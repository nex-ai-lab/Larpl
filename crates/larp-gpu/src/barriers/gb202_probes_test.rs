//! Blackwell (`GB202` `sm_120`) Agility `1.620.2` hardware microbenchmarks:
//! - Probe 1: 4K RTV (`RTV-only` & `RTV|UAV`) and 4K DSV (`D32_FLOAT_S8X24_UINT`) dirty high-entropy
//!   read-layout transition cost (`GENERIC_READ`, `SHADER_RESOURCE`, `DIRECT_QUEUE_SHADER_RESOURCE`,
//!   `COMMON`, `UNORDERED_ACCESS`, plus `DEPTH_STENCIL_READ`).
//! - Probe 2: Wave 4/5 `LARP_DISCARD_ZERO` (`107x Copied + 30x Cleared`) amid `~300 µs` in-flight
//!   compute waves across 4 arms (`2A` current `576001b`, `2B` `SYNC_NONE` + cached footprints,
//!   `2C` `ClearUnorderedAccessViewUint`, `2D` `<8` scoped allowlist).
//! - Probe 3: Mid-`P1` `zero_card_budget` `WriteBufferImmediate` + `host.rs` legacy `COMMON -> UAV`
//!   drain amid `~300 µs` in-flight compute waves across 3 arms (`3A` mid-list `WBI`,
//!   `3B` `COMMON -> UAV` barrier + close `WBI`, `3C` zero mid-list barrier implicit promotion + close `WBI`).

use std::ptr::null_mut;
use std::time::Instant;

use windows::Win32::Foundation::{CloseHandle, HANDLE, RECT};
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::LibraryLoader::{GetModuleFileNameA, GetModuleHandleA};
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::{Interface, s};

use super::{
    ACCESS_COMMON, ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_DEPTH_STENCIL_READ,
    ACCESS_DEPTH_STENCIL_WRITE, ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE,
    ACCESS_UNORDERED_ACCESS, LAYOUT_COMMON, LAYOUT_COPY_DEST, LAYOUT_COPY_SOURCE,
    LAYOUT_DEPTH_STENCIL_READ, LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DIRECT_GENERIC_READ,
    LAYOUT_DIRECT_SHADER_RESOURCE, LAYOUT_GENERIC_READ, LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED,
    LAYOUT_UNORDERED_ACCESS, SYNC_ALL, SYNC_ALL_SHADING, SYNC_CLEAR_UAV, SYNC_COMPUTE_SHADING,
    SYNC_COPY, SYNC_DEPTH_STENCIL, SYNC_NONE, SYNC_RENDER_TARGET, Texture, WHOLE, ZERO_TEXELS,
    record, zero_boxes,
};
use crate::host::{compile, host, root_signature_from_params, transition, wait_test_support};

const FLAG_DISCARD: u32 = 1;

#[derive(Clone, Copy, Debug)]
struct Dist {
    median: f64,
    p10: f64,
    p90: f64,
}

impl Dist {
    fn from_samples(samples: &[f64]) -> Self {
        assert!(!samples.is_empty());
        let mut sorted = samples.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let pct = |p: f64| -> f64 {
            let pos = p * ((sorted.len() - 1) as f64);
            let lo = pos.floor() as usize;
            let hi = pos.ceil() as usize;
            sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
        };
        Self {
            median: pct(0.50),
            p10: pct(0.10),
            p90: pct(0.90),
        }
    }
}

struct BenchCtx {
    device: ID3D12Device,
    device10: ID3D12Device10,
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    list2: ID3D12GraphicsCommandList2,
    list7: ID3D12GraphicsCommandList7,
    fence: ID3D12Fence,
    fence_val: u64,
    event: HANDLE,
    ts_heap: ID3D12QueryHeap,
    ts_freq: u64,
    readback: ID3D12Resource,
    readback_ptr: *mut u8,
}

impl BenchCtx {
    fn new() -> Self {
        let h = host().expect("D3D12 host with enhanced barriers");
        let adapter = wait_test_support::adapter_name(h);
        let d3d12core_path = unsafe {
            match GetModuleHandleA(s!("D3D12Core.dll")) {
                Ok(m) => {
                    let mut buf = [0u8; 512];
                    let len = GetModuleFileNameA(Some(m), &mut buf) as usize;
                    String::from_utf8_lossy(&buf[..len]).into_owned()
                }
                Err(_) => String::from("<D3D12Core.dll not loaded>"),
            }
        };
        let device = h.device.clone();
        let device10: ID3D12Device10 = device.cast().expect("ID3D12Device10");
        let queue: ID3D12CommandQueue = unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
                Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
                NodeMask: 0,
            })
        }
        .expect("CreateCommandQueue");
        let ts_freq = unsafe { queue.GetTimestampFrequency() }.expect("GetTimestampFrequency");
        let alloc: ID3D12CommandAllocator = unsafe {
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
        }
        .expect("CreateCommandAllocator");
        let list: ID3D12GraphicsCommandList = unsafe {
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
        }
        .expect("CreateCommandList");
        unsafe { list.Close() }.expect("initial Close");
        let list2: ID3D12GraphicsCommandList2 = list.cast().expect("ID3D12GraphicsCommandList2");
        let list7: ID3D12GraphicsCommandList7 = list.cast().expect("ID3D12GraphicsCommandList7");
        let fence: ID3D12Fence =
            unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.expect("CreateFence");
        let event = unsafe { CreateEventW(None, false, false, None) }.expect("CreateEventW");
        let mut ts_heap: Option<ID3D12QueryHeap> = None;
        unsafe {
            device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                    Count: 16,
                    NodeMask: 0,
                },
                &mut ts_heap,
            )
        }
        .expect("CreateQueryHeap");
        let ts_heap = ts_heap.expect("ts_heap");

        let rb_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let rb_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        unsafe {
            device.CreateCommittedResource(
                &rb_heap,
                D3D12_HEAP_FLAG_NONE,
                &rb_desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback,
            )
        }
        .expect("CreateCommittedResource readback");
        let readback = readback.expect("readback resource");
        let mut readback_ptr = null_mut();
        unsafe { readback.Map(0, None, Some(&mut readback_ptr)) }.expect("Map readback");

        println!("=== GB202 HARDWARE PROBE CONTEXT ===");
        println!("Adapter           : {adapter}");
        println!("D3D12Core.dll     : {d3d12core_path}");
        println!("TimestampFreq (Hz): {ts_freq}");

        Self {
            device,
            device10,
            queue,
            alloc,
            list,
            list2,
            list7,
            fence,
            fence_val: 0,
            event,
            ts_heap,
            ts_freq,
            readback,
            readback_ptr: readback_ptr.cast(),
        }
    }

    fn begin(&self) {
        unsafe {
            self.alloc.Reset().expect("CommandAllocator::Reset");
            self.list.Reset(&self.alloc, None).expect("CommandList::Reset");
        }
    }

    fn submit_and_wait(&mut self) {
        unsafe {
            self.list.Close().expect("CommandList::Close");
            let cmd: ID3D12CommandList = self.list.cast().expect("ID3D12CommandList");
            self.queue.ExecuteCommandLists(&[Some(cmd)]);
            self.fence_val += 1;
            self.queue
                .Signal(&self.fence, self.fence_val)
                .expect("Queue::Signal");
            if self.fence.GetCompletedValue() < self.fence_val {
                self.fence
                    .SetEventOnCompletion(self.fence_val, self.event)
                    .expect("SetEventOnCompletion");
                let _ = WaitForSingleObject(self.event, INFINITE);
            }
        }
    }

    fn ts_us(&self, slot_a: usize, slot_b: usize) -> f64 {
        let ptr = self.readback_ptr.cast::<u64>();
        let (a, b) = unsafe { (ptr.add(slot_a).read_volatile(), ptr.add(slot_b).read_volatile()) };
        ((b.saturating_sub(a)) as f64) * 1_000_000.0 / (self.ts_freq as f64)
    }

    fn readback_u32(&self, byte_offset: usize) -> u32 {
        unsafe { self.readback_ptr.add(byte_offset).cast::<u32>().read_volatile() }
    }

    fn check_info_queue(&self, context: &str) {
        let Ok(iq) = self.device.cast::<ID3D12InfoQueue>() else {
            return;
        };
        let n = unsafe { iq.GetNumStoredMessages() };
        let mut bad = Vec::new();
        for idx in 0..n {
            let mut len = 0usize;
            let _ = unsafe { iq.GetMessage(idx, None, &mut len) };
            if len == 0 {
                continue;
            }
            let mut bytes = vec![0u8; len];
            let msg_ptr = bytes.as_mut_ptr().cast::<D3D12_MESSAGE>();
            if unsafe { iq.GetMessage(idx, Some(msg_ptr), &mut len) }.is_ok() {
                let msg = unsafe { &*msg_ptr };
                if msg.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 {
                    let desc = unsafe {
                        std::ffi::CStr::from_ptr(msg.pDescription.cast())
                            .to_string_lossy()
                            .into_owned()
                    };
                    bad.push(format!("ID {:?}: {}", msg.ID, desc));
                }
            }
        }
        unsafe { iq.ClearStoredMessages() };
        assert!(
            bad.is_empty(),
            "D3D12 InfoQueue errors in {context}:\n{}",
            bad.join("\n")
        );
    }

    fn create_default_buffer(&self, size: u64, flags: D3D12_RESOURCE_FLAGS) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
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
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut res,
            )
        }
        .expect("CreateCommittedResource buffer");
        res.expect("buffer")
    }

    fn create_texture_layout(
        &self,
        desc1: &D3D12_RESOURCE_DESC1,
        initial_layout: u32,
        clear: Option<&D3D12_CLEAR_VALUE>,
    ) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut tex: Option<ID3D12Resource> = None;
        unsafe {
            self.device10.CreateCommittedResource3(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                desc1,
                D3D12_BARRIER_LAYOUT(initial_layout as i32),
                clear.map(|c| std::ptr::from_ref(c)),
                None::<&ID3D12ProtectedResourceSession>,
                None,
                &mut tex,
            )
        }
        .expect("CreateCommittedResource3");
        tex.expect("texture")
    }
}

impl Drop for BenchCtx {
    fn drop(&mut self) {
        unsafe {
            self.readback.Unmap(0, None);
            let _ = CloseHandle(self.event);
        }
    }
}

struct BusyCompute {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    _buf_a: ID3D12Resource,
    buf_a_va: u64,
    calibrated_iters_full: u32,
    calibrated_iters_wave: u32,
}

impl BusyCompute {
    fn new(ctx: &mut BenchCtx) -> Self {
        const SRC: &str = r#"
cbuffer C : register(b0) { uint iters; uint seed; };
RWByteAddressBuffer out_buf : register(u0);
[numthreads(256, 1, 1)]
void cs_busy(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint gi : SV_GroupIndex) {
    uint v = dtid.x * 747796405u + seed;
    [loop]
    for (uint i = 0; i < iters; ++i) {
        v = (v ^ 61u) ^ (v >> 16u);
        v += (v << 3u);
        v ^= (v >> 4u);
        v *= 0x27d4eb2du;
        v ^= (v >> 15u);
    }
    if (gi == 0u && (v == 0xffffffffu || gid.x < 64u)) {
        out_buf.Store(gid.x * 4u, v);
    }
}
"#;
        let cs = compile(SRC, s!("cs_busy"), s!("cs_5_0")).expect("compile cs_busy");
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Num32BitValues: 2,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let root = root_signature_from_params(&ctx.device, &params).expect("cs_busy root");
        let pso: ID3D12PipelineState = unsafe {
            ctx.device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: cs.as_ptr().cast(),
                        BytecodeLength: cs.len(),
                    },
                    ..Default::default()
                })
        }
        .expect("cs_busy PSO");

        let buf_a = ctx.create_default_buffer(1 << 20, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let buf_a_va = unsafe { buf_a.GetGPUVirtualAddress() };

        let mut me = Self {
            root,
            pso,
            _buf_a: buf_a,
            buf_a_va,
            calibrated_iters_full: 4096,
            calibrated_iters_wave: 4096,
        };
        me.calibrated_iters_full = me.calibrate(ctx, 2048, 1, 300.0);
        // 4 dispatches of 80 groups (~half-GPU occupancy on 188-SM GB202 -> 2 overlapping waves) totaling ~300 us
        me.calibrated_iters_wave = me.calibrate(ctx, 80, 4, 300.0);
        me
    }

    fn record_dispatches(
        &self,
        list: &ID3D12GraphicsCommandList,
        groups: u32,
        dispatches: u32,
        iters: u32,
        seed_base: u32,
    ) {
        unsafe {
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            for d in 0..dispatches {
                let consts = [iters, seed_base.wrapping_add(d * 7919)];
                list.SetComputeRoot32BitConstants(0, 2, consts.as_ptr().cast(), 0);
                list.SetComputeRootUnorderedAccessView(1, self.buf_a_va + u64::from(d) * 4096);
                list.Dispatch(groups, 1, 1);
            }
        }
    }

    fn calibrate(&self, ctx: &mut BenchCtx, groups: u32, dispatches: u32, target_us: f64) -> u32 {
        let mut iters = 2048u32;
        for _ in 0..7 {
            let mut samples = Vec::with_capacity(8);
            for rep in 0..8 {
                ctx.begin();
                unsafe {
                    ctx.list
                        .EndQuery(&ctx.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                }
                self.record_dispatches(&ctx.list, groups, dispatches, iters, rep + 1);
                unsafe {
                    ctx.list
                        .EndQuery(&ctx.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                    ctx.list.ResolveQueryData(
                        &ctx.ts_heap,
                        D3D12_QUERY_TYPE_TIMESTAMP,
                        0,
                        2,
                        &ctx.readback,
                        0,
                    );
                }
                ctx.submit_and_wait();
                if rep >= 2 {
                    samples.push(ctx.ts_us(0, 1));
                }
            }
            let med = Dist::from_samples(&samples).median.max(1.0);
            if (target_us * 0.90..=target_us * 1.10).contains(&med) {
                break;
            }
            let scaled = ((iters as f64) * (target_us / med)).round() as u32;
            iters = scaled.clamp(64, 500_000);
        }
        println!(
            "Calibrated cs_busy ({dispatches}x Dispatch({groups},1,1)) -> loop_iters={iters}"
        );
        iters
    }
}

fn run_probe1(ctx: &mut BenchCtx, warmup: usize, iters: usize) {
    println!("\n=== PROBE 1: 4K RT & DSV READ-LAYOUT DCC / HI-Z EXPANSION ===");

    const HLSL: &str = r#"
cbuffer C : register(b0) { uint seed; };
uint pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
float4 vs_main(uint vid : SV_VertexID) : SV_Position {
    float2 uv = float2((vid << 1u) & 2u, vid & 2u);
    return float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.5, 1.0);
}
float4 ps_color(float4 pos : SV_Position) : SV_Target0 {
    uint2 p = uint2(pos.xy);
    uint h0 = pcg(p.x * 1664525u ^ p.y * 1013904223u ^ seed);
    uint h1 = pcg(h0 ^ 0x9e3779b9u);
    float r = (float(h0 & 0xffffu) / 65535.0) * 6.0 - 3.0;
    float g = (float(h0 >> 16u) / 65535.0) * 10.0 - 5.0;
    float b = (float(h1 & 0xffffu) / 65535.0) * 2.0 - 0.5;
    float a = (float(h1 >> 16u) / 65535.0);
    return float4(r, g, b, a);
}
float ps_depth(float4 pos : SV_Position) : SV_Depth {
    uint2 p = uint2(pos.xy);
    uint h = pcg(p.x * 2246822519u ^ p.y * 3266489917u ^ seed);
    return 0.001 + 0.998 * (float(h & 0xffffffu) / 16777215.0);
}
"#;
    let vs = compile(HLSL, s!("vs_main"), s!("vs_5_0")).expect("compile vs_main");
    let ps_color = compile(HLSL, s!("ps_color"), s!("ps_5_0")).expect("compile ps_color");
    let ps_depth = compile(HLSL, s!("ps_depth"), s!("ps_5_0")).expect("compile ps_depth");

    let param = D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: 0,
                Num32BitValues: 1,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
    };
    let gfx_root = root_signature_from_params(&ctx.device, &[param]).expect("gfx_root");

    let mut rtv_formats = [DXGI_FORMAT_UNKNOWN; 8];
    rtv_formats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;

    let color_pso: ID3D12PipelineState = unsafe {
        ctx.device
            .CreateGraphicsPipelineState(&D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&gfx_root),
                VS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: vs.as_ptr().cast(),
                    BytecodeLength: vs.len(),
                },
                PS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: ps_color.as_ptr().cast(),
                    BytecodeLength: ps_color.len(),
                },
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: rtv_formats,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            })
    }
    .expect("color_pso");

    let stencil_op = D3D12_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D12_STENCIL_OP_REPLACE,
        StencilDepthFailOp: D3D12_STENCIL_OP_REPLACE,
        StencilPassOp: D3D12_STENCIL_OP_REPLACE,
        StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    let depth_pso: ID3D12PipelineState = unsafe {
        ctx.device
            .CreateGraphicsPipelineState(&D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&gfx_root),
                VS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: vs.as_ptr().cast(),
                    BytecodeLength: vs.len(),
                },
                PS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: ps_depth.as_ptr().cast(),
                    BytecodeLength: ps_depth.len(),
                },
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    StencilEnable: true.into(),
                    StencilReadMask: 0xff,
                    StencilWriteMask: 0xff,
                    FrontFace: stencil_op,
                    BackFace: stencil_op,
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            })
    }
    .expect("depth_pso");

    let mk_desc1 = |format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS| D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 3840,
        Height: 2160,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: flags,
        ..Default::default()
    };

    let color_clear = D3D12_CLEAR_VALUE {
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        Anonymous: D3D12_CLEAR_VALUE_0 {
            Color: [0.0, 0.0, 0.0, 0.0],
        },
    };
    let depth_clear = D3D12_CLEAR_VALUE {
        Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        Anonymous: D3D12_CLEAR_VALUE_0 {
            DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
                Depth: 1.0,
                Stencil: 0,
            },
        },
    };

    let rtv_only = ctx.create_texture_layout(
        &mk_desc1(
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ),
        LAYOUT_RENDER_TARGET,
        Some(&color_clear),
    );
    let rtv_uav = ctx.create_texture_layout(
        &mk_desc1(
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ),
        LAYOUT_RENDER_TARGET,
        Some(&color_clear),
    );
    let dsv_tex = ctx.create_texture_layout(
        &mk_desc1(
            DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ),
        LAYOUT_DEPTH_STENCIL_WRITE,
        Some(&depth_clear),
    );

    let rtv_heap: ID3D12DescriptorHeap = unsafe {
        ctx.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            NumDescriptors: 2,
            ..Default::default()
        })
    }
    .expect("rtv_heap");
    let rtv_step = unsafe {
        ctx.device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV)
    } as usize;
    let rtv_base = unsafe { rtv_heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
    let rtv_h0 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv_base };
    let rtv_h1 = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: rtv_base + rtv_step,
    };
    unsafe {
        ctx.device.CreateRenderTargetView(&rtv_only, None, rtv_h0);
        ctx.device.CreateRenderTargetView(&rtv_uav, None, rtv_h1);
    }

    let dsv_heap: ID3D12DescriptorHeap = unsafe {
        ctx.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
            NumDescriptors: 1,
            ..Default::default()
        })
    }
    .expect("dsv_heap");
    let dsv_h0 = unsafe { dsv_heap.GetCPUDescriptorHandleForHeapStart() };
    unsafe {
        ctx.device.CreateDepthStencilView(&dsv_tex, None, dsv_h0);
    }

    // Measure empty timestamp pair floor first.
    let mut noop_gpu = Vec::with_capacity(iters);
    for rep in 0..(warmup + iters) {
        ctx.begin();
        unsafe {
            ctx.list
                .EndQuery(&ctx.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            ctx.list
                .EndQuery(&ctx.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            ctx.list.ResolveQueryData(
                &ctx.ts_heap,
                D3D12_QUERY_TYPE_TIMESTAMP,
                0,
                2,
                &ctx.readback,
                0,
            );
        }
        ctx.submit_and_wait();
        if rep >= warmup {
            noop_gpu.push(ctx.ts_us(0, 1));
        }
    }
    let noop_d = Dist::from_samples(&noop_gpu);
    println!(
        "PROBE1_NOOP_TIMESTAMP_FLOOR | gpu_med={:.3} p10={:.3} p90={:.3} us",
        noop_d.median, noop_d.p10, noop_d.p90
    );

    struct TargetSpec {
        name: &'static str,
        layout: u32,
        access: u32,
        sync: u32,
        needs_uav: bool,
        dsv_only: bool,
    }

    let targets = [
        TargetSpec {
            name: "1_GENERIC_READ(SRV|COPY_SRC,ALL_SHADING|COPY)",
            layout: LAYOUT_GENERIC_READ,
            access: ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE,
            sync: SYNC_ALL_SHADING | SYNC_COPY,
            needs_uav: false,
            dsv_only: false,
        },
        TargetSpec {
            name: "2_SHADER_RESOURCE(SRV,ALL_SHADING)",
            layout: LAYOUT_SHADER_RESOURCE,
            access: ACCESS_SHADER_RESOURCE,
            sync: SYNC_ALL_SHADING,
            needs_uav: false,
            dsv_only: false,
        },
        TargetSpec {
            name: "3_DIRECT_QUEUE_SHADER_RESOURCE(SRV,ALL_SHADING)",
            layout: LAYOUT_DIRECT_SHADER_RESOURCE,
            access: ACCESS_SHADER_RESOURCE,
            sync: SYNC_ALL_SHADING,
            needs_uav: false,
            dsv_only: false,
        },
        TargetSpec {
            name: "4_COMMON(ACCESS_COMMON,SYNC_ALL)",
            layout: LAYOUT_COMMON,
            access: ACCESS_COMMON,
            sync: SYNC_ALL,
            needs_uav: false,
            dsv_only: false,
        },
        TargetSpec {
            name: "5_UNORDERED_ACCESS(UAV,COMPUTE_SHADING)",
            layout: LAYOUT_UNORDERED_ACCESS,
            access: ACCESS_UNORDERED_ACCESS,
            sync: SYNC_COMPUTE_SHADING,
            needs_uav: true,
            dsv_only: false,
        },
        TargetSpec {
            name: "6_DIRECT_QUEUE_GENERIC_READ(SRV|COPY_SRC)",
            layout: LAYOUT_DIRECT_GENERIC_READ,
            access: ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE,
            sync: SYNC_ALL_SHADING | SYNC_COPY,
            needs_uav: false,
            dsv_only: false,
        },
        TargetSpec {
            name: "7_DEPTH_STENCIL_READ(DS_READ,SYNC_DS)",
            layout: LAYOUT_DEPTH_STENCIL_READ,
            access: ACCESS_DEPTH_STENCIL_READ,
            sync: SYNC_DEPTH_STENCIL,
            needs_uav: false,
            dsv_only: true,
        },
    ];

    let vp = [D3D12_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: 3840.0,
        Height: 2160.0,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    }];
    let sc = [RECT {
        left: 0,
        top: 0,
        right: 3840,
        bottom: 2160,
    }];

    let surfaces: [(&str, &ID3D12Resource, bool, bool, D3D12_CPU_DESCRIPTOR_HANDLE); 3] = [
        ("4K_RGBA16F_RTV_ONLY", &rtv_only, false, false, rtv_h0),
        ("4K_RGBA16F_RTV_UAV", &rtv_uav, true, false, rtv_h1),
        ("4K_D32FS8_DSV", &dsv_tex, false, true, dsv_h0),
    ];

    for (surf_name, res, has_uav, is_dsv, view_handle) in surfaces {
        let (write_layout, write_access, write_sync) = if is_dsv {
            (
                LAYOUT_DEPTH_STENCIL_WRITE,
                ACCESS_DEPTH_STENCIL_WRITE,
                SYNC_DEPTH_STENCIL,
            )
        } else {
            (LAYOUT_RENDER_TARGET, ACCESS_RENDER_TARGET, SYNC_RENDER_TARGET)
        };

        for tgt in &targets {
            if tgt.needs_uav && !has_uav {
                continue;
            }
            if tgt.dsv_only && !is_dsv {
                continue;
            }

            let mut gpu_samples = Vec::with_capacity(iters);
            let mut cpu_samples = Vec::with_capacity(iters);

            for rep in 0..(warmup + iters) {
                // Step 1: High-entropy procedural draw to genuinely dirty every 4K tile, then drain GPU.
                ctx.begin();
                unsafe {
                    ctx.list.SetGraphicsRootSignature(&gfx_root);
                    ctx.list
                        .SetPipelineState(if is_dsv { &depth_pso } else { &color_pso });
                    ctx.list
                        .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    ctx.list.RSSetViewports(&vp);
                    ctx.list.RSSetScissorRects(&sc);
                    if is_dsv {
                        ctx.list.OMSetRenderTargets(0, None, false, Some(&view_handle));
                        ctx.list.OMSetStencilRef(((rep * 13 + 7) & 0xff) as u32);
                    } else {
                        ctx.list
                            .OMSetRenderTargets(1, Some(&view_handle), false, None);
                    }
                    let seed = (rep as u32).wrapping_mul(0x9e37_79b9).wrapping_add(1);
                    ctx.list.SetGraphicsRoot32BitConstant(0, seed, 0);
                    ctx.list.DrawInstanced(3, 1, 0, 0);
                }
                ctx.submit_and_wait();

                // Step 2: Isolated transition out of RENDER_TARGET / DEPTH_STENCIL_WRITE -> target layout.
                let to_read = [Texture {
                    sync: [write_sync, tgt.sync],
                    access: [write_access, tgt.access],
                    layout: [write_layout, tgt.layout],
                    resource: res.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                }];
                let back_to_write = [Texture {
                    sync: [tgt.sync, write_sync],
                    access: [tgt.access, write_access],
                    layout: [LayoutBefore(tgt.layout).0, write_layout],
                    resource: res.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                }];

                ctx.begin();
                unsafe {
                    ctx.list
                        .EndQuery(&ctx.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                }
                let t_cpu = Instant::now();
                record(&ctx.list7, &[], &to_read, false);
                let cpu_us = t_cpu.elapsed().as_nanos() as f64 / 1000.0;
                unsafe {
                    ctx.list
                        .EndQuery(&ctx.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                    ctx.list.ResolveQueryData(
                        &ctx.ts_heap,
                        D3D12_QUERY_TYPE_TIMESTAMP,
                        0,
                        2,
                        &ctx.readback,
                        0,
                    );
                }
                record(&ctx.list7, &[], &back_to_write, false);
                ctx.submit_and_wait();
                if rep == 0 {
                    ctx.check_info_queue(&format!("Probe1 {surf_name} -> {}", tgt.name));
                }
                if rep >= warmup {
                    gpu_samples.push(ctx.ts_us(0, 1));
                    cpu_samples.push(cpu_us);
                }
            }

            let gd = Dist::from_samples(&gpu_samples);
            let cd = Dist::from_samples(&cpu_samples);
            println!(
                "PROBE1_DRAINED | {:<21} | {:<48} | gpu_med={:7.3} p10={:7.3} p90={:7.3} us | cpu_med={:6.3} p10={:6.3} p90={:6.3} us",
                surf_name, tgt.name, gd.median, gd.p10, gd.p90, cd.median, cd.p10, cd.p90
            );

            // Also measure single-list in-place transition (no intervening ExecuteCommandLists boundary between 4K draw and barrier):
            let mut inlist_gpu = Vec::with_capacity(iters);
            for rep in 0..(warmup + iters) {
                let to_read = [Texture {
                    sync: [write_sync, tgt.sync],
                    access: [write_access, tgt.access],
                    layout: [write_layout, tgt.layout],
                    resource: res.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                }];
                let back_to_write = [Texture {
                    sync: [tgt.sync, write_sync],
                    access: [tgt.access, write_access],
                    layout: [LayoutBefore(tgt.layout).0, write_layout],
                    resource: res.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                }];
                ctx.begin();
                unsafe {
                    ctx.list.SetGraphicsRootSignature(&gfx_root);
                    ctx.list
                        .SetPipelineState(if is_dsv { &depth_pso } else { &color_pso });
                    ctx.list
                        .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    ctx.list.RSSetViewports(&vp);
                    ctx.list.RSSetScissorRects(&sc);
                    if is_dsv {
                        ctx.list.OMSetRenderTargets(0, None, false, Some(&view_handle));
                        ctx.list.OMSetStencilRef(((rep * 13 + 7) & 0xff) as u32);
                    } else {
                        ctx.list
                            .OMSetRenderTargets(1, Some(&view_handle), false, None);
                    }
                    let seed = (rep as u32).wrapping_mul(0x85eb_ca6b).wrapping_add(11);
                    ctx.list.SetGraphicsRoot32BitConstant(0, seed, 0);
                    ctx.list.DrawInstanced(3, 1, 0, 0);
                    ctx.list
                        .EndQuery(&ctx.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                }
                record(&ctx.list7, &[], &to_read, false);
                unsafe {
                    ctx.list
                        .EndQuery(&ctx.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                    ctx.list.ResolveQueryData(
                        &ctx.ts_heap,
                        D3D12_QUERY_TYPE_TIMESTAMP,
                        0,
                        2,
                        &ctx.readback,
                        0,
                    );
                }
                record(&ctx.list7, &[], &back_to_write, false);
                ctx.submit_and_wait();
                if rep == 0 {
                    ctx.check_info_queue(&format!("Probe1 InList {surf_name} -> {}", tgt.name));
                }
                if rep >= warmup {
                    inlist_gpu.push(ctx.ts_us(0, 1));
                }
            }
            let igd = Dist::from_samples(&inlist_gpu);
            println!(
                "PROBE1_INLIST  | {:<21} | {:<48} | gpu_med={:7.3} p10={:7.3} p90={:7.3} us",
                surf_name, tgt.name, igd.median, igd.p10, igd.p90
            );
        }
    }
}

struct LayoutBefore(u32);

struct CachedUavSub {
    sub_index: u32,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    cpu_uav: D3D12_CPU_DESCRIPTOR_HANDLE,
    gpu_uav: D3D12_GPU_DESCRIPTOR_HANDLE,
}

struct Probe2UavTex {
    res: ID3D12Resource,
    allowlisted: bool,
    subs: Vec<CachedUavSub>,
}

struct Probe2RtvTex {
    res: ID3D12Resource,
    rtv_format: DXGI_FORMAT,
    cached_rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    final_layout: u32,
    final_access: u32,
    final_sync: u32,
    allowlisted: bool,
}

fn run_probe2(ctx: &mut BenchCtx, busy: &BusyCompute, warmup: usize, iters: usize) {
    println!("\n=== PROBE 2: WAVE 4/5 LARP_DISCARD_ZERO (107x COPIED + 30x CLEARED) ===");

    let zero_buf = ctx.create_default_buffer(ZERO_TEXELS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

    // 107 unshared committed UAV textures (~96.9 MiB across 2D, mipmapped 2D, and 3D volume formats).
    // (count, is_3d, width, height, depth, mips, res_fmt, uav_uint_fmt)
    let uav_specs: [(usize, bool, u64, u32, u16, u16, DXGI_FORMAT, DXGI_FORMAT); 5] = [
        (
            3,
            false,
            1920,
            1080,
            1,
            1,
            DXGI_FORMAT_R16G16B16A16_TYPELESS,
            DXGI_FORMAT_R16G16B16A16_UINT,
        ),
        (
            12,
            false,
            1024,
            512,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_TYPELESS,
            DXGI_FORMAT_R8G8B8A8_UINT,
        ),
        (
            24,
            false,
            256,
            256,
            1,
            3,
            DXGI_FORMAT_R16G16_TYPELESS,
            DXGI_FORMAT_R16G16_UINT,
        ),
        (
            24,
            true,
            64,
            64,
            16,
            1,
            DXGI_FORMAT_R16G16B16A16_TYPELESS,
            DXGI_FORMAT_R16G16B16A16_UINT,
        ),
        (
            44,
            false,
            256,
            128,
            1,
            1,
            DXGI_FORMAT_R32_TYPELESS,
            DXGI_FORMAT_R32_UINT,
        ),
    ];

    let total_uav_subs: u32 = uav_specs
        .iter()
        .map(|s| (s.0 as u32) * u32::from(s.5))
        .sum();

    let uav_cpu_heap: ID3D12DescriptorHeap = unsafe {
        ctx.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: total_uav_subs,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        })
    }
    .expect("uav_cpu_heap");
    let uav_gpu_heap: ID3D12DescriptorHeap = unsafe {
        ctx.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: total_uav_subs,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })
    }
    .expect("uav_gpu_heap");
    let uav_step = unsafe {
        ctx.device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    } as usize;
    let uav_cpu_base = unsafe { uav_cpu_heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
    let uav_gpu_cpu_base = unsafe { uav_gpu_heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
    let uav_gpu_base = unsafe { uav_gpu_heap.GetGPUDescriptorHandleForHeapStart() }.ptr;

    let mut uavs = Vec::with_capacity(107);
    let mut uav_slot = 0usize;
    let mut total_uav_bytes = 0u64;

    for (count, is_3d, w, h, d, mips, res_fmt, uint_fmt) in uav_specs {
        for idx in 0..count {
            let desc1 = D3D12_RESOURCE_DESC1 {
                Dimension: if is_3d {
                    D3D12_RESOURCE_DIMENSION_TEXTURE3D
                } else {
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D
                },
                Width: w,
                Height: h,
                DepthOrArraySize: d,
                MipLevels: mips,
                Format: res_fmt,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let res = ctx.create_texture_layout(&desc1, LAYOUT_COMMON, None);
            let legacy_desc = unsafe { res.GetDesc() };
            let mut subs = Vec::with_capacity(usize::from(mips));
            for mip in 0..u32::from(mips) {
                let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
                let mut total_bytes = 0u64;
                unsafe {
                    ctx.device.GetCopyableFootprints(
                        &legacy_desc,
                        mip,
                        1,
                        0,
                        Some(&mut fp),
                        None,
                        None,
                        Some(&mut total_bytes),
                    );
                }
                total_uav_bytes += total_bytes;
                let cpu_uav = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: uav_cpu_base + uav_slot * uav_step,
                };
                let gpu_uav = D3D12_GPU_DESCRIPTOR_HANDLE {
                    ptr: uav_gpu_base + (uav_slot * uav_step) as u64,
                };
                uav_slot += 1;
                let uav_desc = if is_3d {
                    D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: uint_fmt,
                        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
                        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Texture3D: D3D12_TEX3D_UAV {
                                MipSlice: mip,
                                FirstWSlice: 0,
                                WSize: (u32::from(d) >> mip).max(1),
                            },
                        },
                    }
                } else {
                    D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: uint_fmt,
                        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_UAV {
                                MipSlice: mip,
                                PlaneSlice: 0,
                            },
                        },
                    }
                };
                let gpu_cpu_uav = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: uav_gpu_cpu_base + (uav_slot - 1) * uav_step,
                };
                unsafe {
                    ctx.device
                        .CreateUnorderedAccessView(&res, None, Some(&uav_desc), cpu_uav);
                    ctx.device
                        .CreateUnorderedAccessView(&res, None, Some(&uav_desc), gpu_cpu_uav);
                }
                subs.push(CachedUavSub {
                    sub_index: mip,
                    footprint: fp,
                    cpu_uav,
                    gpu_uav,
                });
            }
            // Allowlist 2 UAVs in Arm 2D (1x 1024x512 water target + 1x 64x64x16 volume target).
            let allowlisted = (w == 1024 && idx == 0) || (is_3d && idx == 0);
            uavs.push(Probe2UavTex {
                res,
                allowlisted,
                subs,
            });
        }
    }
    assert_eq!(uavs.len(), 107);

    // 30 RTV textures (cached heap for 2B/2C/2D + scratch dynamic heap for 2A uncached simulation).
    let rtv_cached_heap: ID3D12DescriptorHeap = unsafe {
        ctx.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            NumDescriptors: 30,
            ..Default::default()
        })
    }
    .expect("rtv_cached_heap");
    let rtv_dyn_heap: ID3D12DescriptorHeap = unsafe {
        ctx.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            NumDescriptors: 30,
            ..Default::default()
        })
    }
    .expect("rtv_dyn_heap");
    let rtv_step = unsafe {
        ctx.device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV)
    } as usize;
    let rtv_cached_base = unsafe { rtv_cached_heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
    let rtv_dyn_base = unsafe { rtv_dyn_heap.GetCPUDescriptorHandleForHeapStart() }.ptr;

    let rtv_specs: [(usize, u64, u32, DXGI_FORMAT, bool); 3] = [
        (2, 1920, 1080, DXGI_FORMAT_R16G16B16A16_FLOAT, true), // #5320 Focus Mode SRVs
        (4, 1024, 1024, DXGI_FORMAT_R8G8B8A8_UNORM, false),    // #8 water/blood UAVs
        (24, 512, 256, DXGI_FORMAT_R16G16B16A16_FLOAT, true),
    ];

    let mut rtvs = Vec::with_capacity(30);
    let mut rtv_idx = 0usize;
    let mut total_rtv_bytes = 0u64;
    for (count, w, h, fmt, to_srv) in rtv_specs {
        for i in 0..count {
            let desc1 = D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: w,
                Height: h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: fmt,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                    | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let clear = D3D12_CLEAR_VALUE {
                Format: fmt,
                Anonymous: D3D12_CLEAR_VALUE_0 {
                    Color: [0.0, 0.0, 0.0, 0.0],
                },
            };
            let res = ctx.create_texture_layout(&desc1, LAYOUT_COMMON, Some(&clear));
            let bpp = if fmt == DXGI_FORMAT_R8G8B8A8_UNORM { 4 } else { 8 };
            total_rtv_bytes += w * u64::from(h) * bpp;
            let cached_rtv = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: rtv_cached_base + rtv_idx * rtv_step,
            };
            unsafe {
                ctx.device.CreateRenderTargetView(&res, None, cached_rtv);
            }
            let (final_layout, final_access, final_sync) = if to_srv && (i % 2 == 0) {
                (
                    LAYOUT_GENERIC_READ,
                    ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE,
                    SYNC_ALL_SHADING | SYNC_COPY,
                )
            } else {
                (
                    LAYOUT_UNORDERED_ACCESS,
                    ACCESS_UNORDERED_ACCESS,
                    SYNC_COMPUTE_SHADING,
                )
            };
            // Allowlist 4 RTVs in Arm 2D (2x 1920x1080 #5320 Focus Mode + 2x 1024x1024 #8 water/blood = 6 total with 2 UAVs).
            let allowlisted = (w == 1920) || (w == 1024 && i < 2);
            rtvs.push(Probe2RtvTex {
                res,
                rtv_format: fmt,
                cached_rtv,
                final_layout,
                final_access,
                final_sync,
                allowlisted,
            });
            rtv_idx += 1;
        }
    }
    assert_eq!(rtvs.len(), 30);
    let allow_count =
        uavs.iter().filter(|u| u.allowlisted).count() + rtvs.iter().filter(|r| r.allowlisted).count();
    println!(
        "Probe 2 pool allocated: 107 UAVs ({:.2} MiB, {} subresources) + 30 RTVs ({:.2} MiB), Arm 2D allowlist={} textures",
        total_uav_bytes as f64 / (1024.0 * 1024.0),
        total_uav_subs,
        total_rtv_bytes as f64 / (1024.0 * 1024.0),
        allow_count
    );

    // One-shot functional verification that both Arm 2B (CopyTextureRegion) and Arm 2C (ClearUnorderedAccessViewUint)
    // zero dirty UAV texels bit-for-bit on GB202 silicon.
    for verify_mode in ["2B_COPY", "2C_CLEAR_UINT"] {
        let u0 = &uavs[0];
        let sub0 = &u0.subs[0];
        ctx.begin();
        record(
            &ctx.list7,
            &[],
            &[Texture {
                sync: [SYNC_NONE, SYNC_CLEAR_UAV],
                access: [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS],
                layout: [LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS],
                resource: u0.res.as_raw(),
                sub: WHOLE,
                flags: FLAG_DISCARD,
            }],
        false,
        );
        unsafe {
            ctx.list7.SetDescriptorHeaps(&[Some(uav_gpu_heap.clone())]);
            ctx.list7.ClearUnorderedAccessViewUint(
                sub0.gpu_uav,
                sub0.cpu_uav,
                &u0.res,
                &[0xdead_beef; 4],
                &[],
            );
        }
        ctx.submit_and_wait();

        ctx.begin();
        if verify_mode == "2B_COPY" {
            record(
                &ctx.list7,
                &[],
                &[Texture {
                    sync: [SYNC_NONE, SYNC_COPY],
                    access: [ACCESS_NO_ACCESS, ACCESS_COPY_DEST],
                    layout: [LAYOUT_UNDEFINED, LAYOUT_COPY_DEST],
                    resource: u0.res.as_raw(),
                    sub: WHOLE,
                    flags: FLAG_DISCARD,
                }],
            false,
        );
            let whole = sub0.footprint;
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(&u0.res) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            for [y, z, height, depth] in
                zero_boxes(whole.Footprint.Height, whole.Footprint.Depth, whole.Footprint.RowPitch)
            {
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: unsafe { std::mem::transmute_copy(&zero_buf) },
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Height: height,
                                Depth: depth,
                                ..whole.Footprint
                            },
                        },
                    },
                };
                unsafe { ctx.list7.CopyTextureRegion(&to, 0, y, z, &from, None) };
            }
            record(
                &ctx.list7,
                &[],
                &[Texture {
                    sync: [SYNC_COPY, SYNC_COPY],
                    access: [ACCESS_COPY_DEST, ACCESS_COPY_SOURCE],
                    layout: [LAYOUT_COPY_DEST, LAYOUT_COPY_SOURCE],
                    resource: u0.res.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                }],
            false,
        );
        } else {
            record(
                &ctx.list7,
                &[],
                &[Texture {
                    sync: [SYNC_NONE, SYNC_CLEAR_UAV],
                    access: [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS],
                    layout: [LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS],
                    resource: u0.res.as_raw(),
                    sub: WHOLE,
                    flags: FLAG_DISCARD,
                }],
            false,
        );
            unsafe {
                ctx.list7.SetDescriptorHeaps(&[Some(uav_gpu_heap.clone())]);
                ctx.list7.ClearUnorderedAccessViewUint(
                    sub0.gpu_uav,
                    sub0.cpu_uav,
                    &u0.res,
                    &[0; 4],
                    &[],
                );
            }
            record(
                &ctx.list7,
                &[],
                &[Texture {
                    sync: [SYNC_CLEAR_UAV, SYNC_COPY],
                    access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE],
                    layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_COPY_SOURCE],
                    resource: u0.res.as_raw(),
                    sub: WHOLE,
                    flags: 0,
                }],
            false,
        );
        }
        // Copy 1x1 row (256-byte row pitch, 1 row -> 256 bytes) into a dedicated 512-byte verification readback buffer
        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(&u0.res) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(&ctx.readback) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 512,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R16G16B16A16_TYPELESS,
                        Width: 32,
                        Height: 1,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let box_1row = D3D12_BOX {
            left: 0,
            top: 0,
            front: 0,
            right: 32,
            bottom: 1,
            back: 1,
        };
        unsafe {
            ctx.list7
                .CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, Some(&box_1row));
        }
        ctx.submit_and_wait();
        ctx.check_info_queue(&format!("Probe2 zeroing verify {verify_mode}"));
        for word in 0..64 {
            assert_eq!(
                ctx.readback_u32(512 + word * 4),
                0,
                "Probe2 {verify_mode} failed to zero dirty texel word {word}"
            );
        }
    }
    println!("Probe 2 functional zeroing verification (0xDEADBEEF -> 0x00000000) PASSED for 2B & 2C");

    // Pre-allocated scratch vectors so Vec capacity growth never pollutes CPU recording timing.
    let mut b_first = Vec::with_capacity(140);
    let mut b_to_copy = Vec::with_capacity(110);
    let mut b_then = Vec::with_capacity(140);

    for (p2_mode, p2_straddled) in [
        ("AHEAD_FULL_SM_300US", false),
        ("STRADDLED_WAVES_300US", true),
    ] {
        let mut base_gpu = Vec::with_capacity(iters);
        for rep in 0..(warmup + iters) {
            ctx.begin();
            unsafe {
                ctx.list
                    .EndQuery(&ctx.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            }
            if !p2_straddled {
                busy.record_dispatches(
                    &ctx.list,
                    2048,
                    1,
                    busy.calibrated_iters_full,
                    (rep as u32) * 17 + 3,
                );
            } else {
                busy.record_dispatches(
                    &ctx.list,
                    80,
                    2,
                    busy.calibrated_iters_wave,
                    (rep as u32) * 17 + 3,
                );
                busy.record_dispatches(
                    &ctx.list,
                    80,
                    2,
                    busy.calibrated_iters_wave,
                    (rep as u32) * 17 + 103,
                );
            }
            unsafe {
                ctx.list
                    .EndQuery(&ctx.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                ctx.list.ResolveQueryData(
                    &ctx.ts_heap,
                    D3D12_QUERY_TYPE_TIMESTAMP,
                    0,
                    2,
                    &ctx.readback,
                    0,
                );
            }
            ctx.submit_and_wait();
            if rep >= warmup {
                base_gpu.push(ctx.ts_us(0, 1));
            }
        }
        let base_d = Dist::from_samples(&base_gpu);
        println!(
            "PROBE2_COMPUTE_ONLY [{p2_mode}] | gpu_med={:7.3} p10={:7.3} p90={:7.3} us",
            base_d.median, base_d.p10, base_d.p90
        );

    for arm in [
        "2A_CURRENT_576001B",
        "2A_CACHED_KEEP_SYNC_ALL",
        "2B_SYNC_NONE_CACHED",
        "2C_CLEAR_UAV_UINT",
        "2D_SCOPED_ALLOWLIST_6",
    ] {
        let mut raw_gpu = Vec::with_capacity(iters);
        let mut delta_gpu = Vec::with_capacity(iters);
        let mut rec_cpu = Vec::with_capacity(iters);

        for rep in 0..(warmup + iters) {
            // Paired per-iteration iso-clock baseline submission right ahead of the arm submission:
            ctx.begin();
            unsafe {
                ctx.list
                    .EndQuery(&ctx.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            }
            if !p2_straddled {
                busy.record_dispatches(
                    &ctx.list,
                    2048,
                    1,
                    busy.calibrated_iters_full,
                    (rep as u32) * 17 + 3,
                );
            } else {
                busy.record_dispatches(
                    &ctx.list,
                    80,
                    2,
                    busy.calibrated_iters_wave,
                    (rep as u32) * 17 + 3,
                );
                busy.record_dispatches(
                    &ctx.list,
                    80,
                    2,
                    busy.calibrated_iters_wave,
                    (rep as u32) * 17 + 103,
                );
            }
            unsafe {
                ctx.list
                    .EndQuery(&ctx.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                ctx.list.ResolveQueryData(
                    &ctx.ts_heap,
                    D3D12_QUERY_TYPE_TIMESTAMP,
                    0,
                    2,
                    &ctx.readback,
                    0,
                );
            }
            ctx.submit_and_wait();
            let paired_base_us = ctx.ts_us(0, 1);

            ctx.begin();
            unsafe {
                ctx.list
                    .EndQuery(&ctx.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            }
            if !p2_straddled {
                busy.record_dispatches(
                    &ctx.list,
                    2048,
                    1,
                    busy.calibrated_iters_full,
                    (rep as u32) * 17 + 3,
                );
            } else {
                busy.record_dispatches(
                    &ctx.list,
                    80,
                    2,
                    busy.calibrated_iters_wave,
                    (rep as u32) * 17 + 3,
                );
            }

            let t_cpu = Instant::now();
            b_first.clear();
            b_to_copy.clear();
            b_then.clear();

            match arm {
                "2A_CURRENT_576001B" => {
                    // 1. cleared_slots: uncached GetDesc() on all 30 RTVs.
                    let mut _needed = 0usize;
                    for r in &rtvs {
                        let d = unsafe { r.res.GetDesc() };
                        _needed = _needed.max(usize::from(d.MipLevels.max(1)));
                    }
                    // 2. First barrier batch: wait_for_the_memory forces SYNC_ALL on all 30 RTVs + 107 UAVs!
                    for r in &rtvs {
                        b_first.push(Texture {
                            sync: [SYNC_ALL, SYNC_RENDER_TARGET],
                            access: [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET],
                            layout: [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET],
                            resource: r.res.as_raw(),
                            sub: WHOLE,
                            flags: FLAG_DISCARD,
                        });
                        b_then.push(Texture {
                            sync: [SYNC_RENDER_TARGET, r.final_sync],
                            access: [ACCESS_RENDER_TARGET, r.final_access],
                            layout: [LAYOUT_RENDER_TARGET, r.final_layout],
                            resource: r.res.as_raw(),
                            sub: WHOLE,
                            flags: 0,
                        });
                    }
                    for u in &uavs {
                        b_first.push(Texture {
                            sync: [SYNC_ALL, SYNC_COMPUTE_SHADING],
                            access: [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS],
                            layout: [LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS],
                            resource: u.res.as_raw(),
                            sub: WHOLE,
                            flags: FLAG_DISCARD,
                        });
                        b_to_copy.push(Texture {
                            sync: [SYNC_ALL, SYNC_COPY],
                            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_DEST],
                            layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_COPY_DEST],
                            resource: u.res.as_raw(),
                            sub: WHOLE,
                            flags: 0,
                        });
                    }
                    record(&ctx.list7, &[], &b_first, false);

                    // 3. 30x clear_range: uncached GetDesc() + CreateRenderTargetView + ClearRenderTargetView.
                    for (slot, r) in rtvs.iter().enumerate() {
                        let d = unsafe { r.res.GetDesc() };
                        let mips = u32::from(d.MipLevels).max(1);
                        for mip in 0..mips {
                            let h = D3D12_CPU_DESCRIPTOR_HANDLE {
                                ptr: rtv_dyn_base + slot * rtv_step,
                            };
                            let view = D3D12_RENDER_TARGET_VIEW_DESC {
                                Format: r.rtv_format,
                                ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                                Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                                    Texture2D: D3D12_TEX2D_RTV {
                                        MipSlice: mip,
                                        PlaneSlice: 0,
                                    },
                                },
                            };
                            unsafe {
                                ctx.device.CreateRenderTargetView(&r.res, Some(&view), h);
                                ctx.list7.ClearRenderTargetView(h, &[0.0; 4], None);
                            }
                        }
                    }

                    // 4. copied_batch to_copy (second SYNC_ALL!) + uncached GetDesc/GetCopyableFootprints + CopyTextureRegion.
                    record(&ctx.list7, &[], &b_to_copy, false);
                    for u in &uavs {
                        let d = unsafe { u.res.GetDesc() };
                        let mips = u32::from(d.MipLevels).max(1);
                        for index in 0..mips {
                            let mut whole = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
                            unsafe {
                                ctx.device.GetCopyableFootprints(
                                    &d,
                                    index,
                                    1,
                                    0,
                                    Some(&mut whole),
                                    None,
                                    None,
                                    None,
                                );
                            }
                            let to = D3D12_TEXTURE_COPY_LOCATION {
                                pResource: unsafe { std::mem::transmute_copy(&u.res) },
                                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                    SubresourceIndex: index,
                                },
                            };
                            for [y, z, height, depth] in zero_boxes(
                                whole.Footprint.Height,
                                whole.Footprint.Depth,
                                whole.Footprint.RowPitch,
                            ) {
                                let from = D3D12_TEXTURE_COPY_LOCATION {
                                    pResource: unsafe { std::mem::transmute_copy(&zero_buf) },
                                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                            Offset: 0,
                                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                                Height: height,
                                                Depth: depth,
                                                ..whole.Footprint
                                            },
                                        },
                                    },
                                };
                                unsafe {
                                    ctx.list7.CopyTextureRegion(&to, 0, y, z, &from, None);
                                }
                            }
                        }
                        b_then.push(Texture {
                            sync: [SYNC_COPY, SYNC_COMPUTE_SHADING],
                            access: [ACCESS_COPY_DEST, ACCESS_UNORDERED_ACCESS],
                            layout: [LAYOUT_COPY_DEST, LAYOUT_UNORDERED_ACCESS],
                            resource: u.res.as_raw(),
                            sub: WHOLE,
                            flags: 0,
                        });
                    }
                    // 5. Final restore batch.
                    record(&ctx.list7, &[], &b_then, false);
                }
                "2A_CACHED_KEEP_SYNC_ALL" => {
                    // Identical 576001b GPU barrier/command stream (SYNC_ALL + 3-barrier copy bounce),
                    // but with pre-cached footprints & RTV descriptors (isolates pure CPU cache win vs GPU SYNC_ALL).
                    for r in &rtvs {
                        b_first.push(Texture {
                            sync: [SYNC_ALL, SYNC_RENDER_TARGET],
                            access: [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET],
                            layout: [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET],
                            resource: r.res.as_raw(),
                            sub: WHOLE,
                            flags: FLAG_DISCARD,
                        });
                        b_then.push(Texture {
                            sync: [SYNC_RENDER_TARGET, r.final_sync],
                            access: [ACCESS_RENDER_TARGET, r.final_access],
                            layout: [LAYOUT_RENDER_TARGET, r.final_layout],
                            resource: r.res.as_raw(),
                            sub: WHOLE,
                            flags: 0,
                        });
                    }
                    for u in &uavs {
                        b_first.push(Texture {
                            sync: [SYNC_ALL, SYNC_COMPUTE_SHADING],
                            access: [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS],
                            layout: [LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS],
                            resource: u.res.as_raw(),
                            sub: WHOLE,
                            flags: FLAG_DISCARD,
                        });
                        b_to_copy.push(Texture {
                            sync: [SYNC_ALL, SYNC_COPY],
                            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_DEST],
                            layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_COPY_DEST],
                            resource: u.res.as_raw(),
                            sub: WHOLE,
                            flags: 0,
                        });
                    }
                    record(&ctx.list7, &[], &b_first, false);
                    for r in &rtvs {
                        unsafe {
                            ctx.list7
                                .ClearRenderTargetView(r.cached_rtv, &[0.0; 4], None);
                        }
                    }
                    record(&ctx.list7, &[], &b_to_copy, false);
                    for u in &uavs {
                        for sub in &u.subs {
                            let whole = sub.footprint;
                            let to = D3D12_TEXTURE_COPY_LOCATION {
                                pResource: unsafe { std::mem::transmute_copy(&u.res) },
                                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                    SubresourceIndex: sub.sub_index,
                                },
                            };
                            for [y, z, height, depth] in zero_boxes(
                                whole.Footprint.Height,
                                whole.Footprint.Depth,
                                whole.Footprint.RowPitch,
                            ) {
                                let from = D3D12_TEXTURE_COPY_LOCATION {
                                    pResource: unsafe { std::mem::transmute_copy(&zero_buf) },
                                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                            Offset: 0,
                                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                                Height: height,
                                                Depth: depth,
                                                ..whole.Footprint
                                            },
                                        },
                                    },
                                };
                                unsafe {
                                    ctx.list7.CopyTextureRegion(&to, 0, y, z, &from, None);
                                }
                            }
                        }
                        b_then.push(Texture {
                            sync: [SYNC_COPY, SYNC_COMPUTE_SHADING],
                            access: [ACCESS_COPY_DEST, ACCESS_UNORDERED_ACCESS],
                            layout: [LAYOUT_COPY_DEST, LAYOUT_UNORDERED_ACCESS],
                            resource: u.res.as_raw(),
                            sub: WHOLE,
                            flags: 0,
                        });
                    }
                    record(&ctx.list7, &[], &b_then, false);
                }
                "2B_SYNC_NONE_CACHED" => {
                    // Single entry batch: SyncBefore = SYNC_NONE (no drain of in-flight compute!), UAVs straight to COPY_DEST.
                    for r in &rtvs {
                        b_first.push(Texture {
                            sync: [SYNC_NONE, SYNC_RENDER_TARGET],
                            access: [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET],
                            layout: [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET],
                            resource: r.res.as_raw(),
                            sub: WHOLE,
                            flags: FLAG_DISCARD,
                        });
                        b_then.push(Texture {
                            sync: [SYNC_RENDER_TARGET, r.final_sync],
                            access: [ACCESS_RENDER_TARGET, r.final_access],
                            layout: [LAYOUT_RENDER_TARGET, r.final_layout],
                            resource: r.res.as_raw(),
                            sub: WHOLE,
                            flags: 0,
                        });
                    }
                    for u in &uavs {
                        b_first.push(Texture {
                            sync: [SYNC_NONE, SYNC_COPY],
                            access: [ACCESS_NO_ACCESS, ACCESS_COPY_DEST],
                            layout: [LAYOUT_UNDEFINED, LAYOUT_COPY_DEST],
                            resource: u.res.as_raw(),
                            sub: WHOLE,
                            flags: FLAG_DISCARD,
                        });
                        b_then.push(Texture {
                            sync: [SYNC_COPY, SYNC_COMPUTE_SHADING],
                            access: [ACCESS_COPY_DEST, ACCESS_UNORDERED_ACCESS],
                            layout: [LAYOUT_COPY_DEST, LAYOUT_UNORDERED_ACCESS],
                            resource: u.res.as_raw(),
                            sub: WHOLE,
                            flags: 0,
                        });
                    }
                    record(&ctx.list7, &[], &b_first, false);
                    for r in &rtvs {
                        unsafe {
                            ctx.list7
                                .ClearRenderTargetView(r.cached_rtv, &[0.0; 4], None);
                        }
                    }
                    for u in &uavs {
                        for sub in &u.subs {
                            let whole = sub.footprint;
                            let to = D3D12_TEXTURE_COPY_LOCATION {
                                pResource: unsafe { std::mem::transmute_copy(&u.res) },
                                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                    SubresourceIndex: sub.sub_index,
                                },
                            };
                            for [y, z, height, depth] in zero_boxes(
                                whole.Footprint.Height,
                                whole.Footprint.Depth,
                                whole.Footprint.RowPitch,
                            ) {
                                let from = D3D12_TEXTURE_COPY_LOCATION {
                                    pResource: unsafe { std::mem::transmute_copy(&zero_buf) },
                                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                            Offset: 0,
                                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                                Height: height,
                                                Depth: depth,
                                                ..whole.Footprint
                                            },
                                        },
                                    },
                                };
                                unsafe {
                                    ctx.list7.CopyTextureRegion(&to, 0, y, z, &from, None);
                                }
                            }
                        }
                    }
                    record(&ctx.list7, &[], &b_then, false);
                }
                "2C_CLEAR_UAV_UINT" => {
                    for r in &rtvs {
                        b_first.push(Texture {
                            sync: [SYNC_NONE, SYNC_RENDER_TARGET],
                            access: [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET],
                            layout: [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET],
                            resource: r.res.as_raw(),
                            sub: WHOLE,
                            flags: FLAG_DISCARD,
                        });
                        b_then.push(Texture {
                            sync: [SYNC_RENDER_TARGET, r.final_sync],
                            access: [ACCESS_RENDER_TARGET, r.final_access],
                            layout: [LAYOUT_RENDER_TARGET, r.final_layout],
                            resource: r.res.as_raw(),
                            sub: WHOLE,
                            flags: 0,
                        });
                    }
                    for u in &uavs {
                        b_first.push(Texture {
                            sync: [SYNC_NONE, SYNC_CLEAR_UAV],
                            access: [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS],
                            layout: [LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS],
                            resource: u.res.as_raw(),
                            sub: WHOLE,
                            flags: FLAG_DISCARD,
                        });
                        b_then.push(Texture {
                            sync: [SYNC_CLEAR_UAV, SYNC_COMPUTE_SHADING],
                            access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
                            layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS],
                            resource: u.res.as_raw(),
                            sub: WHOLE,
                            flags: 0,
                        });
                    }
                    record(&ctx.list7, &[], &b_first, false);
                    unsafe {
                        ctx.list7.SetDescriptorHeaps(&[Some(uav_gpu_heap.clone())]);
                    }
                    for r in &rtvs {
                        unsafe {
                            ctx.list7
                                .ClearRenderTargetView(r.cached_rtv, &[0.0; 4], None);
                        }
                    }
                    for u in &uavs {
                        for sub in &u.subs {
                            unsafe {
                                ctx.list7.ClearUnorderedAccessViewUint(
                                    sub.gpu_uav,
                                    sub.cpu_uav,
                                    &u.res,
                                    &[0, 0, 0, 0],
                                    &[],
                                );
                            }
                        }
                    }
                    record(&ctx.list7, &[], &b_then, false);
                }
                "2D_SCOPED_ALLOWLIST_6" => {
                    // Only the 6 allowlisted (#5320 Focus Mode + #8 water/blood) textures get zeroed;
                    // the other 131 pass straight through UNDEFINED -> target_layout + DISCARD.
                    for r in &rtvs {
                        if r.allowlisted {
                            b_first.push(Texture {
                                sync: [SYNC_NONE, SYNC_RENDER_TARGET],
                                access: [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET],
                                layout: [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET],
                                resource: r.res.as_raw(),
                                sub: WHOLE,
                                flags: FLAG_DISCARD,
                            });
                            b_then.push(Texture {
                                sync: [SYNC_RENDER_TARGET, r.final_sync],
                                access: [ACCESS_RENDER_TARGET, r.final_access],
                                layout: [LAYOUT_RENDER_TARGET, r.final_layout],
                                resource: r.res.as_raw(),
                                sub: WHOLE,
                                flags: 0,
                            });
                        } else {
                            b_first.push(Texture {
                                sync: [SYNC_NONE, r.final_sync],
                                access: [ACCESS_NO_ACCESS, r.final_access],
                                layout: [LAYOUT_UNDEFINED, r.final_layout],
                                resource: r.res.as_raw(),
                                sub: WHOLE,
                                flags: FLAG_DISCARD,
                            });
                        }
                    }
                    for u in &uavs {
                        if u.allowlisted {
                            b_first.push(Texture {
                                sync: [SYNC_NONE, SYNC_COPY],
                                access: [ACCESS_NO_ACCESS, ACCESS_COPY_DEST],
                                layout: [LAYOUT_UNDEFINED, LAYOUT_COPY_DEST],
                                resource: u.res.as_raw(),
                                sub: WHOLE,
                                flags: FLAG_DISCARD,
                            });
                            b_then.push(Texture {
                                sync: [SYNC_COPY, SYNC_COMPUTE_SHADING],
                                access: [ACCESS_COPY_DEST, ACCESS_UNORDERED_ACCESS],
                                layout: [LAYOUT_COPY_DEST, LAYOUT_UNORDERED_ACCESS],
                                resource: u.res.as_raw(),
                                sub: WHOLE,
                                flags: 0,
                            });
                        } else {
                            b_first.push(Texture {
                                sync: [SYNC_NONE, SYNC_COMPUTE_SHADING],
                                access: [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS],
                                layout: [LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS],
                                resource: u.res.as_raw(),
                                sub: WHOLE,
                                flags: FLAG_DISCARD,
                            });
                        }
                    }
                    record(&ctx.list7, &[], &b_first, false);
                    for r in rtvs.iter().filter(|r| r.allowlisted) {
                        unsafe {
                            ctx.list7
                                .ClearRenderTargetView(r.cached_rtv, &[0.0; 4], None);
                        }
                    }
                    for u in uavs.iter().filter(|u| u.allowlisted) {
                        for sub in &u.subs {
                            let whole = sub.footprint;
                            let to = D3D12_TEXTURE_COPY_LOCATION {
                                pResource: unsafe { std::mem::transmute_copy(&u.res) },
                                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                    SubresourceIndex: sub.sub_index,
                                },
                            };
                            for [y, z, height, depth] in zero_boxes(
                                whole.Footprint.Height,
                                whole.Footprint.Depth,
                                whole.Footprint.RowPitch,
                            ) {
                                let from = D3D12_TEXTURE_COPY_LOCATION {
                                    pResource: unsafe { std::mem::transmute_copy(&zero_buf) },
                                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                            Offset: 0,
                                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                                Height: height,
                                                Depth: depth,
                                                ..whole.Footprint
                                            },
                                        },
                                    },
                                };
                                unsafe {
                                    ctx.list7.CopyTextureRegion(&to, 0, y, z, &from, None);
                                }
                            }
                        }
                    }
                    record(&ctx.list7, &[], &b_then, false);
                }
                _ => unreachable!(),
            }

            let cpu_us = t_cpu.elapsed().as_nanos() as f64 / 1000.0;
            if p2_straddled {
                busy.record_dispatches(
                    &ctx.list,
                    80,
                    2,
                    busy.calibrated_iters_wave,
                    (rep as u32) * 17 + 103,
                );
            }
            unsafe {
                ctx.list
                    .EndQuery(&ctx.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                ctx.list.ResolveQueryData(
                    &ctx.ts_heap,
                    D3D12_QUERY_TYPE_TIMESTAMP,
                    0,
                    2,
                    &ctx.readback,
                    0,
                );
            }
            ctx.submit_and_wait();
            if rep == 0 {
                ctx.check_info_queue(&format!("Probe2 {p2_mode} {arm}"));
            }
            if rep >= warmup {
                let g = ctx.ts_us(0, 1);
                raw_gpu.push(g);
                delta_gpu.push(g - paired_base_us);
                rec_cpu.push(cpu_us);
            }
        }

        let rg = Dist::from_samples(&raw_gpu);
        let dg = Dist::from_samples(&delta_gpu);
        let rc = Dist::from_samples(&rec_cpu);
        println!(
            "PROBE2 [{:<21}] | {:<23} | eop_gpu_med={:7.3} (p10={:7.3} p90={:7.3}) us | net_gpu_med={:+7.3} (p10={:+7.3} p90={:+7.3}) us | cpu_rec_med={:7.3} (p10={:7.3} p90={:7.3}) us",
            p2_mode,
            arm,
            rg.median,
            rg.p10,
            rg.p90,
            dg.median,
            dg.p10,
            dg.p90,
            rc.median,
            rc.p10,
            rc.p90
        );
    }
    }
}

fn run_probe3(ctx: &mut BenchCtx, busy: &BusyCompute, warmup: usize, iters: usize) {
    println!("\n=== PROBE 3: MID-P1 ZERO_CARD_BUDGET WBI + LEGACY COMMON->UAV DRAIN ===");

    const CONSUMER_HLSL: &str = r#"
RWByteAddressBuffer budget : register(u0);
[numthreads(64, 1, 1)]
void cs_consumer(uint3 dtid : SV_DispatchThreadID) {
    uint prev;
    budget.InterlockedAdd(0u, 1u, prev);
}
"#;
    let cs_bytes =
        compile(CONSUMER_HLSL, s!("cs_consumer"), s!("cs_5_0")).expect("compile cs_consumer");
    let param = D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: 0,
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let consumer_root = root_signature_from_params(&ctx.device, &[param]).expect("consumer_root");
    let consumer_pso: ID3D12PipelineState = unsafe {
        ctx.device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&consumer_root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: cs_bytes.as_ptr().cast(),
                    BytecodeLength: cs_bytes.len(),
                },
                ..Default::default()
            })
    }
    .expect("consumer_pso");

    // Unrelated 4-byte budget buffer B (DEFAULT heap, ALLOW_UNORDERED_ACCESS) + persistent 64B zero UPLOAD buffer.
    let budget_b = ctx.create_default_buffer(4, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let budget_b_va = unsafe { budget_b.GetGPUVirtualAddress() };
    let wbi_zero = [D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
        Dest: budget_b_va,
        Value: 0,
    }];
    let upload_zeros = {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        unsafe {
            ctx.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut res,
                )
                .expect("CreateCommittedResource upload_zeros");
            let res = res.expect("upload_zeros");
            let mut ptr = null_mut();
            res.Map(0, None, Some(&mut ptr)).expect("Map upload_zeros");
            std::ptr::write_bytes(ptr.cast::<u8>(), 0, 64);
            res.Unmap(0, None);
            res
        }
    };

    // Run both topologies:
    // 1. AHEAD_ONLY_300US: 1x 2048-group (~300 us) ahead of budget_op + consumer_cs
    // 2. STRADDLED_WAVES_300US: 2x 80-group ahead + budget_op + consumer_cs + 2x 80-group behind (~300 us overlapping waves)
    for (mode_name, straddled) in [
        ("AHEAD_300US", false),
        ("STRADDLED_WAVES_300US", true),
    ] {
        // Measure [compute_only] baseline for this topology
        let mut base_gpu = Vec::with_capacity(iters);
        for rep in 0..(warmup + iters) {
            ctx.begin();
            unsafe {
                ctx.list
                    .EndQuery(&ctx.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            }
            if !straddled {
                busy.record_dispatches(
                    &ctx.list,
                    2048,
                    1,
                    busy.calibrated_iters_full,
                    (rep as u32) * 31 + 5,
                );
            } else {
                busy.record_dispatches(
                    &ctx.list,
                    80,
                    2,
                    busy.calibrated_iters_wave,
                    (rep as u32) * 31 + 5,
                );
                busy.record_dispatches(
                    &ctx.list,
                    80,
                    2,
                    busy.calibrated_iters_wave,
                    (rep as u32) * 31 + 105,
                );
            }
            unsafe {
                ctx.list
                    .EndQuery(&ctx.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                ctx.list.ResolveQueryData(
                    &ctx.ts_heap,
                    D3D12_QUERY_TYPE_TIMESTAMP,
                    0,
                    2,
                    &ctx.readback,
                    0,
                );
            }
            ctx.submit_and_wait();
            if rep >= warmup {
                base_gpu.push(ctx.ts_us(0, 1));
            }
        }
        let base_d = Dist::from_samples(&base_gpu);
        println!(
            "PROBE3_COMPUTE_ONLY [{mode_name}] | gpu_med={:7.3} p10={:7.3} p90={:7.3} us",
            base_d.median, base_d.p10, base_d.p90
        );

        for arm in [
            "3A_MID_WBI_CLOSE_OFF",
            "3B_MID_COMMON_TO_UAV_BUG",
            "3C_ZERO_MID_BARRIER_FIX",
            "3D_ZERO_MID_CLOSE_COPY",
        ] {
            // Prime budget_b to 0 in COMMON state before starting 3B / 3C.
            ctx.begin();
            unsafe {
                ctx.list.ResourceBarrier(&[transition(
                    &budget_b,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
                ctx.list2.WriteBufferImmediate(1, wbi_zero.as_ptr(), None);
                ctx.list.ResourceBarrier(&[transition(
                    &budget_b,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COMMON,
                )]);
            }
            ctx.submit_and_wait();

            let mut mid_delta_gpu = Vec::with_capacity(iters);
            let mut full_delta_gpu = Vec::with_capacity(iters);
            let mut mid_raw_gpu = Vec::with_capacity(iters);
            let mut full_raw_gpu = Vec::with_capacity(iters);
            let mut rec_cpu = Vec::with_capacity(iters);

            for rep in 0..(warmup + iters) {
                // Paired per-iteration iso-clock baseline submission right ahead of the arm submission:
                ctx.begin();
                unsafe {
                    ctx.list
                        .EndQuery(&ctx.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                }
                if !straddled {
                    busy.record_dispatches(
                        &ctx.list,
                        2048,
                        1,
                        busy.calibrated_iters_full,
                        (rep as u32) * 31 + 5,
                    );
                } else {
                    busy.record_dispatches(
                        &ctx.list,
                        80,
                        2,
                        busy.calibrated_iters_wave,
                        (rep as u32) * 31 + 5,
                    );
                    busy.record_dispatches(
                        &ctx.list,
                        80,
                        2,
                        busy.calibrated_iters_wave,
                        (rep as u32) * 31 + 105,
                    );
                }
                unsafe {
                    ctx.list
                        .EndQuery(&ctx.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                    ctx.list.ResolveQueryData(
                        &ctx.ts_heap,
                        D3D12_QUERY_TYPE_TIMESTAMP,
                        0,
                        2,
                        &ctx.readback,
                        0,
                    );
                }
                ctx.submit_and_wait();
                let paired_base_us = ctx.ts_us(0, 1);

                ctx.begin();
                unsafe {
                    ctx.list
                        .EndQuery(&ctx.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                }

                if !straddled {
                    busy.record_dispatches(
                        &ctx.list,
                        2048,
                        1,
                        busy.calibrated_iters_full,
                        (rep as u32) * 31 + 5,
                    );
                } else {
                    busy.record_dispatches(
                        &ctx.list,
                        80,
                        2,
                        busy.calibrated_iters_wave,
                        (rep as u32) * 31 + 5,
                    );
                }

                let t_mid_cpu = Instant::now();
                match arm {
                    "3A_MID_WBI_CLOSE_OFF" => unsafe {
                        ctx.list.ResourceBarrier(&[transition(
                            &budget_b,
                            D3D12_RESOURCE_STATE_COMMON,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        )]);
                        ctx.list2.WriteBufferImmediate(1, wbi_zero.as_ptr(), None);
                        ctx.list.ResourceBarrier(&[transition(
                            &budget_b,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        )]);
                    },
                    "3B_MID_COMMON_TO_UAV_BUG" => unsafe {
                        ctx.list.ResourceBarrier(&[transition(
                            &budget_b,
                            D3D12_RESOURCE_STATE_COMMON,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        )]);
                    },
                    "3C_ZERO_MID_BARRIER_FIX" | "3D_ZERO_MID_CLOSE_COPY" => {
                        // Zero mid-list barrier: rely on D3D12 implicit COMMON -> UNORDERED_ACCESS buffer promotion!
                    }
                    _ => unreachable!(),
                }
                let mid_cpu_us = t_mid_cpu.elapsed().as_nanos() as f64 / 1000.0;

                // Consumer clamp CS atomic increment on budget_b (verifies 0 -> 64 and drives implicit promotion in 3C).
                unsafe {
                    ctx.list.SetComputeRootSignature(&consumer_root);
                    ctx.list.SetPipelineState(&consumer_pso);
                    ctx.list
                        .SetComputeRootUnorderedAccessView(0, budget_b_va);
                    ctx.list.Dispatch(1, 1, 1);
                }

                if straddled {
                    busy.record_dispatches(
                        &ctx.list,
                        80,
                        2,
                        busy.calibrated_iters_wave,
                        (rep as u32) * 31 + 105,
                    );
                }

                unsafe {
                    // T1: end of active P1 compute + mid-list budget op (before list-close epilogue)
                    ctx.list
                        .EndQuery(&ctx.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);

                    // Close-time card_budget_out epilogue (readback copy + optional hoisted WBI zero)
                    ctx.list.ResourceBarrier(&[transition(
                        &budget_b,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    ctx.list
                        .CopyBufferRegion(&ctx.readback, 64, &budget_b, 0, 4);
                    if arm == "3A_MID_WBI_CLOSE_OFF" {
                        ctx.list.ResourceBarrier(&[transition(
                            &budget_b,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_COMMON,
                        )]);
                    } else {
                        ctx.list.ResourceBarrier(&[transition(
                            &budget_b,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        )]);
                        if arm == "3D_ZERO_MID_CLOSE_COPY" {
                            ctx.list
                                .CopyBufferRegion(&budget_b, 0, &upload_zeros, 0, 4);
                        } else {
                            ctx.list2.WriteBufferImmediate(1, wbi_zero.as_ptr(), None);
                        }
                        ctx.list.ResourceBarrier(&[transition(
                            &budget_b,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_COMMON,
                        )]);
                    }

                    // T2: full command-list EOP including close-time epilogue / hoisted WBI
                    ctx.list
                        .EndQuery(&ctx.ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 2);
                    ctx.list.ResolveQueryData(
                        &ctx.ts_heap,
                        D3D12_QUERY_TYPE_TIMESTAMP,
                        0,
                        3,
                        &ctx.readback,
                        0,
                    );
                }

                ctx.submit_and_wait();
                if rep == 0 {
                    ctx.check_info_queue(&format!("Probe3 {mode_name} {arm}"));
                }
                let observed = ctx.readback_u32(64);
                assert_eq!(
                    observed, 64,
                    "Probe3 {mode_name} {arm} iter {rep}: budget_b atomic sum expected 64, got {observed}"
                );

                if rep >= warmup {
                    let g_mid = ctx.ts_us(0, 1);
                    let g_full = ctx.ts_us(0, 2);
                    mid_raw_gpu.push(g_mid);
                    full_raw_gpu.push(g_full);
                    mid_delta_gpu.push(g_mid - paired_base_us);
                    full_delta_gpu.push(g_full - paired_base_us);
                    rec_cpu.push(mid_cpu_us);
                }
            }

            let mr = Dist::from_samples(&mid_raw_gpu);
            let md = Dist::from_samples(&mid_delta_gpu);
            let fr = Dist::from_samples(&full_raw_gpu);
            let fd = Dist::from_samples(&full_delta_gpu);
            let rc = Dist::from_samples(&rec_cpu);
            println!(
                "PROBE3 [{:<21}] | {:<24} | mid_eop={:7.3} net_mid={:+7.3} (p10={:+7.3} p90={:+7.3}) us | close_eop={:7.3} net_close={:+7.3} (p10={:+7.3} p90={:+7.3}) us | cpu_rec={:6.3} (p10={:6.3} p90={:6.3}) us",
                mode_name,
                arm,
                mr.median,
                md.median,
                md.p10,
                md.p90,
                fr.median,
                fd.median,
                fd.p10,
                fd.p90,
                rc.median,
                rc.p10,
                rc.p90
            );
        }
    }
}

#[test]
#[ignore = "requires hardware D3D12 enhanced barriers (GB202 Agility 1.620.2); run in isolation"]
fn gb202_w5b_barrier_discard_wbi_probes() {
    let iters = std::env::var("LARP_W5B_PROBE_ITERS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(96)
        .max(4);
    let warmup = std::env::var("LARP_W5B_PROBE_WARMUP")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(16)
        .max(2);
    let filter = std::env::var("LARP_W5B_PROBE_FILTER").unwrap_or_else(|_| "123".to_owned());

    println!("Running gb202_w5b_barrier_discard_wbi_probes (warmup={warmup}, iters={iters}, filter={filter})");
    let mut ctx = BenchCtx::new();

    if filter.contains('1') {
        run_probe1(&mut ctx, warmup, iters);
    }
    if filter.contains('2') || filter.contains('3') {
        let busy = BusyCompute::new(&mut ctx);
        if filter.contains('2') {
            run_probe2(&mut ctx, &busy, warmup, iters);
        }
        if filter.contains('3') {
            run_probe3(&mut ctx, &busy, warmup, iters);
        }
    }
    println!("\n=== ALL REQUESTED W5B GB202 PROBES COMPLETED CLEANLY ===");
}
