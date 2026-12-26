use std::ffi::c_void;
use std::ptr::{from_ref, null, null_mut};
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D::Fxc::{D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCompile};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R11G11B10_FLOAT,
    DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT,
    DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use windows::core::{IUnknown, Interface, PCSTR};

use super::{
    ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET,
    ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, GROUP_TEXTURE, Group, LAYOUT_COPY_DEST,
    LAYOUT_COPY_SOURCE, LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED,
    LAYOUT_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING, SYNC_COPY, SYNC_NONE, SYNC_RENDER_TARGET,
    TextureRecord, WHOLE, title_groups,
};
use crate::host::{Host, HostList, host, wait_test_support};
use crate::object::{S_OK, This};
use crate::resource::{self, HostTexture};

mod discard_rule;

const DISCARD: u32 = 1;
const NOTHING: (u32, u32, u32) = (SYNC_NONE, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED);
const UAV_STATE: (u32, u32, u32) = (
    SYNC_COMPUTE_SHADING,
    ACCESS_UNORDERED_ACCESS,
    LAYOUT_UNORDERED_ACCESS,
);
const SRV_STATE: (u32, u32, u32) = (
    SYNC_COMPUTE_SHADING,
    ACCESS_SHADER_RESOURCE,
    LAYOUT_SHADER_RESOURCE,
);
const COPY_FROM: (u32, u32, u32) = (SYNC_COPY, ACCESS_COPY_SOURCE, LAYOUT_COPY_SOURCE);
const RT_STATE: (u32, u32, u32) = (
    SYNC_RENDER_TARGET,
    ACCESS_RENDER_TARGET,
    LAYOUT_RENDER_TARGET,
);

const HLSL_UINT: &str = r#"
cbuffer Params : register(b0) {
    uint width;
    uint height;
    uint canary;
    uint written_val;
};
RWTexture2D<uint> uav_tex : register(u0);
RWByteAddressBuffer stats : register(u1);
Texture2D<uint> srv_tex : register(t0);

[numthreads(8, 8, 1)]
void fill_canary(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= width || tid.y >= height) return;
    uav_tex[tid.xy] = (canary ^ (tid.x * 73856093u) ^ (tid.y * 19349663u)) | 1u;
}

[numthreads(8, 8, 1)]
void partial_write(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= width || tid.y >= height) return;
    uint old_v = uav_tex[tid.xy];
    if (old_v != 0u) {
        stats.InterlockedAdd(0, 1);
    }
    if ((tid.x & 3u) == 0u && (tid.y & 3u) == 0u) {
        uav_tex[tid.xy] = written_val;
    }
}

[numthreads(8, 8, 1)]
void verify_srv(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= width || tid.y >= height) return;
    uint v = srv_tex.Load(int3(tid.xy, 0));
    if ((tid.x & 3u) == 0u && (tid.y & 3u) == 0u) {
        if (v == written_val) {
            stats.InterlockedAdd(12, 1);
        } else {
            stats.InterlockedAdd(4, 1);
        }
    } else {
        if (v == 0u) {
            stats.InterlockedAdd(16, 1);
        } else {
            stats.InterlockedAdd(8, 1);
        }
    }
}
"#;

const HLSL_FLOAT: &str = r#"
cbuffer Params : register(b0) {
    uint width;
    uint height;
    uint has_alpha;
    uint _pad;
};
RWTexture2D<float4> uav_tex : register(u0);
RWByteAddressBuffer stats : register(u1);
Texture2D<float4> srv_tex : register(t0);

[numthreads(8, 8, 1)]
void fill_canary(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= width || tid.y >= height) return;
    uav_tex[tid.xy] = float4(0.75, 0.5, 0.25, 1.0);
}

[numthreads(8, 8, 1)]
void partial_write(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= width || tid.y >= height) return;
    float4 old_v = uav_tex[tid.xy];
    uint nz = asuint(old_v.x) | asuint(old_v.y) | asuint(old_v.z) | (has_alpha != 0u ? asuint(old_v.w) : 0u);
    if (nz != 0u) {
        stats.InterlockedAdd(0, 1);
    }
    if ((tid.x & 3u) == 0u && (tid.y & 3u) == 0u) {
        uav_tex[tid.xy] = float4(0.5, 0.25, 0.75, 1.0);
    }
}

[numthreads(8, 8, 1)]
void verify_srv(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= width || tid.y >= height) return;
    float4 v = srv_tex.Load(int3(tid.xy, 0));
    if ((tid.x & 3u) == 0u && (tid.y & 3u) == 0u) {
        bool ok = abs(v.x - 0.5) < 0.02 && abs(v.y - 0.25) < 0.02 && abs(v.z - 0.75) < 0.02
            && (has_alpha == 0u || abs(v.w - 1.0) < 0.02);
        if (ok) {
            stats.InterlockedAdd(12, 1);
        } else {
            stats.InterlockedAdd(4, 1);
        }
    } else {
        uint nz = asuint(v.x) | asuint(v.y) | asuint(v.z) | (has_alpha != 0u ? asuint(v.w) : 0u);
        if (nz == 0u) {
            stats.InterlockedAdd(16, 1);
        } else {
            stats.InterlockedAdd(8, 1);
        }
    }
}
"#;

unsafe extern "system" fn message(
    _: D3D12_MESSAGE_CATEGORY,
    severity: D3D12_MESSAGE_SEVERITY,
    id: D3D12_MESSAGE_ID,
    description: PCSTR,
    context: *mut c_void,
) {
    if severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 || id == D3D12_MESSAGE_ID_INVALID_BARRIER_ACCESS
    {
        let error = unsafe { &*context.cast::<AtomicI32>() };
        if error.compare_exchange(-1, id.0, Relaxed, Relaxed).is_ok() && !description.is_null() {
            use std::io::Write;
            let text = unsafe { std::ffi::CStr::from_ptr(description.as_ptr().cast()) };
            let _ = writeln!(
                std::io::stderr().lock(),
                "D3D12 ID {}: {}",
                id.0,
                text.to_string_lossy()
            );
        }
    }
}

struct Callback(ID3D12InfoQueue1, u32, &'static AtomicI32);
impl Callback {
    fn listen(host: &Host, error: &'static AtomicI32) -> Option<Self> {
        let queue = host.device.cast::<ID3D12InfoQueue1>().ok()?;
        error.store(-1, Relaxed);
        let mut cookie = 0;
        unsafe {
            queue.RegisterMessageCallback(
                Some(message),
                D3D12_MESSAGE_CALLBACK_FLAG_NONE,
                from_ref(error).cast_mut().cast(),
                &mut cookie,
            )
        }
        .ok()?;
        Some(Self(queue, cookie, error))
    }

    fn assert_clean(&self) {
        assert_eq!(self.2.load(Relaxed), -1, "D3D12 validation message ID");
    }
}

impl Drop for Callback {
    fn drop(&mut self) {
        let _ = unsafe { self.0.UnregisterMessageCallback(self.1) };
    }
}

fn compile_cs(source: &str, entry: &str) -> Vec<u8> {
    let mut code: Option<ID3DBlob> = None;
    let mut err: Option<ID3DBlob> = None;
    let entry_c = std::ffi::CString::new(entry).unwrap();
    let target_c = std::ffi::CString::new("cs_5_1").unwrap();
    let hr = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            PCSTR::null(),
            None,
            None,
            PCSTR(entry_c.as_ptr().cast()),
            PCSTR(target_c.as_ptr().cast()),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0,
            &mut code,
            Some(&mut err),
        )
    };
    if let Err(e) = hr {
        let msg = err
            .map(|b| unsafe {
                std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())
                    .to_vec()
            })
            .map(|v| String::from_utf8_lossy(&v).into_owned())
            .unwrap_or_default();
        panic!("D3DCompile({entry}) failed: {e:?}: {msg}");
    }
    let blob = code.expect("compiled shader blob");
    unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
            .to_vec()
    }
}

fn make_root_sig(device: &ID3D12Device) -> ID3D12RootSignature {
    let uav_range = [D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        NumDescriptors: 2,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: 0,
    }];
    let srv_range = [D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: 0,
    }];
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 4,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: uav_range.as_ptr(),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: srv_range.as_ptr(),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        NumStaticSamplers: 0,
        pStaticSamplers: null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    let mut blob: Option<ID3DBlob> = None;
    let mut err: Option<ID3DBlob> = None;
    unsafe { D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, Some(&mut err)) }
        .expect("serialize root sig");
    let blob = blob.unwrap();
    let bytes = unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    };
    unsafe { device.CreateRootSignature(0, bytes) }.expect("CreateRootSignature")
}

fn make_pso(device: &ID3D12Device, rs: &ID3D12RootSignature, bc: &[u8]) -> ID3D12PipelineState {
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: unsafe { std::mem::transmute_copy(rs) },
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: bc.as_ptr().cast(),
            BytecodeLength: bc.len(),
        },
        ..Default::default()
    };
    unsafe { device.CreateComputePipelineState(&desc) }.expect("CreateComputePipelineState")
}

fn create_buffer(
    device: &ID3D12Device,
    heap_type: D3D12_HEAP_TYPE,
    size: u64,
    flags: D3D12_RESOURCE_FLAGS,
    initial: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let hp = D3D12_HEAP_PROPERTIES {
        Type: heap_type,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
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
    let mut out: Option<ID3D12Resource> = None;
    unsafe {
        device.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &desc, initial, None, &mut out)
    }
    .expect("CreateCommittedResource buffer");
    out.unwrap()
}

struct AliasTex(IUnknown, Arc<HostTexture>);

impl AliasTex {
    fn create(
        address: usize,
        w: u64,
        h: u32,
        format: DXGI_FORMAT,
        flags: D3D12_RESOURCE_FLAGS,
        initial_layout: u32,
        clear_color: Option<(DXGI_FORMAT, [f32; 4])>,
    ) -> Self {
        let desc = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: w,
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: flags,
            ..Default::default()
        };
        let clear_words = clear_color.map(|(fmt, c)| {
            [
                fmt.0 as u32,
                c[0].to_bits(),
                c[1].to_bits(),
                c[2].to_bits(),
                c[3].to_bits(),
            ]
        });
        let clear_ptr = clear_words
            .as_ref()
            .map_or(null(), |w| from_ref(w).cast::<c_void>());
        let mut raw = null();
        let device = std::ptr::without_provenance::<u8>(8);
        let hr = resource::create_at_address(
            device.cast(),
            address as u64,
            from_ref(&desc).cast(),
            initial_layout,
            clear_ptr,
            &resource::PAGEABLE_IIDS[0],
            &mut raw,
        );
        assert_eq!(hr, S_OK, "create_at_address");
        let owner = unsafe { IUnknown::from_raw(raw.cast_mut().cast()) };
        let copy = resource::host_copy(raw).expect("host_copy");
        Self(owner, copy)
    }

    fn guest(&self) -> This {
        self.0.as_raw().cast()
    }

    fn entry(&self, from: (u32, u32, u32), to: (u32, u32, u32), flags: u32) -> TextureRecord {
        TextureRecord {
            sync: [from.0, to.0],
            access: [from.1, to.1],
            layout: [from.2, to.2],
            resource: self.guest() as usize,
            sub: WHOLE,
            flags,
            _pad: 0,
        }
    }
}

fn title_barrier(list: &HostList, entry: TextureRecord) {
    let group = Group {
        kind: GROUP_TEXTURE,
        count: 1,
        records: from_ref(&entry).cast(),
    };
    title_groups(list, 1, from_ref(&group).cast());
}

fn alloc_alias_pool_region(size: usize) -> usize {
    let room = std::alloc::Layout::from_size_align(size, 64 << 10).unwrap();
    let base = unsafe { std::alloc::alloc_zeroed(room) } as usize;
    assert_ne!(base, 0);
    let (kind, flags, protect) = crate::regions::POOL;
    crate::regions::reserved(base, size, kind, flags, protect, false);
    base
}

struct FormatCase {
    name: &'static str,
    res_fmt: DXGI_FORMAT,
    view_fmt: DXGI_FORMAT,
    is_uint: bool,
    has_alpha: bool,
}

#[test]
#[ignore = "requires hardware/Wine D3D12 enhanced barriers; run in isolation"]
fn s3_blackwell_same_list_uav_canary_discard_partial_write_readback() {
    crate::host::on_failure(|msg| panic!("HOST FAIL: {msg}"));
    // Exercise committed clearless UAV zeroing explicitly. Narrowed Auto skips it.
    unsafe {
        std::env::set_var("LARP_ALIAS_SHARE", "0");
        std::env::set_var("LARP_DISCARD_ZERO", "all");
    }
    let host = host().expect("D3D12 host with enhanced barriers");
    eprintln!(
        "[S3-VERIFY] adapter: {}",
        wait_test_support::adapter_name(host)
    );
    static ERROR: AtomicI32 = AtomicI32::new(-1);
    let callback = Callback::listen(host, &ERROR);
    let check_cb = || {
        if let Some(cb) = &callback {
            cb.assert_clean();
        }
        unsafe { host.device.GetDeviceRemovedReason() }.expect("device removed");
    };

    let rs = make_root_sig(&host.device);
    let pso_fill_u = make_pso(&host.device, &rs, &compile_cs(HLSL_UINT, "fill_canary"));
    let pso_part_u = make_pso(&host.device, &rs, &compile_cs(HLSL_UINT, "partial_write"));
    let pso_ver_u = make_pso(&host.device, &rs, &compile_cs(HLSL_UINT, "verify_srv"));
    let pso_fill_f = make_pso(&host.device, &rs, &compile_cs(HLSL_FLOAT, "fill_canary"));
    let pso_part_f = make_pso(&host.device, &rs, &compile_cs(HLSL_FLOAT, "partial_write"));
    let pso_ver_f = make_pso(&host.device, &rs, &compile_cs(HLSL_FLOAT, "verify_srv"));

    let heap: ID3D12DescriptorHeap = unsafe {
        host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 8,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })
    }
    .expect("shader-visible descriptor heap");
    let step = unsafe {
        host.device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    } as usize;
    let cpu0 = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
    let gpu0 = unsafe { heap.GetGPUDescriptorHandleForHeapStart() };

    let stats_gpu = create_buffer(
        &host.device,
        D3D12_HEAP_TYPE_DEFAULT,
        64,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let stats_zero = create_buffer(
        &host.device,
        D3D12_HEAP_TYPE_UPLOAD,
        64,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let stats_rb = create_buffer(
        &host.device,
        D3D12_HEAP_TYPE_READBACK,
        64,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    unsafe {
        let mut p: *mut c_void = null_mut();
        stats_zero.Map(0, None, Some(&mut p)).unwrap();
        std::ptr::write_bytes(p.cast::<u8>(), 0, 64);
        stats_zero.Unmap(0, None);
    }

    let read_stats = || -> [u32; 5] {
        let mut p: *mut c_void = null_mut();
        unsafe {
            stats_rb
                .Map(0, Some(&D3D12_RANGE { Begin: 0, End: 20 }), Some(&mut p))
                .unwrap();
            let v = *p.cast::<[u32; 5]>();
            stats_rb.Unmap(0, None);
            v
        }
    };

    const W: u32 = 512;
    const H: u32 = 512;
    const TOTAL: u32 = W * H;
    const EXP_WRITTEN: u32 = TOTAL / 16;
    const EXP_ZERO: u32 = TOTAL - EXP_WRITTEN;

    let cases = [
        FormatCase {
            name: "R32_TYPELESS",
            res_fmt: DXGI_FORMAT_R32_TYPELESS,
            view_fmt: DXGI_FORMAT_R32_UINT,
            is_uint: true,
            has_alpha: false,
        },
        FormatCase {
            name: "R32_UINT_CASTABLE",
            res_fmt: DXGI_FORMAT_R32_UINT,
            view_fmt: DXGI_FORMAT_R32_UINT,
            is_uint: true,
            has_alpha: false,
        },
        FormatCase {
            name: "RGBA16F",
            res_fmt: DXGI_FORMAT_R16G16B16A16_FLOAT,
            view_fmt: DXGI_FORMAT_R16G16B16A16_FLOAT,
            is_uint: false,
            has_alpha: true,
        },
        FormatCase {
            name: "RGBA8_UNORM",
            res_fmt: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_fmt: DXGI_FORMAT_R8G8B8A8_UNORM,
            is_uint: false,
            has_alpha: true,
        },
        FormatCase {
            name: "R11G11B10_FLOAT",
            res_fmt: DXGI_FORMAT_R11G11B10_FLOAT,
            view_fmt: DXGI_FORMAT_R11G11B10_FLOAT,
            is_uint: false,
            has_alpha: false,
        },
    ];

    let pool_base = alloc_alias_pool_region(64 << 20);
    let uav_only = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let target_uav = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    for (idx, (c, flags)) in cases.iter().flat_map(|c| [(c, uav_only), (c, target_uav)]).enumerate() {
        let addr = pool_base + idx * (6 << 20);
        let tex = AliasTex::create(
            addr,
            u64::from(W),
            H,
            c.res_fmt,
            flags,
            LAYOUT_UNDEFINED,
            None,
        );
        assert_eq!(tex.1.desc().Flags, host.caps.committed_flags(flags), "{}: committed host flags", c.name);
        if flags == target_uav {
            assert!(tex.1.ensure_clear_rtvs().is_some(), "{}: ensure_clear_rtvs failed", c.name);
        }

        let uav_tex_h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr };
        let uav_stats_h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + step };
        let srv_tex_h = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu0.ptr + 2 * step,
        };
        let gpu_uav_table = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr };
        let gpu_srv_table = D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: gpu0.ptr + 2 * step as u64,
        };

        let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: c.view_fmt,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV {
                    MipSlice: 0,
                    PlaneSlice: 0,
                },
            },
        };
        let stats_uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: 0,
                    NumElements: 16,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: c.view_fmt,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        unsafe {
            host.device
                .CreateUnorderedAccessView(&tex.1.texture, None, Some(&uav_desc), uav_tex_h);
            host.device
                .CreateUnorderedAccessView(&stats_gpu, None, Some(&stats_uav_desc), uav_stats_h);
            host.device
                .CreateShaderResourceView(&tex.1.texture, Some(&srv_desc), srv_tex_h);
        }

        let (pso_fill, pso_part, pso_ver) = if c.is_uint {
            (&pso_fill_u, &pso_part_u, &pso_ver_u)
        } else {
            (&pso_fill_f, &pso_part_f, &pso_ver_f)
        };
        let consts: [u32; 4] = if c.is_uint {
            [W, H, 0xDEAD_BEEF, 0xCAFE_1234]
        } else {
            [W, H, u32::from(c.has_alpha), 0]
        };

        let reset_stats = |list: &HostList| unsafe {
            let b0 = [D3D12_BUFFER_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_COPY,
                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                AccessAfter: D3D12_BARRIER_ACCESS_COPY_DEST,
                pResource: std::mem::transmute_copy(&stats_gpu),
                Offset: 0,
                Size: u64::MAX,
            }];
            let g0 = [D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pBufferBarriers: b0.as_ptr(),
                },
            }];
            list.list7().Barrier(&g0);
            list.list().CopyBufferRegion(&stats_gpu, 0, &stats_zero, 0, 64);
            let b1 = [D3D12_BUFFER_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COPY,
                SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
                AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                pResource: std::mem::transmute_copy(&stats_gpu),
                Offset: 0,
                Size: u64::MAX,
            }];
            let g1 = [D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pBufferBarriers: b1.as_ptr(),
                },
            }];
            list.list7().Barrier(&g1);
        };
        let copy_stats_out = |list: &HostList| unsafe {
            let b = [D3D12_BUFFER_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                SyncAfter: D3D12_BARRIER_SYNC_COPY,
                AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
                pResource: std::mem::transmute_copy(&stats_gpu),
                Offset: 0,
                Size: u64::MAX,
            }];
            let g = [D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pBufferBarriers: b.as_ptr(),
                },
            }];
            list.list7().Barrier(&g);
            list.list().CopyBufferRegion(&stats_rb, 0, &stats_gpu, 0, 64);
        };
        let bind_compute = |list: &HostList| unsafe {
            list.list().SetDescriptorHeaps(&[Some(heap.clone())]);
            list.list().SetComputeRootSignature(&rs);
            list.list()
                .SetComputeRoot32BitConstants(0, 4, consts.as_ptr().cast(), 0);
            list.list().SetComputeRootDescriptorTable(1, gpu_uav_table);
            list.list().SetComputeRootDescriptorTable(2, gpu_srv_table);
        };

        // --- PATH A: Same-list tracked (`PriorInList::Uniform(LAYOUT_UNORDERED_ACCESS)`) ---
        {
            let list = host.new_list().unwrap();
            list.mark_work();
            reset_stats(&list);
            bind_compute(&list);

            title_barrier(&list, tex.entry(NOTHING, UAV_STATE, DISCARD));
            super::flush(&list);
            unsafe {
                list.list().SetPipelineState(pso_fill);
                list.list().Dispatch(W / 8, H / 8, 1);
            }

            // BLACKWELL L2 HAZARD: same-list DISCARD over dirty UAV L2 cache!
            title_barrier(
                &list,
                tex.entry(
                    (SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS, LAYOUT_UNDEFINED),
                    UAV_STATE,
                    DISCARD,
                ),
            );
            super::flush(&list);
            unsafe {
                list.list().SetPipelineState(pso_part);
                list.list().Dispatch(W / 8, H / 8, 1);
            }
            title_barrier(&list, tex.entry(UAV_STATE, SRV_STATE, 0));
            super::flush(&list);
            unsafe {
                list.list().SetPipelineState(pso_ver);
                list.list().Dispatch(W / 8, H / 8, 1);
            }
            copy_stats_out(&list);
            list.close();
            host.execute(&[&list]);
            drop(list);
            check_cb();

            let s = read_stats();
            assert_eq!(
                s,
                [0, 0, 0, EXP_WRITTEN, EXP_ZERO],
                "{} Path A (same-list tracked): [pre_nz={}, wr_err={}, zero_err={}, ok_wr={}, ok_zero={}]",
                c.name, s[0], s[1], s[2], s[3], s[4]
            );
            eprintln!("[S3-VERIFY] {} {flags:?} Path A (same-list tracked): PASS ({TOTAL} px, 0 err)", c.name);
        }

        // --- PATH B: Same-list UNTRACKED (`PriorInList::Untouched` -> `FLUSH_FOR_RT_CLEAR`) ---
        {
            let list1 = host.new_list().unwrap();
            list1.mark_work();
            title_barrier(&list1, tex.entry(SRV_STATE, UAV_STATE, 0));
            super::flush(&list1);
            list1.close();
            host.execute(&[&list1]);
            drop(list1);

            let list2 = host.new_list().unwrap();
            list2.mark_work();
            reset_stats(&list2);
            bind_compute(&list2);
            unsafe {
                list2.list().SetPipelineState(pso_fill);
                list2.list().Dispatch(W / 8, H / 8, 1);
            }
            title_barrier(
                &list2,
                tex.entry(
                    (SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS, LAYOUT_UNDEFINED),
                    UAV_STATE,
                    DISCARD,
                ),
            );
            super::flush(&list2);
            unsafe {
                list2.list().SetPipelineState(pso_part);
                list2.list().Dispatch(W / 8, H / 8, 1);
            }
            title_barrier(&list2, tex.entry(UAV_STATE, SRV_STATE, 0));
            super::flush(&list2);
            unsafe {
                list2.list().SetPipelineState(pso_ver);
                list2.list().Dispatch(W / 8, H / 8, 1);
            }
            copy_stats_out(&list2);
            list2.close();
            host.execute(&[&list2]);
            drop(list2);
            check_cb();

            let s = read_stats();
            assert_eq!(
                s,
                [0, 0, 0, EXP_WRITTEN, EXP_ZERO],
                "{} Path B (same-list untracked): [pre_nz={}, wr_err={}, zero_err={}, ok_wr={}, ok_zero={}]",
                c.name, s[0], s[1], s[2], s[3], s[4]
            );
            eprintln!("[S3-VERIFY] {} {flags:?} Path B (same-list untracked): PASS ({TOTAL} px, 0 err)", c.name);
        }

        // --- PATH C: Cross-list back-to-back in ONE ExecuteCommandLists submission ---
        {
            let list1 = host.new_list().unwrap();
            list1.mark_work();
            bind_compute(&list1);
            title_barrier(&list1, tex.entry(SRV_STATE, UAV_STATE, 0));
            super::flush(&list1);
            unsafe {
                list1.list().SetPipelineState(pso_fill);
                list1.list().Dispatch(W / 8, H / 8, 1);
            }
            list1.close();

            let list2 = host.new_list().unwrap();
            list2.mark_work();
            reset_stats(&list2);
            bind_compute(&list2);
            title_barrier(&list2, tex.entry(NOTHING, UAV_STATE, DISCARD));
            super::flush(&list2);
            unsafe {
                list2.list().SetPipelineState(pso_part);
                list2.list().Dispatch(W / 8, H / 8, 1);
            }
            title_barrier(&list2, tex.entry(UAV_STATE, SRV_STATE, 0));
            super::flush(&list2);
            unsafe {
                list2.list().SetPipelineState(pso_ver);
                list2.list().Dispatch(W / 8, H / 8, 1);
            }
            copy_stats_out(&list2);
            list2.close();

            host.execute(&[&list1, &list2]);
            drop(list1);
            drop(list2);
            check_cb();

            let s = read_stats();
            assert_eq!(
                s,
                [0, 0, 0, EXP_WRITTEN, EXP_ZERO],
                "{} Path C (cross-list overlap): [pre_nz={}, wr_err={}, zero_err={}, ok_wr={}, ok_zero={}]",
                c.name, s[0], s[1], s[2], s[3], s[4]
            );
            eprintln!("[S3-VERIFY] {} {flags:?} Path C (cross-list overlap): PASS ({TOTAL} px, 0 err)", c.name);
        }
    }
}

const HLSL_UINT_READS: &str = r#"
cbuffer Params : register(b0) {
    uint width;
    uint height;
    uint expected;
};
RWTexture2D<uint> stored : register(u0);
RWByteAddressBuffer stats : register(u1);
Texture2D<uint> source : register(t0);

[numthreads(8, 8, 1)]
void store(uint3 tid : SV_DispatchThreadID) {
    stored[tid.xy] = expected;
}

[numthreads(8, 8, 1)]
void compare(uint3 tid : SV_DispatchThreadID) {
    stats.InterlockedAdd(source.Load(int3(tid.xy, 0)) == expected ? 0 : 4, 1);
}
"#;

const HLSL_READS: &str = r#"
cbuffer Params : register(b0) {
    uint width;
    uint height;
    float expected;
    float tolerance;
};
RWTexture2D<float4> stored : register(u0);
RWByteAddressBuffer stats : register(u1);
Texture2D<float4> source : register(t0);

[numthreads(8, 8, 1)]
void store(uint3 tid : SV_DispatchThreadID) {
    stored[tid.xy] = expected.xxxx;
}

[numthreads(8, 8, 1)]
void compare(uint3 tid : SV_DispatchThreadID) {
    stats.InterlockedAdd(abs(source.Load(int3(tid.xy, 0)).x - expected) <= tolerance ? 0 : 4, 1);
}
"#;

#[test]
#[ignore = "requires hardware D3D12 enhanced barriers and relaxed format casting; run in isolation"]
fn concrete_depth_and_srgb_storage_read_through_their_casts_on_hardware() {
    check_cast_views(false);
}

#[test]
fn native_depth_uav_and_fallback_use_the_physical_backing_for_barriers() {
    let Some(host) = host() else {
        assert!(std::env::var_os("LARP_TEST_REQUIRE_GPU").is_none(), "no D3D12 device");
        return;
    };
    let flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let mut bytes = vec![0u8; 1 << 20];
    for fmt in [40, 55, 45, 20, 118] {
        let tex = AliasTex::create(bytes.as_mut_ptr() as usize, 64, 64, DXGI_FORMAT(fmt), flags, UAV_STATE.2, None);
        let direct = host.caps.depth_casts(fmt as u32, 1).is_some() && crate::formatviews::casting().is_some();
        assert_eq!(resource::host_side(tex.guest()).unwrap().1.is_none(), direct, "format {fmt}");
        assert_eq!(tex.1.flags() & 6, if direct { 6 } else { 2 });
        let mut read = super::Read::default();
        read.texture(&tex.entry(UAV_STATE, SRV_STATE, 0));
        assert_eq!(read.textures[0].layout[0], if direct { UAV_STATE.2 } else { super::LAYOUT_COMMON });
        assert_eq!(read.twins.is_empty(), direct);
        assert_eq!(read.kept.is_empty(), direct);
    }
}

#[test]
#[ignore = "requires Agility 621, depth UAVs, Debug Layer and GBV in an isolated process"]
fn native_depth_uav_readback_on_hardware() {
    check_cast_views(true);
}

// Render at depth zero with a read-only LESS test. The preceding clear to zero
// must fail this test. Only the subsequent UAV store can make all samples pass.
fn depth_probe(
    host: &Host, rs: &ID3D12RootSignature, format: DXGI_FORMAT, vs: &[u8],
) -> ID3D12PipelineState {
    let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: unsafe { std::mem::transmute_copy(rs) },
        VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr().cast(), BytecodeLength: vs.len() },
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            DepthClipEnable: true.into(),
            ..Default::default()
        },
        DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: true.into(),
            DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
            DepthFunc: D3D12_COMPARISON_FUNC_LESS,
            ..Default::default()
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        DSVFormat: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    unsafe { host.device.CreateGraphicsPipelineState(&desc) }.expect("depth test pipeline")
}

fn check_cast_views(native: bool) {
    const W: u32 = 256;
    const H: u32 = 256;
    const DEPTH_WRITE: (u32, u32, u32) =
        (super::SYNC_DEPTH_STENCIL, super::ACCESS_DEPTH_STENCIL_WRITE, super::LAYOUT_DEPTH_STENCIL_WRITE);
    crate::host::on_failure(|msg| panic!("HOST FAIL: {msg}"));
    unsafe { std::env::set_var("LARP_ALIAS_SHARE", "0") };
    let host = host().expect("D3D12 host with enhanced barriers");
    assert!(crate::formatviews::casting().is_some(), "relaxed format casting");
    static ERROR: AtomicI32 = AtomicI32::new(-1);
    let callback = Callback::listen(host, &ERROR);
    let rs = make_root_sig(&host.device);
    let probe = native.then(|| {
        assert!(crate::host::d3d12_debug_on() && crate::host::d3d12_gbv_on() && callback.is_some());
        eprintln!("depth UAV device {:?}", host.caps);
        // The SM 6.6 fixture is host::PLANE_CORNERS compiled with dxc -E corner -T vs_6_6.
        let vs = std::env::var_os("LARP_PC_PIN_DIR")
            .map(|dir| std::path::PathBuf::from(dir).join("depth-corner.vs.dxil"))
            .filter(|path| path.is_file())
            .map(|path| std::fs::read(path).unwrap());
        let sm66 = vs.is_some();
        let vs = vs.unwrap_or_else(|| crate::host::compile(
            crate::host::PLANE_CORNERS, windows::core::s!("corner"), windows::core::s!("vs_5_1"),
        ).unwrap());
        let mut queries: Option<ID3D12QueryHeap> = None;
        unsafe { host.device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC {
            Type: D3D12_QUERY_HEAP_TYPE_OCCLUSION, Count: 1, NodeMask: 0,
        }, &mut queries) }.unwrap();
        (vs, queries.unwrap(), sm66)
    });
    let pipelines = |source| (
        make_pso(&host.device, &rs, &compile_cs(source, "store")),
        make_pso(&host.device, &rs, &compile_cs(source, "compare")),
    );
    let float = pipelines(HLSL_READS);
    let uint = native.then(|| pipelines(HLSL_UINT_READS));
    let heap: ID3D12DescriptorHeap = unsafe {
        host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 3,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })
    }
    .expect("shader-visible descriptor heap");
    let step = unsafe { host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize;
    let cpu = |n: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr + n * step,
    };
    let gpu = |n: usize| D3D12_GPU_DESCRIPTOR_HANDLE {
        ptr: unsafe { heap.GetGPUDescriptorHandleForHeapStart() }.ptr + (n * step) as u64,
    };
    let stats = host.uav_buffer(crate::hostmem::Pool::Textures, 64).unwrap();
    if native {
        assert!(host.caps.tight_alignment_tier >= 1);
        assert!(unsafe { stats.GetDesc() }.Flags.contains(crate::capabilities::USE_TIGHT_ALIGNMENT));
        eprintln!("tight alignment on committed buffer verified");
    }
    let stats_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: 0,
                NumElements: 16,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            },
        },
    };
    let zero = create_buffer(
        &host.device,
        D3D12_HEAP_TYPE_UPLOAD,
        64,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let back = create_buffer(
        &host.device,
        D3D12_HEAP_TYPE_READBACK,
        72,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let buffer_barrier = |list: &HostList, before: (u32, u32), after: (u32, u32)| unsafe {
        let barriers = [D3D12_BUFFER_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(before.0 as i32),
            SyncAfter: D3D12_BARRIER_SYNC(after.0 as i32),
            AccessBefore: D3D12_BARRIER_ACCESS(before.1 as i32),
            AccessAfter: D3D12_BARRIER_ACCESS(after.1 as i32),
            pResource: std::mem::transmute_copy(&stats),
            Offset: 0,
            Size: u64::MAX,
        }];
        list.list7().Barrier(&[D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: barriers.as_ptr() },
        }]);
    };
    let texture_2d = |format: u32, mapping: u32| {
        if mapping == 0 { [format, 4, 0, 0, 0, 0, 0, 0, 0, 0] } else { [format, 4, mapping, 0, 0, 1, 0, 0, 0, 0] }
    };
    const DEFAULT_MAPPING: u32 = 5768;
    let pool = alloc_alias_pool_region(32 << 20);
    let depth = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    let storage = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let direct = depth | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let cases: &[_] = if native {
        &[
            (40, direct, 41, 0.25, 0.25), (55, direct, 56, 1.0, 1.0),
            (39, direct, 41, 0.75, 0.75), (53, direct, 56, 1.0, 1.0),
            // R32_UINT stores the float depth bits. R16_UINT stores the raw UNORM code.
            (40, direct, 42, 0.375, 0.375), (55, direct, 57, 42330.0, 42330.0),
            (39, direct, 42, 0.625, 0.625), (53, direct, 57, 23130.0, 23130.0),
        ]
    } else { &[
        (40, depth, 41, 0.5f32, 0.5f32),
        (55, depth, 56, 0.5, 0.5),
        (29, storage, 29, 0.5, 0.214_041),
        (29, storage, 28, 0.5, 0.5),
    ] };
    for (n, &(format, flags, view, written, expected)) in cases.iter().enumerate() {
        let physical = match format {
            39 | 40 => 40,
            53 | 55 => 55,
            _ => format as u32,
        };
        let (store, compare) = if matches!(view, 42 | 57) { uint.as_ref().unwrap() } else { &float };
        let payload = |value: f32| if view == 57 { value as u32 } else { value.to_bits() };
        let tex = AliasTex::create(
            pool + n * (4 << 20),
            u64::from(W),
            H,
            DXGI_FORMAT(format),
            flags,
            if native { DEPTH_WRITE.2 } else { LAYOUT_UNDEFINED },
            native.then_some((DXGI_FORMAT(physical as i32), [0.0; 4])),
        );
        assert_eq!(tex.1.desc().Format, DXGI_FORMAT(physical as i32));
        assert_eq!(tex.1.casts()[0], physical);
        let barrier = |list: &HostList, from, to| {
            let entry = tex.entry(from, to, 0);
            if native {
                let mut translated = super::Read::default();
                translated.texture(&entry);
                assert!(translated.kept.is_empty() && translated.twins.is_empty());
                assert_eq!(translated.textures.len(), 1);
                assert_eq!(translated.textures[0].layout, entry.layout);
                assert!(!entry.layout.contains(&super::LAYOUT_COMMON));
            }
            title_barrier(list, entry);
            super::flush(list);
        };
        if native {
            assert!(tex.1.desc().Flags.contains(crate::capabilities::USE_TIGHT_ALIGNMENT));
            assert_eq!(tex.1.flags() & 6, 6);
            assert_eq!(tex.1.casts(), [physical, physical + 1, physical + 2]);
            assert!(resource::host_side(tex.guest()).unwrap().1.is_none());
        }
        let title = tex.guest() as usize;
        let read = crate::descriptor::View::shader(title, Some(texture_2d(view, DEFAULT_MAPPING)));
        let _kept_read = crate::descriptor::host::make(&read, cpu(2)).expect("a shader view");
        unsafe { host.device.CreateUnorderedAccessView(&stats, None, Some(&stats_desc), cpu(1)) };

        let list = host.new_list().unwrap();
        list.mark_work();
        buffer_barrier(&list, (SYNC_NONE, ACCESS_NO_ACCESS), (SYNC_COPY, ACCESS_COPY_DEST));
        unsafe { list.list().CopyBufferRegion(&stats, 0, &zero, 0, 64) };
        buffer_barrier(&list, (SYNC_COPY, ACCESS_COPY_DEST), (SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS));
        let bind = |value: f32| unsafe {
            list.list().SetDescriptorHeaps(&[Some(heap.clone())]);
            list.list().SetComputeRootSignature(&rs);
            let constants = [W, H, payload(value), if native { 0 } else { 0.004f32.to_bits() }];
            list.list().SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
            list.list().SetComputeRootDescriptorTable(1, gpu(0));
            list.list().SetComputeRootDescriptorTable(2, gpu(2));
        };
        let _kept_store;
        let depth_pso;
        let state = if let Some((vs, queries, _)) = &probe {
            let write = crate::descriptor::View::unordered(title, 0, Some(texture_2d(view, 0)));
            _kept_store = crate::descriptor::host::make(&write, cpu(0)).expect("direct UAV");
            let target = host.dsv(&tex.1.texture, None).expect("DSV");
            unsafe { list.list().ClearDepthStencilView(target, D3D12_CLEAR_FLAG_DEPTH, 0.0, 0, None) };
            barrier(&list, DEPTH_WRITE, UAV_STATE);
            let dispatch = || {
                bind(written);
                unsafe {
                    list.list().SetPipelineState(store);
                    list.list().Dispatch(W / 8, H / 8, 1);
                }
            };
            dispatch();
            let read = (super::SYNC_DEPTH_STENCIL, super::ACCESS_DEPTH_STENCIL_READ, super::LAYOUT_DEPTH_STENCIL_READ);
            barrier(&list, UAV_STATE, read);
            depth_pso = depth_probe(host, &rs, tex.1.desc().Format, vs);
            let dsv = host.dsv(&tex.1.texture, Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: tex.1.desc().Format,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                Flags: D3D12_DSV_FLAG_READ_ONLY_DEPTH,
                ..Default::default()
            })).unwrap();
            unsafe {
                let l = list.list();
                l.SetGraphicsRootSignature(&rs);
                l.SetPipelineState(&depth_pso);
                l.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                l.RSSetViewports(&[D3D12_VIEWPORT { Width: W as f32, Height: H as f32, MaxDepth: 1.0, ..Default::default() }]);
                l.RSSetScissorRects(&[windows::Win32::Foundation::RECT { right: W as i32, bottom: H as i32, ..Default::default() }]);
                l.OMSetRenderTargets(0, None, false, Some(&dsv));
                l.BeginQuery(queries, D3D12_QUERY_TYPE_OCCLUSION, 0);
                l.DrawInstanced(3, 1, 0, 0);
                l.EndQuery(queries, D3D12_QUERY_TYPE_OCCLUSION, 0);
                l.OMSetRenderTargets(0, None, false, None);
            }
            barrier(&list, read, DEPTH_WRITE);
            let target = host.dsv(&tex.1.texture, None).unwrap();
            unsafe { list.list().ClearDepthStencilView(target, D3D12_CLEAR_FLAG_DEPTH, 0.0, 0, None) };
            barrier(&list, DEPTH_WRITE, UAV_STATE);
            dispatch();
            UAV_STATE
        } else if flags == depth {
            unsafe {
                let null = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    ..Default::default()
                };
                host.device.CreateUnorderedAccessView(None, None, Some(&null), cpu(0));
            }
            title_barrier(&list, tex.entry(NOTHING, DEPTH_WRITE, DISCARD));
            super::flush(&list);
            let target = host.dsv(&tex.1.texture, None).expect("a depth view");
            unsafe { list.list().ClearDepthStencilView(target, D3D12_CLEAR_FLAG_DEPTH, written, 0, None) };
            DEPTH_WRITE
        } else {
            let write = crate::descriptor::View::unordered(title, 0, Some(texture_2d(28, 0)));
            _kept_store = crate::descriptor::host::make(&write, cpu(0)).expect("an unordered view");
            title_barrier(&list, tex.entry(NOTHING, UAV_STATE, DISCARD));
            super::flush(&list);
            bind(written);
            unsafe {
                list.list().SetPipelineState(store);
                list.list().Dispatch(W / 8, H / 8, 1);
            }
            UAV_STATE
        };
        barrier(&list, state, SRV_STATE);
        bind(expected);
        unsafe {
            list.list().SetPipelineState(compare);
            list.list().Dispatch(W / 8, H / 8, 1);
        }
        buffer_barrier(&list, (SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS), (SYNC_COPY, ACCESS_COPY_SOURCE));
        unsafe {
            list.list().CopyBufferRegion(&back, 0, &stats, 0, 64);
            if let Some((_, queries, _)) = &probe {
                list.list().ResolveQueryData(queries, D3D12_QUERY_TYPE_OCCLUSION, 0, 1, &back, 64);
            }
        }
        list.close();
        host.execute(&[&list]);
        drop(list);
        let mut mapped: *mut c_void = null_mut();
        let counts = unsafe {
            back.Map(0, None, Some(&mut mapped)).unwrap();
            let counts = mapped.cast::<[u32; 2]>().read();
            if native {
                assert_eq!(mapped.cast::<u64>().add(8).read(), u64::from(W * H), "DSV samples");
                eprintln!("depth={physical} view={view} guest={format} DSV={} exact SRV={counts:?} expected={:#x} twin=0 common=0 globals=0", W * H, payload(expected));
            }
            back.Unmap(0, None);
            counts
        };
        if let Some(callback) = &callback {
            callback.assert_clean();
        }
        assert_eq!(counts, [W * H, 0], "format {format} read as {view}");
    }
    if let Some((_, _, true)) = probe {
        eprintln!("PASS SM 6.6 depth-test VS draws={} rejects=0", cases.len());
    }
}

fn readback_bytes(host: &Host, tex: &AliasTex, from_state: (u32, u32, u32)) -> Vec<u8> {
    let list = host.new_list().unwrap();
    list.mark_work();
    title_barrier(&list, tex.entry(from_state, COPY_FROM, 0));
    super::flush(&list);
    let (buffer, placed) = crate::capture::read_back(&host.device, list.list(), &tex.1.texture)
        .expect("read_back");
    let shape = placed.Footprint;
    let bpp = match shape.Format {
        DXGI_FORMAT_R16G16B16A16_FLOAT => 8usize,
        _ => 4usize,
    };
    let row = shape.Width as usize * bpp;
    let rows = shape.Height as usize;
    let mut out = vec![0xAAu8; row * rows];
    list.defer_read_back(buffer, out.as_mut_ptr(), [row, rows, shape.RowPitch as usize]);
    list.close();
    host.execute(&[&list]);
    out
}

#[test]
#[ignore = "requires hardware/Wine D3D12 enhanced barriers; run in isolation"]
fn every_selected_target_discard_clears_on_hardware() {
    crate::host::on_failure(|msg| panic!("HOST FAIL: {msg}"));
    // Exercise committed clearless UAV zeroing explicitly. Narrowed Auto skips it.
    unsafe {
        std::env::set_var("LARP_ALIAS_SHARE", "0");
        std::env::set_var("LARP_DISCARD_ZERO", "all");
    }
    let host = host().expect("D3D12 host with enhanced barriers");
    static ERROR: AtomicI32 = AtomicI32::new(-1);
    let callback = Callback::listen(host, &ERROR);
    let check_cb = || {
        if let Some(cb) = &callback {
            cb.assert_clean();
        }
        unsafe { host.device.GetDeviceRemovedReason() }.expect("device removed");
    };

    let pool_base = alloc_alias_pool_region(32 << 20);

    let tex_a = AliasTex::create(
        pool_base,
        128,
        64,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        LAYOUT_UNDEFINED,
        None,
    );
    assert!(!tex_a.1.pooled(), "committed texture expected");
    assert_eq!(tex_a.1.clear_color(), None);
    {
        let list = host.new_list().unwrap();
        list.mark_work();
        title_barrier(&list, tex_a.entry(NOTHING, UAV_STATE, DISCARD));
        super::flush(&list);
        list.close();
        host.execute(&[&list]);
    }
    let bytes = readback_bytes(host, &tex_a, UAV_STATE);
    assert!(bytes.iter().all(|&b| b == 0), "fresh committed texture must read bit-exact zero after DISCARD");
    check_cb();

    {
        let list = host.new_list().unwrap();
        list.mark_work();
        title_barrier(&list, tex_a.entry(COPY_FROM, RT_STATE, 0));
        super::flush(&list);
        let rtv = host.rtv(0, Some(&tex_a.1.texture), None);
        unsafe { list.list().ClearRenderTargetView(rtv, &[1.0, 0.5, 0.25, 1.0], None) };
        title_barrier(&list, tex_a.entry(NOTHING, UAV_STATE, DISCARD));
        super::flush(&list);
        list.close();
        host.execute(&[&list]);
    }
    let bytes = readback_bytes(host, &tex_a, UAV_STATE);
    assert!(bytes.iter().all(|&b| b == 0), "dirty texture after second DISCARD must read bit-exact zero");
    check_cb();

    let tex_b = AliasTex::create(
        pool_base + (4 << 20),
        128,
        64,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        LAYOUT_UNDEFINED,
        None,
    );
    {
        let list = host.new_list().unwrap();
        list.mark_work();
        title_barrier(&list, tex_b.entry(NOTHING, RT_STATE, 0));
        super::flush(&list);
        let rtv = host.rtv(0, Some(&tex_b.1.texture), None);
        unsafe { list.list().ClearRenderTargetView(rtv, &[1.0, 0.75, 0.5, 1.0], None) };
        title_barrier(&list, tex_b.entry(NOTHING, UAV_STATE, DISCARD));
        super::flush(&list);
        list.close();
        host.execute(&[&list]);
    }
    let bytes = readback_bytes(host, &tex_b, UAV_STATE);
    assert!(bytes.iter().all(|&b| b == 0), "pre-written texture must read bit-exact zero after first DISCARD");
    check_cb();

    let tex_c = AliasTex::create(
        pool_base + (8 << 20),
        128,
        64,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        LAYOUT_UNDEFINED,
        Some((DXGI_FORMAT_R8G8B8A8_UNORM, [1.0, 0.0, 1.0, 1.0])),
    );
    {
        let list = host.new_list().unwrap();
        list.mark_work();
        title_barrier(&list, tex_c.entry(NOTHING, SRV_STATE, DISCARD));
        super::flush(&list);
        list.close();
        host.execute(&[&list]);
    }
    let bytes = readback_bytes(host, &tex_c, SRV_STATE);
    for px in bytes.chunks_exact(4) {
        assert_eq!(px, &[255, 0, 255, 255], "non-zero clear color must be applied");
    }
    check_cb();
    eprintln!("[S3-VERIFY] target discard clears with zero and non-zero clear colors: PASS");
}

#[test]
#[ignore = "requires hardware/Wine D3D12 enhanced barriers; run in isolation"]
fn uav_only_discard_zeroes_by_copy_on_hardware() {
    crate::host::on_failure(|msg| panic!("HOST FAIL: {msg}"));
    // Exercise committed clearless UAV zeroing explicitly. Narrowed Auto skips it.
    unsafe {
        std::env::set_var("LARP_ALIAS_SHARE", "0");
        std::env::set_var("LARP_DISCARD_ZERO", "all");
    }
    let host = host().expect("D3D12 host with enhanced barriers");
    static ERROR: AtomicI32 = AtomicI32::new(-1);
    let callback = Callback::listen(host, &ERROR);

    let pool_base = alloc_alias_pool_region(16 << 20);
    let tex = AliasTex::create(
        pool_base,
        128,
        64,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        LAYOUT_UNDEFINED,
        None,
    );
    assert!(
        !tex.1
            .desc()
            .Flags
            .contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
        "host desc must remain UAV-only"
    );

    let list = host.new_list().unwrap();
    list.mark_work();
    title_barrier(&list, tex.entry(NOTHING, (SYNC_COPY, ACCESS_COPY_DEST, LAYOUT_COPY_DEST), 0));
    super::flush(&list);
    let row_bytes = 128 * 4;
    let total_bytes = row_bytes * 64;
    let (src, ptr) = list.upload(host, total_bytes as u64).unwrap();
    unsafe { std::ptr::write_bytes(ptr, 0x7E, total_bytes) };
    let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(&tex.1.texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let src_loc = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(&src) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    Width: 128,
                    Height: 64,
                    Depth: 1,
                    RowPitch: row_bytes as u32,
                },
            },
        },
    };
    unsafe { list.list().CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None) };
    title_barrier(&list, tex.entry(NOTHING, UAV_STATE, DISCARD));
    super::flush(&list);
    assert!(
        tex.1.cached_zero_copy_plan().is_some(),
        "a UAV-only discard must use ZeroCopyPlan (Taken::Copied)"
    );
    list.close();
    host.execute(&[&list]);
    drop(list);

    let bytes = readback_bytes(host, &tex, UAV_STATE);
    assert!(bytes.iter().all(|&b| b == 0), "Taken::Copied must zero all bytes");
    if let Some(cb) = &callback {
        cb.assert_clean();
    }
    eprintln!("[S3-VERIFY] UAV-only discard (Taken::Copied): PASS");
}


#[test]
#[ignore = "requires hardware/Wine D3D12 enhanced barriers; run in isolation with LARP_ALIAS_SHARE=1"]
fn s3_pooled_alias_sibling_same_list_reentry_and_pending_barriers() {
    crate::host::on_failure(|msg| panic!("HOST FAIL: {msg}"));
    unsafe {
        std::env::set_var("LARP_ALIAS_SHARE", "1");
        std::env::set_var("LARP_DISCARD_ZERO", "auto");
    }
    let host = host().expect("D3D12 host with enhanced barriers");
    static ERROR: AtomicI32 = AtomicI32::new(-1);
    let callback = Callback::listen(host, &ERROR);

    static SIB_PART: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static SIB_AT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    fn sib_share(from: usize, to: usize, out: &mut Vec<(usize, [usize; 2])>) -> bool {
        let (base, part) = (SIB_AT.load(Relaxed), SIB_PART.load(Relaxed));
        out.extend((from..to).step_by(64 << 10).map(|at| (at, [1, (at - base) % part])));
        true
    }

    const HALF: usize = 16 << 20;
    let room = std::alloc::Layout::from_size_align(2 * HALF, 64 << 10).unwrap();
    let base = unsafe { std::alloc::alloc_zeroed(room) } as usize;
    assert_ne!(base, 0);
    SIB_AT.store(base, Relaxed);
    SIB_PART.store(HALF, Relaxed);
    crate::regions::mapped_pages_from(sib_share);
    let (kind, flags, protect) = crate::regions::POOL;
    crate::regions::reserved(base, 2 * HALF, kind, flags, protect, false);

    // Register both pooled members BEFORE creating host copies so poolheap places both in one shared heap!
    let make_guest = |addr: usize, fl: D3D12_RESOURCE_FLAGS| {
        let desc = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: fl,
            ..Default::default()
        };
        let mut raw = null();
        let dev = std::ptr::without_provenance::<u8>(8);
        assert_eq!(
            resource::create_at_address(
                dev.cast(),
                addr as u64,
                from_ref(&desc).cast(),
                LAYOUT_UNDEFINED,
                null(),
                &resource::PAGEABLE_IIDS[0],
                &mut raw,
            ),
            S_OK
        );
        unsafe { IUnknown::from_raw(raw.cast_mut().cast()) }
    };
    let raw_a = make_guest(base, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let raw_b = make_guest(base + HALF, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let tex_a = AliasTex(raw_a.clone(), resource::host_copy(raw_a.as_raw().cast()).unwrap());
    let tex_b = AliasTex(raw_b.clone(), resource::host_copy(raw_b.as_raw().cast()).unwrap());
    assert!(tex_a.1.pooled() && tex_b.1.pooled(), "both siblings must be pooled in shared heap");
    assert_eq!(tex_a.1.desc().Flags, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

    // Same-list sequence (pooled alias sibling re-entry with NO manual flush between A->SRV and B->RT, exercising pending barriers):
    // 1. A: UNDEFINED -> UAV + DISCARD
    // 2. A: UAV -> SRV (buffered in pending_barriers if deep_barriers on!)
    // 3. B (same heap bytes!): UNDEFINED -> RT + DISCARD, ClearRenderTargetView(non-zero!)
    // 4. A: UNDEFINED -> UAV + DISCARD (MUST NOT rewrite to SRV->RT; MUST flush B + zero A!)
    let list = host.new_list().unwrap();
    list.mark_work();
    title_barrier(&list, tex_a.entry(NOTHING, UAV_STATE, DISCARD));
    title_barrier(&list, tex_a.entry(UAV_STATE, SRV_STATE, 0));
    title_barrier(&list, tex_b.entry(NOTHING, RT_STATE, DISCARD));
    super::flush(&list);
    let rtv_b = host.rtv(0, Some(&tex_b.1.texture), None);
    unsafe { list.list().ClearRenderTargetView(rtv_b, &[1.0, 0.75, 0.5, 1.0], None) };
    title_barrier(&list, tex_a.entry(NOTHING, UAV_STATE, DISCARD));
    super::flush(&list);
    list.close();
    host.execute(&[&list]);
    drop(list);

    assert!(tex_a.1.cached_zero_copy_plan().is_some(), "a pooled UAV-only discard is zeroed by copy");
    let bytes = readback_bytes(host, &tex_a, UAV_STATE);
    assert!(
        bytes.iter().all(|&b| b == 0),
        "pooled alias sibling A must read bit-exact zero after sibling B wrote shared heap"
    );
    if let Some(cb) = &callback {
        cb.assert_clean();
    }
    eprintln!("[S3-VERIFY] pooled alias sibling + pending barriers: PASS (262144 bytes, 0 err)");
}


/// Same-binary hardware check of v1 title barriers with external DXIL.
#[test]
#[ignore = "requires native enhanced-barrier D3D12 and the DXIL canary fixtures"]
fn store_provenance_direct_dispatch_canary() {
    use super::{ACCESS_INDIRECT_ARGUMENT, BufferRecord, COMPUTE_UAV, GROUP_BUFFER, SYNC_EXECUTE_INDIRECT};
    use larp_shader::emit::StoreProvenance;

    larp_core::logging::init();
    assert!(crate::perf_flags::deep_barriers(), "run with LARP_DEEP_BARRIERS=1");
    let dir = std::path::PathBuf::from(std::env::var_os("LARP_STORE_PROVENANCE_FIXTURES").unwrap());
    if std::env::var_os("LARP_STORE_PROVENANCE_AGILITY").is_some() {
        let mut sdk: Option<ID3D12SDKConfiguration1> = None;
        unsafe {
            D3D12GetInterface(&CLSID_D3D12SDKConfiguration, &mut sdk).unwrap();
            let factory: ID3D12DeviceFactory = sdk.unwrap()
                .CreateDeviceFactory(621, windows::core::s!(".\\D3D12\\")).unwrap();
            factory.ApplyToGlobalState().unwrap();
        }
    }
    let host = host().expect("D3D12 host with enhanced barriers");
    eprintln!("[store-provenance] adapter: {}", wait_test_support::adapter_name(host));
    static ERROR: AtomicI32 = AtomicI32::new(-1);
    let callback = Callback::listen(host, &ERROR);
    let rs = make_root_sig(&host.device);
    let shader = |name| {
        let code = std::fs::read(dir.join(name)).unwrap();
        (make_pso(&host.device, &rs, &code), StoreProvenance::scan_dxil(&code))
    };
    let buffer_writer = shader("write_buffer.dxil");
    let image_writer = shader("write_image.dxil");
    let uav_reader = shader("read_uav.dxil");
    let srv_reader = shader("read_srv.dxil");
    let local_only = shader("local_only.dxil");
    let verify = shader("verify.dxil");
    assert!(uav_reader.1.is_read_only() && uav_reader.1.accesses_resources);
    assert!(srv_reader.1.is_read_only() && srv_reader.1.accesses_resources);
    assert!(local_only.1.is_read_only() && !local_only.1.accesses_resources);
    assert!(buffer_writer.1.writes_any_unknown_buffer());
    assert!(matches!(std::env::var("LARP_STORE_PROVENANCE").as_deref(), Ok("0" | "1")));
    assert_eq!(image_writer.1.store_flags, StoreProvenance::STORES_DYNAMIC_HEAP_IMG);
    let use_provenance = crate::perf_flags::store_provenance();
    let before_elided = super::STORE_PROV_UAV_BARRIERS_ELIDED.load(Relaxed);
    let before_readers = super::STORE_PROV_READONLY_DISPATCHES.load(Relaxed);
    let before_binds = super::STORE_PROV_READONLY_UAV_BINDS_SKIPPED.load(Relaxed);

    let make_card = |flags| create_buffer(&host.device, D3D12_HEAP_TYPE_DEFAULT, 64, flags, D3D12_RESOURCE_STATE_COMMON);
    let guest = alloc_alias_pool_region(64 << 10);
    crate::shadow::register(guest, guest as u64, 64);
    let args_shadow = crate::shadow::find(guest as u64, 64).expect("guest argument buffer");
    let args = &args_shadow.buffer;
    let offset = args_shadow.gpu(guest as u64) - unsafe { args.GetGPUVirtualAddress() };
    let out = make_card(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let rb = create_buffer(&host.device, D3D12_HEAP_TYPE_READBACK, 64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    let image = AliasTex::create(
        alloc_alias_pool_region(4 << 20), 16, 16, DXGI_FORMAT_R32_UINT,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, LAYOUT_UNDEFINED, None,
    );
    let heap: ID3D12DescriptorHeap = unsafe { host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 5,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0,
    }) }.unwrap();
    let step = unsafe { host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    let cpu = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr + (i * step) as usize,
    };
    let gpu = |i: u32| D3D12_GPU_DESCRIPTOR_HANDLE {
        ptr: unsafe { heap.GetGPUDescriptorHandleForHeapStart() }.ptr + u64::from(i * step),
    };
    let raw_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV { NumElements: 16, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
        },
    };
    unsafe {
        host.device.CreateUnorderedAccessView(&image.1.texture, None, None, cpu(0));
        let mut args_desc = raw_desc;
        args_desc.Anonymous.Buffer.FirstElement = offset / 4;
        host.device.CreateUnorderedAccessView(args, None, Some(&args_desc), cpu(1));
        host.device.CreateUnorderedAccessView(&image.1.texture, None, None, cpu(2));
        host.device.CreateUnorderedAccessView(&out, None, Some(&raw_desc), cpu(3));
        host.device.CreateShaderResourceView(&image.1.texture, None, cpu(4));
    }
    let list = host.new_list().unwrap();
    unsafe {
        list.list().SetDescriptorHeaps(&[Some(heap.clone())]);
        list.list().SetComputeRootSignature(&rs);
        list.list().SetComputeRootDescriptorTable(1, gpu(0));
        list.list().SetComputeRootDescriptorTable(2, gpu(4));
    }
    let global = |barrier: super::Global| {
        let entry = BufferRecord {
            sync: barrier.sync, access: barrier.access, resource: 0, offset: 0, size: u64::MAX,
        };
        let group = Group { kind: GROUP_BUFFER, count: 1, records: from_ref(&entry).cast() };
        title_groups(&list, 1, from_ref(&group).cast())
    };
    let dispatch = |(pso, stores): &(ID3D12PipelineState, StoreProvenance)| {
        let read_only = use_provenance && stores.is_read_only();
        let resource_free = read_only && !stores.accesses_resources;
        super::flush_for_shader_dispatch(&list, resource_free);
        super::mark_dispatch(&list, read_only, resource_free);
        unsafe {
            list.list().SetPipelineState(pso);
            list.list().Dispatch(1, 1, 1);
        }
    };
    title_barrier(&list, image.entry(NOTHING, UAV_STATE, 0));
    args_shadow.gpu_writes(&list, guest as u64, 64);
    dispatch(&buffer_writer);
    dispatch(&image_writer);
    global(COMPUTE_UAV);
    let mut resource = [0; 14];
    resource[0] = 1; // buffer
    resource[4] = 64; // width
    let mut view = [0; 16];
    view[0] = DXGI_FORMAT_R32_TYPELESS.0 as u32;
    view[1] = D3D12_UAV_DIMENSION_BUFFER.0 as u32;
    view[4] = 16;
    view[8] = D3D12_BUFFER_UAV_FLAG_RAW.0 as u32;
    view[10] = guest as u32;
    view[11] = (guest as u64 >> 32) as u32;
    crate::draw::store_provenance_canary_uav(&list, &crate::descriptor::View::Placed(true, resource.into(), view.into()), &uav_reader.1);
    dispatch(&uav_reader);
    global(COMPUTE_UAV);
    assert_eq!(super::STORE_PROV_UAV_BARRIERS_ELIDED.load(Relaxed), before_elided, "kept WAR");
    dispatch(&buffer_writer);
    title_barrier(&list, image.entry(UAV_STATE, SRV_STATE, 0));
    super::flush(&list);
    global(COMPUTE_UAV);
    dispatch(&srv_reader);
    global(COMPUTE_UAV);
    assert_eq!(super::STORE_PROV_UAV_BARRIERS_ELIDED.load(Relaxed), before_elided, "kept SRV WAR");
    dispatch(&srv_reader);
    global(COMPUTE_UAV);
    dispatch(&local_only);
    global(COMPUTE_UAV);
    dispatch(&local_only);

    let indirect_desc = D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, ..Default::default() };
    let mut indirect: Option<ID3D12CommandSignature> = None;
    unsafe { host.device.CreateCommandSignature(&D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: 12, NumArgumentDescs: 1, pArgumentDescs: &indirect_desc, NodeMask: 0,
    }, None, &mut indirect) }.unwrap();
    assert!(global(super::Global {
        sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
        access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
    }));
    super::flush(&list);
    list.mark_work();
    unsafe {
        list.list().SetComputeRootDescriptorTable(1, gpu(2));
        list.list().SetPipelineState(&verify.0);
        list.list().ExecuteIndirect(&indirect.unwrap(), 1, args, offset, None, 0);
    }
    global(super::Global {
        sync: [SYNC_COMPUTE_SHADING, SYNC_COPY],
        access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE],
    });
    super::flush(&list);
    list.mark_work();
    unsafe { list.list().CopyBufferRegion(&rb, 0, &out, 0, 4) };
    list.close();
    host.execute(&[&list]);
    drop(list);
    unsafe { host.device.GetDeviceRemovedReason() }.unwrap();
    if let Some(callback) = callback { callback.assert_clean(); }
    let mut mapped = null_mut();
    unsafe { rb.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 4 }), Some(&mut mapped)) }.unwrap();
    let bytes = unsafe { mapped.cast::<[u8; 4]>().read_unaligned() };
    unsafe { rb.Unmap(0, None) };
    assert_eq!(u32::from_le_bytes(bytes), 0xcafe_1234);
    let readers = super::STORE_PROV_READONLY_DISPATCHES.load(Relaxed) - before_readers;
    let elided = super::STORE_PROV_UAV_BARRIERS_ELIDED.load(Relaxed) - before_elided;
    let binds = super::STORE_PROV_READONLY_UAV_BINDS_SKIPPED.load(Relaxed) - before_binds;
    assert_eq!(binds, u64::from(use_provenance));
    assert_eq!(readers, 5 * u64::from(use_provenance));
    assert_eq!(elided, u64::from(use_provenance));
    eprintln!("[store-provenance] readback BLAKE3={} readers={readers} binds_skipped={binds} elided={elided}", blake3::hash(&bytes));
    crate::shadow::unregister(guest, guest as u64);
}
