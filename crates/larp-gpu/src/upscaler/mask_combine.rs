//! Internal D3D12 compute combiner for DLSS SR/RR reactive, bias, and responsivity masks plus
//! optional RR `InColor` NaN/Inf/negative sanitization (`LARP_RR_SANITIZE_COLOR`, zero `larp-shader` edits):
//! - SR (`LARP_DLSS_REACTIVE`): DLSS Programming Guide §3.15 binary mask
//!   (`max(reactive, transparency_and_composition) >= 0.5 ? 1.0 : 0.0`) into `R8_UNORM`.

use std::ffi::c_void;
use std::sync::{Mutex, Once, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

const GROUP: u32 = 8;
const HEAPS: usize = 16;
const VIEWS: u32 = 5;
const REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

const TRANSPARENCY_ALPHA: u32 = 1 << 0;
const NO_REACTIVE: u32 = 1 << 1;
const NO_TRANSPARENCY: u32 = 1 << 2;
const CONTINUOUS_RR: u32 = 1 << 3;
const USE_COLOR_FIREFLY: u32 = 1 << 4;
const WRITE_MASK: u32 = 1 << 5;
const WRITE_COLOR: u32 = 1 << 6;
const RESPONSIVITY_MODE: u32 = 1 << 7;

const ROOT: &str = "RootConstants(num32BitConstants=9, b0), DescriptorTable(SRV(t0, numDescriptors=3), UAV(u0, numDescriptors=2))";

const SOURCE: &str = r#"
cbuffer Constants : register(b0)
{
    uint width;
    uint height;
    uint r_max_x;
    uint r_max_y;
    uint t_max_x;
    uint t_max_y;
    uint c_max_x;
    uint c_max_y;
    uint flags;
};
static const uint TRANSPARENCY_ALPHA = 1u << 0;
static const uint NO_REACTIVE        = 1u << 1;
static const uint NO_TRANSPARENCY    = 1u << 2;
static const uint CONTINUOUS_RR      = 1u << 3;
static const uint USE_COLOR_FIREFLY  = 1u << 4;
static const uint WRITE_MASK         = 1u << 5;
static const uint WRITE_COLOR        = 1u << 6;
static const uint RESPONSIVITY_MODE  = 1u << 7;

Texture2D<float4> reactive_in : register(t0);
Texture2D<float4> transparency_in : register(t1);
Texture2D<float4> color_in : register(t2);
RWTexture2D<float> mask_out : register(u0);
RWTexture2D<float4> color_out : register(u1);

float clean_mask(float v)
{
    return isfinite(v) ? saturate(v) : 0.0;
}

static const float BRIGHTEST = 65000.0;
static const float HALF_MAX = 65504.0;
static const float FLOAT_MAX = 3.402823466e38;

float3 clean_hdr(float3 c)
{
    uint3 magnitude = asuint(c) & 0x7fffffffu;
    if (any(magnitude > 0x7f800000u))
        return 0.0;
    c = max(c, 0.0);
    c = float3(c.x > FLOAT_MAX ? HALF_MAX : c.x, c.y > FLOAT_MAX ? HALF_MAX : c.y, c.z > FLOAT_MAX ? HALF_MAX : c.z);
    float peak = max(c.x, max(c.y, c.z));
    return peak > BRIGHTEST ? c * (BRIGHTEST / peak) : c;
}

float hdr_luma(float4 c)
{
    return dot(clean_hdr(c.rgb), float3(0.2126, 0.7152, 0.0722));
}

[RootSignature(LARP_MASK_ROOT)]
[numthreads(8, 8, 1)]
void larp_dlss_mask_combine(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height)
        return;

    float firefly = 0.0;
    if ((flags & (USE_COLOR_FIREFLY | WRITE_COLOR)) != 0u)
    {
        uint2 cq = min(id.xy, uint2(c_max_x, c_max_y));
        float4 c = color_in.Load(int3(cq, 0));
        float3 rgb = clean_hdr(c.rgb);
        if ((flags & WRITE_COLOR) != 0u)
        {
            float alpha = isfinite(c.w) ? saturate(c.w) : 1.0;
            color_out[id.xy] = float4(rgb, alpha);
        }
        if ((flags & USE_COLOR_FIREFLY) != 0u)
        {
            float luma = dot(rgb, float3(0.2126, 0.7152, 0.0722));
            if (luma > 4.0)
            {
                // Local 3x3 spatial-contrast guard: average finite non-negative luma of
                // in-bounds 8-neighbors so flat sunlit facades (ratio ~ 1.0) stay at 0.0
                // while isolated specular fireflies / glints keep full reactive protection.
                float n_sum = 0.0;
                uint n_cnt = 0u;
                int2 ci = int2(cq);
                int2 c_max = int2(int(min(c_max_x, width - 1u)), int(min(c_max_y, height - 1u)));
                [unroll] for (int dy = -1; dy <= 1; ++dy)
                {
                    [unroll] for (int dx = -1; dx <= 1; ++dx)
                    {
                        if (dx == 0 && dy == 0)
                            continue;
                        int2 nq = ci + int2(dx, dy);
                        if (nq.x < 0 || nq.y < 0 || nq.x > c_max.x || nq.y > c_max.y)
                            continue;
                        n_sum += hdr_luma(color_in.Load(int3(nq, 0)));
                        n_cnt += 1u;
                    }
                }
                if (n_cnt > 0u)
                {
                    float neighbor_mean = n_sum / float(n_cnt);
                    if (luma > max(neighbor_mean * 2.5, 2.0))
                    {
                        float ratio = luma / max(neighbor_mean, 0.25);
                        float contrast = saturate((ratio - 2.5) / 1.5);
                        firefly = saturate((luma - 4.0) / 12.0) * 0.85 * contrast;
                    }
                }
            }
        }
    }

    if ((flags & WRITE_MASK) != 0u)
    {
        uint2 rq = min(id.xy, uint2(r_max_x, r_max_y));
        uint2 tq = min(id.xy, uint2(t_max_x, t_max_y));
        float r = (flags & NO_REACTIVE) != 0u ? 0.0 : clean_mask(reactive_in.Load(int3(rq, 0)).x);
        float4 ts = transparency_in.Load(int3(tq, 0));
        float t = (flags & NO_TRANSPARENCY) != 0u ? 0.0 : clean_mask(ts.x);
        if ((flags & (TRANSPARENCY_ALPHA | NO_TRANSPARENCY)) == TRANSPARENCY_ALPHA)
            t = max(t, clean_mask(ts.w));
        float title_mask = max(r, t);
        if ((flags & CONTINUOUS_RR) != 0u)
        {
            float m = max(title_mask, firefly);
            mask_out[id.xy] = (flags & RESPONSIVITY_MODE) != 0u ? clamp(m, -1.0, 1.0) : saturate(m);
        }
        else
        {
            mask_out[id.xy] = title_mask >= 0.5 ? 1.0 : 0.0;
        }
    }
}
"#;

pub(crate) fn source() -> String {
    format!("#define LARP_MASK_ROOT \"{ROOT}\"\n{SOURCE}")
}

/// Output format for the RR mask pass (`R8_UNORM` for `bias`, `R16_FLOAT` for `responsivity`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RrMaskFormat {
    BiasR8Unorm,
    ResponsivityR16Float,
}

impl RrMaskFormat {
    pub(crate) fn dxgi(self) -> DXGI_FORMAT {
        match self {
            Self::BiasR8Unorm => DXGI_FORMAT_R8_UNORM,
            Self::ResponsivityR16Float => DXGI_FORMAT_R16_FLOAT,
        }
    }
}

/// Outputs produced by [`record_rr`].
pub(crate) struct RrPrep {
    pub(crate) mask: Option<*mut c_void>,
    pub(crate) color: Option<*mut c_void>,
}

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

static MADE: OnceLock<Option<Pass>> = OnceLock::new();

struct Target {
    size: [u32; 2],
    format: DXGI_FORMAT,
    texture: ID3D12Resource,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Target {}
// SAFETY: as above.
unsafe impl Sync for Target {}

impl Target {
    fn covers(&self, size: [u32; 2], format: DXGI_FORMAT) -> bool {
        self.format == format && self.size[0] >= size[0] && self.size[1] >= size[1]
    }
}

static MASK_TARGET: Mutex<Option<Target>> = Mutex::new(None);
static RESPONSE_TARGET: Mutex<Option<Target>> = Mutex::new(None);
static COLOR_TARGET: Mutex<Option<Target>> = Mutex::new(None);

#[derive(Clone, Copy)]
struct Seen {
    format: DXGI_FORMAT,
    readable: Option<(DXGI_FORMAT, bool, [u32; 2])>,
}

fn seen(texture: &ID3D12Resource) -> Seen {
    let desc = unsafe { texture.GetDesc() };
    Seen { format: desc.Format, readable: valid_srv_desc(&desc) }
}

struct Bound<T, H, const VIEWS: usize> {
    key: [usize; VIEWS],
    _held: [Option<T>; VIEWS],
    seen: [Option<Seen>; VIEWS],
    heap: H,
    used: u64,
}

struct ViewSets<T, H, const VIEWS: usize> {
    sets: Vec<Bound<T, H, VIEWS>>,
    tick: u64,
}

unsafe impl<const VIEWS: usize> Send for ViewSets<ID3D12Resource, ID3D12DescriptorHeap, VIEWS> {}

impl<T: Clone, H: Clone, const VIEWS: usize> ViewSets<T, H, VIEWS> {
    const fn new() -> Self {
        ViewSets { sets: Vec::new(), tick: 0 }
    }

    fn known(&self, key: usize) -> Option<Seen> {
        self.sets.iter().find_map(|set| set.key.iter().position(|&k| k == key).and_then(|i| set.seen[i]))
    }

    fn bind(
        &mut self,
        views: [Option<&T>; VIEWS],
        address: impl Fn(&T) -> usize,
        look: impl Fn(&T) -> Seen,
        heap: impl FnOnce() -> Option<H>,
        write: impl FnOnce(&H, &[Option<Seen>; VIEWS]) -> bool,
    ) -> Option<(H, [Option<Seen>; VIEWS])> {
        self.tick += 1;
        let key = views.map(|view| view.map_or(0, &address));
        if let Some(set) = self.sets.iter_mut().find(|set| set.key == key) {
            set.used = self.tick;
            return Some((set.heap.clone(), set.seen));
        }
        let seen = views.map(|view| view.map(|view| self.known(address(view)).unwrap_or_else(|| look(view))));
        let oldest = if self.sets.len() < HEAPS {
            None
        } else {
            self.sets.iter().enumerate().min_by_key(|(_, set)| set.used).map(|(at, _)| at)
        };
        let heap = match oldest {
            Some(at) => self.sets.swap_remove(at).heap,
            None => heap()?,
        };
        if !write(&heap, &seen) {
            return None;
        }
        self.sets.push(Bound { key, _held: views.map(|view| view.cloned()), seen, heap: heap.clone(), used: self.tick });
        Some((heap, seen))
    }
}

type MaskViews = ViewSets<ID3D12Resource, ID3D12DescriptorHeap, { VIEWS as usize }>;
type ResponseViews = ViewSets<ID3D12Resource, ID3D12DescriptorHeap, { RESPONSE_VIEWS as usize }>;
static MASK_VIEWS: Mutex<MaskViews> = Mutex::new(ViewSets::new());
static RESPONSE_VIEW_SETS: Mutex<ResponseViews> = Mutex::new(ViewSets::new());

fn descriptor_heap(device: &ID3D12Device, views: u32) -> Option<ID3D12DescriptorHeap> {
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        NumDescriptors: views,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        NodeMask: 0,
    };
    unsafe { device.CreateDescriptorHeap(&desc) }.ok()
}

unsafe fn write_views<const VIEWS: usize>(
    device: &ID3D12Device,
    heap: &ID3D12DescriptorHeap,
    inputs: usize,
    views: [Option<&ID3D12Resource>; VIEWS],
    formats: [DXGI_FORMAT; VIEWS],
) {
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let first = heap.GetCPUDescriptorHandleForHeapStart().ptr;
        for (i, (view, format)) in views.into_iter().zip(formats).enumerate() {
            let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: first + i * step };
            if i < inputs {
                let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                    },
                };
                device.CreateShaderResourceView(view, Some(&desc), at);
            } else {
                let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
                };
                device.CreateUnorderedAccessView(view, None::<&ID3D12Resource>, Some(&desc), at);
            }
        }
    }
}

fn move_outputs(
    list: &ID3D12GraphicsCommandList,
    outputs: [Option<&ID3D12Resource>; 2],
    from: D3D12_RESOURCE_STATES,
    to: D3D12_RESOURCE_STATES,
) {
    let barrier = |texture| crate::host::transition(texture, from, to);
    match outputs {
        [Some(first), Some(second)] => unsafe { list.ResourceBarrier(&[barrier(first), barrier(second)]) },
        [Some(only), None] | [None, Some(only)] => unsafe { list.ResourceBarrier(&[barrier(only)]) },
        [None, None] => {}
    }
}

pub(crate) fn clear() {
    for kept in [&MASK_TARGET, &RESPONSE_TARGET, &COLOR_TARGET] {
        let old = lock(kept).take();
        if let Some(old) = old {
            crate::host::retire(old);
        }
    }
    crate::host::retire(std::mem::replace(&mut *lock(&MASK_VIEWS), ViewSets::new()));
    crate::host::retire(std::mem::replace(&mut *lock(&RESPONSE_VIEW_SETS), ViewSets::new()));
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

fn make_for_device(device: &ID3D12Device) -> Option<Pass> {
    make_pass(device, &source(), s!("larp_dlss_mask_combine"))
}

fn make_pass(device: &ID3D12Device, source: &str, entry: windows::core::PCSTR) -> Option<Pass> {
    let code = match crate::host::compile(source, entry, s!("cs_5_1")) {
        Ok(code) => code,
        Err(e) => {
            tracing::warn!(error = %e, "DLSS: reactive/transparency mask combiner shader did not compile");
            return None;
        }
    };
    // SAFETY: bytecode contains embedded root signature.
    let made = unsafe {
        device
            .CreateRootSignature::<ID3D12RootSignature>(0, &code)
            .and_then(|root| {
                let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                };
                let pso = device.CreateComputePipelineState::<ID3D12PipelineState>(&desc)?;
                Ok(Pass { root, pso })
            })
    };
    match made {
        Ok(pass) => Some(pass),
        Err(e) => {
            tracing::warn!(error = %e, "DLSS: reactive/transparency mask combiner PSO was not made");
            None
        }
    }
}

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    MADE.get_or_init(|| make_for_device(device)).as_ref()
}

/// Maps a mask or HDR color texture's `DXGI_FORMAT` to `(srv_format, has_alpha_channel)`.
pub(crate) fn srv_format_and_alpha(format: DXGI_FORMAT) -> Option<(DXGI_FORMAT, bool)> {
    Some(match format {
        DXGI_FORMAT_R8_TYPELESS | DXGI_FORMAT_R8_UNORM => (DXGI_FORMAT_R8_UNORM, false),
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R16_FLOAT => (DXGI_FORMAT_R16_FLOAT, false),
        DXGI_FORMAT_R16_UNORM => (DXGI_FORMAT_R16_UNORM, false),
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_R32_FLOAT => (DXGI_FORMAT_R32_FLOAT, false),
        DXGI_FORMAT_R8G8_TYPELESS | DXGI_FORMAT_R8G8_UNORM => (DXGI_FORMAT_R8G8_UNORM, false),
        DXGI_FORMAT_R16G16_TYPELESS | DXGI_FORMAT_R16G16_FLOAT => (DXGI_FORMAT_R16G16_FLOAT, false),
        DXGI_FORMAT_R16G16_UNORM => (DXGI_FORMAT_R16G16_UNORM, false),
        DXGI_FORMAT_R32G32_TYPELESS | DXGI_FORMAT_R32G32_FLOAT => (DXGI_FORMAT_R32G32_FLOAT, false),
        DXGI_FORMAT_R11G11B10_FLOAT => (DXGI_FORMAT_R11G11B10_FLOAT, false),
        DXGI_FORMAT_R8G8B8A8_TYPELESS
        | DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => (DXGI_FORMAT_R8G8B8A8_UNORM, true),
        DXGI_FORMAT_B8G8R8A8_TYPELESS
        | DXGI_FORMAT_B8G8R8A8_UNORM
        | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => (DXGI_FORMAT_B8G8R8A8_UNORM, true),
        DXGI_FORMAT_R10G10B10A2_TYPELESS | DXGI_FORMAT_R10G10B10A2_UNORM => {
            (DXGI_FORMAT_R10G10B10A2_UNORM, true)
        }
        DXGI_FORMAT_R16G16B16A16_TYPELESS | DXGI_FORMAT_R16G16B16A16_FLOAT => {
            (DXGI_FORMAT_R16G16B16A16_FLOAT, true)
        }
        DXGI_FORMAT_R16G16B16A16_UNORM => (DXGI_FORMAT_R16G16B16A16_UNORM, true),
        DXGI_FORMAT_R32G32B32A32_TYPELESS | DXGI_FORMAT_R32G32B32A32_FLOAT => {
            (DXGI_FORMAT_R32G32B32A32_FLOAT, true)
        }
        _ => return None,
    })
}

/// Maps an HDR `InColor` texture format to its exact UAV-compatible typed format for NaN sanitization.
pub(crate) fn sanitize_color_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format {
        DXGI_FORMAT_R16G16B16A16_TYPELESS | DXGI_FORMAT_R16G16B16A16_FLOAT => DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R11G11B10_FLOAT => DXGI_FORMAT_R11G11B10_FLOAT,
        DXGI_FORMAT_R32G32B32A32_TYPELESS | DXGI_FORMAT_R32G32B32A32_FLOAT => DXGI_FORMAT_R32G32B32A32_FLOAT,
        DXGI_FORMAT_R10G10B10A2_TYPELESS | DXGI_FORMAT_R10G10B10A2_UNORM => DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R8G8B8A8_TYPELESS | DXGI_FORMAT_R8G8B8A8_UNORM => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R16G16B16A16_UNORM => DXGI_FORMAT_R16G16B16A16_UNORM,
        _ => return None,
    })
}

fn valid_srv_desc(desc: &D3D12_RESOURCE_DESC) -> Option<(DXGI_FORMAT, bool, [u32; 2])> {
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize == 0
        || desc.SampleDesc.Count != 1
        || (desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) != D3D12_RESOURCE_FLAG_NONE
        || desc.Width == 0
        || desc.Width > u64::from(u32::MAX)
        || desc.Height == 0
    {
        return None;
    }
    let (fmt, has_alpha) = srv_format_and_alpha(desc.Format)?;
    Some((fmt, has_alpha, [desc.Width as u32, desc.Height]))
}

fn make_uav_texture(
    device: &ID3D12Device,
    size: [u32; 2],
    format: DXGI_FORMAT,
    track_hostmem: bool,
) -> Option<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain committed resource creation in REST (`NON_PIXEL_SHADER_RESOURCE`).
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, REST, None, &mut made) }.ok()?;
    let made = made?;
    if track_hostmem {
        crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &made);
        crate::residency::set_resource(device, &made, crate::residency::Priority::Critical);
    }
    Some(made)
}

fn target_of(
    kept: &Mutex<Option<Target>>,
    device: &ID3D12Device,
    size: [u32; 2],
    format: DXGI_FORMAT,
) -> Option<ID3D12Resource> {
    let mut kept = lock(kept);
    if let Some(target) = kept.as_ref().filter(|target| target.covers(size, format)) {
        return Some(target.texture.clone());
    }
    if let Some(old) = kept.take() {
        crate::host::retire(old);
    }
    let texture = make_uav_texture(device, size, format, true)?;
    *kept = Some(Target { size, format, texture: texture.clone() });
    Some(texture)
}

#[cfg(test)]
pub(crate) fn keep_targets_for_test(device: &ID3D12Device, size: [u32; 2]) {
    for (kept, format) in [
        (&MASK_TARGET, DXGI_FORMAT_R8_UNORM),
        (&RESPONSE_TARGET, DXGI_FORMAT_R16_FLOAT),
        (&COLOR_TARGET, DXGI_FORMAT_R16G16B16A16_FLOAT),
    ] {
        target_of(kept, device, size, format).unwrap();
    }
}

struct DispatchArgs<'a> {
    reactive: Option<&'a ID3D12Resource>,
    transparency: Option<&'a ID3D12Resource>,
    color: Option<&'a ID3D12Resource>,
    mask_out: Option<(&'a ID3D12Resource, DXGI_FORMAT)>,
    color_out: Option<(&'a ID3D12Resource, DXGI_FORMAT)>,
    continuous_rr: bool,
    responsivity: bool,
    use_firefly: bool,
    render: [u32; 2],
}

/// Dispatches the mask combiner / color sanitizer onto `raw_list`. Outputs enter and exit in `REST`.
unsafe fn dispatch_into(
    device: &ID3D12Device,
    raw_list: &ID3D12GraphicsCommandList,
    pass: &Pass,
    args: &DispatchArgs<'_>,
) -> Option<ID3D12DescriptorHeap> {
    if args.render[0] == 0 || args.render[1] == 0 {
        return None;
    }
    if args.mask_out.is_none() && args.color_out.is_none() {
        return None;
    }
    let present = args.reactive.or(args.transparency).or(args.color)?;
    let reactive_in = args.reactive.unwrap_or(present);
    let transparency_in = args.transparency.unwrap_or(present);
    let color_in = args.color.unwrap_or(present);

    let views = [
        Some(reactive_in),
        Some(transparency_in),
        Some(color_in),
        args.mask_out.map(|(texture, _)| texture),
        args.color_out.map(|(texture, _)| texture),
    ];
    let (heap, seen) = lock(&MASK_VIEWS).bind(
        views,
        |texture| texture.as_raw() as usize,
        seen,
        || descriptor_heap(device, VIEWS),
        |heap, seen| {
            let readable = |i: usize| seen[i].and_then(|seen| seen.readable).map(|(format, ..)| format);
            let (Some(r), Some(t), Some(c)) = (readable(0), readable(1), readable(2)) else { return false };
            let mask = args.mask_out.map_or(DXGI_FORMAT_R8_UNORM, |(_, format)| format);
            let color = args.color_out.map_or(DXGI_FORMAT_R16G16B16A16_FLOAT, |(_, format)| format);
            unsafe { write_views(device, heap, 3, views, [r, t, c, mask, color]) };
            true
        },
    )?;
    let readable = |i: usize| seen[i].and_then(|seen| seen.readable);
    let ((_, _, r_size), (_, t_has_alpha, t_size), (_, _, c_size)) = (readable(0)?, readable(1)?, readable(2)?);

    let flags = if t_has_alpha { TRANSPARENCY_ALPHA } else { 0 }
        | if args.reactive.is_none() { NO_REACTIVE } else { 0 }
        | if args.transparency.is_none() { NO_TRANSPARENCY } else { 0 }
        | if args.continuous_rr { CONTINUOUS_RR } else { 0 }
        | if args.use_firefly && args.color.is_some() { USE_COLOR_FIREFLY } else { 0 }
        | if args.mask_out.is_some() { WRITE_MASK } else { 0 }
        | if args.color_out.is_some() && args.color.is_some() { WRITE_COLOR } else { 0 }
        | if args.responsivity { RESPONSIVITY_MODE } else { 0 };

    let words: [u32; 9] = [
        args.render[0],
        args.render[1],
        r_size[0] - 1,
        r_size[1] - 1,
        t_size[0] - 1,
        t_size[1] - 1,
        c_size[0] - 1,
        c_size[1] - 1,
        flags,
    ];

    let outputs = [views[3], views[4]];
    let written = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    move_outputs(raw_list, outputs, REST, written);
    unsafe {
        raw_list.SetDescriptorHeaps(&[Some(heap.clone())]);
        raw_list.SetComputeRootSignature(&pass.root);
        raw_list.SetPipelineState(&pass.pso);
        raw_list.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        raw_list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
        raw_list.Dispatch(args.render[0].div_ceil(GROUP), args.render[1].div_ceil(GROUP), 1);
    }
    move_outputs(raw_list, outputs, written, REST);
    Some(heap)
}

fn firefly_wanted(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| v.trim().eq_ignore_ascii_case("firefly"))
}

fn firefly_boost() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| firefly_wanted(std::env::var("LARP_DLSS_RR_MASK").ok().as_deref()))
}

/// Runs the fused RR continuous bias/responsivity mask (`max(title_mask, firefly)`) and/or
/// `InColor` NaN/Inf/negative sanitization pass on `list`, restoring title recording state afterwards.
pub(crate) fn record_rr(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    reactive: Option<&ID3D12Resource>,
    transparency: Option<&ID3D12Resource>,
    color: &ID3D12Resource,
    mask_format: Option<RrMaskFormat>,
    sanitize_color: bool,
    render: [u32; 2],
    alloc_render: [u32; 2],
) -> RrPrep {
    let empty = RrPrep { mask: None, color: None };
    let firefly = firefly_boost();
    let mask_format = mask_format.filter(|_| firefly || reactive.is_some() || transparency.is_some());
    if render[0] == 0 || render[1] == 0 || (mask_format.is_none() && !sanitize_color) {
        return empty;
    }
    let Some(host) = crate::host::host() else { return empty };
    let device = &host.device;
    let Some(pass) = pass(device) else { return empty };
    let alloc_size = [alloc_render[0].max(render[0]), alloc_render[1].max(render[1])];

    let mask_target = mask_format.and_then(|fmt| {
        let dxgi = fmt.dxgi();
        let tex = target_of(&MASK_TARGET, device, alloc_size, dxgi)?;
        Some((tex, dxgi, fmt == RrMaskFormat::ResponsivityR16Float))
    });

    let color_target = if sanitize_color {
        let known = lock(&MASK_VIEWS).known(color.as_raw() as usize);
        sanitize_color_format(known.unwrap_or_else(|| seen(color)).format).and_then(|dxgi| {
            let tex = target_of(&COLOR_TARGET, device, alloc_size, dxgi)?;
            Some((tex, dxgi))
        })
    } else {
        None
    };

    if mask_target.is_none() && color_target.is_none() {
        return empty;
    }
    let args = DispatchArgs {
        reactive,
        transparency,
        color: Some(color),
        mask_out: mask_target.as_ref().map(|(t, fmt, _)| (t, *fmt)),
        color_out: color_target.as_ref().map(|(t, fmt)| (t, *fmt)),
        continuous_rr: true,
        responsivity: mask_target.as_ref().is_some_and(|(_, _, resp)| *resp),
        use_firefly: firefly && mask_target.is_some(),
        render,
    };
    // SAFETY: `list` is open; `color`, `reactive`, `transparency` are already in `NON_PIXEL_SHADER_RESOURCE`.
    let heap = list.foreign(|| unsafe { dispatch_into(device, list.list(), pass, &args) });
    state.after_foreign(list);
    let Some(heap) = heap else { return empty };
    list.keep(&heap);
    let mask = mask_target.map(|(tex, _, _)| {
        let raw = tex.as_raw();
        list.keep(&tex);
        raw
    });
    let color = color_target.map(|(tex, _)| {
        let raw = tex.as_raw();
        list.keep(&tex);
        raw
    });
    RrPrep { mask, color }
}

/// Rust mirror of the spatial-contrast-gated HDR firefly mask curve for unit verification.
const RESPONSE_VIEWS: u32 = 7;
const RESPONSE_ROOT: &str =
    "RootConstants(num32BitConstants=12, b0), DescriptorTable(SRV(t0, numDescriptors=6), UAV(u0, numDescriptors=1))";
const RESPONSE_SOURCE: &str = r#"
cbuffer Constants : register(b0)
{
    uint2 size;
    uint2 reactive_max;
    uint2 transparency_max;
    uint2 color_max;
    uint flags;
    uint reset_cooldown;
    float2 motion_scale_px;
};
Texture2D<float4> reactive_in : register(t0);
Texture2D<float4> transparency_in : register(t1);
Texture2D<float4> color_in : register(t2);
Texture2D<float4> normal_roughness : register(t3);
Texture2D<float2> motion_in : register(t4);
Texture2D<float> hit_in : register(t5);
RWTexture2D<RESPONSE_TYPE> responsivity_out : register(u0);

float clean(float x)
{
    return isfinite(x) ? clamp(x, 0.0, 65000.0) : 0.0;
}

float luminance(int2 px)
{
    float3 c = color_in.Load(int3(min(px, int2(color_max)), 0)).rgb;
    return dot(float3(clean(c.x), clean(c.y), clean(c.z)), float3(0.2126, 0.7152, 0.0722));
}

bool surface(float4 guide)
{
    return all(isfinite(guide)) && dot(guide.xyz, guide.xyz) > 0.25;
}

[RootSignature(LARP_RESPONSE_ROOT)]
[numthreads(8, 8, 1)]
void larp_rr_responsivity(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= size))
        return;
    int2 p = int2(id.xy);
    float r = reactive_in.Load(int3(min(id.xy, reactive_max), 0)).x;
    float4 t = transparency_in.Load(int3(min(id.xy, transparency_max), 0));
    float transparency = saturate(clean(t.x));
    if ((flags & 1u) != 0u)
        transparency = max(transparency, saturate(clean(t.w)));
    float positive = min(0.65, max(saturate(clean(r)) * 0.75, smoothstep(0.12, 0.60, transparency) * 0.65));
    float4 guide = normal_roughness.Load(int3(p, 0));
    float2 mv = motion_in.Load(int3(p, 0)) * motion_scale_px;
    bool motion_valid = (flags & 2u) != 0u && all(isfinite(mv));
    float speed_px = motion_valid ? length(mv) : 0.0;
    float hit = hit_in.Load(int3(p, 0));
    if (surface(guide) && motion_valid && (flags & 4u) != 0u && hit == 0.0
        && guide.w < 0.22 && speed_px > 0.35)
        positive = max(positive, 0.35);

    float response = positive;
    // A 65504 sky sentinel, invalid vectors and newly reset history exclude damping.
    if (positive < 0.02 && surface(guide) && hit != 65504.0 && motion_valid
        && speed_px < 0.75 && reset_cooldown == 0u)
    {
        float3 sum = normalize(guide.xyz);
        float normal_count = 1.0;
        float neighbor_luma = 0.0;
        float luma_count = 0.0;
        float center_luma = guide.w < 0.45 ? luminance(p) : 0.0;
        [unroll] for (int y = -1; y <= 1; ++y)
        {
            [unroll] for (int x = -1; x <= 1; ++x)
            {
                if (x == 0 && y == 0)
                    continue;
                int2 q = p + int2(x, y);
                if (any(q < 0) || any(q >= int2(size)))
                    continue;
                float4 neighbor = normal_roughness.Load(int3(q, 0));
                if (surface(neighbor))
                {
                    sum += normalize(neighbor.xyz);
                    normal_count += 1.0;
                }
                if (center_luma > 0.5)
                {
                    neighbor_luma += luminance(q);
                    luma_count += 1.0;
                }
            }
        }
        float variance = 1.0 - length(sum / normal_count);
        float thin_geo = smoothstep(0.06, 0.22, variance) * 0.40;
        float threshold = 4.0 * neighbor_luma / max(luma_count, 1.0) + 0.5;
        float firefly = luma_count > 0.0 ? saturate((center_luma - threshold) / max(threshold, 1.0)) * 0.45 : 0.0;
        float still = 1.0 - smoothstep(0.25, 0.75, speed_px);
        response = -still * min(max(thin_geo, firefly), 0.50);
    }
    responsivity_out[id.xy] = abs(response) < 0.02 ? 0.0 : response;
}
"#;

fn response_source(format: DXGI_FORMAT) -> String {
    let output = if format == DXGI_FORMAT_R8_SNORM { "snorm float" } else { "float" };
    format!("#define LARP_RESPONSE_ROOT \"{RESPONSE_ROOT}\"\n#define RESPONSE_TYPE {output}\n{RESPONSE_SOURCE}")
}

fn format_supports_response(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
    // SAFETY: the feature query writes a D3D12_FEATURE_DATA_FORMAT_SUPPORT.
    let result = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT,
            (&mut support as *mut D3D12_FEATURE_DATA_FORMAT_SUPPORT).cast(),
            std::mem::size_of_val(&support) as u32,
        )
    };
    result.is_ok() && (support.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD) != D3D12_FORMAT_SUPPORT1_NONE
        && (support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE) != D3D12_FORMAT_SUPPORT2_NONE
}

fn make_response(device: &ID3D12Device, format: DXGI_FORMAT) -> Option<Pass> {
    make_pass(device, &response_source(format), s!("larp_rr_responsivity"))
}

pub(crate) struct ResponseInputs<'a> {
    pub reactive: Option<&'a ID3D12Resource>,
    pub transparency: Option<&'a ID3D12Resource>,
    pub color: &'a ID3D12Resource,
    pub normal_roughness: &'a ID3D12Resource,
    pub motion: Option<&'a ID3D12Resource>,
    pub hit: Option<&'a ID3D12Resource>,
    pub motion_scale_px: [f32; 2],
    pub reset_cooldown: u8,
    pub render: [u32; 2],
}

fn dispatch_response(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    pass: &Pass,
    out: &ID3D12Resource,
    format: DXGI_FORMAT,
    args: &ResponseInputs<'_>,
) -> Option<ID3D12DescriptorHeap> {
    let [w, h] = args.render;
    if w == 0 || h == 0 {
        return None;
    }
    let inputs = [
        args.reactive, args.transparency, Some(args.color), Some(args.normal_roughness), args.motion, args.hit,
    ];
    let [reactive, transparency, color, normal_roughness, motion, hit] = inputs;
    let views = [reactive, transparency, color, normal_roughness, motion, hit, Some(out)];
    let judged = |seen: &[Option<Seen>; RESPONSE_VIEWS as usize]| {
        let descs: [_; 6] = std::array::from_fn(|i| seen[i].and_then(|seen| seen.readable));
        let covers = |i: usize| descs[i].is_some_and(|(_, _, size)| size[0] >= w && size[1] >= h);
        let moves = covers(4)
            && descs[4].is_some_and(|(f, _, _)| matches!(f, DXGI_FORMAT_R16G16_FLOAT | DXGI_FORMAT_R32G32_FLOAT));
        let present = [descs[0].is_some(), descs[1].is_some(), true, true, moves, covers(5)];
        (descs[2].is_some() && covers(3)).then_some((descs, present))
    };
    let (heap, seen) = lock(&RESPONSE_VIEW_SETS).bind(
        views,
        |texture| texture.as_raw() as usize,
        seen,
        || descriptor_heap(device, RESPONSE_VIEWS),
        |heap, seen| {
            let Some((descs, present)) = judged(seen) else { return false };
            let shown: [_; RESPONSE_VIEWS as usize] = std::array::from_fn(|i| views[i].filter(|_| i == 6 || present[i]));
            let formats = std::array::from_fn(|i| match i {
                6 => format,
                _ => descs[i].map_or(DXGI_FORMAT_R32G32B32A32_FLOAT, |(f, _, _)| f),
            });
            unsafe { write_views(device, heap, 6, shown, formats) };
            true
        },
    )?;
    let (descs, present) = judged(&seen)?;
    let motion_valid = present[4] && args.motion_scale_px.iter().all(|v| v.is_finite() && *v != 0.0);
    let max = |i: usize| descs[i].map_or([0, 0], |(_, _, size)| [size[0] - 1, size[1] - 1]);
    let [rx, ry] = max(0);
    let [tx, ty] = max(1);
    let [cx, cy] = max(2);
    let flags = u32::from(descs[1].is_some_and(|(_, alpha, _)| alpha))
        | (u32::from(motion_valid) << 1) | (u32::from(present[5]) << 2);
    let [sx, sy] = if motion_valid { args.motion_scale_px.map(f32::to_bits) } else { [0, 0] };
    let words = [w, h, rx, ry, tx, ty, cx, cy, flags, u32::from(args.reset_cooldown), sx, sy];

    let written = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    move_outputs(list, [Some(out), None], REST, written);
    unsafe {
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.SetComputeRootSignature(&pass.root);
        list.SetPipelineState(&pass.pso);
        list.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
        list.Dispatch(w.div_ceil(GROUP), h.div_ceil(GROUP), 1);
    }
    move_outputs(list, [Some(out), None], written, REST);
    Some(heap)
}

fn response_pass(device: &ID3D12Device) -> Option<&'static (Pass, DXGI_FORMAT)> {
    static PASS: OnceLock<Option<(Pass, DXGI_FORMAT)>> = OnceLock::new();
    PASS.get_or_init(|| {
        [DXGI_FORMAT_R8_SNORM, DXGI_FORMAT_R16_FLOAT].into_iter()
            .filter(|&f| format_supports_response(device, f))
            .find_map(|f| make_response(device, f).map(|pass| (pass, f)))
    }).as_ref()
}

pub(crate) fn prepare_responsivity() {
    if let Some(host) = crate::host::host() {
        response_pass(&host.device);
    }
}

pub(crate) fn record_responsivity(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    inputs: &ResponseInputs<'_>,
    alloc_render: [u32; 2],
) -> Option<*mut c_void> {
    let device = &crate::host::host()?.device;
    let (pass, format) = response_pass(device)?;
    let size = [alloc_render[0].max(inputs.render[0]), alloc_render[1].max(inputs.render[1])];
    let out = target_of(&RESPONSE_TARGET, device, size, *format)?;
    let heap = list.foreign(|| dispatch_response(device, list.list(), pass, &out, *format, inputs));
    state.after_foreign(list);
    let heap = heap?;
    static BOUND: Once = Once::new();
    BOUND.call_once(|| tracing::info!(format = format.0, "DLSS Ray Reconstruction: Preset F signed responsivity mask"));
    list.keep(&out);
    list.keep(&heap);
    for resource in [inputs.reactive, inputs.transparency, Some(inputs.color), Some(inputs.normal_roughness), inputs.motion, inputs.hit]
        .into_iter().flatten()
    {
        list.keep(resource);
    }
    Some(out.as_raw())
}

#[cfg(test)]
fn clean_hdr(rgb: [f32; 3]) -> [f32; 3] {
    if rgb.iter().any(|v| v.is_nan()) {
        return [0.0; 3];
    }
    let c = rgb.map(|v| if v == f32::INFINITY { 65504.0 } else { v.max(0.0) });
    let peak = c.into_iter().fold(0.0, f32::max);
    if peak > 65000.0 { c.map(|v| v * (65000.0 / peak)) } else { c }
}

/// Rust mirror of the spatial-contrast-gated HDR firefly mask curve for unit verification.

#[cfg(test)]
fn firefly_mask(rgb: [f32; 3], neighbor_mean: f32) -> f32 {
    let c = clean_hdr(rgb);
    let luma = c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722;
    if !(luma > 4.0) || !(luma > (neighbor_mean * 2.5).max(2.0)) {
        return 0.0;
    }
    let ratio = luma / neighbor_mean.max(0.25);
    let contrast = ((ratio - 2.5) / 1.5).clamp(0.0, 1.0);
    ((luma - 4.0) / 12.0).clamp(0.0, 1.0) * 0.85 * contrast
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(size: u32) -> Seen {
        Seen { format: DXGI_FORMAT_R8_UNORM, readable: Some((DXGI_FORMAT_R8_UNORM, false, [size, size])) }
    }

    fn bind(sets: &mut ViewSets<usize, usize, 2>, views: [Option<&usize>; 2], work: &std::cell::Cell<[usize; 3]>) -> Option<usize> {
        let count = |i: usize| {
            let mut done = work.get();
            done[i] += 1;
            work.set(done);
            done[i]
        };
        sets.bind(
            views,
            |view| *view,
            |view| {
                count(0);
                plain(*view as u32)
            },
            || Some(count(1)),
            |_, _| {
                count(2);
                true
            },
        )
        .map(|(heap, _)| heap)
    }

    #[test]
    fn the_same_textures_are_described_and_viewed_once() {
        let (mut sets, work) = (ViewSets::new(), std::cell::Cell::new([0; 3]));
        let first = bind(&mut sets, [Some(&1), Some(&2)], &work);
        assert_eq!(work.get(), [2, 1, 1]);
        for _ in 0..100 {
            assert_eq!(bind(&mut sets, [Some(&1), Some(&2)], &work), first);
        }
        assert_eq!(work.get(), [2, 1, 1]);
        assert_ne!(bind(&mut sets, [Some(&1), Some(&3)], &work), first);
        assert_eq!(work.get(), [3, 2, 2]);
        assert!(bind(&mut sets, [Some(&1), None], &work).is_some());
        assert_eq!(work.get(), [3, 3, 3]);
    }

    #[test]
    fn views_are_rewritten_only_in_the_heap_unused_for_longest() {
        let (mut sets, work) = (ViewSets::new(), std::cell::Cell::new([0; 3]));
        let keys: Vec<usize> = (1..=HEAPS + 1).collect();
        let heaps: Vec<_> = keys[..HEAPS].iter().map(|key| bind(&mut sets, [Some(key), None], &work).unwrap()).collect();
        assert_eq!(bind(&mut sets, [Some(&keys[0]), None], &work), Some(heaps[0]));
        assert_eq!(bind(&mut sets, [Some(&keys[HEAPS]), None], &work), Some(heaps[1]));
        assert_eq!(work.get()[1], HEAPS);
        assert_eq!(bind(&mut sets, [Some(&keys[0]), None], &work), Some(heaps[0]));
    }

    #[test]
    fn views_that_could_not_be_written_are_not_remembered() {
        let mut sets: ViewSets<usize, usize, 1> = ViewSets::new();
        let refused = sets.bind([Some(&1)], |view| *view, |_| plain(1), || Some(1), |_, _| false);
        assert!(refused.is_none() && sets.sets.is_empty());
    }

    fn f16_to_f32(bits: u16) -> f32 {
        let sign = u32::from(bits >> 15) << 31;
        let exp = u32::from((bits >> 10) & 0x1f);
        let frac = u32::from(bits & 0x3ff);
        if exp == 0 {
            if frac == 0 {
                f32::from_bits(sign)
            } else {
                let mut f = frac;
                let mut e = 127 - 14;
                while (f & 0x400) == 0 {
                    f <<= 1;
                    e -= 1;
                }
                f &= 0x3ff;
                f32::from_bits(sign | (e << 23) | (f << 13))
            }
        } else if exp == 31 {
            f32::from_bits(sign | (0xff << 23) | (frac << 13))
        } else {
            f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
        }
    }

    #[test]
    fn mask_combiner_shader_compiles_and_maps_formats() {
        for format in [DXGI_FORMAT_R8_SNORM, DXGI_FORMAT_R16_FLOAT] {
            crate::host::compile(&response_source(format), s!("larp_rr_responsivity"), s!("cs_5_1"))
                .expect("signed responsivity compiles");
        }
        if let Err(e) = crate::host::compile(&source(), s!("larp_dlss_mask_combine"), s!("cs_5_1")) {
            panic!("mask combiner compile failed: {e}");
        }
        assert_eq!(srv_format_and_alpha(DXGI_FORMAT_R8_UNORM), Some((DXGI_FORMAT_R8_UNORM, false)));
        assert_eq!(srv_format_and_alpha(DXGI_FORMAT_R8_TYPELESS), Some((DXGI_FORMAT_R8_UNORM, false)));
        assert_eq!(srv_format_and_alpha(DXGI_FORMAT_R16_FLOAT), Some((DXGI_FORMAT_R16_FLOAT, false)));
        assert_eq!(
            srv_format_and_alpha(DXGI_FORMAT_R8G8B8A8_TYPELESS),
            Some((DXGI_FORMAT_R8G8B8A8_UNORM, true))
        );
        assert_eq!(srv_format_and_alpha(DXGI_FORMAT_UNKNOWN), None);
        assert_eq!(
            sanitize_color_format(DXGI_FORMAT_R16G16B16A16_FLOAT),
            Some(DXGI_FORMAT_R16G16B16A16_FLOAT)
        );
        assert_eq!(sanitize_color_format(DXGI_FORMAT_R11G11B10_FLOAT), Some(DXGI_FORMAT_R11G11B10_FLOAT));
        assert_eq!(sanitize_color_format(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB), None);
    }

    #[test]
    fn firefly_curve_matches_contrast_guard_bounds_and_sanitizes_nans() {
        // Below luma=4.0 or NaN/Inf/negative: always 0.0.
        assert_eq!(firefly_mask([0.0, 0.0, 0.0], 0.5), 0.0);
        assert_eq!(firefly_mask([4.0, 4.0, 4.0], 0.5), 0.0);
        assert_eq!(firefly_mask([f32::NAN, f32::INFINITY, -10.0], 0.5), 0.0);
        // Flat sunlit yellow wall (luma=12.0, neighbor_mean=12.0, ratio=1.0): strictly 0.0!
        assert_eq!(firefly_mask([12.0, 12.0, 12.0], 12.0), 0.0);
        assert_eq!(firefly_mask([16.0, 16.0, 16.0], 16.0), 0.0);
        // Isolated specular firefly (ratio >= 4.0): full reactive protection!
        assert!((firefly_mask([10.0, 10.0, 10.0], 1.0) - 0.425).abs() < 1e-5);
        assert!((firefly_mask([12.0, 12.0, 12.0], 1.5) - (8.0 / 12.0 * 0.85)).abs() < 1e-5);
        assert!((firefly_mask([16.0, 16.0, 16.0], 1.0) - 0.85).abs() < 1e-5);
        assert!((firefly_mask([1000.0, 1000.0, 1000.0], 1.0) - 0.85).abs() < 1e-5);
    }

    #[test]
    fn an_isolated_lamp_asks_for_no_current_frame_bias_unless_it_is_opted_in() {
        for raw in [None, Some(""), Some("bias"), Some("1"), Some("responsivity"), Some("off")] {
            assert!(!firefly_wanted(raw), "{raw:?}");
        }
        assert!(firefly_wanted(Some(" Firefly ")));
    }

    #[test]
    fn mask_combiner_writes_a_binary_mask_from_one_or_both_inputs_on_d3d12() {
        let device = crate::host::test_device();
        let pass = make_for_device(&device).expect("mask combiner PSO");

        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .unwrap();

            let make_tex = |fmt: DXGI_FORMAT, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let mut tex: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: 4,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: fmt,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut tex,
                    )
                    .unwrap();
                tex.unwrap()
            };
            let reactive = make_tex(DXGI_FORMAT_R8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
            let transparency = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
            let outs: [ID3D12Resource; 3] =
                std::array::from_fn(|_| make_uav_texture(&device, [4, 1], DXGI_FORMAT_R8_UNORM, false).unwrap());

            let make_buf = |heap_type: D3D12_HEAP_TYPE, size: u64, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let mut buf: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: heap_type, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: size,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_UNKNOWN,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut buf,
                    )
                    .unwrap();
                buf.unwrap()
            };
            let upload = make_buf(D3D12_HEAP_TYPE_UPLOAD, 1024, D3D12_RESOURCE_STATE_GENERIC_READ);
            let readback = make_buf(D3D12_HEAP_TYPE_READBACK, 2048, D3D12_RESOURCE_STATE_COPY_DEST);

            let mut ptr = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut ptr)).unwrap();
            let slice = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), 1024);
            slice.fill(0);
            slice[0..4].copy_from_slice(&[127, 200, 50, 128]);
            slice[512..528].copy_from_slice(&[
                100, 0, 0, 0,
                80, 0, 0, 40,
                10, 0, 0, 180,
                0, 0, 0, 0,
            ]);
            upload.Unmap(0, None);

            let copy_row = |dst: &ID3D12Resource, fmt: DXGI_FORMAT, offset: u64| {
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(dst),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&upload),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: offset,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: fmt,
                                Width: 4,
                                Height: 1,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            };
            copy_row(&reactive, DXGI_FORMAT_R8_UNORM, 0);
            copy_row(&transparency, DXGI_FORMAT_R8G8B8A8_UNORM, 512);
            list.ResourceBarrier(&[
                crate::host::transition(&reactive, D3D12_RESOURCE_STATE_COPY_DEST, REST),
                crate::host::transition(&transparency, D3D12_RESOURCE_STATE_COPY_DEST, REST),
            ]);

            let inputs = [
                (Some(&reactive), Some(&transparency)),
                (Some(&reactive), None),
                (None, Some(&transparency)),
            ];
            for (i, (r, t)) in inputs.into_iter().enumerate() {
                let args = DispatchArgs {
                    reactive: r,
                    transparency: t,
                    color: None,
                    mask_out: Some((&outs[i], DXGI_FORMAT_R8_UNORM)),
                    color_out: None,
                    continuous_rr: false,
                    responsivity: false,
                    use_firefly: false,
                    render: [4, 1],
                };
                assert!(dispatch_into(&device, &list, &pass, &args).is_some());
                list.ResourceBarrier(&[crate::host::transition(
                    &outs[i],
                    REST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: (i * 512) as u64,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8_UNORM,
                                Width: 4,
                                Height: 1,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&outs[i]),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            }
            list.Close().unwrap();

            let cmd: ID3D12CommandList = Interface::cast(&list).unwrap();
            queue.ExecuteCommandLists(&[Some(cmd)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }

            let mut rb_ptr = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut rb_ptr)).unwrap();
            let rb = std::slice::from_raw_parts(rb_ptr.cast::<u8>(), 2048);
            assert_eq!(&rb[0..4], &[0, 255, 255, 255], "both masks");
            assert_eq!(&rb[512..516], &[0, 255, 0, 255], "reactive only");
            assert_eq!(&rb[1024..1028], &[0, 0, 255, 0], "transparency only");
            readback.Unmap(0, None);
        }
    }

    #[test]
    fn rr_continuous_bias_responsivity_firefly_and_color_sanitization_on_d3d12() {
        let device = crate::host::test_device();
        let pass = make_for_device(&device).expect("mask combiner PSO");

        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .unwrap();

            let make_tex = |fmt: DXGI_FORMAT, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let mut tex: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: 7,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: fmt,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut tex,
                    )
                    .unwrap();
                tex.unwrap()
            };
            let make_buf = |ht: D3D12_HEAP_TYPE, bytes: u64, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let mut buf: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: ht, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: bytes,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_UNKNOWN,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut buf,
                    )
                    .unwrap();
                buf.unwrap()
            };

            let reactive = make_tex(DXGI_FORMAT_R8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
            let color_in = make_tex(DXGI_FORMAT_R32G32B32A32_FLOAT, D3D12_RESOURCE_STATE_COPY_DEST);
            let bias_out = make_uav_texture(&device, [7, 1], DXGI_FORMAT_R8_UNORM, false).unwrap();
            let resp_out = make_uav_texture(&device, [7, 1], DXGI_FORMAT_R16_FLOAT, false).unwrap();
            let color_out = make_uav_texture(&device, [7, 1], DXGI_FORMAT_R32G32B32A32_FLOAT, false).unwrap();

            let upload = make_buf(D3D12_HEAP_TYPE_UPLOAD, 1024, D3D12_RESOURCE_STATE_GENERIC_READ);
            let readback = make_buf(D3D12_HEAP_TYPE_READBACK, 2048, D3D12_RESOURCE_STATE_COPY_DEST);

            let mut ptr = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut ptr)).unwrap();
            let slice = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), 1024);
            slice.fill(0);
            slice[0] = 64;
            let colors: [[f32; 4]; 7] = [
                [4.0, 4.0, 4.0, 1.0],
                [16.0, 16.0, 16.0, 1.0],
                [f32::NAN, -5.0, f32::INFINITY, f32::NAN],
                [80000.0, 1.0, 2.0, 1.0],
                [f32::NAN, 1.0, 1.0, 1.0],
                [f32::INFINITY, 60000.0, 40000.0, 1.0],
                [f32::NEG_INFINITY, 0.5, 0.25, 1.0],
            ];
            for (i, px) in colors.iter().enumerate() {
                for (c, v) in px.iter().enumerate() {
                    let off = 512 + i * 16 + c * 4;
                    slice[off..off + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            upload.Unmap(0, None);

            let copy_in = |dst: &ID3D12Resource, fmt: DXGI_FORMAT, offset: u64| {
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(dst),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&upload),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: offset,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: fmt,
                                Width: 7,
                                Height: 1,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            };
            copy_in(&reactive, DXGI_FORMAT_R8_UNORM, 0);
            copy_in(&color_in, DXGI_FORMAT_R32G32B32A32_FLOAT, 512);
            list.ResourceBarrier(&[
                crate::host::transition(&reactive, D3D12_RESOURCE_STATE_COPY_DEST, REST),
                crate::host::transition(&color_in, D3D12_RESOURCE_STATE_COPY_DEST, REST),
            ]);

            // Pass 0: RR Bias (R8_UNORM continuous) + fused InColor sanitization
            let args_bias = DispatchArgs {
                reactive: Some(&reactive),
                transparency: None,
                color: Some(&color_in),
                mask_out: Some((&bias_out, DXGI_FORMAT_R8_UNORM)),
                color_out: Some((&color_out, DXGI_FORMAT_R32G32B32A32_FLOAT)),
                continuous_rr: true,
                responsivity: false,
                use_firefly: true,
                render: [7, 1],
            };
            assert!(dispatch_into(&device, &list, &pass, &args_bias).is_some());

            // Pass 1: RR Responsivity (R16_FLOAT [-1, 1])
            let args_resp = DispatchArgs {
                reactive: Some(&reactive),
                transparency: None,
                color: Some(&color_in),
                mask_out: Some((&resp_out, DXGI_FORMAT_R16_FLOAT)),
                color_out: None,
                continuous_rr: true,
                responsivity: true,
                use_firefly: true,
                render: [7, 1],
            };
            assert!(dispatch_into(&device, &list, &pass, &args_resp).is_some());

            list.ResourceBarrier(&[
                crate::host::transition(&bias_out, REST, D3D12_RESOURCE_STATE_COPY_SOURCE),
                crate::host::transition(&resp_out, REST, D3D12_RESOURCE_STATE_COPY_SOURCE),
                crate::host::transition(&color_out, REST, D3D12_RESOURCE_STATE_COPY_SOURCE),
            ]);
            let copy_out = |src: &ID3D12Resource, fmt: DXGI_FORMAT, offset: u64| {
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: offset,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: fmt,
                                Width: 7,
                                Height: 1,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(src),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            };
            copy_out(&bias_out, DXGI_FORMAT_R8_UNORM, 0);
            copy_out(&resp_out, DXGI_FORMAT_R16_FLOAT, 512);
            copy_out(&color_out, DXGI_FORMAT_R32G32B32A32_FLOAT, 1024);
            list.Close().unwrap();

            let cmd: ID3D12CommandList = Interface::cast(&list).unwrap();
            queue.ExecuteCommandLists(&[Some(cmd)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }

            let mut rb_ptr = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut rb_ptr)).unwrap();
            let rb = std::slice::from_raw_parts(rb_ptr.cast::<u8>(), 2048);

            // R8_UNORM bias mask: px0 ~ 64 (0.25, NOT binarized to 0!), px1 ~ 217 (0.85), px2 = 0, px3 ~ 217 (0.85)
            let bias_px = &rb[0..4];
            assert!((i32::from(bias_px[0]) - 64).abs() <= 1, "continuous 0.25 bias: {bias_px:?}");
            assert!((i32::from(bias_px[1]) - 217).abs() <= 1, "firefly 0.85 bias: {bias_px:?}");
            assert_eq!(bias_px[2], 0, "NaN/neg/Inf color must yield 0 mask: {bias_px:?}");
            assert!((i32::from(bias_px[3]) - 217).abs() <= 1, "clamped bright firefly 0.85: {bias_px:?}");

            // R16_FLOAT responsivity mask: px0 ~ 0.251, px1 ~ 0.85, px2 = 0.0, px3 ~ 0.85
            let resp_u16: [u16; 4] = std::array::from_fn(|i| {
                u16::from_le_bytes([rb[512 + i * 2], rb[512 + i * 2 + 1]])
            });
            let resp_f32: [f32; 4] = resp_u16.map(f16_to_f32);
            assert!((resp_f32[0] - (64.0 / 255.0)).abs() < 0.01, "resp px0: {resp_f32:?}");
            assert!((resp_f32[1] - 0.85).abs() < 0.01, "resp px1: {resp_f32:?}");
            assert_eq!(resp_f32[2], 0.0, "resp px2: {resp_f32:?}");
            assert!((resp_f32[3] - 0.85).abs() < 0.01, "resp px3: {resp_f32:?}");

            let read_rgba = |idx: usize| -> [f32; 4] {
                std::array::from_fn(|c| {
                    let o = 1024 + idx * 16 + c * 4;
                    f32::from_le_bytes([rb[o], rb[o + 1], rb[o + 2], rb[o + 3]])
                })
            };
            assert_eq!(read_rgba(2), [0.0, 0.0, 0.0, 1.0], "NaN/neg/Inf sanitized to 0");
            for (px, color) in colors.iter().enumerate() {
                let want = clean_hdr([color[0], color[1], color[2]]);
                let got = read_rgba(px);
                for c in 0..3 {
                    assert!((got[c] - want[c]).abs() <= want[c] * 1e-5, "px {px}: {got:?} for {want:?}");
                }
            }
            assert_eq!(clean_hdr([80000.0, 1.0, 2.0]), [65000.0, 0.8125, 1.625]);
            assert_eq!(clean_hdr([f32::NAN, 1.0, 1.0]), [0.0; 3]);
            assert_eq!(clean_hdr([f32::NEG_INFINITY, 0.5, 0.25]), [0.0, 0.5, 0.25]);
            let [r, g, b, _] = read_rgba(5);
            assert!(r > g && g > b && b > 0.6 * r, "an overflowed channel keeps the hue: {r} {g} {b}");

            readback.Unmap(0, None);
        }
    }

    #[test]
    fn firefly_spatial_contrast_guard_suppresses_uniform_patch_and_flags_isolated_spike_on_d3d12() {
        let device = crate::host::test_device();
        let pass = make_for_device(&device).expect("mask combiner PSO");

        // Two 3x3 HDR patches tested on D3D12 compute:
        //   Patch 0 (uniform sunlit wall): all 9 texels luma = 12.0 -> mask == 0.0 everywhere.
        //   Patch 1 (isolated firefly):    8 surround texels luma = 1.0, center (1,1) luma = 16.0
        //                                  -> center mask >= 0.70 (~0.85), surround == 0.0.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .unwrap();

            let make_tex = |fmt: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let mut tex: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: 3,
                            Height: 3,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: fmt,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Flags: flags,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut tex,
                    )
                    .unwrap();
                tex.unwrap()
            };
            let make_buf = |ht: D3D12_HEAP_TYPE, bytes: u64, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let mut buf: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: ht, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: bytes,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_UNKNOWN,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut buf,
                    )
                    .unwrap();
                buf.unwrap()
            };

            let flat_in = make_tex(DXGI_FORMAT_R32G32B32A32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let spike_in = make_tex(DXGI_FORMAT_R32G32B32A32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let flat_out = make_tex(DXGI_FORMAT_R16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, REST);
            let spike_out = make_tex(DXGI_FORMAT_R16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, REST);
            let resting_out = make_tex(DXGI_FORMAT_R16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, REST);
            let upload = make_buf(D3D12_HEAP_TYPE_UPLOAD, 4096, D3D12_RESOURCE_STATE_GENERIC_READ);
            let readback = make_buf(D3D12_HEAP_TYPE_READBACK, 4096, D3D12_RESOURCE_STATE_COPY_DEST);

            // Upload two 3x3 RGBA32F textures (RowPitch = 256 bytes, 3 rows = 768 bytes each; offsets 0 and 1024).
            let mut ptr = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut ptr)).unwrap();
            let buf = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), 4096);
            buf.fill(0);
            let write_px = |dst: &mut [u8], base: usize, x: usize, y: usize, rgba: [f32; 4]| {
                let o = base + y * 256 + x * 16;
                for (c, v) in rgba.into_iter().enumerate() {
                    dst[o + c * 4..o + (c + 1) * 4].copy_from_slice(&v.to_le_bytes());
                }
            };
            for y in 0..3 {
                for x in 0..3 {
                    write_px(buf, 0, x, y, [12.0, 12.0, 12.0, 1.0]);
                    let v = if x == 1 && y == 1 { 16.0 } else { 1.0 };
                    write_px(buf, 1024, x, y, [v, v, v, 1.0]);
                }
            }
            upload.Unmap(0, None);

            let copy_in = |dst: &ID3D12Resource, offset: u64| {
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(dst),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&upload),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: offset,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                                Width: 3,
                                Height: 3,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            };
            copy_in(&flat_in, 0);
            copy_in(&spike_in, 1024);
            list.ResourceBarrier(&[
                crate::host::transition(&flat_in, D3D12_RESOURCE_STATE_COPY_DEST, REST),
                crate::host::transition(&spike_in, D3D12_RESOURCE_STATE_COPY_DEST, REST),
            ]);

            assert!(dispatch_into(&device, &list, &pass, &DispatchArgs {
                reactive: None,
                transparency: None,
                color: Some(&flat_in),
                mask_out: Some((&flat_out, DXGI_FORMAT_R16_FLOAT)),
                color_out: None,
                continuous_rr: true,
                responsivity: false,
                use_firefly: true,
                render: [3, 3],
            }).is_some());
            assert!(dispatch_into(&device, &list, &pass, &DispatchArgs {
                reactive: None,
                transparency: None,
                color: Some(&spike_in),
                mask_out: Some((&spike_out, DXGI_FORMAT_R16_FLOAT)),
                color_out: None,
                continuous_rr: true,
                responsivity: false,
                use_firefly: true,
                render: [3, 3],
            }).is_some());

            assert!(dispatch_into(&device, &list, &pass, &DispatchArgs {
                reactive: None,
                transparency: None,
                color: Some(&spike_in),
                mask_out: Some((&resting_out, DXGI_FORMAT_R16_FLOAT)),
                color_out: None,
                continuous_rr: true,
                responsivity: false,
                use_firefly: false,
                render: [3, 3],
            }).is_some());

            list.ResourceBarrier(&[
                crate::host::transition(&resting_out, REST, D3D12_RESOURCE_STATE_COPY_SOURCE),
                crate::host::transition(&flat_out, REST, D3D12_RESOURCE_STATE_COPY_SOURCE),
                crate::host::transition(&spike_out, REST, D3D12_RESOURCE_STATE_COPY_SOURCE),
            ]);
            let copy_out = |src: &ID3D12Resource, offset: u64| {
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: offset,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R16_FLOAT,
                                Width: 3,
                                Height: 3,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(src),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            };
            copy_out(&flat_out, 0);
            copy_out(&spike_out, 1024);
            copy_out(&resting_out, 2048);
            list.Close().unwrap();

            let cmd: ID3D12CommandList = Interface::cast(&list).unwrap();
            queue.ExecuteCommandLists(&[Some(cmd)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }

            let mut rb_ptr = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut rb_ptr)).unwrap();
            let rb = std::slice::from_raw_parts(rb_ptr.cast::<u8>(), 4096);
            let read_f16 = |base: usize, x: usize, y: usize| -> f32 {
                let o = base + y * 256 + x * 2;
                f16_to_f32(u16::from_le_bytes([rb[o], rb[o + 1]]))
            };

            for y in 0..3 {
                for x in 0..3 {
                    let v = read_f16(0, x, y);
                    assert_eq!(v, 0.0, "uniform luma=12.0 sunlit patch at ({x},{y}) must output mask == 0.0, got {v}");
                }
            }
            for y in 0..3 {
                for x in 0..3 {
                    let v = read_f16(1024, x, y);
                    if x == 1 && y == 1 {
                        assert!(v >= 0.70, "isolated luma=16.0 spike in luma=1.0 surround must output mask >= 0.70, got {v}");
                    } else {
                        assert_eq!(v, 0.0, "luma=1.0 surround pixel ({x},{y}) must output 0.0, got {v}");
                    }
                }
            }
            for y in 0..3 {
                for x in 0..3 {
                    assert_eq!(read_f16(2048, x, y), 0.0, "an isolated lamp at rest asks for no bias at ({x},{y})");
                }
            }
            readback.Unmap(0, None);
        }
    }

    #[test]
    #[ignore = "needs a D3D12 host device"]
    fn one_target_is_kept_and_serves_every_smaller_size() {
        crate::cardmem::isolated_gpu_test_env(
            concat!(module_path!(), "::one_target_is_kept_and_serves_every_smaller_size"),
            None,
            &[],
            || {
                let device = &crate::host::host().expect("D3D12 host").device;
                let color = DXGI_FORMAT_R16G16B16A16_FLOAT;
                let target = |size, format| target_of(&COLOR_TARGET, device, size, format).unwrap();
                let first = target([256, 128], color);
                assert_eq!(first, target([256, 128], color));
                assert_eq!(first, target([200, 100], color));
                let taller = target([128, 256], color);
                assert_ne!(first, taller);
                assert_eq!(taller, target([128, 256], color));
                assert_ne!(taller, target([128, 256], DXGI_FORMAT_R11G11B10_FLOAT));
            },
        );
    }
}
