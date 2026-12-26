//! Internal D3D12 compute combiner for DLSS SR/RR reactive, bias, and responsivity masks plus
//! optional RR `InColor` NaN/Inf/negative sanitization (`LARP_RR_SANITIZE_COLOR`, zero `larp-shader` edits):
//! - SR (`LARP_DLSS_REACTIVE`): DLSS Programming Guide §3.15 binary mask
//!   (`max(reactive, transparency_and_composition) >= 0.5 ? 1.0 : 0.0`) into `R8_UNORM`.
//! - RR (`LARP_DLSS_RR_MASK=bias|responsivity|off`, default `bias`): continuous `[0, 1]` mask
//!   `max(max(r, t), firefly)` where `firefly` uses a local `3x3` spatial-contrast guard
//!   (`luma > 4.0` AND `luma > max(neighbor_mean * 2.5, 2.0)`, NaN-safe) so flat sunlit
//!   daylight facades output `0.0` while isolated specular fireflies stay protected, into
//!   `R8_UNORM` (`DLSS.Input.Bias.Current.Color.Mask`) or `R16_FLOAT` `[-1, 1]`
//!   (`DLSSD.ResponsivityMask`).
//! - RR `InColor` sanitization (`LARP_RR_SANITIZE_COLOR=1` default): fuses `!isfinite(c) || c < 0 -> 0`,
//!   `min(c, 65000.0)` into a ring-buffered `color_out` matching `color_in`'s exact format with zero WAR hazards.

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

const GROUP: u32 = 8;
/// Adapter VRAM threshold (MiB) at or below which mask/color rings stay at 2 slots (`<= 16 GiB`).
const TIGHT_VRAM_MIB: u64 = 17_408;
/// Render dimension threshold at or above which mask/color rings stay at 2 slots (`4K`).
const FOUR_K_DIM: u32 = 3840;
/// Cooldown (in `acquire` calls) before retrying lazy slot growth after a transient allocation failure.
const GROWTH_RETRY_COOLDOWN: u32 = 60;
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

float clean_hdr(float v)
{
    return (isfinite(v) && v > 0.0) ? min(v, 65000.0) : 0.0;
}

float hdr_luma(float4 c)
{
    float3 rgb = float3(clean_hdr(c.x), clean_hdr(c.y), clean_hdr(c.z));
    return dot(rgb, float3(0.2126, 0.7152, 0.0722));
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
        float3 rgb = float3(clean_hdr(c.x), clean_hdr(c.y), clean_hdr(c.z));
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

pub(super) fn source() -> String {
    format!("#define LARP_MASK_ROOT \"{ROOT}\"\n{SOURCE}")
}

/// Output format for the RR mask pass (`R8_UNORM` for `bias`, `R16_FLOAT` for `responsivity`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RrMaskFormat {
    BiasR8Unorm,
    ResponsivityR16Float,
}

impl RrMaskFormat {
    pub(super) fn dxgi(self) -> DXGI_FORMAT {
        match self {
            Self::BiasR8Unorm => DXGI_FORMAT_R8_UNORM,
            Self::ResponsivityR16Float => DXGI_FORMAT_R16_FLOAT,
        }
    }
}

/// Outputs produced by [`record_rr`].
pub(super) struct RrPrep {
    pub(super) mask: Option<*mut c_void>,
    pub(super) color: Option<*mut c_void>,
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

/// VRAM- and resolution-gated ring depth for `MASK_POOL` and `COLOR_POOL`:
/// - `<= 16 GiB` or `4K` (`width.max(height) >= 3840`): `2` slots (GPU barriers order reuse on the same queue).
/// - `> 16 GiB` (or unknown VRAM `0`) at `< 4K`: `3` slots.
pub(super) fn ring_depth_for(dedicated_mib: u64, size: [u32; 2]) -> usize {
    let is_4k = size[0].max(size[1]) >= FOUR_K_DIM;
    let tight_vram = dedicated_mib > 0 && dedicated_mib <= TIGHT_VRAM_MIB;
    if tight_vram || is_4k { 2 } else { 3 }
}

fn current_ring_depth(size: [u32; 2]) -> usize {
    let mib = crate::host::host().map_or(0, |h| h.adapter_memory() >> 20);
    ring_depth_for(mib, size)
}

struct RingPool<T> {
    size: [u32; 2],
    format: DXGI_FORMAT,
    cap: usize,
    next: usize,
    growth_cooldown: u32,
    textures: Vec<T>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for RingPool<ID3D12Resource> {}
// SAFETY: as above.
unsafe impl Sync for RingPool<ID3D12Resource> {}

impl<T: Clone> RingPool<T> {
    fn new(size: [u32; 2], format: DXGI_FORMAT, cap: usize, first: T) -> Self {
        let cap = cap.max(1);
        let mut textures = Vec::with_capacity(cap);
        textures.push(first);
        Self { size, format, cap, next: 0, growth_cooldown: 0, textures }
    }

    fn matches(&self, alloc_size: [u32; 2], format: DXGI_FORMAT) -> bool {
        self.format == format
            && self.size[0] >= alloc_size[0]
            && self.size[1] >= alloc_size[1]
            && !self.textures.is_empty()
    }

    fn take_existing(&mut self) -> T {
        let len = self.textures.len();
        let idx = self.next % len;
        self.next = (idx + 1) % len;
        self.textures[idx].clone()
    }

    fn push_and_take(&mut self, tex: T) -> T {
        let prev_len = self.textures.len();
        self.textures.push(tex);
        self.growth_cooldown = 0;
        if prev_len > 0 {
            self.next %= prev_len;
        } else {
            self.next = 0;
        }
        self.textures[prev_len].clone()
    }
}

static MASK_POOL: Mutex<Option<RingPool<ID3D12Resource>>> = Mutex::new(None);
static COLOR_POOL: Mutex<Option<RingPool<ID3D12Resource>>> = Mutex::new(None);

struct Heaps(Vec<ID3D12DescriptorHeap>);
// SAFETY: D3D12 descriptor heaps are free-threaded when indexed round-robin.
unsafe impl Send for Heaps {}
static HEAP_LIST: Mutex<Heaps> = Mutex::new(Heaps(Vec::new()));
static NEXT_HEAP: AtomicUsize = AtomicUsize::new(0);

/// Retires pooled mask and sanitized-color textures via the host GPU fence when the last upscaler context goes.
pub(super) fn clear() {
    let old_mask = MASK_POOL.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(old) = old_mask {
        crate::host::retire(old);
    }
    let old_color = COLOR_POOL.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(old) = old_color {
        crate::host::retire(old);
    }
}

fn make_for_device(device: &ID3D12Device) -> Option<Pass> {
    let code = match crate::host::compile(&source(), s!("larp_dlss_mask_combine"), s!("cs_5_1")) {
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
pub(super) fn srv_format_and_alpha(format: DXGI_FORMAT) -> Option<(DXGI_FORMAT, bool)> {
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
pub(super) fn sanitize_color_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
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

/// Lazily acquires a pooled texture (allocating at most 1 texture per call outside `pool`,
/// up to `cap`). If lazy growth fails while at least one compatible texture already exists,
/// reuses an existing slot and backs off growth retries rather than failing the frame.
fn acquire_pool_slot<T: Clone>(
    pool: &Mutex<Option<RingPool<T>>>,
    alloc_size: [u32; 2],
    format: DXGI_FORMAT,
    cap: usize,
    cooldown_on_fail: u32,
    make: impl FnOnce([u32; 2]) -> Option<T>,
) -> (Option<T>, Vec<RingPool<T>>, Option<T>) {
    let cap = cap.max(1);
    let mut retired = Vec::new();
    let (target_size, target_cap) = {
        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = guard.as_mut() {
            if existing.matches(alloc_size, format) {
                if existing.textures.len() >= existing.cap {
                    return (Some(existing.take_existing()), retired, None);
                }
                if existing.growth_cooldown > 0 {
                    existing.growth_cooldown -= 1;
                    return (Some(existing.take_existing()), retired, None);
                }
                (existing.size, existing.cap)
            } else {
                if let Some(old) = guard.take() {
                    retired.push(old);
                }
                (alloc_size, cap)
            }
        } else {
            (alloc_size, cap)
        }
    };

    let made = make(target_size);
    let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
    match made {
        Some(tex) => {
            if let Some(existing) = guard.as_mut()
                && existing.matches(alloc_size, format)
            {
                if existing.size == target_size && existing.textures.len() < existing.cap {
                    return (Some(existing.push_and_take(tex)), retired, None);
                }
                return (Some(existing.take_existing()), retired, Some(tex));
            }
            let out = tex.clone();
            if let Some(old) = guard.replace(RingPool::new(target_size, format, target_cap, tex)) {
                retired.push(old);
            }
            (Some(out), retired, None)
        }
        None => {
            if let Some(existing) = guard.as_mut()
                && existing.matches(alloc_size, format)
            {
                existing.growth_cooldown = cooldown_on_fail;
                return (Some(existing.take_existing()), retired, None);
            }
            (None, retired, None)
        }
    }
}

fn acquire_from_pool(
    pool: &Mutex<Option<RingPool<ID3D12Resource>>>,
    device: &ID3D12Device,
    alloc_size: [u32; 2],
    format: DXGI_FORMAT,
) -> Option<ID3D12Resource> {
    let cap = current_ring_depth(alloc_size);
    let (tex, retired, discarded) = acquire_pool_slot(
        pool,
        alloc_size,
        format,
        cap,
        GROWTH_RETRY_COOLDOWN,
        |sz| make_uav_texture(device, sz, format, true),
    );
    drop(discarded);
    for old in retired {
        crate::host::retire(old);
    }
    tex
}

fn acquire_heap(device: &ID3D12Device) -> Option<ID3D12DescriptorHeap> {
    let mut heaps = HEAP_LIST.lock().unwrap_or_else(|e| e.into_inner());
    while heaps.0.len() < HEAPS {
        // SAFETY: plain shader-visible CBV/SRV/UAV descriptor heap creation.
        let made = unsafe {
            device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: VIEWS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
        }
        .ok()?;
        heaps.0.push(made);
    }
    Some(heaps.0[NEXT_HEAP.fetch_add(1, Ordering::Relaxed) % HEAPS].clone())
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
    heap: &ID3D12DescriptorHeap,
    args: &DispatchArgs<'_>,
) -> bool {
    if args.render[0] == 0 || args.render[1] == 0 {
        return false;
    }
    if args.mask_out.is_none() && args.color_out.is_none() {
        return false;
    }
    let Some(present) = args.reactive.or(args.transparency).or(args.color) else {
        return false;
    };
    let reactive_in = args.reactive.unwrap_or(present);
    let transparency_in = args.transparency.unwrap_or(present);
    let color_in = args.color.unwrap_or(present);

    // SAFETY: live D3D12 resources provided by caller.
    let (r_desc, t_desc, c_desc) = unsafe { (reactive_in.GetDesc(), transparency_in.GetDesc(), color_in.GetDesc()) };
    let Some((r_fmt, _, r_size)) = valid_srv_desc(&r_desc) else { return false };
    let Some((t_fmt, t_has_alpha, t_size)) = valid_srv_desc(&t_desc) else { return false };
    let Some((c_fmt, _, c_size)) = valid_srv_desc(&c_desc) else { return false };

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

    // SAFETY: writing views into an exclusive round-robin descriptor heap slot and recording CS + barriers.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + i * step };
        let srv_desc = |format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        };
        device.CreateShaderResourceView(Some(reactive_in), Some(&srv_desc(r_fmt)), at(0));
        device.CreateShaderResourceView(Some(transparency_in), Some(&srv_desc(t_fmt)), at(1));
        device.CreateShaderResourceView(Some(color_in), Some(&srv_desc(c_fmt)), at(2));

        let uav_desc = |format: DXGI_FORMAT| D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
            },
        };
        let (m_res, m_fmt) = match args.mask_out {
            Some((tex, fmt)) => (Some(tex), fmt),
            None => (None, DXGI_FORMAT_R8_UNORM),
        };
        let (c_res, c_out_fmt) = match args.color_out {
            Some((tex, fmt)) => (Some(tex), fmt),
            None => (None, DXGI_FORMAT_R16G16B16A16_FLOAT),
        };
        device.CreateUnorderedAccessView(m_res, None::<&ID3D12Resource>, Some(&uav_desc(m_fmt)), at(3));
        device.CreateUnorderedAccessView(c_res, None::<&ID3D12Resource>, Some(&uav_desc(c_out_fmt)), at(4));

        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let mut to_uav = Vec::with_capacity(2);
        let mut to_rest = Vec::with_capacity(2);
        if let Some((tex, _)) = args.mask_out {
            to_uav.push(crate::host::transition(tex, REST, uav));
            to_rest.push(crate::host::transition(tex, uav, REST));
        }
        if let Some((tex, _)) = args.color_out {
            to_uav.push(crate::host::transition(tex, REST, uav));
            to_rest.push(crate::host::transition(tex, uav, REST));
        }
        raw_list.ResourceBarrier(&to_uav);
        raw_list.SetDescriptorHeaps(&[Some(heap.clone())]);
        raw_list.SetComputeRootSignature(&pass.root);
        raw_list.SetPipelineState(&pass.pso);
        raw_list.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        raw_list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
        raw_list.Dispatch(args.render[0].div_ceil(GROUP), args.render[1].div_ceil(GROUP), 1);
        raw_list.ResourceBarrier(&to_rest);
    }
    true
}

/// Combines `reactive` (`0xD8`) and/or `transparency` (`0x108`) into a pooled binary `R8_UNORM` mask
/// texture on `list` for DLSS SR (§3.15), restoring title recording state afterwards.
pub(super) fn record(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    reactive: Option<&ID3D12Resource>,
    transparency: Option<&ID3D12Resource>,
    render: [u32; 2],
    alloc_render: [u32; 2],
) -> Option<*mut c_void> {
    if render[0] == 0 || render[1] == 0 || (reactive.is_none() && transparency.is_none()) {
        return None;
    }
    let host = crate::host::host()?;
    let device = &host.device;
    let pass = pass(device)?;
    let alloc_size = [alloc_render[0].max(render[0]), alloc_render[1].max(render[1])];
    let out_tex = acquire_from_pool(&MASK_POOL, device, alloc_size, DXGI_FORMAT_R8_UNORM)?;
    let heap = acquire_heap(device)?;
    let args = DispatchArgs {
        reactive,
        transparency,
        color: None,
        mask_out: Some((&out_tex, DXGI_FORMAT_R8_UNORM)),
        color_out: None,
        continuous_rr: false,
        responsivity: false,
        use_firefly: false,
        render,
    };
    // SAFETY: `list` is open; inputs are already in `NON_PIXEL_SHADER_RESOURCE`.
    let ok = list.foreign(|| unsafe { dispatch_into(device, &list.list, pass, &heap, &args) });
    state.after_foreign(list);
    if !ok {
        return None;
    }
    let raw = out_tex.as_raw();
    list.keep(&out_tex);
    list.keep(&heap);
    Some(raw)
}

/// Runs the fused RR continuous bias/responsivity mask (`max(title_mask, firefly)`) and/or
/// `InColor` NaN/Inf/negative sanitization pass on `list`, restoring title recording state afterwards.
pub(super) fn record_rr(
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
    if render[0] == 0 || render[1] == 0 || (mask_format.is_none() && !sanitize_color) {
        return empty;
    }
    let Some(host) = crate::host::host() else { return empty };
    let device = &host.device;
    let Some(pass) = pass(device) else { return empty };
    let alloc_size = [alloc_render[0].max(render[0]), alloc_render[1].max(render[1])];

    let mask_target = mask_format.and_then(|fmt| {
        let dxgi = fmt.dxgi();
        let tex = acquire_from_pool(&MASK_POOL, device, alloc_size, dxgi)?;
        Some((tex, dxgi, fmt == RrMaskFormat::ResponsivityR16Float))
    });

    let color_target = if sanitize_color {
        // SAFETY: live D3D12 resource provided by caller.
        let c_desc = unsafe { color.GetDesc() };
        sanitize_color_format(c_desc.Format).and_then(|dxgi| {
            let tex = acquire_from_pool(&COLOR_POOL, device, alloc_size, dxgi)?;
            Some((tex, dxgi))
        })
    } else {
        None
    };

    if mask_target.is_none() && color_target.is_none() {
        return empty;
    }
    let Some(heap) = acquire_heap(device) else { return empty };
    let args = DispatchArgs {
        reactive,
        transparency,
        color: Some(color),
        mask_out: mask_target.as_ref().map(|(t, fmt, _)| (t, *fmt)),
        color_out: color_target.as_ref().map(|(t, fmt)| (t, *fmt)),
        continuous_rr: true,
        responsivity: mask_target.as_ref().is_some_and(|(_, _, resp)| *resp),
        use_firefly: mask_target.is_some(),
        render,
    };
    // SAFETY: `list` is open; `color`, `reactive`, `transparency` are already in `NON_PIXEL_SHADER_RESOURCE`.
    let ok = list.foreign(|| unsafe { dispatch_into(device, &list.list, pass, &heap, &args) });
    state.after_foreign(list);
    if !ok {
        return empty;
    }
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
#[cfg(test)]
fn firefly_mask(rgb: [f32; 3], neighbor_mean: f32) -> f32 {
    let clean = |v: f32| if v.is_finite() && v > 0.0 { v.min(65000.0) } else { 0.0 };
    let c = [clean(rgb[0]), clean(rgb[1]), clean(rgb[2])];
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
    fn mask_combiner_writes_a_binary_mask_from_one_or_both_inputs_on_d3d12() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;

        let mut device: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device).unwrap() };
        let device = device.unwrap();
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
            let heaps: [ID3D12DescriptorHeap; 3] = std::array::from_fn(|_| {
                device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: VIEWS,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .unwrap()
            });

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
                assert!(dispatch_into(&device, &list, &pass, &heaps[i], &args));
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
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;

        let mut device: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device).unwrap() };
        let device = device.unwrap();
        let pass = make_for_device(&device).expect("mask combiner PSO");

        // 4 pixels:
        //  px 0: title reactive=0.25 (64/255), color=[4.0, 4.0, 4.0] (luma=4 -> firefly=0) -> continuous mask=0.25!
        //  px 1: title reactive=0.0, color=[16.0, 16.0, 16.0] (luma=16 -> firefly=0.85)    -> mask=0.85!
        //  px 2: title reactive=0.0, color=[NaN, -5.0, +Inf]                               -> mask=0.0, sanitized=[0,0,0]!
        //  px 3: title reactive=0.0, color=[80000.0, 1.0, 2.0]                             -> mask=0.85, sanitized=[65000,1,2]!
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
            let heaps: [ID3D12DescriptorHeap; 2] = std::array::from_fn(|_| {
                device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: VIEWS,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .unwrap()
            });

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
            let bias_out = make_uav_texture(&device, [4, 1], DXGI_FORMAT_R8_UNORM, false).unwrap();
            let resp_out = make_uav_texture(&device, [4, 1], DXGI_FORMAT_R16_FLOAT, false).unwrap();
            let color_out = make_uav_texture(&device, [4, 1], DXGI_FORMAT_R32G32B32A32_FLOAT, false).unwrap();

            let upload = make_buf(D3D12_HEAP_TYPE_UPLOAD, 1024, D3D12_RESOURCE_STATE_GENERIC_READ);
            let readback = make_buf(D3D12_HEAP_TYPE_READBACK, 2048, D3D12_RESOURCE_STATE_COPY_DEST);

            let mut ptr = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut ptr)).unwrap();
            let slice = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), 1024);
            slice.fill(0);
            slice[0..4].copy_from_slice(&[64, 0, 0, 0]);
            let colors: [[f32; 4]; 4] = [
                [4.0, 4.0, 4.0, 1.0],
                [16.0, 16.0, 16.0, 1.0],
                [f32::NAN, -5.0, f32::INFINITY, f32::NAN],
                [80000.0, 1.0, 2.0, 1.0],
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
                render: [4, 1],
            };
            assert!(dispatch_into(&device, &list, &pass, &heaps[0], &args_bias));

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
                render: [4, 1],
            };
            assert!(dispatch_into(&device, &list, &pass, &heaps[1], &args_resp));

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
                                Width: 4,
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

            // Sanitized color_out: px2 = [0, 0, 0, 1], px3 = [65000, 1, 2, 1]
            let read_rgba = |idx: usize| -> [f32; 4] {
                std::array::from_fn(|c| {
                    let o = 1024 + idx * 16 + c * 4;
                    f32::from_le_bytes([rb[o], rb[o + 1], rb[o + 2], rb[o + 3]])
                })
            };
            assert_eq!(read_rgba(2), [0.0, 0.0, 0.0, 1.0], "NaN/neg/Inf sanitized to 0");
            assert_eq!(read_rgba(3), [65000.0, 1.0, 2.0, 1.0], "80000 clamped to 65000");

            readback.Unmap(0, None);
        }
    }

    #[test]
    fn firefly_spatial_contrast_guard_suppresses_uniform_patch_and_flags_isolated_spike_on_d3d12() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;

        let mut device: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device).unwrap() };
        let device = device.unwrap();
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
            let heaps: [ID3D12DescriptorHeap; 2] = std::array::from_fn(|_| {
                device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: VIEWS,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .unwrap()
            });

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

            assert!(dispatch_into(&device, &list, &pass, &heaps[0], &DispatchArgs {
                reactive: None,
                transparency: None,
                color: Some(&flat_in),
                mask_out: Some((&flat_out, DXGI_FORMAT_R16_FLOAT)),
                color_out: None,
                continuous_rr: true,
                responsivity: false,
                use_firefly: true,
                render: [3, 3],
            }));
            assert!(dispatch_into(&device, &list, &pass, &heaps[1], &DispatchArgs {
                reactive: None,
                transparency: None,
                color: Some(&spike_in),
                mask_out: Some((&spike_out, DXGI_FORMAT_R16_FLOAT)),
                color_out: None,
                continuous_rr: true,
                responsivity: false,
                use_firefly: true,
                render: [3, 3],
            }));

            list.ResourceBarrier(&[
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
            readback.Unmap(0, None);
        }
    }

    #[test]
    fn ring_pool_vram_gate_lazy_growth_and_oom_reuse() {
        // <= 16 GiB or 4K render: cap at 2 slots.
        assert_eq!(ring_depth_for(12_282, [2560, 1440]), 2);
        assert_eq!(ring_depth_for(16_303, [2560, 1440]), 2);
        assert_eq!(ring_depth_for(17_408, [2560, 1440]), 2);
        assert_eq!(ring_depth_for(32_607, [3840, 2160]), 2);
        assert_eq!(ring_depth_for(0, [3840, 2160]), 2);
        // > 16 GiB (or unknown VRAM 0) below 4K: cap at 3 slots.
        assert_eq!(ring_depth_for(24_576, [2560, 1440]), 3);
        assert_eq!(ring_depth_for(32_607, [2560, 1440]), 3);
        assert_eq!(ring_depth_for(0, [2560, 1440]), 3);

        let pool: Mutex<Option<RingPool<(usize, [u32; 2])>>> = Mutex::new(None);
        let mut allocs = 0usize;

        // First acquire allocates 1 slot only at 4K (cap=2).
        let (t0, retired, disc) =
            acquire_pool_slot(&pool, [3840, 2160], DXGI_FORMAT_R16G16B16A16_FLOAT, 2, 1, |sz| {
                let id = allocs;
                allocs += 1;
                Some((id, sz))
            });
        assert_eq!((t0, allocs, retired.len(), disc), (Some((0, [3840, 2160])), 1, 0, None));

        // Transient OOM while growing slot 2: reuses slot 0 cleanly!
        let (t_oom, _, _) =
            acquire_pool_slot(&pool, [3840, 2160], DXGI_FORMAT_R16G16B16A16_FLOAT, 2, 1, |_| None);
        assert_eq!((t_oom, allocs), (Some((0, [3840, 2160])), 1));

        // 1 cooldown call skips allocator, then DRS shrink (2560x1440) grows slot 2 at pool's full 4K size!
        let (t_cool, _, _) = acquire_pool_slot(
            &pool,
            [2560, 1440],
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            2,
            1,
            |_| panic!("allocator must not run during cooldown"),
        );
        assert_eq!(t_cool, Some((0, [3840, 2160])));

        let (t1, _, _) =
            acquire_pool_slot(&pool, [2560, 1440], DXGI_FORMAT_R16G16B16A16_FLOAT, 2, 1, |sz| {
                let id = allocs;
                allocs += 1;
                Some((id, sz))
            });
        assert_eq!((t1, allocs), (Some((1, [3840, 2160])), 2));

        // Steady-state rotation alternates 0, 1, 0, 1 with zero new allocations.
        let seq: Vec<usize> = (0..4)
            .map(|_| {
                acquire_pool_slot(
                    &pool,
                    [3840, 2160],
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    2,
                    1,
                    |_| panic!("steady-state ring must not allocate"),
                )
                .0
                .unwrap()
                .0
            })
            .collect();
        assert_eq!(seq, vec![0, 1, 0, 1]);

        // Incompatible format resize with immediate OOM retires old pool and returns None cleanly.
        let (t_none, retired, _) =
            acquire_pool_slot(&pool, [3840, 2160], DXGI_FORMAT_R11G11B10_FLOAT, 2, 1, |_| None);
        assert_eq!(t_none, None);
        assert_eq!(retired.len(), 1);
    }
}
