//! The decode pass of DLSS Ray Reconstruction's guides (`crate::gbuffer`):
//! the title's G-buffer holds its albedo as sRGB, its normal as 24-bit
//! octahedral bytes beside smoothness, and its specular albedo encoded; ray
//! reconstruction takes linear albedo (no sRGB formats), world normals in
//! `[-1, 1]` with roughness in their alpha (packed) and linear specular
//! albedo integrated with the environment BRDF. A compute shader of ours, recorded on the host list just before
//! the evaluation, writes the three into textures of ours (RGBA16F, the
//! G-buffer's size), which are handed over in place of the targets. Ported
//! Ray-reconstruction decode pass: the albedo
//! copy added.
//!
//! The math is here twice: in the shader, and in Rust (test only) to check
//! it against the title's encoding as its pixel shaders do it. Keep the two
//! alike.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, Once, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

/// A side of the square of pixels a thread group decodes.
const GROUP: u32 = 8;
#[path = "rr_frontdoor.rs"]
pub mod frontdoor;

// t0..t4 base, hit, depth. t5/t6 are the wet pair. u0..u3 start at 7.
const VIEWS: u32 = 12;
// The marker is outside both the decode and resolve tables. Only the capture marker clear uses it.
const MARKER: usize = VIEWS as usize;
const HEAP_SIZE: usize = MARKER + 1;

/// The state the outputs are in between passes and when handed over.
const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0,
);

const ROOT: &str = "RootConstants(num32BitConstants=20, b0), DescriptorTable(SRV(t0, numDescriptors=7), UAV(u0, numDescriptors=4))";

const SOURCE: &str = r#"
cbuffer Constants : register(b0)
{
    uint width;
    uint height;
    // bit 0: hit distance snapshot bound; bit 1: depth inverted (1 near); bit 2: depth bound;
    // bits 3..4: hit filter mode (0 = bilateral3, 1 = nearest, 2 = legacy)
    // bit 5: wet pair; 6: native metres; 7: PT metres; 8: GPU validity marker
    uint flags;
    float near_plane;
    float far_plane;
    uint hit_width;
    uint hit_height;
    float near_over_far; // zero in the infinite-far limit
    float3 camera_right;
    float projection_x;
    float3 camera_up;
    float projection_y;
    float3 camera_forward;
};
Texture2D<float4> albedo_in : register(t0);
Texture2D<float4> normals_in : register(t1);
Texture2D<float4> specular_in : register(t2);
RWTexture2D<float4> albedo_out : register(u0);
RWTexture2D<float4> normal_roughness_out : register(u1);
RWTexture2D<float4> specular_out : register(u2);
// The reflections' hit distance (`crate::rrhit`): active guide size (half at GI-High, full at GI-Ultra), signed metres in red.
Texture2D<float4> hit_in : register(t3);
Texture2D<float> depth_in : register(t4);
Texture2D<float4> coat_in : register(t5);
Texture2D<uint2> stencil_in : register(t6);
RWTexture2D<float> hit_distance_out : register(u3);

float linear_depth(float d)
{
    float rz = (flags & 2u) != 0u ? d : 1.0 - d;
    if (!(rz > 0.0 && rz <= 1.0) || !(near_plane > 0.0) || !isfinite(near_plane))
        return 0.0;
    // Divide numerator and denominator by far to avoid near * far overflow.
    // At infinite far this reduces to near / rz for either depth direction.
    float denom = rz + (1.0 - rz) * near_over_far;
    if (!(denom > 0.0) || !isfinite(denom))
        return 0.0;
    float z = near_plane / denom;
    return isfinite(z) ? z : 0.0;
}

// The title's 24-bit octahedral normal: green, blue, alpha bytes; 12 bits
// of u, then 12 of v, low byte first.
float3 oct24(float4 t)
{
    uint3 b = (uint3)round(saturate(t.yzw) * 255.0);
    uint u = b.x | ((b.y & 15u) << 8);
    uint v = (b.y >> 4) | (b.z << 4);
    float2 e = float2(u, v) * (2.0 / 4095.0) - 1.0;
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    float f = saturate(-n.z);
    n.x += n.x >= 0.0 ? -f : f;
    n.y += n.y >= 0.0 ? -f : f;
    return normalize(n);
}

#ifdef ORDERED_WET
RWByteAddressBuffer wet_pixels : register(u4);
ByteAddressBuffer wet_allowed : register(t7);
bool use_wet() { return wet_allowed.Load(0) != 0u; }
#else
bool use_wet() { return (flags & 32u) != 0u; }
#endif

uint wet_kind(int2 p)
{
    return (stencil_in.Load(int3(p, 0)).y >> 4u) & 3u;
}

float valid_sample(float value, float fallback)
{
    return isfinite(value) && value >= 0.0 ? value : fallback;
}

// Environment BRDF fit used by RR guide conversion. The input is
// the material's F0; NGX needs the view-dependent specular albedo.
float3 environment_brdf(float3 f0, float alpha, float n_dot_v)
{
    float nov = saturate(abs(n_dot_v));
    float3 x = float3(1.0, nov, nov * nov * nov);
    float3 y = float3(1.0, alpha, alpha * alpha * alpha);
    float2x2 bias_num = float2x2(0.99044, -1.28514, 1.29678, -0.755907);
    float3x3 bias_den = float3x3(1.0, 2.92338, 59.4188, 20.3225, -27.0302, 222.592, 121.563, 626.13, 316.627);
    float2x2 scale_num = float2x2(0.0365463, 3.32707, 9.0632, -9.04756);
    float3x3 scale_den = float3x3(1.0, 3.59685, -1.36772, 9.04401, -16.3174, 9.22949, 5.56589, 19.7886, -20.2123);
    float bias = dot(mul(bias_num, x.xy), y.xy) / dot(mul(bias_den, x), y);
    float scale = dot(mul(scale_num, x.xy), y.xy) / dot(mul(scale_den, float3(1.0, nov * nov, x.z)), y);
    bias *= saturate(f0.g * 50.0);
    return f0 * max(0.0, scale) + max(0.0, bias);
}

void apply_coat(int2 p, float3 view, inout float3 n, inout float rough, inout float3 specular)
{
    uint kind = wet_kind(p);
    if (kind < 2u) return;
    float4 coat = coat_in.Load(int3(p, 0));
    if (!all(isfinite(coat)) || any(coat < 0.0) || any(coat > 1.0)) return;
    float3 top = oct24(float4(0.0, coat.rgb));
    float coat_f0 = kind == 2u ? 0.04 : 0.02;
    float nov = dot(top, view);
    float coat_f = coat_f0 + (1.0 - coat_f0) * pow(1.0 - saturate(nov), 5.0);
    float3 film = environment_brdf(coat_f0.xxx, coat.a * coat.a, nov);
    float transmission = 1.0 - coat_f;
    specular = film + transmission * transmission * specular;
#ifdef ORDERED_WET
    wet_pixels.InterlockedAdd(0, 1u);
#endif
    n = top;
    rough = coat.a;
}

float3 eye_ray(float2 pixel)
{
    float2 ndc = ((pixel + 0.5) / float2(width, height) * 2.0 - 1.0) * float2(1.0, -1.0);
    return ndc.x / projection_x * camera_right + ndc.y / projection_y * camera_up + camera_forward;
}

float owner_hit(int2 p, float zc, float3 nc, float rc)
{
    if (!(zc > 0.0)) return 0.0;
    float3 centre = zc * eye_ray(float2(p));
    if (!all(isfinite(centre))) return 0.0;
    float tolerance = max(0.025, 0.015 * zc);
    bool wet = use_wet();
    uint kind = 0u;
    [branch] if (wet) kind = wet_kind(p);
    int2 cell = p & ~1;
    float best = 1e9;
    float metres = 0.0;
    [loop] for (uint i = 0u; i < 9u; ++i)
    {
        int2 tap = int2(int(i % 3u) - 1, int(i / 3u) - 1);
        int2 q = p + tap;
        if (any(q < 0) || any(q >= int2(width, height)))
            continue;
        float raw = hit_in.Load(int3(q, 0)).x;
        if (!(raw > 0.0))
            continue;
        float rank = float(dot(tap, tap)) + (all((q & ~1) == cell) ? 0.0 : 4.0);
        if (rank >= best)
            continue;
        float d = depth_in.Load(int3(q, 0));
        float zq = isfinite(d) ? linear_depth(d) : 0.0;
        if (!(zq > 0.0) || !(abs(dot(nc, zq * eye_ray(float2(q)) - centre)) < tolerance))
            continue;
        float4 nr = normals_in.Load(int3(q, 0));
        if (!all(isfinite(nr)) || any(nr < 0.0))
            continue;
        if (dot(nc, oct24(nr)) < 0.90 || abs(saturate(1.0 - nr.x) - rc) > 0.15)
            continue;
        [branch] if (wet) {
            if (wet_kind(q) != kind) continue;
        }
        best = rank;
        metres = raw;
    }
    return metres;
}

#ifdef RR_TOKSVIG
static const int2 TOKSVIG_TAPS[8] = {
    int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1),
    int2(-1, -1), int2(-1, 1), int2(1, -1), int2(1, 1)
};

void toksvig_guides(int2 p, float z, float3 ray, inout float3 normal, inout float rough)
{
    float ray_length_sq = dot(ray, ray);
    float3 centre = z * ray;
    if (!(z > 0.0) || !isfinite(z) || !(ray_length_sq > 0.0)
        || !isfinite(ray_length_sq) || !all(isfinite(centre)))
        return;

    float tolerance = max(0.025, 0.015 * z);
    float3 delta_n = 0.0;
    float total = 2.0;
    uint centre_kind = 0u;
    [branch] if (use_wet()) {
        centre_kind = wet_kind(p);
    }
    [unroll] for (uint i = 0u; i < 8u; ++i)
    {
        int2 q = p + TOKSVIG_TAPS[i];
        if (any(q < 0) || any(q >= int2(width, height)))
            continue;
        [branch] if (use_wet()) {
            if (centre_kind != wet_kind(q)) continue;
        }
        float d = depth_in.Load(int3(q, 0));
        if (!isfinite(d) || d < 0.0 || d > 1.0)
            continue;
        float zq = linear_depth(d);
        if (!(zq > 0.0) || !isfinite(zq))
            continue;
        float3 other = zq * eye_ray(float2(q));
        float plane_distance = abs(dot(normal, other - centre));
        if (!isfinite(plane_distance) || plane_distance >= tolerance)
            continue;

        float4 nr = normals_in.Load(int3(q, 0));
        if (!all(isfinite(nr)) || any(nr < 0.0))
            continue;
        float3 tap_normal = oct24(nr);
        float tap_rough = saturate(1.0 - nr.x);
        float facing = saturate((dot(normal, tap_normal) - 0.72) / 0.28);
        float material = saturate((0.25 - abs(tap_rough - rough)) / 0.18);
        float weight = (1.0 - plane_distance / tolerance) * facing * material * (i < 4u ? 1.0 : 0.70710678);
        delta_n += weight * (tap_normal - normal);
        total += weight;
    }

    float3 mean_n = normal + delta_n / total;
    float len = length(mean_n);
    float3 axis = mean_n / max(len, 1e-4);
    float variance = saturate((1.0 - len) / max(len, 0.25));
    float broadened = sqrt(saturate(rough * rough + 0.15 * max(variance - 0.01, 0.0)));
    float grazing = saturate((0.85 - abs(dot(axis, ray * rsqrt(ray_length_sq)))) / 0.55);
    float amount = RR_TOKSVIG * saturate((0.65 - rough) / 0.20)
                 * max(0.96 * grazing, 0.85 * saturate(14.0 * variance));
    if (amount > 0.0 && any(delta_n != 0.0))
        normal = normalize(lerp(normal, axis, amount));
    rough = lerp(rough, max(rough, broadened), amount);
}
#endif

[RootSignature(LARP_RR_ROOT)]
[numthreads(8, 8, 1)]
void larp_rr_decode(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height)
        return;
    // The extra texel belongs to the DIRECT timeline. A missing producer
    // must never expose an old render's metres, even when CPU lists race.
    bool valid_hit = (flags & 1u) != 0u;
    float rays = 1.0;
    [branch] if ((flags & 256u) != 0u) {
        rays = hit_in.Load(int3(0, height, 0)).x;
        valid_hit = rays == 1.0 || rays == 2.0;
    }
    float3 alb = albedo_in[id.xy].rgb;
    float4 t = normals_in[id.xy];
    float3 s = specular_in[id.xy].rgb;
    bool with_depth = (flags & 4u) != 0u;
    float depth = with_depth ? depth_in[id.xy] : 0.0;
    float sky_rz = with_depth ? ((flags & 2u) != 0u ? depth : 1.0 - depth) : 1.0;
    bool sky = with_depth ? (!isfinite(sky_rz) || sky_rz <= 0.0 || sky_rz > 1.0) : (!any(alb) && !any(t) && !any(s));
    if (sky)
    {
        // A clear texel has no surface. Use neutral diffuse albedo and no
        // specular or normal guide, also when these textures were used last frame.
        albedo_out[id.xy] = float4(0.5, 0.5, 0.5, 1.0);
        normal_roughness_out[id.xy] = 0.0;
        specular_out[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        hit_distance_out[id.xy] = valid_hit ? 65504.0 : 0.0;
        return;
    }
    alb = float3(valid_sample(alb.x, 0.0), valid_sample(alb.y, 0.0), valid_sample(alb.z, 0.0));
    albedo_out[id.xy] = float4(alb, 1.0);
    if (!all(isfinite(t)) || any(t < 0.0))
        t = float4(0.0, 0.0, 8.0 / 255.0, 128.0 / 255.0); // Rough surface, normal near +Z.
    float3 normal = oct24(t);
    float rough = saturate(1.0 - t.x); // Red holds smoothness.
    float3 guide_normal = normal;
    float guide_rough = rough;
    float3 ray = eye_ray(float2(id.xy));
    if (!all(isfinite(ray)) || !(dot(ray, ray) > 1e-12)) ray = float3(0.0, 0.0, 1.0);
#ifdef RR_TOKSVIG
    [branch] if (with_depth && sky_rz > 1e-6 && sky_rz <= 1.0 && guide_rough < 0.65)
        toksvig_guides(int2(id.xy), linear_depth(depth), ray, guide_normal, guide_rough);
#endif
    s = saturate(float3(valid_sample(s.x, 0.0), valid_sample(s.y, 0.0), valid_sample(s.z, 0.0)));
    float3 squared = s * s;
    float3 f0 = squared * (2.0 - squared);
    float3 view = -normalize(ray);
    float3 specular = environment_brdf(f0, guide_rough * guide_rough, dot(guide_normal, view));
    [branch] if (use_wet())
        apply_coat(int2(id.xy), view, guide_normal, guide_rough, specular);
    normal_roughness_out[id.xy] = float4(guide_normal, guide_rough);
    specular_out[id.xy] = float4(specular, 1.0);

    // Native (bit 6) and PT (bit 7) are already resolved world lengths.
    [branch] if ((flags & 192u) != 0u)
    {
        float metres = valid_hit ? hit_in.Load(int3(id.xy, 0)).x : 0.0;
        [branch] if (metres == 0.0 && rays == 2.0 && (flags & 24u) == 0u)
            metres = owner_hit(int2(id.xy), with_depth ? linear_depth(depth) : 0.0, normal, rough);
        hit_distance_out[id.xy] = min(valid_sample(metres, 0.0), 65504.0);
        return;
    }

    // Specular hit distance (`DLSSD.SpecularHitDistance`, `LARP_RR_HIT_FILTER`):
    //   0 = bilateral3 (default): 3x3 center-weighted linear filter stopped on BOTH depth (<= max(4%, 0.08 m))
    //       and oct24 normal similarity (dot >= 0.90), rough < 0.85. Sky/far reflection misses
    //       (`abs(raw) >= 9999.0`) map to `max_hit` (`min(far_plane, 1000.0)` or `1000.0` when
    //       `far_plane <= 1.0` / infinite reverse-Z) rather than falling back to `0.0 m`.
    //   1 = nearest: single active-guide sample, rough < 0.85, mapping `abs(raw) >= 9999.0` to `max_hit`.
    //   2 = legacy: prior 5x5 depth-only harmonic mean with rough < 0.48 -> 64.0 m.
    uint filter_mode = (flags >> 3u) & 3u;
    float max_hit = (isfinite(far_plane) && far_plane > 1.0) ? min(far_plane, 1000.0) : 1000.0;
    float hit = (filter_mode == 2u) ? 64.0 : 0.0;
    if ((flags & 1u) != 0u && hit_width > 0u && hit_height > 0u)
    {
        int2 hit_max = int2(int(hit_width) - 1, int(hit_height) - 1);
        int2 full_max = int2(int(width) - 1, int(height) - 1);
        float2 uv = (float2(id.xy) + 0.5) / float2(width, height);
        int2 hc = clamp(int2(floor(uv * float2(hit_width, hit_height))), int2(0, 0), hit_max);
        bool has_depth = (flags & 4u) != 0u;
        float zc = has_depth ? linear_depth(depth_in[id.xy]) : 0.0;
        float eps = zc > 0.0 ? max(zc * 0.04, 0.08) : 1e9;
        if (filter_mode == 2u)
        {
            if (rough < 0.48)
            {
                float inv_sum = 0.0;
                float w_sum = 0.0;
                [unroll] for (int dy = -2; dy <= 2; ++dy)
                {
                    [unroll] for (int dx = -2; dx <= 2; ++dx)
                    {
                        int2 q = clamp(hc + int2(dx, dy), int2(0, 0), hit_max);
                        float raw = hit_in.Load(int3(q, 0)).x;
                        float d = abs(raw);
                        if (!isfinite(raw) || d <= 0.001)
                            continue;
                        float w = (dx == 0 && dy == 0) ? 3.0 : 1.0 / (1.0 + 0.5 * float(dx * dx + dy * dy));
                        if (has_depth && zc > 0.0 && (dx != 0 || dy != 0))
                        {
                            int2 dq = clamp(int2(((2u * uint2(q) + 1u) * uint2(width, height) - 1u) / (2u * uint2(hit_width, hit_height))), int2(0, 0), full_max);
                            float zq = linear_depth(depth_in.Load(int3(dq, 0)));
                            if (zq <= 0.0 || abs(zq - zc) > eps)
                                continue;
                        }
                        inv_sum += w / clamp(d, 0.12, 64.0);
                        w_sum += w;
                    }
                }
                if (inv_sum > 0.0)
                    hit = lerp(64.0, clamp(w_sum / inv_sum, 0.12, 64.0), saturate((0.48 - rough) / 0.12));
            }
        }
        else if (rough < 0.85)
        {
            if (filter_mode == 1u)
            {
                float raw = hit_in.Load(int3(hc, 0)).x;
                float d = abs(raw);
                if (isfinite(raw) && d > 0.001)
                    hit = (d >= 9999.0) ? max_hit : clamp(d, 0.05, max_hit);
            }
            else
            {
                float d_sum = 0.0;
                float w_sum = 0.0;
                bool center_miss = false;
                uint miss_count = 0u;
                [unroll] for (int dy = -1; dy <= 1; ++dy)
                {
                    [unroll] for (int dx = -1; dx <= 1; ++dx)
                    {
                        int2 q = hc + int2(dx, dy);
                        if (q.x < 0 || q.y < 0 || q.x > hit_max.x || q.y > hit_max.y)
                            continue;
                        float raw = hit_in.Load(int3(q, 0)).x;
                        float d = abs(raw);
                        if (!isfinite(raw) || d <= 0.001)
                            continue;
                        if (dx != 0 || dy != 0)
                        {
                            int2 dq = clamp(int2(((2u * uint2(q) + 1u) * uint2(width, height) - 1u) / (2u * uint2(hit_width, hit_height))), int2(0, 0), full_max);
                            if (has_depth && zc > 0.0)
                            {
                                float zq = linear_depth(depth_in.Load(int3(dq, 0)));
                                if (zq <= 0.0 || abs(zq - zc) > eps)
                                    continue;
                            }
                            float4 tq = normals_in.Load(int3(dq, 0));
                            if (!all(isfinite(tq)) || any(tq < 0.0))
                                continue;
                            if (!any(tq) && !any(albedo_in.Load(int3(dq, 0)).rgb) && !any(specular_in.Load(int3(dq, 0)).rgb))
                                continue;
                            if (dot(normal, oct24(tq)) < 0.90)
                                continue;
                        }
                        // Keep sky misses out of the valid-hit average so real reflection hits
                        // near a sky silhouette are never smeared toward max_hit; output max_hit
                        // when the center ray missed to sky or when all surface-matched taps missed.
                        if (d >= 9999.0)
                        {
                            if (dx == 0 && dy == 0)
                                center_miss = true;
                            miss_count += 1u;
                            continue;
                        }
                        float w = (dx == 0 && dy == 0) ? 4.0 : ((dx == 0 || dy == 0) ? 2.0 : 1.0);
                        d_sum += w * clamp(d, 0.05, max_hit);
                        w_sum += w;
                    }
                }
                if (center_miss)
                    hit = max_hit;
                else if (w_sum > 0.0)
                    hit = clamp(d_sum / w_sum, 0.05, max_hit);
                else if (miss_count > 0u)
                    hit = max_hit;
            }
        }
    }
    hit_distance_out[id.xy] = hit;
}
"#;

/// Hit-distance filter mode (`LARP_RR_HIT_FILTER=bilateral3|nearest|legacy`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HitFilter {
    Bilateral3 = 0,
    Nearest = 1,
    Legacy = 2,
}

static HIT_FILTER_MODE: AtomicU8 = AtomicU8::new(HitFilter::Bilateral3 as u8);
static HIT_FILTER_INIT: Once = Once::new();

fn hit_filter_from_u8(raw: u8) -> HitFilter {
    match raw {
        1 => HitFilter::Nearest,
        2 => HitFilter::Legacy,
        _ => HitFilter::Bilateral3,
    }
}

fn ensure_hit_filter_init() {
    HIT_FILTER_INIT.call_once(|| {
        let mode = parse_hit_filter(std::env::var("LARP_RR_HIT_FILTER").ok().as_deref());
        tracing::info!(?mode, "DLSS Ray Reconstruction: specular hit distance filter (LARP_RR_HIT_FILTER)");
        HIT_FILTER_MODE.store(mode as u8, Ordering::Relaxed);
    });
}

pub(crate) fn parse_hit_filter(raw: Option<&str>) -> HitFilter {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("nearest" | "point" | "vodka") => HitFilter::Nearest,
        Some("legacy" | "harmonic" | "harmonic5") => HitFilter::Legacy,
        _ => HitFilter::Bilateral3,
    }
}

/// Returns the live specular hit-distance filter mode (`LARP_RR_HIT_FILTER`, default `Bilateral3`).
pub fn hit_filter() -> HitFilter {
    ensure_hit_filter_init();
    hit_filter_from_u8(HIT_FILTER_MODE.load(Ordering::Relaxed))
}

/// Live-updates the specular hit-distance filter mode.
pub fn set_hit_filter(mode: HitFilter) {
    ensure_hit_filter_init();
    HIT_FILTER_MODE.store(mode as u8, Ordering::Relaxed);
}

/// Canonical string representation of [`HitFilter`].
pub fn hit_filter_name(mode: HitFilter) -> &'static str {
    match mode {
        HitFilter::Bilateral3 => "bilateral3",
        HitFilter::Nearest => "nearest",
        HitFilter::Legacy => "legacy",
    }
}

fn toksvig_strength(raw: Option<&str>) -> f32 {
    match raw.unwrap_or_default().trim().to_ascii_lowercase().as_str() {
        "" | "on" | "true" => 1.0,
        "off" | "false" => 0.0,
        value => match value.parse::<f32>() {
            Ok(n) if n.is_finite() => n.clamp(0.0, 1.0),
            _ => {
                tracing::warn!("DLSS Ray Reconstruction: invalid LARP_RR_TOKSVIG strength, using 1.0");
                1.0
            }
        },
    }
}

fn source(strength: f32) -> String {
    if strength > 0.0 {
        format!("#define LARP_RR_ROOT \"{ROOT}\"\n#define RR_TOKSVIG {strength:e}\n{SOURCE}")
    } else {
        format!("#define LARP_RR_ROOT \"{ROOT}\"\n{SOURCE}")
    }
}

fn build_wet(device: &ID3D12Device, strength: f32) -> Result<Pass, String> {
    let wet = format!(
        "#define ORDERED_WET 1\n{}",
        source(strength).replace(ROOT, &format!("{ROOT}, UAV(u4), SRV(t7)"))
    );
    let code = crate::host::compile(&wet, s!("larp_rr_decode"), s!("cs_5_1"))
        .map_err(|e| e.to_string())?;
    build_compute(device, &code)
}

fn wet_pass() -> Option<&'static Pass> {
    static WET: OnceLock<Pass> = OnceLock::new();
    if WET.get().is_none() {
        let strength = toksvig_strength(std::env::var("LARP_RR_TOKSVIG").ok().as_deref());
        let host = crate::host::host()?;
        let (pass, _) =
            try_build_with_toksvig_fallback(strength, |s| build_wet(&host.device, s)).ok()?;
        let _ = WET.set(pass);
    }
    WET.get()
}

fn compile_guides(strength: f32) -> windows::core::Result<Vec<u8>> {
    crate::host::compile(&source(strength), s!("larp_rr_decode"), s!("cs_5_1"))
}

/// The compiled pass.
pub(crate) struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

/// The pass once it is made; the first ask starts making it on a thread of
/// its own (until then the upscaling falls back to Super Resolution), and a
/// pass that fails to make stays absent (said once).
static MADE: OnceLock<Option<Pass>> = OnceLock::new();
static STARTED: AtomicBool = AtomicBool::new(false);

fn pass() -> Option<&'static Pass> {
    if let Some(made) = MADE.get() {
        return made.as_ref();
    }
    if !STARTED.swap(true, Ordering::AcqRel) {
        let spawned = std::thread::Builder::new()
            .name("larp-rr-decode-compile".into())
            .spawn(|| {
                let _ = MADE.set(make());
                // Publish the legacy decode immediately, then warm the native
                // reflection pair on this same worker before its first use.
                if let Some(host) = crate::host::made_host() {
                    frontdoor::prewarm_pipelines(&host.device);
                }
            });
        if spawned.is_err() {
            let _ = MADE.set(None);
        }
    }
    None
}

/// Starts making the pass (the upscaler was set to ray reconstruction).
pub(crate) fn prepare() {
    let _ = pass();
    if specular_motion_enabled()
        && let Some(host) = crate::host::made_host()
    {
        let _ = motion_pass(&host.device);
    }
}

/// Whether background compilation finished and permanently failed.
pub(crate) fn failed() -> bool {
    MADE.get().is_some_and(Option::is_none)
}

/// Retires cached RR decode output textures through the host GPU fence when
/// the last upscaler context is destroyed (reclaiming up to ~215 MiB at 4K).
pub(crate) fn clear() {
    clear_views();
    frontdoor::clear_captures();
    if let Some(old) = OUTPUTS.lock().unwrap_or_else(|e| e.into_inner()).take() {
        crate::host::retire(old);
    }
}

fn make() -> Option<Pass> {
    let host = crate::host::host()?;
    let strength = toksvig_strength(std::env::var("LARP_RR_TOKSVIG").ok().as_deref());
    make_for_device(&host.device, strength)
}

fn build_pass_for_device(device: &ID3D12Device, strength: f32) -> Result<Pass, String> {
    let code = compile_guides(strength)
        .map_err(|e| format!("the guide decode shader did not compile ({e})"))?;
    build_compute(device, &code)
}

fn build_compute(device: &ID3D12Device, code: &[u8]) -> Result<Pass, String> {
    // SAFETY: the code's own bytes, the root signature inside it; plain creations.
    unsafe {
        let root = device
            .CreateRootSignature::<ID3D12RootSignature>(0, code)
            .map_err(|e| format!("the guide decode root signature was not made ({e})"))?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        };
        let pso = device
            .CreateComputePipelineState::<ID3D12PipelineState>(&desc)
            .map_err(|e| format!("the guide decode pipeline was not made ({e})"))?;
        Ok(Pass { root, pso })
    }
}

fn try_build_with_toksvig_fallback<T, E: std::fmt::Display>(
    strength: f32,
    mut build: impl FnMut(f32) -> Result<T, E>,
) -> Result<(T, f32), E> {
    if strength > 0.0 {
        match build(strength) {
            Ok(pass) => Ok((pass, strength)),
            Err(error) => {
                tracing::warn!(%error, "DLSS Ray Reconstruction: Toksvig guide pass failed, retrying without the filter");
                build(0.0).map(|pass| (pass, 0.0))
            }
        }
    } else {
        build(0.0).map(|pass| (pass, 0.0))
    }
}

fn make_for_device(device: &ID3D12Device, strength: f32) -> Option<Pass> {
    match try_build_with_toksvig_fallback(strength, |s| build_pass_for_device(device, s)) {
        Ok((pass, active_strength)) => {
            tracing::info!(toksvig_strength = active_strength, "DLSS Ray Reconstruction: the guide decode pass is made");
            Some(pass)
        }
        Err(error) => {
            tracing::warn!(%error, "DLSS Ray Reconstruction: the guide decode pass was not made");
            None
        }
    }
}

/// Our outputs at a size: albedo, normals with roughness, specular albedo.
/// Every list that names them holds a share until it has run.
pub struct Outputs {
    pub albedo: ID3D12Resource,
    pub normal_roughness: ID3D12Resource,
    pub specular: ID3D12Resource,
    /// The reflections' hit distance in metres (R16F; `DLSSD.SpecularHitDistance`, `crate::rrhit`).
    pub hit_distance: ID3D12Resource,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Outputs {}
// SAFETY: as above.
unsafe impl Sync for Outputs {}

/// Error returned by [`record`], separating transient allocation/readiness failures
/// (which trigger a per-frame SR fallback without setting `RR_BROKEN`) from permanent
/// compile failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordError {
    Transient(&'static str),
    Permanent(&'static str),
}

type Kept = ([u32; 2], Arc<Outputs>);
static OUTPUTS: Mutex<Option<Kept>> = Mutex::new(None);

fn outputs_of(device: &ID3D12Device, size: [u32; 2]) -> Result<Arc<Outputs>, &'static str> {
    let mut kept = OUTPUTS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, outputs)) = kept.as_ref().filter(|(made, _)| *made == size) {
        return Ok(outputs.clone());
    }
    if let Some(old) = kept.take() {
        crate::host::retire(old);
    }
    let outputs = Arc::new(Outputs {
        albedo: output(device, size)?,
        normal_roughness: output(device, size)?,
        specular: output(device, size)?,
        hit_distance: output_as(device, size, DXGI_FORMAT_R16_FLOAT)?,
    });
    *kept = Some((size, outputs.clone()));
    Ok(outputs)
}

#[cfg(test)]
pub(crate) fn keep_outputs_for_test(device: &ID3D12Device, size: [u32; 2]) {
    outputs_of(device, size).unwrap();
}

// A slot remains leased until the list retires. Recording more than 16
// lists ahead must never rewrite a descriptor still referenced by the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ViewKey {
    resource: usize,
    format: DXGI_FORMAT,
    extent: [u64; 2],
    plane: u32,
    uav: bool,
}

// Weak allocation identities prevent address reuse from validating a stale
// descriptor, without keeping retired title pools or guide outputs alive.
struct CachedView {
    key: ViewKey,
    owner: Option<std::sync::Weak<dyn Send + Sync>>,
    // Only the legacy entry and external PT inputs lack an Arc identity.
    _bare: Option<ID3D12Resource>,
}
impl CachedView {
    fn matches(&self, key: ViewKey) -> bool {
        self.key == key && self.owner.as_ref().is_none_or(|o| o.strong_count() != 0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Table {
    Decode { wet: bool, output: usize },
    Resolve(usize),
    Reset,
    SpecularMotion,
}

struct ResolveConstants {
    resource: ID3D12Resource,
    mapped: *mut u32,
}

impl ResolveConstants {
    fn new(device: &ID3D12Device) -> Result<Self, RecordError> {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let fail = |_| RecordError::Transient("RR resolve constants unavailable");
        let mut resource: Option<ID3D12Resource> = None;
        let mut mapped = std::ptr::null_mut();
        unsafe {
            device.CreateCommittedResource(
                &heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut resource,
            ).map_err(fail)?;
            let resource = resource.ok_or(RecordError::Transient("RR resolve constants unavailable"))?;
            resource.Map(0, Some(&D3D12_RANGE::default()), Some(&mut mapped)).map_err(fail)?;
            crate::hostmem::committed(crate::hostmem::Pool::Upload, &heap, &resource);
            Ok(Self { resource, mapped: mapped.cast() })
        }
    }

    fn write(&self, words: &[u32]) -> u64 {
        assert!(words.len() <= 64);
        // This upload belongs to the exclusive descriptor lease for the recorded list.
        unsafe {
            self.mapped.write_bytes(0, 64);
            self.mapped.copy_from_nonoverlapping(words.as_ptr(), words.len());
            self.resource.GetGPUVirtualAddress()
        }
    }
}

struct PrivateHeap {
    heap: ID3D12DescriptorHeap,
    start: D3D12_CPU_DESCRIPTOR_HANDLE,
    gpu: D3D12_GPU_DESCRIPTOR_HANDLE,
    step: usize,
    device: usize,
    table: Table,
    epoch: u64,
    views: [Option<CachedView>; HEAP_SIZE],
    resolve_constants: Option<ResolveConstants>,
    #[cfg(test)]
    creations: usize,
}
// SAFETY: the pool moves a heap to exactly one lease until GPU retirement.
unsafe impl Send for PrivateHeap {}
static FREE: Mutex<Vec<PrivateHeap>> = Mutex::new(Vec::new());
static EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn clear_views() {
    EPOCH.fetch_add(1, Ordering::AcqRel);
    FREE.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

// A single list hold owns the heap, outputs and any borrowed hit input.
// list.uses already retains title HostTextures in Named until reset.
struct Lease {
    slot: Option<PrivateHeap>,
    outputs: Option<Arc<Outputs>>,
    hit: Option<HitInput>,
    capture: Option<Arc<frontdoor::Capture>>,
}
impl Drop for Lease {
    fn drop(&mut self) {
        if let Some(mut slot) = self.slot.take() {
            if slot.table == Table::SpecularMotion {
                slot.views[..5].fill_with(|| None);
            }
            let mut pool = FREE.lock().unwrap_or_else(|e| e.into_inner());
            if slot.epoch == EPOCH.load(Ordering::Acquire) && pool.len() < 16 {
                pool.push(slot);
            }
        }
    }
}
impl Lease {
    fn get(&mut self) -> &mut PrivateHeap { self.slot.as_mut().unwrap() }
}

fn private_heap(device: &ID3D12Device, table: Table) -> Result<Lease, RecordError> {
    let id = device.as_raw() as usize;
    let free = {
        let mut pool = FREE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = pool.iter().rposition(|s| s.device == id && s.table == table) {
            Some(pool.swap_remove(i))
        } else {
            if pool.len() >= 16 { pool.remove(0); }
            None
        }
    };
    let slot = if let Some(slot) = free { slot } else {
        // SAFETY: all handles come from this freshly allocated, exclusive heap.
        unsafe {
            let heap = device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: if table == Table::SpecularMotion { 5 } else { HEAP_SIZE as u32 },
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            }).map_err(|_| RecordError::Transient("RR descriptor allocation failed"))?;
            let mut slot = PrivateHeap {
                start: heap.GetCPUDescriptorHandleForHeapStart(),
                gpu: heap.GetGPUDescriptorHandleForHeapStart(),
                step: device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
                heap, device: id, table, epoch: EPOCH.load(Ordering::Acquire),
                views: std::array::from_fn(|_| None),
                resolve_constants: matches!(table, Table::Resolve(_))
                    .then(|| ResolveConstants::new(device)).transpose()?,
                #[cfg(test)]
                creations: 0,
            };
            if matches!(table, Table::Decode { wet: false, .. }) {
                slot.bind(device, 5, None, DXGI_FORMAT_B8G8R8A8_UNORM, [0;2], 0, false, None);
                slot.bind(device, 6, None, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT, [0;2], 1, false, None);
            }
            slot
        }
    };
    Ok(Lease { slot: Some(slot), outputs: None, hit: None, capture: None })
}

type Owner = std::sync::Weak<dyn Send + Sync>;
fn identity<T: Send + Sync + 'static>(arc: &Arc<T>) -> Owner {
    let weak: std::sync::Weak<T> = Arc::downgrade(arc);
    weak
}

impl PrivateHeap {
    fn bind(&mut self, device: &ID3D12Device, i: usize, texture: Option<&ID3D12Resource>,
            format: DXGI_FORMAT, extent: [u64; 2], plane: u32, uav: bool, owner: Option<Owner>) {
        let key = ViewKey { resource: texture.map_or(0, |t| t.as_raw() as usize), format, extent, plane, uav };
        if self.views[i].as_ref().is_some_and(|v| v.matches(key)) { return; }
        #[cfg(test)]
        { self.creations += 1; }
        let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start.ptr + i * self.step };
        // SAFETY: the lease is exclusive and format/plane were validated at acquisition.
        unsafe {
            if uav {
                let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: plane },
                    },
                };
                device.CreateUnorderedAccessView(texture, None::<&ID3D12Resource>, Some(&desc), at);
            } else {
                let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, PlaneSlice: plane, ..Default::default() },
                    },
                };
                device.CreateShaderResourceView(texture, Some(&desc), at);
            }
        }
        let bare = if owner.is_none() { texture.cloned() } else { None };
        self.views[i] = Some(CachedView { key, owner, _bare: bare });
    }
}

#[cfg(test)]
fn wet_views(device: &ID3D12Device, at: impl Fn(usize) -> D3D12_CPU_DESCRIPTOR_HANDLE,
             pair: Option<(&ID3D12Resource, &ID3D12Resource, DXGI_FORMAT)>) {
    for (slot, texture, format, plane) in [
        (5, pair.map(|p| p.0), DXGI_FORMAT_B8G8R8A8_UNORM, 0),
        (6, pair.map(|p| p.1), pair.map_or(DXGI_FORMAT_X32_TYPELESS_G8X24_UINT, |p| p.2), 1),
    ] {
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, PlaneSlice: plane, ..Default::default() },
            },
        };
        unsafe { device.CreateShaderResourceView(texture, Some(&desc), at(slot)); }
    }
}

struct HitInput {
    texture: ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
}

#[derive(Default)]
struct Extras<'a> {
    hit: Option<HitInput>,
    wet: Option<(&'a Arc<crate::resource::HostTexture>, &'a Arc<crate::resource::HostTexture>, DXGI_FORMAT, &'a crate::pt::WetCounter)>,
    hosts: Option<[&'a Arc<crate::resource::HostTexture>; 4]>,
    capture: Option<Arc<frontdoor::Capture>>,
    pt: bool,
}

fn output(device: &ID3D12Device, size: [u32; 2]) -> Result<ID3D12Resource, &'static str> {
    output_as(device, size, DXGI_FORMAT_R16G16B16A16_FLOAT)
}

fn output_as(device: &ID3D12Device, size: [u32; 2], format: DXGI_FORMAT) -> Result<ID3D12Resource, &'static str> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation into our own out value.
    unsafe {
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, READ, None, &mut made)
    }
    .map_err(|_| "no texture for the decoded guides")?;
    let made = made.ok_or("no texture for the decoded guides")?;
    crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &made);
    crate::residency::set_resource(device, &made, crate::residency::Priority::Critical);
    Ok(made)
}

/// A G-buffer target's format as the pass views it: its bytes as they are,
/// or decoded from sRGB for `srgb` (the albedo bound sRGB).
fn view_format(format: DXGI_FORMAT, srgb: bool) -> DXGI_FORMAT {
    match format {
        // (A UNORM texture cannot be viewed sRGB, nor bound so.)
        DXGI_FORMAT_R8G8B8A8_TYPELESS | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB if srgb => {
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        }
        DXGI_FORMAT_R8G8B8A8_TYPELESS | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => {
            DXGI_FORMAT_R8G8B8A8_UNORM
        }
        other => other,
    }
}

fn record_inner(
    list: &crate::host::HostList,
    inputs: [&ID3D12Resource; 3],
    albedo_srgb: bool,
    size: [u32; 2],
    depth: Option<&ID3D12Resource>,
    planes: [f32; 2],
    depth_inverted: bool,
    camera: &[[[f32; 4]; 4]; 2],
    extras: Extras<'_>,
) -> Result<(Arc<Outputs>, bool), RecordError> {
    let pass = pass().ok_or_else(|| {
        if failed() {
            RecordError::Permanent("the guide decode pass failed to compile")
        } else {
            RecordError::Transient("the guide decode pass is not made (yet)")
        }
    })?;
    let host = crate::host::host().ok_or(RecordError::Transient("no host device"))?;
    let device = &host.device;
    let outputs = outputs_of(device, size).map_err(RecordError::Transient)?;
    let mut lease = private_heap(device, Table::Decode {
        wet: extras.wet.is_some(), output: Arc::as_ptr(&outputs) as usize,
    })?;
    let slot = lease.get();
    let hit = extras.hit;
    let hit_size = hit.as_ref().map_or([0, 0], |h| h.size);
    let has_hit = hit.is_some();
    let depth_format = depth.and_then(|d| {
        // SAFETY: a live texture's description.
        let desc = extras.hosts.map_or_else(|| unsafe { d.GetDesc() }, |h| *h[3].desc());
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || desc.DepthOrArraySize != 1
            || desc.SampleDesc.Count != 1
            || (desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) != D3D12_RESOURCE_FLAG_NONE
            || desc.Width < u64::from(size[0])
            || desc.Height < size[1]
        {
            return None;
        }
        depth_view_format(desc.Format)
    });
    let depth = depth.filter(|_| depth_format.is_some());
    let flags = u32::from(has_hit)
        | (u32::from(depth_inverted) << 1)
        | (u32::from(depth.is_some()) << 2)
        | ((hit_filter() as u32) << 3)
        | (u32::from(extras.wet.is_some()) << 5)
        | (u32::from(has_hit && !extras.pt) << 6)
        | (u32::from(extras.pt && has_hit) << 7)
        | (u32::from(extras.capture.is_some() && !extras.pt) << 8);
    let words = pack_constants(size, flags, planes, hit_size, camera);
    let outs = [
        &outputs.albedo,
        &outputs.normal_roughness,
        &outputs.specular,
        &outputs.hit_distance,
    ];
    let extent = size.map(u64::from);
    for (i, texture) in inputs.into_iter().enumerate() {
        let desc = extras.hosts.map_or_else(|| unsafe { texture.GetDesc() }, |h| *h[i].desc());
        slot.bind(device, i, Some(texture), view_format(desc.Format, i == 0 && albedo_srgb),
            [desc.Width, desc.Height as u64], 0, false, extras.hosts.map(|h| identity(h[i])));
    }
    let pass = if extras.wet.is_some() { wet_pass().ok_or(RecordError::Transient("wet pipeline unavailable"))? } else { pass };
    let native_hit = extras.capture.as_ref().filter(|_| !extras.pt);
    slot.bind(device, 3, hit.as_ref().map(|h| &h.texture),
        hit.as_ref().map_or(DXGI_FORMAT_R32_FLOAT, |h| h.format), hit_size.map(u64::from),
        0, false, native_hit.map(identity));
    slot.bind(device, 4, depth, depth_format.unwrap_or(DXGI_FORMAT_R32_FLOAT), extent, 0, false,
        extras.hosts.map(|h| identity(h[3])));
    if let Some((coat, flags, fmt, _)) = extras.wet {
        slot.bind(device, 5, Some(&coat.texture), DXGI_FORMAT_B8G8R8A8_UNORM, extent, 0, false, Some(identity(coat)));
        slot.bind(device, 6, Some(&flags.texture), fmt, extent, 1, false, Some(identity(flags)));
    }
    for (i, out) in outs.iter().enumerate() {
        let fmt = if i == 3 { DXGI_FORMAT_R16_FLOAT } else { DXGI_FORMAT_R16G16B16A16_FLOAT };
        slot.bind(device, 7+i, Some(*out), fmt, extent, 0, true, Some(identity(&outputs)));
    }
    if let Some(c) = &extras.capture { c.bind_marker(device, slot); }
    let l = list.list();
    // SAFETY: the held lease outlives the GPU work. Private outputs and
    // the capture are in READ between DIRECT dispatches.
    unsafe {
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        l.ResourceBarrier(&outs.map(|o| crate::host::transition(o, READ, uav)));
        l.SetDescriptorHeaps(&[Some(slot.heap.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(&pass.pso);
        l.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, slot.gpu);
        if let Some((_,_,_,counter)) = extras.wet { counter.begin(l); }
        l.Dispatch(size[0].div_ceil(GROUP), size[1].div_ceil(GROUP), 1);
        if let Some((_,_,_,counter)) = extras.wet { counter.end(l); }
        l.ResourceBarrier(&outs.map(|o| crate::host::transition(o, uav, READ)));
    }
    if let Some(c) = &extras.capture { c.consume(list, slot, extras.pt); }
    lease.outputs = Some(outputs.clone());
    lease.hit = hit;
    lease.capture = extras.capture;
    list.hold(Box::new(lease));
    Ok((outputs, has_hit))
}

fn ordered_planes(planes: [f32; 2]) -> [f32; 2] {
    if planes.iter().any(|&p| p.is_nan() || p <= 0.0) || planes[0] == planes[1] {
        return [0.0, 0.0];
    }
    let near = planes[0].min(planes[1]);
    let far = planes[0].max(planes[1]);
    // Only a positive finite near can accompany the infinite-far sentinel.
    [near, if far.is_infinite() { 0.0 } else { far }]
}

fn pack_constants(
    size: [u32; 2],
    flags: u32,
    planes: [f32; 2],
    hit_size: [u32; 2],
    camera: &[[[f32; 4]; 4]; 2],
) -> [u32; 20] {
    let [near, far] = ordered_planes(planes);
    let near_over_far = if far > 0.0 { near / far } else { 0.0 };
    let mut words = [0; 20];
    words[..8].copy_from_slice(&[
        size[0],
        size[1],
        flags,
        near.to_bits(),
        far.to_bits(),
        hit_size[0],
        hit_size[1],
        near_over_far.to_bits(),
    ]);
    words[8..].copy_from_slice(&camera_constants(camera));
    words
}

/// The rotation of the row-vector world-to-view matrix is orthonormal.
/// Its columns are the camera's right, up and forward vectors in world space.
fn camera_constants([to_view, to_clip]: &[[[f32; 4]; 4]; 2]) -> [u32; 12] {
    [
        to_view[0][0], to_view[1][0], to_view[2][0], to_clip[0][0],
        to_view[0][1], to_view[1][1], to_view[2][1], to_clip[1][1],
        to_view[0][2], to_view[1][2], to_view[2][2], 0.0,
    ].map(f32::to_bits)
}

/// A depth texture's format as a compute shader reads its depth.
fn depth_view_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format {
        DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32_FLOAT => DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_R24G8_TYPELESS | DXGI_FORMAT_D24_UNORM_S8_UINT => DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_R16_UNORM => DXGI_FORMAT_R16_UNORM,
        _ => return None,
    })
}

const SPECULAR_MOTION_ROOT: &str =
    "RootConstants(num32BitConstants=32, b0), DescriptorTable(SRV(t0, numDescriptors=4), UAV(u0))";

const SPECULAR_MOTION_SOURCE: &str = r#"
cbuffer Constants : register(b0) {
    uint2 size;
    float2 projection;
    float2 jitter_ndc;
    float2 vectors_scale;
    float near_plane;
    float near_over_far;
    uint flags;
    float rough_begin;
    float rough_end;
    float3 rotation;
    row_major float4x4 clip_to_prev;
};

Texture2D<float> depth_in : register(t0);
Texture2D<float2> vectors_in : register(t1);
Texture2D<float> hit_in : register(t2);
Texture2D<float4> normals_in : register(t3);
RWTexture2D<float2> motion_out : register(u0);

groupshared uint shiny;
groupshared float4 surface_tile[144];
groupshared float hit_tile[144];

float linear_z(float depth) {
    float rz = (flags & 1u) != 0u ? depth : 1.0 - depth;
    if (!isfinite(rz) || rz <= 0.0 || rz > 1.0) return 0.0;
    float z = near_plane / (rz + (1.0 - rz) * near_over_far);
    return isfinite(z) ? z : 0.0;
}

float3 unit_normal(float3 n) {
    float squared = dot(n, n);
    return isfinite(squared) && squared > 0.0 ? n * rsqrt(squared) : 0.0;
}

float3 world_ray(float3 ray) {
    uint omitted = (flags >> 2u) & 3u;
    float4 q;
    [unroll] for (uint i = 0u; i < 4u; ++i) {
        uint at = min(i - uint(i > omitted), 2u);
        q[i] = i == omitted ? sqrt(saturate(1.0 - dot(rotation, rotation))) : rotation[at];
    }
    if ((flags & 2u) != 0u) ray.z = -ray.z;
    float3 t = 2.0 * cross(q.xyz, ray);
    return ray + q.w * t + cross(q.xyz, t);
}

float mean_hit(uint2 at, float4 centre, float limit, float centre_hit) {
    float finite_sum = 0.0;
    uint finite_count = 0u;
    uint far_count = 0u;
    [unroll] for (uint y = 0u; y < 5u; ++y) {
        [unroll] for (uint x = 0u; x < 5u; ++x) {
            uint i = (at.y + y) * 12u + at.x + x;
            float hit = hit_tile[i];
            float4 sample_surface = surface_tile[i];
            if (hit > 0.0 && abs(sample_surface.w - centre.w) <= limit &&
                    dot(centre.xyz, sample_surface.xyz) >= 0.90) {
                if (hit >= 65504.0) {
                    ++far_count;
                } else {
                    finite_sum += hit;
                    ++finite_count;
                }
            }
        }
    }
    if (far_count > finite_count) return 65504.0;
    return finite_count != 0u ? finite_sum / float(finite_count) : centre_hit;
}

float3 previous_ndc(float2 ndc, float z, bool far_away) {
    float slope = 1.0 / (1.0 - near_over_far);
    float reversed_far = -near_over_far * slope;
    float reversed = far_away ? reversed_far : (near_plane / z) * slope + reversed_far;
    float depth = (flags & 1u) != 0u ? reversed : 1.0 - reversed;
    float w = far_away ? 1.0 : z;
    float4 before = mul(float4(ndc * w, depth * w, w), clip_to_prev);
    if (!all(isfinite(before)) || before.w <= 1e-6) return 0.0;
    float2 prev = before.xy / before.w;
    return all(isfinite(prev)) ? float3(prev, 1.0) : 0.0;
}

[RootSignature(SPECULAR_MOTION_ROOT)]
[numthreads(8, 8, 1)]
void larp_rr_specular_motion(uint3 pixel : SV_DispatchThreadID, uint3 group : SV_GroupID,
                            uint3 local : SV_GroupThreadID, uint lane : SV_GroupIndex) {
    bool inside = all(pixel.xy < size);
    float2 primary = inside ? vectors_in.Load(int3(pixel.xy, 0)) : 0.0;
    if ((flags & 16u) != 0u) {
        if (inside) motion_out[pixel.xy] = primary;
        return;
    }

    if (lane == 0u) shiny = 0u;
    GroupMemoryBarrierWithGroupSync();
    float roughness = inside ? normals_in.Load(int3(pixel.xy, 0)).w : rough_end;
    bool reflective = isfinite(roughness) && roughness < rough_end;
    if (reflective) InterlockedOr(shiny, 1u);
    GroupMemoryBarrierWithGroupSync();

    [branch] if (shiny != 0u) {
        for (uint i = lane; i < 144u; i += 64u) {
            int2 tap = int2(group.xy * 8u) + int2(i % 12u, i / 12u) - 2;
            float4 surface = 0.0;
            float hit = 0.0;
            if (all(tap >= 0) && all(tap < int2(size))) {
                surface.w = linear_z(depth_in.Load(int3(tap, 0)));
                if (surface.w > 0.0) {
                    surface.xyz = unit_normal(normals_in.Load(int3(tap, 0)).xyz);
                    hit = hit_in.Load(int3(tap, 0));
                }
            }
            surface_tile[i] = surface;
            hit_tile[i] = isfinite(hit) && hit > 0.0 ? hit : 0.0;
        }
        GroupMemoryBarrierWithGroupSync();

        if (inside && reflective && all(isfinite(primary))) {
            uint centre_index = (local.y + 2u) * 12u + local.x + 2u;
            float4 centre = surface_tile[centre_index];
            float hit = hit_tile[centre_index];
            if (hit > 0.0 && any(centre.xyz != 0.0)) {
                float2 ndc = ((float2(pixel.xy) + 0.5) / float2(size) * 2.0 - 1.0)
                    * float2(1.0, -1.0) - jitter_ndc;
                float3 ray = float3(ndc / projection, 1.0);
                float ray_length = length(ray);
                float NoV = dot(centre.xyz, -world_ray(ray) / ray_length);
                hit = mean_hit(local.xy, centre, 0.02 * centre.w / max(NoV, 0.15), hit);
                float3 surface = previous_ndc(ndc, centre.w, false);
                float3 image = previous_ndc(ndc, centre.w + hit / ray_length, hit >= 65504.0);
                if (surface.z != 0.0 && image.z != 0.0) {
                    float2 extra = (image.xy - surface.xy) * float2(0.5, -0.5) / vectors_scale;
                    float2 result = primary + (1.0 - smoothstep(rough_begin, rough_end, roughness)) * extra;
                    if (all(isfinite(result)) && all(abs(result) <= 65504.0)) primary = result;
                }
            }
        }
    }
    if (inside) motion_out[pixel.xy] = primary;
}
"#;

fn specular_motion_switch() -> &'static AtomicBool {
    static SWITCH: OnceLock<AtomicBool> = OnceLock::new();
    SWITCH.get_or_init(|| {
        AtomicBool::new(
            std::env::var("LARP_RR_SPECULAR_MOTION").is_ok_and(|value| value.trim() == "1"),
        )
    })
}

pub fn set_specular_motion_enabled(enabled: bool) {
    specular_motion_switch().store(enabled, Ordering::Relaxed);
}

pub fn specular_motion_enabled() -> bool {
    specular_motion_switch().load(Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RefusalReason {
    CameraReset,
    CarriedPose,
    MissingHit,
    SizeMismatch,
    InvalidCamera,
    InputFormat,
    Queue,
    Host,
    PipelinePending,
    PipelineUnavailable,
    OutputAllocation,
    DescriptorAllocation,
}

static MOTION_REFUSALS: [std::sync::atomic::AtomicU64; 12] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 12];

pub(super) fn count_motion_refusal(reason: RefusalReason) {
    MOTION_REFUSALS[reason as usize].fetch_add(1, Ordering::Relaxed);
}

pub(super) fn report_motion_refusals() {
    let [
        camera_reset,
        carried_pose,
        missing_hit,
        size_mismatch,
        invalid_camera,
        input_format,
        queue,
        host,
        pipeline_pending,
        pipeline_unavailable,
        output_allocation,
        descriptor_allocation,
    ] = MOTION_REFUSALS
        .each_ref()
        .map(|count| count.load(Ordering::Relaxed));
    tracing::info!(
        camera_reset,
        carried_pose,
        missing_hit,
        size_mismatch,
        invalid_camera,
        input_format,
        queue,
        host,
        pipeline_pending,
        pipeline_unavailable,
        output_allocation,
        descriptor_allocation,
        "RR specular motion refusals"
    );
}

#[repr(C)]
struct SpecularMotionWords {
    size: [u32; 2],
    projection: [f32; 2],
    jitter_ndc: [f32; 2],
    vectors_scale: [f32; 2],
    near: f32,
    near_over_far: f32,
    flags: u32,
    rough_begin: f32,
    rough_end: f32,
    pad: [u32; 3],
    clip_to_prev: [[f32; 4]; 4],
}

const _: () = assert!(size_of::<SpecularMotionWords>() == 128);

pub(crate) struct SpecularMotion<'a> {
    pub(crate) target: &'a SpecularMotionTarget,
    pub(crate) depth: &'a ID3D12Resource,
    pub(crate) vectors: &'a ID3D12Resource,
    pub(crate) hit: Option<&'a ID3D12Resource>,
    pub(crate) normal_roughness: &'a ID3D12Resource,
    pub(crate) size: [u32; 2],
    pub(crate) jitter: [f32; 2],
    pub(crate) vectors_scale: [f32; 2],
    pub(crate) depth_inverted: bool,
    pub(crate) camera_reset: bool,
    pub(crate) carried_pose: bool,
    pub(crate) view: &'a crate::dlssfg::View,
    pub(crate) clip_to_prev: [[f32; 4]; 4],
}

impl SpecularMotionWords {
    fn frame(request: &SpecularMotion<'_>) -> Result<Self, RefusalReason> {
        let [right, up, forward, _] = request.view.axes();
        let (rotation, handedness, omitted) = motion_rotation(right, up, forward);
        let [width, height] = request.size;
        let view = request.view;
        let projection = [view.to_clip[0][0] as f32, view.to_clip[1][1] as f32];
        let a = view.to_clip[2][2];
        let near_over_far = (if request.depth_inverted {
            a / (a - 1.0)
        } else {
            (a - 1.0) / a
        }) as f32;
        let jitter_ndc = [
            2.0 * request.jitter[0] / width as f32,
            -2.0 * request.jitter[1] / height as f32,
        ];
        if !projection
            .iter()
            .all(|&value| value.is_finite() && value > 0.0)
            || !jitter_ndc.iter().all(|value| value.is_finite())
            || !request
                .vectors_scale
                .iter()
                .all(|&value| value.is_finite() && value != 0.0)
            || !request
                .clip_to_prev
                .iter()
                .flatten()
                .all(|value| value.is_finite())
            || ![right, up, forward]
                .iter()
                .flatten()
                .all(|value| value.is_finite())
            || !view.near.is_finite()
            || view.near <= 0.0
            || !(0.0..1.0).contains(&near_over_far)
        {
            return Err(RefusalReason::InvalidCamera);
        }
        Ok(Self {
            size: request.size,
            projection,
            jitter_ndc,
            vectors_scale: request.vectors_scale,
            near: view.near,
            near_over_far,
            flags: u32::from(request.depth_inverted)
                | (handedness << 1)
                | (omitted << 2)
                | (u32::from(request.clip_to_prev == crate::dlssfg::FG_IDENTITY) << 4),
            rough_begin: 0.45,
            rough_end: 0.65,
            pad: [
                rotation[0].to_bits(),
                rotation[1].to_bits(),
                rotation[2].to_bits(),
            ],
            clip_to_prev: request.clip_to_prev,
        })
    }
}

fn motion_rotation(right: [f32; 3], up: [f32; 3], mut forward: [f32; 3]) -> ([f32; 3], u32, u32) {
    let cross = std::array::from_fn::<_, 3, _>(|i| {
        right[(i + 1) % 3] * up[(i + 2) % 3] - right[(i + 2) % 3] * up[(i + 1) % 3]
    });
    let reflected = cross
        .into_iter()
        .zip(forward)
        .map(|(a, b)| a * b)
        .sum::<f32>()
        < 0.0;
    if reflected {
        forward = forward.map(|value| -value);
    }
    let [x, y, z] = [right[0], up[1], forward[2]];
    let diag = [
        1.0 + x - y - z,
        1.0 + y - x - z,
        1.0 + z - x - y,
        1.0 + x + y + z,
    ];
    let largest = (1..4).fold(0, |best, i| if diag[i] > diag[best] { i } else { best });
    let [xy, xz, yz] = [right[1] + up[0], right[2] + forward[0], up[2] + forward[1]];
    let [wx, wy, wz] = [up[2] - forward[1], forward[0] - right[2], right[1] - up[0]];
    let rest = match largest {
        0 => [xy, xz, wx],
        1 => [xy, yz, wy],
        2 => [xz, yz, wz],
        _ => [wx, wy, wz],
    };
    (
        rest.map(|value| value * (0.5 / diag[largest].sqrt())),
        u32::from(reflected),
        largest as u32,
    )
}

#[derive(Default)]
pub(crate) struct SpecularMotionTarget(std::cell::RefCell<Option<Arc<MotionOutput>>>);

struct MotionOutput {
    texture: ID3D12Resource,
    size: [u32; 2],
    submitted: AtomicBool,
}

impl SpecularMotionTarget {
    pub(crate) fn clear(&mut self) {
        self.0.get_mut().take();
    }

    fn retire_other_size(&self, size: [u32; 2]) {
        let mut slot = self.0.borrow_mut();
        if slot.as_ref().is_some_and(|output| output.size != size) {
            slot.take();
        }
    }

    fn acquire(
        &self,
        device: &ID3D12Device,
        size: [u32; 2],
    ) -> Result<Arc<MotionOutput>, RefusalReason> {
        let mut slot = self.0.borrow_mut();
        if let Some(output) = slot.as_ref().filter(|output| output.size == size) {
            return Ok(output.clone());
        }
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R16G16_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut texture = None;
        unsafe {
            device.cast::<ID3D12Device10>().and_then(|device| {
                device.CreateCommittedResource3(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    None,
                    None::<&ID3D12ProtectedResourceSession>,
                    None,
                    &mut texture,
                )
            })
        }
        .map_err(|_| RefusalReason::OutputAllocation)?;
        let texture = texture.ok_or(RefusalReason::OutputAllocation)?;
        crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &texture);
        crate::residency::set_resource(device, &texture, crate::residency::Priority::Critical);
        let output = Arc::new(MotionOutput {
            texture,
            size,
            submitted: AtomicBool::new(false),
        });
        *slot = Some(output.clone());
        Ok(output)
    }
}

fn motion_pass(device: &ID3D12Device) -> Result<&'static Pass, RefusalReason> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    static STARTED: AtomicBool = AtomicBool::new(false);
    if PASS.get().is_none() && !STARTED.swap(true, Ordering::AcqRel) {
        let device = device.clone();
        if std::thread::Builder::new().name("larp-rr-specular-motion".into()).spawn(move || {
            let source = format!("#define SPECULAR_MOTION_ROOT \"{SPECULAR_MOTION_ROOT}\"\n{SPECULAR_MOTION_SOURCE}");
            let pass = crate::host::compile(&source, s!("larp_rr_specular_motion"), s!("cs_5_1"))
                .map_err(|error| error.to_string())
                .and_then(|code| build_compute(&device, &code));
            if let Err(error) = &pass {
                tracing::warn!(%error, "RR specular motion pipeline creation failed");
            }
            let _ = PASS.set(pass.ok());
        }).is_err() {
            let _ = PASS.set(None);
        }
    }
    PASS.get()
        .ok_or(RefusalReason::PipelinePending)?
        .as_ref()
        .ok_or(RefusalReason::PipelineUnavailable)
}

fn motion_input_formats(
    textures: [&ID3D12Resource; 4],
    size: [u32; 2],
) -> Result<[DXGI_FORMAT; 4], RefusalReason> {
    let descs = textures.map(|texture| unsafe { texture.GetDesc() });
    if size.contains(&0)
        || descs
            .iter()
            .any(|desc| desc.Width != u64::from(size[0]) || desc.Height != size[1])
    {
        return Err(RefusalReason::SizeMismatch);
    }
    if descs.iter().any(|desc| {
        desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || desc.DepthOrArraySize != 1
            || desc.SampleDesc.Count != 1
            || desc
                .Flags
                .contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
    }) {
        return Err(RefusalReason::InputFormat);
    }
    let depth = depth_view_format(descs[0].Format).ok_or(RefusalReason::InputFormat)?;
    let vectors = match descs[1].Format {
        DXGI_FORMAT_R16G16_TYPELESS => DXGI_FORMAT_R16G16_FLOAT,
        DXGI_FORMAT_R16G16_FLOAT
        | DXGI_FORMAT_R16G16_SNORM
        | DXGI_FORMAT_R16G16_UNORM
        | DXGI_FORMAT_R32G32_FLOAT
        | DXGI_FORMAT_R16G16B16A16_FLOAT
        | DXGI_FORMAT_R32G32B32A32_FLOAT => descs[1].Format,
        _ => return Err(RefusalReason::InputFormat),
    };
    if !matches!(
        descs[2].Format,
        DXGI_FORMAT_R16_FLOAT | DXGI_FORMAT_R32_FLOAT
    ) || !matches!(
        descs[3].Format,
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R32G32B32A32_FLOAT
    ) {
        return Err(RefusalReason::InputFormat);
    }
    Ok([depth, vectors, descs[2].Format, descs[3].Format])
}

fn motion_barrier(
    list: &ID3D12GraphicsCommandList7,
    texture: &ID3D12Resource,
    sync: [D3D12_BARRIER_SYNC; 2],
    access: [D3D12_BARRIER_ACCESS; 2],
    layout: [D3D12_BARRIER_LAYOUT; 2],
    flags: D3D12_TEXTURE_BARRIER_FLAGS,
) {
    let barrier = D3D12_TEXTURE_BARRIER {
        SyncBefore: sync[0],
        SyncAfter: sync[1],
        AccessBefore: access[0],
        AccessAfter: access[1],
        LayoutBefore: layout[0],
        LayoutAfter: layout[1],
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
            IndexOrFirstMipLevel: u32::MAX,
            ..Default::default()
        },
        Flags: flags,
    };
    unsafe {
        list.Barrier(&[D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pTextureBarriers: &raw const barrier,
            },
        }]);
    }
}

pub(crate) fn specular_motion(
    list: &crate::host::HostList,
    request: &SpecularMotion<'_>,
) -> Result<ID3D12Resource, RefusalReason> {
    request.target.retire_other_size(request.size);
    if request.camera_reset {
        return Err(RefusalReason::CameraReset);
    }
    if request.carried_pose {
        return Err(RefusalReason::CarriedPose);
    }
    let hit = request.hit.ok_or(RefusalReason::MissingHit)?;
    let textures = [
        request.depth,
        request.vectors,
        hit,
        request.normal_roughness,
    ];
    let formats = motion_input_formats(textures, request.size)?;
    let words = SpecularMotionWords::frame(request)?;
    let cmd = list.list();
    if list.refuse_graphics_on_compute(crate::queues::FALLBACK_RR_PASS) {
        return Err(RefusalReason::Queue);
    }
    let device = &crate::host::host().ok_or(RefusalReason::Host)?.device;
    let pass = motion_pass(device)?;
    let output = request.target.acquire(device, request.size)?;
    let mut lease = private_heap(device, Table::SpecularMotion)
        .map_err(|_| RefusalReason::DescriptorAllocation)?;
    let slot = lease.get();
    let extent = request.size.map(u64::from);
    for (i, (texture, format)) in textures.into_iter().zip(formats).enumerate() {
        slot.bind(device, i, Some(texture), format, extent, 0, false, None);
    }
    slot.bind(
        device,
        4,
        Some(&output.texture),
        DXGI_FORMAT_R16G16_FLOAT,
        extent,
        0,
        true,
        None,
    );

    let first = list.keep_once(&output.texture) && !output.submitted.load(Ordering::Acquire);
    let write = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
    let read = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
    let uav = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    let srv = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
    let compute = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
    let shading = D3D12_BARRIER_SYNC_ALL_SHADING;
    let (before_access, before_layout, flags) = if first {
        let output = output.clone();
        list.after_signal(move |f| {
            if !matches!(f.value, 0 | u64::MAX) {
                output.submitted.store(true, Ordering::Release);
            }
        });
        (
            D3D12_BARRIER_ACCESS_NO_ACCESS,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
        )
    } else {
        (read, srv, D3D12_TEXTURE_BARRIER_FLAG_NONE)
    };
    motion_barrier(
        list.list7(),
        &output.texture,
        [shading, compute],
        [before_access, write],
        [before_layout, uav],
        flags,
    );
    unsafe {
        cmd.SetDescriptorHeaps(&[Some(slot.heap.clone())]);
        cmd.SetComputeRootSignature(&pass.root);
        cmd.SetPipelineState(&pass.pso);
        cmd.SetComputeRoot32BitConstants(0, 32, std::ptr::from_ref(&words).cast(), 0);
        cmd.SetComputeRootDescriptorTable(1, slot.gpu);
        cmd.Dispatch(
            words.size[0].div_ceil(GROUP),
            words.size[1].div_ceil(GROUP),
            1,
        );
    }
    motion_barrier(
        list.list7(),
        &output.texture,
        [compute, shading],
        [write, read],
        [uav, srv],
        D3D12_TEXTURE_BARRIER_FLAG_NONE,
    );
    list.hold(Box::new(lease));
    list.mark_work();
    Ok(output.texture.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MOTION_SIZE: [u32; 2] = [13, 11];

    #[derive(Clone, Copy)]
    struct MotionScene {
        inverted: bool,
        jitter: [f32; 2],
        pixels_per_unit: [f32; 2],
        eye: [f64; 3],
        earlier_yaw: f64,
    }

    impl Default for MotionScene {
        fn default() -> Self {
            Self {
                inverted: true,
                jitter: [0.0; 2],
                pixels_per_unit: [1.0; 2],
                eye: [0.2, 0.0, 0.0],
                earlier_yaw: 0.0,
            }
        }
    }

    impl MotionScene {
        fn view(&self) -> crate::dlssfg::View {
            let mut view = crate::dlssfg::View::projection_only(
                [0.25, 8192.0],
                1.1,
                MOTION_SIZE,
                self.inverted,
            )
            .unwrap();
            for (i, eye) in self.eye.into_iter().enumerate() {
                view.to_world[3][i] = eye;
                view.from_world[3][i] = -eye;
            }
            view
        }

        fn earlier(&self, mut view: crate::dlssfg::View) -> crate::dlssfg::View {
            let (s, c) = self.earlier_yaw.sin_cos();
            view.to_world = [
                [c, 0.0, -s, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [s, 0.0, c, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ];
            view.from_world = std::array::from_fn(|i| std::array::from_fn(|j| view.to_world[j][i]));
            view
        }

        fn ndc(&self, [x, y]: [u32; 2]) -> [f64; 2] {
            [
                2.0 * (f64::from(x) + 0.5 - f64::from(self.jitter[0])) / f64::from(MOTION_SIZE[0])
                    - 1.0,
                1.0 - 2.0 * (f64::from(y) + 0.5 - f64::from(self.jitter[1]))
                    / f64::from(MOTION_SIZE[1]),
            ]
        }

        fn previous(&self, pixel: [u32; 2], z: f64, hit: f64) -> [f64; 2] {
            let view = self.view();
            let earlier = self.earlier(view);
            let [x, y] = self.ndc(pixel);
            let ray = [x / view.to_clip[0][0], y / view.to_clip[1][1], 1.0];
            let ray_length = ray.iter().map(|value| value * value).sum::<f64>().sqrt();
            let world = if hit >= 65504.0 {
                ray
            } else {
                std::array::from_fn(|i| ray[i] * (z + hit / ray_length) + self.eye[i])
            };
            let eye: [f64; 3] =
                std::array::from_fn(|i| (0..3).map(|j| world[j] * earlier.from_world[j][i]).sum());
            [
                eye[0] * earlier.to_clip[0][0] / eye[2],
                eye[1] * earlier.to_clip[1][1] / eye[2],
            ]
        }

        fn pixels(&self, from: [f64; 2], to: [f64; 2]) -> [f64; 2] {
            std::array::from_fn(|i| {
                let slope = if i == 0 { 0.5 } else { -0.5 };
                (to[i] - from[i]) * slope * f64::from(MOTION_SIZE[i])
                    / f64::from(self.pixels_per_unit[i])
            })
        }
    }

    fn dispatch_motion(
        scene: MotionScene,
        primary: impl Fn([u32; 2]) -> [f32; 2],
        z: impl Fn([u32; 2]) -> f64,
        hit: impl Fn([u32; 2]) -> f32,
        normal: impl Fn([u32; 2]) -> [f32; 4],
    ) -> Vec<Vec<[u16; 2]>> {
        use crate::test_images::filled;
        use std::time::{Duration, Instant};

        let host = crate::host::host().unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            match motion_pass(&host.device) {
                Ok(_) => break,
                Err(RefusalReason::PipelinePending) if Instant::now() < deadline => {
                    std::thread::yield_now()
                }
                Err(reason) => panic!("could not compile the specular motion shader: {reason:?}"),
            }
        }
        let view = scene.view();
        let list = host.new_list().unwrap();
        let size = MOTION_SIZE;
        let none = D3D12_RESOURCE_FLAG_NONE;
        let depth = filled(
            host,
            &list,
            DXGI_FORMAT_R32_FLOAT,
            size,
            none,
            READ,
            |x, y| ((view.to_clip[2][2] + view.to_clip[3][2] / z([x, y])) as f32).to_le_bytes(),
        );
        let vectors = filled(
            host,
            &list,
            DXGI_FORMAT_R32G32_FLOAT,
            size,
            none,
            READ,
            |x, y| {
                let v = primary([x, y]).map(f32::to_le_bytes);
                std::array::from_fn::<_, 8, _>(|i| v[i / 4][i % 4])
            },
        );
        let hit = filled(
            host,
            &list,
            DXGI_FORMAT_R32_FLOAT,
            size,
            none,
            READ,
            |x, y| hit([x, y]).to_le_bytes(),
        );
        let normals = filled(
            host,
            &list,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            size,
            none,
            READ,
            |x, y| {
                let n = normal([x, y]).map(f32::to_le_bytes);
                std::array::from_fn::<_, 16, _>(|i| n[i / 4][i % 4])
            },
        );
        let target = SpecularMotionTarget::default();
        let request = SpecularMotion {
            target: &target,
            depth: &depth,
            vectors: &vectors,
            hit: Some(&hit),
            normal_roughness: &normals,
            size,
            jitter: scene.jitter,
            vectors_scale: std::array::from_fn(|i| scene.pixels_per_unit[i] / size[i] as f32),
            depth_inverted: scene.inverted,
            camera_reset: false,
            carried_pose: false,
            view: &view,
            clip_to_prev: crate::dlssfg::single(&view.clip_to_clip_of(&scene.earlier(view))),
        };
        let out = specular_motion(&list, &request).unwrap();
        assert_eq!(specular_motion(&list, &request).unwrap(), out);
        let [copy, restore] = crate::barriers::copy_read(
            &out,
            crate::barriers::WHOLE,
            (crate::barriers::LAYOUT_SHADER_RESOURCE, None),
            false,
        )
        .unwrap();
        crate::barriers::record_textures7(list.list7(), &[copy]);
        let (readback, footprint) =
            crate::capture::read_back(&host.device, list.list(), &out).unwrap();
        crate::barriers::record_textures7(list.list7(), &[restore]);
        drop(target);
        list.close();
        host.execute(&[&list]);

        let pixels = unsafe {
            let mut bytes = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut bytes)).unwrap();
            let rows = (0..size[1])
                .map(|y| {
                    (0..size[0])
                        .map(|x| {
                            let offset = footprint.Offset as usize
                                + (y * footprint.Footprint.RowPitch + 4 * x) as usize;
                            bytes.cast::<[u16; 2]>().byte_add(offset).read_unaligned()
                        })
                        .collect()
                })
                .collect();
            readback.Unmap(0, None);
            rows
        };
        pixels
    }

    #[test]
    fn specular_motion_identity_keeps_primary_bits_after_rg16f_rounding() {
        let primary = |[x, y]: [u32; 2]| [x as f32 + 0.123456, -0.256789 * y as f32];
        let image = dispatch_motion(
            MotionScene {
                eye: [0.0; 3],
                ..Default::default()
            },
            primary,
            |_| 3.0,
            |_| 5.0,
            |_| [0.0, 0.0, -1.0, 0.2],
        );
        for (y, row) in image.iter().enumerate() {
            for (x, pixel) in row.iter().enumerate() {
                assert_eq!(*pixel, primary([x as u32, y as u32]).map(f32_to_f16));
            }
        }
    }

    #[test]
    fn specular_motion_sideways_at_zero_plus_matches_primary() {
        let primary = |_| [1.25, -0.25];
        let image = dispatch_motion(
            MotionScene::default(),
            primary,
            |_| 2.0,
            |[x, _]| [f16_to_f32(1), 0.0, f32::NAN][x as usize % 3],
            |_| [0.0, 0.0, -1.0, 0.1],
        );
        assert!(
            image
                .iter()
                .flatten()
                .all(|p| *p == primary([0; 2]).map(f32_to_f16))
        );
    }

    #[test]
    fn specular_motion_majority_far_keeps_rotation_only() {
        let scene = MotionScene {
            earlier_yaw: 0.15,
            ..Default::default()
        };
        let primary = |pixel| {
            scene
                .pixels(scene.ndc(pixel), scene.previous(pixel, 2.0, 0.0))
                .map(|v| v as f32)
        };
        let pixel = [6, 5];
        let want = scene.pixels(scene.ndc(pixel), scene.previous(pixel, 2.0, 65504.0));
        let image = dispatch_motion(
            scene,
            primary,
            |_| 2.0,
            |[x, y]| if [x, y] == pixel { 0.5 } else { 65504.0 },
            |_| [0.0, 0.0, -1.0, 0.25],
        );
        assert_ne!(want[0], f64::from(primary(pixel)[0]));
        let got = image[5][6].map(f16_to_f32);
        assert!(
            (f64::from(got[0]) - want[0]).abs() < 1.0 / 1024.0,
            "{got:?} vs {want:?}"
        );
        assert_eq!(got[1], 0.0);
    }

    #[test]
    fn specular_motion_finite_hit_agrees_with_double_precision_projection() {
        for inverted in [false, true] {
            let scene = MotionScene {
                inverted,
                jitter: [-0.35, 0.28],
                pixels_per_unit: [-0.75, 1.5],
                eye: [0.6, 1.3, 0.4],
                earlier_yaw: 0.22,
            };
            let primary = [0.25_f32, -1.0];
            let image = dispatch_motion(
                scene,
                |_| primary,
                |_| 2.0,
                |_| 7.0,
                |_| [0.0, 0.0, -1.0, 0.4],
            );
            for [x, y] in [[2, 3], [6, 5], [8, 7], [12, 10]] {
                let pixel = [x, y];
                let expected = scene.pixels(
                    scene.previous(pixel, 2.0, 0.0),
                    scene.previous(pixel, 2.0, 7.0),
                );
                let actual = image[y as usize][x as usize].map(f16_to_f32);
                for i in 0..2 {
                    let want = expected[i] + f64::from(primary[i]);
                    let error_px = (f64::from(actual[i]) - want).abs()
                        * f64::from(scene.pixels_per_unit[i].abs());
                    assert!(
                        want.abs() < 32.0 && error_px < 1.0 / 64.0,
                        "{pixel:?} {i}: {} vs {want}",
                        actual[i]
                    );
                }
            }
        }
    }

    #[test]
    fn specular_motion_roughness_weights_are_full_half_and_zero() {
        let pixel = [6, 5];
        let reference = MotionScene::default();
        let primary = [1.25_f32, -0.25];
        let extra = reference.pixels(
            reference.previous(pixel, 2.0, 0.0),
            reference.previous(pixel, 2.0, 5.0),
        );
        for (roughness, weight) in [(0.45, 1.0), (0.55, 0.5), (0.65, 0.0)] {
            let image = dispatch_motion(
                MotionScene::default(),
                |_| primary,
                |_| 2.0,
                |_| 5.0,
                |_| [0.0, 0.0, -1.0, roughness],
            );
            let expected = std::array::from_fn(|i| {
                f32_to_f16((f64::from(primary[i]) + extra[i] * weight) as f32)
            });
            assert_eq!(image[5][6], expected, "roughness {roughness}");
            if weight == 0.0 {
                assert!(
                    image
                        .iter()
                        .flatten()
                        .all(|p| *p == primary.map(f32_to_f16))
                );
            }
        }
    }

    #[test]
    fn specular_motion_gather_cannot_cross_depth_or_normal_edges() {
        let pixel = [7, 5];
        let reference = MotionScene::default();
        let extra = reference.pixels(
            reference.previous(pixel, 2.0, 0.0),
            reference.previous(pixel, 2.0, 9.0),
        );
        let expected = extra.map(|v| f32_to_f16(v as f32 + 0.0));
        for depth_edge in [false, true] {
            for across_edge in [24.0, 65504.0] {
                let image = dispatch_motion(
                    MotionScene::default(),
                    |_| [0.0; 2],
                    |[x, _]| if depth_edge && x > 7 { 3.0 } else { 2.0 },
                    |[x, _]| {
                        if x > 7 {
                            across_edge
                        } else if x == 7 {
                            3.0
                        } else {
                            12.0
                        }
                    },
                    |[x, _]| {
                        if !depth_edge && x > 7 {
                            [0.0, 1.0, 0.0, 0.1]
                        } else {
                            [0.0, 0.0, -1.0, 0.1]
                        }
                    },
                );
                assert_eq!(image[5][7], expected, "{depth_edge} {across_edge}");
            }
        }
    }

    #[test]
    fn toksvig_strength_parses_booleans_and_clamps_finite_numbers() {
        for (raw, want) in [
            (None, 1.0),
            (Some(""), 1.0),
            (Some("true"), 1.0),
            (Some("ON"), 1.0),
            (Some(" Off "), 0.0),
            (Some("false"), 0.0),
            (Some("0"), 0.0),
            (Some(" 0.45 "), 0.45),
            (Some("-1.5"), 0.0),
            (Some("2"), 1.0),
            (Some("NaN"), 1.0),
            (Some("inf"), 1.0),
            (Some("0\n#define RR_TOKSVIG 2"), 1.0),
        ] {
            assert_eq!(toksvig_strength(raw), want, "{raw:?}");
        }
    }

    #[test]
    fn the_decode_shader_compiles_with_and_without_toksvig() {
        let off = compile_guides(0.0).expect("unfiltered FXC cs_5_1 guide shader");
        let on = compile_guides(1.0).expect("Toksvig FXC cs_5_1 guide shader");
        assert!(!off.is_empty() && !on.is_empty());
        assert_ne!(off, on);
        assert!(!source(0.0).contains("#define RR_TOKSVIG"));
    }

    #[test]
    fn pack_constants_orders_near_and_far_planes_regardless_of_input_order() {
        let to_view = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let to_clip = [
            [1.25, 0.0, 0.0, 0.0],
            [0.0, 2.5, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.15, 0.0],
        ];
        let cam = [to_view, to_clip];
        let forward = pack_constants([1920, 1080], 0b111, [0.15, 5000.0], [960, 540], &cam);
        let reversed = pack_constants([1920, 1080], 0b111, [5000.0, 0.15], [960, 540], &cam);
        assert_eq!(forward, reversed);
        assert_eq!(forward[3], 0.15_f32.to_bits());
        assert_eq!(forward[4], 5000.0_f32.to_bits());
        assert_eq!(f32::from_bits(forward[7]), 0.15_f32 / 5000.0);
        for flags in [0b101, 0b111] {
            for planes in [[0.15, f32::INFINITY], [f32::INFINITY, 0.15]] {
                let words = pack_constants([1920, 1080], flags, planes, [960, 540], &cam);
                assert_eq!(words[2], flags);
                assert_eq!(words[3], 0.15_f32.to_bits());
                assert_eq!([words[4], words[7]], [0, 0]);
            }
        }
        for bad in [
            [f32::NAN, 5000.0],
            [5000.0, f32::NAN],
            [0.0, 5000.0],
            [0.15, 0.0],
            [0.0, 0.0],
            [-0.15, 5000.0],
            [0.15, 0.15],
            [0.0, f32::INFINITY],
            [f32::INFINITY, f32::INFINITY],
            [f32::NEG_INFINITY, 0.15],
        ] {
            let words = pack_constants([1920, 1080], 0b111, bad, [960, 540], &cam);
            assert_eq!(words[3], 0.0_f32.to_bits(), "{bad:?}");
            assert_eq!(words[4], 0.0_f32.to_bits(), "{bad:?}");
            assert_eq!(words[7], 0, "{bad:?}");
        }
    }

    #[test]
    fn toksvig_fallback_retries_unfiltered_on_compile_or_pipeline_failure() {
        let mut seen = Vec::new();
        let got = try_build_with_toksvig_fallback(1.0, |strength| {
            seen.push(strength);
            if strength > 0.0 {
                Err("pipeline creation failed")
            } else {
                Ok("unfiltered")
            }
        });
        assert_eq!(got, Ok(("unfiltered", 0.0)));
        assert_eq!(seen, vec![1.0, 0.0]);

        let mut zero_seen = Vec::new();
        let err = try_build_with_toksvig_fallback(0.0, |strength| -> Result<&str, &str> {
            zero_seen.push(strength);
            Err("unfiltered failed")
        });
        assert_eq!(err, Err("unfiltered failed"));
        assert_eq!(zero_seen, vec![0.0]);

        let mut ok_seen = Vec::new();
        let ok = try_build_with_toksvig_fallback(0.75, |strength| -> Result<&str, &str> {
            ok_seen.push(strength);
            Ok("filtered")
        });
        assert_eq!(ok, Ok(("filtered", 0.75)));
        assert_eq!(ok_seen, vec![0.75]);
    }

    #[test]
    fn decode_camera_constants_use_world_axes_and_clip_scale() {
        let to_view = [
            [0.0, 0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [12.0, 34.0, 56.0, 1.0],
        ];
        let mut to_clip = [[0.0; 4]; 4];
        to_clip[0][0] = 1.25;
        to_clip[1][1] = 2.5;
        assert_eq!(
            camera_constants(&[to_view, to_clip]).map(f32::from_bits),
            [0.0, -1.0, 0.0, 1.25, 0.0, 0.0, 1.0, 2.5, 1.0, 0.0, 0.0, 0.0],
        );
    }

    /// The shader's normal decode, in Rust.
    fn oct24(t: [f32; 4]) -> [f32; 3] {
        let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u32;
        let (b0, b1, b2) = (byte(t[1]), byte(t[2]), byte(t[3]));
        let u = b0 | ((b1 & 15) << 8);
        let v = (b1 >> 4) | (b2 << 4);
        let (mut x, mut y) = (
            u as f32 * (2.0 / 4095.0) - 1.0,
            v as f32 * (2.0 / 4095.0) - 1.0,
        );
        let z = 1.0 - x.abs() - y.abs();
        let f = (-z).clamp(0.0, 1.0);
        x += if x >= 0.0 { -f } else { f };
        y += if y >= 0.0 { -f } else { f };
        let l = (x * x + y * y + z * z).sqrt();
        [x / l, y / l, z / l]
    }

    /// Rust mirror of the shader's active-guide coordinate mapping (`hc`) and depth tap (`dq`).
    fn hit_sample_coord(pixel: [u32; 2], full: [u32; 2], hit: [u32; 2]) -> [u32; 2] {
        let hit_max = [hit[0].saturating_sub(1), hit[1].saturating_sub(1)];
        let map = |p: u32, f: u32, h: u32, m: u32| {
            let uv = (p as f32 + 0.5) / (f as f32);
            ((uv * (h as f32)).floor() as i32).clamp(0, m as i32) as u32
        };
        [
            map(pixel[0], full[0], hit[0], hit_max[0]),
            map(pixel[1], full[1], hit[1], hit_max[1]),
        ]
    }

    fn depth_tap_coord(q: [u32; 2], full: [u32; 2], hit: [u32; 2]) -> [u32; 2] {
        let full_max = [full[0].saturating_sub(1), full[1].saturating_sub(1)];
        let map = |qi: u32, f: u32, h: u32, m: u32| {
            (((2u64 * u64::from(qi) + 1) * u64::from(f) - 1) / (2 * u64::from(h))).min(u64::from(m)) as u32
        };
        [
            map(q[0], full[0], hit[0], full_max[0]),
            map(q[1], full[1], hit[1], full_max[1]),
        ]
    }

    #[test]
    fn hit_guide_uv_mapping_covers_half_res_full_res_and_all_four_quadrants() {
        // Legacy half-res (GI-High): matches `id.xy >> 1` and `q * 2` identically across all 4 quadrants.
        let full = [1920, 1080];
        let half = [960, 540];
        for px in [0, 1, 479, 480, 959, 960, 1440, 1918, 1919] {
            for py in [0, 1, 269, 270, 539, 540, 810, 1078, 1079] {
                let hc = hit_sample_coord([px, py], full, half);
                assert_eq!(hc, [px >> 1, py >> 1], "half-res mismatch at ({px},{py})");
                assert_eq!(depth_tap_coord(hc, full, half), [hc[0] * 2, hc[1] * 2]);
            }
        }
        // Full-res (GI-Ultra): exact 1:1 mapping in all four quadrants (TL, TR, BL, BR).
        for &(full_res, q_points) in &[
            ([1920, 1080], [(100, 100), (1800, 100), (100, 980), (1800, 980), (1919, 1079)]),
            ([2688, 1560], [(10, 10), (2600, 10), (10, 1500), (2600, 1500), (2687, 1559)]),
            ([3840, 2160], [(0, 0), (3839, 0), (0, 2159), (3839, 2159), (2500, 1500)]),
        ] {
            for (px, py) in q_points {
                let hc = hit_sample_coord([px, py], full_res, full_res);
                assert_eq!(hc, [px, py], "full-res quadrant mismatch at ({px},{py})");
                assert_eq!(depth_tap_coord(hc, full_res, full_res), [px, py]);
            }
        }
        // P1-1 odd-resolution round-trip invariant: every guide texel q must map to a full-res
        // depth pixel dq whose forward hit_sample_coord(dq) maps right back to q (0 mismatches).
        for &(fw, fh, hw, hh) in &[
            (1920u32, 1080u32, 960u32, 540u32),
            (1919, 1079, 959, 539),
            (1919, 1079, 960, 540),
            (2689, 1561, 1344, 780),
            (2688, 1560, 2688, 1560),
            (3840, 2160, 3840, 2160),
        ] {
            for qx in 0..hw {
                let dq = depth_tap_coord([qx, 0], [fw, fh], [hw, hh]);
                assert_eq!(hit_sample_coord(dq, [fw, fh], [hw, hh])[0], qx, "roundtrip X failed for {fw}/{hw} at qx={qx}");
            }
            for qy in 0..hh {
                let dq = depth_tap_coord([0, qy], [fw, fh], [hw, hh]);
                assert_eq!(hit_sample_coord(dq, [fw, fh], [hw, hh])[1], qy, "roundtrip Y failed for {fh}/{hh} at qy={qy}");
            }
        }
    }

    /// The shader's specular decode of one channel.
    fn specular(t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        let a = 1.0 - t * t;
        1.0 - a * a
    }

    /// The title's encoding of a unit normal: octahedral, 12 bits an axis
    /// (`2047.5 * o + 2047.5`, truncated), as UNORM green, blue, alpha.
    fn title_oct24(n: [f32; 3]) -> [f32; 4] {
        let l1 = n[0].abs() + n[1].abs() + n[2].abs();
        let (x, y, z) = (n[0] / l1, n[1] / l1, n[2] / l1);
        let sign = |v: f32| if v >= 0.0 { 1.0 } else { -1.0 };
        let (ox, oy) = if z >= 0.0 {
            (x, y)
        } else {
            ((1.0 - y.abs()) * sign(x), (1.0 - x.abs()) * sign(y))
        };
        let bits = (2047.5 * ox + 2047.5) as u32 | ((2047.5 * oy + 2047.5) as u32) << 12;
        let byte = |shift: u32| ((bits >> shift) & 255) as f32 / 255.0;
        [0.0, byte(0), byte(8), byte(16)]
    }

    #[test]
    fn the_title_normals_come_back() {
        let n = 4000;
        let mut worst = 0.0f32;
        for i in 0..n {
            let z = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
            let r = (1.0 - z * z).sqrt();
            let phi = i as f32 * 2.399_963;
            let d = [r * phi.cos(), r * phi.sin(), z];
            let back = oct24(title_oct24(d));
            let dot = (d[0] * back[0] + d[1] * back[1] + d[2] * back[2]).clamp(-1.0, 1.0);
            worst = worst.max(dot.acos());
        }
        // 12 bits an axis, truncated: within a fifth of a degree.
        assert!(worst < 0.003, "worst {worst} rad");
        assert!(oct24(title_oct24([0.0, 0.0, 1.0]))[2] > 0.9999);
        assert!(oct24(title_oct24([0.0, 0.0, -1.0]))[2] < -0.9999);
        // A cleared target decodes to a unit normal (straight down).
        assert!(oct24([0.0; 4])[2] < -0.9999);
    }

    #[test]
    fn specular_albedo_comes_back() {
        for i in 0..=100 {
            let f0 = i as f32 / 100.0;
            let stored = (1.0 - (1.0 - f0).sqrt()).sqrt();
            assert!((specular(stored) - f0).abs() < 1e-5, "{f0}");
        }
    }

    #[test]
    fn the_shader_matches_and_views_decode_srgb_albedo_only() {
        let s = source(0.0);
        assert!(s.contains(&format!("#define LARP_RR_ROOT \"{ROOT}\"")));
        assert!(
            s.contains("2.0 / 4095.0")
                && s.contains("(b.y & 15u) << 8")
                && s.contains("(b.z << 4)")
        );
        assert!(s.contains(&format!("[numthreads({GROUP}, {GROUP}, 1)]")));
        assert_eq!(
            view_format(DXGI_FORMAT_R8G8B8A8_TYPELESS, true),
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        );
        assert_eq!(
            view_format(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, false),
            DXGI_FORMAT_R8G8B8A8_UNORM
        );
        assert_eq!(
            view_format(DXGI_FORMAT_R8G8B8A8_TYPELESS, false),
            DXGI_FORMAT_R8G8B8A8_UNORM
        );
        assert_eq!(
            view_format(DXGI_FORMAT_R8G8B8A8_UNORM, true),
            DXGI_FORMAT_R8G8B8A8_UNORM
        );
    }

    #[test]
    fn hit_filter_env_parser_defaults_to_bilateral3_and_supports_nearest_and_legacy() {
        assert_eq!(parse_hit_filter(None), HitFilter::Bilateral3);
        assert_eq!(parse_hit_filter(Some("")), HitFilter::Bilateral3);
        assert_eq!(parse_hit_filter(Some("bilateral3")), HitFilter::Bilateral3);
        assert_eq!(parse_hit_filter(Some("nearest")), HitFilter::Nearest);
        assert_eq!(parse_hit_filter(Some("LEGACY")), HitFilter::Legacy);
    }

    pub(super) fn f16_to_f32(bits: u16) -> f32 {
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

    fn f32_to_f16(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let frac = bits & 0x7fffff;
        if exp == 0xff {
            return sign | 0x7c00 | if frac != 0 { 1 } else { 0 };
        }
        let new_exp = exp - 112;
        if new_exp >= 31 {
            return sign | 0x7c00;
        }
        if new_exp <= 0 {
            return sign;
        }
        sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
    }

    #[test]
    fn bilateral3_decode_shader_preserves_mid_roughness_excludes_misses_stops_on_normals_and_sends_sky_to_fp16_max() {
        let rz_10m = (0.1_f32 * 1000.0 / 10.0 - 0.1) / (1000.0 - 0.1);
        let got = bilateral_hits([0.1, 1000.0], true, [rz_10m; 2], false);
        assert_eq!(got[0], 65504.0, "a sky texel by depth must write FP16 max, got {got:?}");
        assert!(
            (got[1] - 12.0).abs() < 0.25,
            "rough=0.50 must preserve 12.0 m hit and block 90-deg neighbor & 10000 miss, got {got:?}"
        );
        assert!(
            (got[2] - 200.0).abs() < 2.0,
            "200.0 m hit must not cap at 64.0 m and must block 90-deg neighbor & -10000 miss, got {got:?}"
        );
        assert!(
            (got[3] - 1000.0).abs() < 1.0,
            "surface pixel with -10000.0 sky miss must output max_hit (1000.0 m), never 0.0, got {got:?}"
        );
    }

    #[test]
    fn bilateral3_rejects_depth_edges_with_a_hit_texture_and_finite_or_infinite_far() {
        for inverted in [false, true] {
            for planes in [[1000.0, 0.1], [0.1, f32::INFINITY]] {
                let got = bilateral_hits(planes, inverted, [0.01, 0.0005], true);
                assert!((got[1] - 12.0).abs() < 0.25, "{planes:?} inverted={inverted} {got:?}");
                assert!((got[2] - 200.0).abs() < 0.25, "{planes:?} inverted={inverted} {got:?}");
            }
        }
        // Equal depths blend the same hits with weights 4:2. Invalid planes
        // disable depth rejection and keep that same finite weighted average.
        for (planes, depths) in [([0.1, f32::INFINITY], [0.01; 2]), ([0.0, 0.0], [0.01, 0.0005])] {
            let got = bilateral_hits(planes, true, depths, true);
            assert!((got[1] - (2.0 * 12.0 + 200.0) / 3.0).abs() < 0.25, "{got:?}");
            assert!((got[2] - (2.0 * 200.0 + 12.0) / 3.0).abs() < 0.25, "{got:?}");
        }
    }

    #[test]
    fn native_hit_preserves_misses_and_holes_without_bilateral_fill_on_d3d12() {
        let got = guide_hits([0.1, 1000.0], true, [0.1; 2], true, true);
        assert_eq!(got, [65504.0, 0.0, 12.0, 65504.0]);
    }

    const FILL_SIZE: [u32; 2] = [8, 6];

    struct HitScene {
        hits: Vec<Vec<f32>>,
        marker: f32,
        metres: fn(u32) -> f32,
        normal: fn(u32) -> [f32; 3],
        rough: fn(u32) -> f32,
        wet: Option<fn(u32) -> u8>,
        filter: HitFilter,
    }

    impl HitScene {
        fn half_rate(offset: [u32; 2], cell: impl Fn(u32, u32) -> f32) -> Self {
            let [width, height] = FILL_SIZE;
            let owner = |x: u32, y: u32| [x & 1, y & 1] == offset;
            let hits = (0..height)
                .map(|y| (0..width).map(|x| if owner(x, y) { cell(x / 2, y / 2) } else { 0.0 }).collect())
                .collect();
            HitScene {
                hits,
                marker: 2.0,
                metres: |_| 10.0,
                normal: |_| [0.0, 0.0, 1.0],
                rough: |_| 0.2,
                wet: None,
                filter: HitFilter::Bilateral3,
            }
        }

        fn decoded(&self) -> Vec<Vec<f32>> {
            use crate::test_images::{filled, read, texture};
            const PLANES: [f32; 2] = [0.1, 1000.0];
            let [width, height] = FILL_SIZE;
            let with_marker = [width, height + 1];
            let host = crate::host::host().unwrap();
            let device = &host.device;
            let pass = make_for_device(device, 1.0).expect("rrdecode PSO");
            let list = host.new_list().unwrap();
            let none = D3D12_RESOURCE_FLAG_NONE;
            let bytes = |t: [f32; 4]| t.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
            let rgba = DXGI_FORMAT_R8G8B8A8_UNORM;
            let albedo = filled(host, &list, rgba, with_marker, none, READ, |_, _| [128, 128, 128, 255]);
            let normals = filled(host, &list, rgba, with_marker, none, READ, |x, _| {
                let packed = title_oct24((self.normal)(x));
                bytes([1.0 - (self.rough)(x), packed[1], packed[2], packed[3]])
            });
            let hits = filled(host, &list, DXGI_FORMAT_R32_FLOAT, with_marker, none, READ, |x, y| {
                let value = match y {
                    y if y < height => self.hits[y as usize][x as usize],
                    _ if x == 0 => self.marker,
                    _ => 0.0,
                };
                value.to_le_bytes()
            });
            let depth = filled(host, &list, DXGI_FORMAT_R32_FLOAT, with_marker, none, READ, |x, _| {
                let ratio = PLANES[0] / PLANES[1];
                ((PLANES[0] / (self.metres)(x) - ratio) / (1.0 - ratio)).to_le_bytes()
            });
            let kinds = self.wet.map(|kind| {
                filled(host, &list, DXGI_FORMAT_R8G8_UINT, with_marker, none, READ, |x, _| [0, kind(x) << 4])
            });
            let outputs = [DXGI_FORMAT_R16G16B16A16_FLOAT; 3].into_iter().chain([DXGI_FORMAT_R16_FLOAT]).map(|format| {
                let state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                (texture(format, FILL_SIZE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, state), format)
            }).collect::<Vec<_>>();
            let mut lease = private_heap(device, Table::Decode { wet: false, output: outputs.as_ptr() as usize }).unwrap();
            let slot = lease.get();
            let extent = with_marker.map(u64::from);
            for (i, (input, format)) in [
                (&albedo, rgba), (&normals, rgba), (&albedo, rgba),
                (&hits, DXGI_FORMAT_R32_FLOAT), (&depth, DXGI_FORMAT_R32_FLOAT),
            ].into_iter().enumerate() {
                slot.bind(device, i, Some(input), format, extent, 0, false, None);
            }
            if let Some(kinds) = &kinds {
                slot.bind(device, 6, Some(kinds), DXGI_FORMAT_R8G8_UINT, extent, 0, false, None);
            }
            for (i, (output, format)) in outputs.iter().enumerate() {
                slot.bind(device, 7 + i, Some(output), *format, FILL_SIZE.map(u64::from), 0, true, None);
            }
            let mut camera = [[[0.0; 4]; 4]; 2];
            for i in 0..4 {
                camera[0][i][i] = 1.0;
                camera[1][i][i] = if i < 2 { 200.0 } else { 1.0 };
            }
            let flags = 1 | 2 | 4 | ((self.filter as u32) << 3) | (u32::from(kinds.is_some()) << 5) | 64 | 256;
            let words = pack_constants(FILL_SIZE, flags, PLANES, FILL_SIZE, &camera);
            let l = list.list();
            unsafe {
                l.SetDescriptorHeaps(&[Some(slot.heap.clone())]);
                l.SetComputeRootSignature(&pass.root);
                l.SetPipelineState(&pass.pso);
                l.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
                l.SetComputeRootDescriptorTable(1, slot.gpu);
                l.Dispatch(1, 1, 1);
            }
            let image = read(host, &list, &outputs[3].0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            list.close();
            host.execute(&[&list]);
            unsafe { device.GetDeviceRemovedReason() }.expect("device removed");
            image.texels::<2>().into_iter().map(|row| row.into_iter().map(|t| f16_to_f32(u16::from_le_bytes(t))).collect()).collect()
        }
    }

    #[test]
    fn coat_guide_layers_dry_and_wet_and_rejects_nonfinite_texels_on_d3d12() {
        use crate::test_images::{filled, read, texture};

        fn brdf(f0: f32, rough: f32, nov: f32) -> f32 {
            let v = nov.abs().clamp(0.0, 1.0);
            let a = rough * rough;
            let dot = |x: [f32; 3], y: [f32; 3]| x.into_iter().zip(y).map(|(x, y)| x * y).sum::<f32>();
            let cubic_v = v.powi(3);
            let cubic_a = a.powi(3);
            let y = [1.0, a, cubic_a];
            let bias = (0.99044 - 1.28514 * v + a * (1.29678 - 0.755907 * v))
                / dot(y, [
                    1.0 + 2.92338 * v + 59.4188 * cubic_v,
                    20.3225 - 27.0302 * v + 222.592 * cubic_v,
                    121.563 + 626.13 * v + 316.627 * cubic_v,
                ]);
            let scale = (0.0365463 + 3.32707 * v + a * (9.0632 - 9.04756 * v))
                / dot(y, [
                    1.0 + 3.59685 * v * v - 1.36772 * cubic_v,
                    9.04401 - 16.3174 * v * v + 9.22949 * cubic_v,
                    5.56589 + 19.7886 * v * v - 20.2123 * cubic_v,
                ]);
            f0 * scale.max(0.0) + (bias * (f0 * 50.0).min(1.0)).max(0.0)
        }

        let host = crate::host::host().unwrap();
        let device = &host.device;
        let list = host.new_list().unwrap();
        let pass = build_pass_for_device(device, 0.0).unwrap();
        let size = [4, 1];
        let rgba = DXGI_FORMAT_R32G32B32A32_FLOAT;
        let none = D3D12_RESOURCE_FLAG_NONE;
        let bytes = |v: [f32; 4]| std::array::from_fn::<_, 16, _>(|i| v[i / 4].to_le_bytes()[i % 4]);
        let albedo = filled(host, &list, rgba, size, none, READ, |_, _| bytes([0.5, 0.25, 1.0, 1.0]));
        let [_, a, b, c] = title_oct24([0.0, 0.0, 1.0]);
        let normal_texel = [0.5, a, b, c];
        let normal = filled(host, &list, rgba, size, none, READ, |_, _| bytes(normal_texel));
        let f0 = filled(host, &list, rgba, size, none, READ, |_, _| bytes([0.25; 4]));
        let [_, a, b, c] = title_oct24([0.6, 0.0, 0.8]);
        let coat = filled(host, &list, rgba, size, none, READ, |x, _| {
            bytes([a, b, c, if x == 3 { f32::NAN } else { 0.25 }])
        });
        let stencil_format = DXGI_FORMAT_R8G8_UINT;
        let stencil = filled(host, &list, stencil_format, size, none, READ,
            |x, _| [0, [0, 2, 3, 2][x as usize] << 4]);
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let formats = [rgba, rgba, rgba, DXGI_FORMAT_R32_FLOAT];
        let outputs = formats.map(|f| texture(f, size, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, uav));
        let mut lease = private_heap(device, Table::Decode { wet: false, output: outputs.as_ptr() as usize }).unwrap();
        let slot = lease.get();
        for (i, input, format) in [
            (0, Some(&albedo), rgba), (1, Some(&normal), rgba), (2, Some(&f0), rgba),
            (3, None, DXGI_FORMAT_R32_FLOAT), (4, None, DXGI_FORMAT_R32_FLOAT),
            (5, Some(&coat), rgba), (6, Some(&stencil), stencil_format),
        ] {
            slot.bind(device, i, input, format, size.map(u64::from), 0, false, None);
        }
        for (i, (texture, format)) in outputs.iter().zip(formats).enumerate() {
            slot.bind(device, 7 + i, Some(texture), format, size.map(u64::from), 0, true, None);
        }
        let mut camera = [[[0.0; 4]; 4]; 2];
        camera[0][2][2] = -1.0;
        camera[1][0][0] = 1.0;
        camera[1][1][1] = 1.0;
        let words = pack_constants(size, 32, [0.1, 100.0], size, &camera);
        let cmd = list.list();
        unsafe {
            cmd.SetDescriptorHeaps(&[Some(slot.heap.clone())]);
            cmd.SetComputeRootSignature(&pass.root);
            cmd.SetPipelineState(&pass.pso);
            cmd.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
            cmd.SetComputeRootDescriptorTable(1, slot.gpu);
            cmd.Dispatch(1, 1, 1);
        }
        let images = outputs[..3].iter().map(|t| read(host, &list, t, uav)).collect::<Vec<_>>();
        list.close();
        host.execute(&[&list]);
        let guides = images.iter().map(|image| {
            image.texels::<16>()[0].iter().map(|p| {
                std::array::from_fn::<_, 4, _>(|i| f32::from_le_bytes(p[4*i..4*i+4].try_into().unwrap()))
            }).collect::<Vec<_>>()
        }).collect::<Vec<_>>();

        let base_normal = oct24(normal_texel);
        let top = oct24([0.0, a, b, c]);
        let base = brdf(specular(0.25), 0.5, base_normal[2]);
        for (i, film_f0) in [None, Some(0.04f32), Some(0.02), None].into_iter().enumerate() {
            let (n, rough, want) = match film_f0 {
                Some(f0) => {
                    let coat_f = f0 + (1.0 - f0) * (1.0 - top[2]).powi(5);
                    (top, 0.25, brdf(f0, 0.25, top[2]) + (1.0 - coat_f).powi(2) * base)
                }
                None => (base_normal, 0.5, base),
            };
            assert_eq!(guides[0][i], [0.5, 0.25, 1.0, 1.0]);
            for (got, expected) in guides[1][i].into_iter().zip([n[0], n[1], n[2], rough])
                .chain(guides[2][i].into_iter().zip([want, want, want, 1.0]))
            {
                assert!((got - expected).abs() < 2e-5, "texel {i}: {got} vs {expected}");
            }
        }
    }

    const OWNER_OFFSETS: [[u32; 2]; 4] = [[0, 0], [1, 0], [0, 1], [1, 1]];

    fn every_pixel(value: impl Fn(u32, u32) -> f32) -> Vec<Vec<f32>> {
        (0..FILL_SIZE[1]).map(|y| (0..FILL_SIZE[0]).map(|x| value(x, y)).collect()).collect()
    }

    fn numbered(cx: u32, cy: u32) -> f32 {
        (2 + cx + 4 * cy) as f32
    }

    fn split_at_the_edge(change: impl Fn(&mut HitScene)) {
        for offset in OWNER_OFFSETS {
            let mut scene = HitScene::half_rate(offset, |cx, _| [3.0, 7.0, 9.0, 9.0][cx as usize]);
            change(&mut scene);
            let row = if offset[0] == 0 { [3.0, 3.0, 7.0, 9.0, 9.0, 9.0, 9.0, 9.0] } else { [3.0, 3.0, 3.0, 7.0, 9.0, 9.0, 9.0, 9.0] };
            assert_eq!(scene.decoded(), every_pixel(|x, _| row[x as usize]), "{offset:?}");
        }
    }

    #[test]
    fn half_rate_holes_take_their_own_cell_s_ray_on_a_flat_surface_on_d3d12() {
        for offset in OWNER_OFFSETS {
            let scene = HitScene::half_rate(offset, numbered);
            assert_eq!(scene.decoded(), every_pixel(|x, y| numbered(x / 2, y / 2)), "{offset:?}");
        }
    }

    #[test]
    fn half_rate_fill_never_blends_a_miss_with_a_hit_on_d3d12() {
        let cell = |cx: u32, cy: u32| if (cx + cy) % 2 == 0 { 65504.0 } else { 5.0 };
        for offset in OWNER_OFFSETS {
            assert_eq!(HitScene::half_rate(offset, cell).decoded(), every_pixel(|x, y| cell(x / 2, y / 2)), "{offset:?}");
        }
    }

    #[test]
    fn half_rate_fill_stops_at_a_normal_edge_on_d3d12() {
        split_at_the_edge(|scene| scene.normal = |x| if x < 3 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] });
    }

    #[test]
    fn half_rate_fill_stops_at_a_depth_edge_on_d3d12() {
        split_at_the_edge(|scene| scene.metres = |x| if x < 3 { 10.0 } else { 20.0 });
    }

    #[test]
    fn half_rate_fill_stops_at_a_roughness_edge_on_d3d12() {
        split_at_the_edge(|scene| scene.rough = |x| if x < 3 { 0.2 } else { 0.6 });
    }

    #[test]
    fn half_rate_fill_stops_where_the_wet_class_changes_on_d3d12() {
        split_at_the_edge(|scene| scene.wet = Some(|x| u8::from(x >= 3)));
    }

    #[test]
    fn an_untraced_cell_borrows_the_nearest_ray_or_stays_a_hole_on_d3d12() {
        let cell = |cx, cy| if (cx, cy) == (1, 1) { 0.0 } else { numbered(cx, cy) };
        let expected = every_pixel(|x, y| match (x, y) {
            (2, 2) => 0.0,
            (3, 2) | (3, 3) => 8.0,
            (2, 3) => 11.0,
            _ => numbered(x / 2, y / 2),
        });
        assert_eq!(HitScene::half_rate([0, 0], cell).decoded(), expected);
    }

    #[test]
    fn the_validity_marker_is_never_read_as_a_ray_on_d3d12() {
        assert_eq!(HitScene::half_rate([0, 0], |_, _| 0.0).decoded(), every_pixel(|_, _| 0.0));
    }

    #[test]
    fn full_rate_and_the_other_filters_keep_their_holes_on_d3d12() {
        let scene = |marker, filter| HitScene { marker, filter, ..HitScene::half_rate([1, 0], numbered) };
        for (marker, filter) in [(1.0, HitFilter::Bilateral3), (2.0, HitFilter::Nearest), (2.0, HitFilter::Legacy)] {
            let scene = scene(marker, filter);
            assert_eq!(scene.decoded(), scene.hits, "{marker} {filter:?}");
        }
        for marker in [0.0, 3.0] {
            assert_eq!(scene(marker, HitFilter::Bilateral3).decoded(), every_pixel(|_, _| 0.0), "{marker}");
        }
    }

    fn bilateral_hits(planes: [f32; 2], inverted: bool, depths: [f32; 2], same_normal: bool) -> [f32; 4] {
        guide_hits(planes, inverted, depths, same_normal, false)
    }

    fn guide_hits(planes: [f32; 2], inverted: bool, depths: [f32; 2], same_normal: bool, native: bool) -> [f32; 4] {
        let device = crate::host::test_device();
        let pass = make_for_device(&device, 1.0).expect("rrdecode PSO");

        let w = 4u32;
        let h = 1u32;
        // Baseline layout (4x1, 1:1 hit guide). Depth tests give pixels 1 and 2
        // equal normals so only their depth difference can reject a valid hit.
        //   px 1: rough=0.50 (gloss=0.50), normal=+Z, hit=12.0 m;
        //         left neighbor px 0 is clear/miss (10000.0),
        //         right neighbor px 2 is 90-deg normal (+X) with hit=200.0 m -> BOTH excluded -> expects ~12.0 m!
        //   px 2: rough=0.50, normal=+X, hit=200.0 m;
        //         left neighbor px 1 is 90-deg normal (+Z, excluded),
        //         right neighbor px 3 is -10000.0 miss (excluded)          -> expects ~200.0 m (not 64.0 cap)!
        //   px 3: rough=0.50, normal=+Y (90 deg from px 2), hit=-10000.0   -> sky miss on surface -> expects max_hit (1000.0 m)!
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
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .unwrap();

            let make_tex = |fmt: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let mut tex: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: u64::from(w),
                            Height: h,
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

            let albedo = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let normals = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let specular = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let hit_in = make_tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let depth_in = make_tex(DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

            let out_albedo = make_tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let out_norm = make_tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let out_spec = make_tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let out_hit = make_tex(DXGI_FORMAT_R16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

            let upload = make_buf(D3D12_HEAP_TYPE_UPLOAD, 2560, D3D12_RESOURCE_STATE_GENERIC_READ);
            let readback = make_buf(D3D12_HEAP_TYPE_READBACK, 512, D3D12_RESOURCE_STATE_COPY_DEST);

            let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            let pack_norm = |gloss: f32, n: [f32; 3]| -> [u8; 4] {
                let t = title_oct24(n);
                [to_u8(gloss), to_u8(t[1]), to_u8(t[2]), to_u8(t[3])]
            };
            let mut ptr = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut ptr)).unwrap();
            let buf = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), 2560);
            buf.fill(0);
            // Offset 0: albedo (px 0 clear, px 1..3 non-zero)
            buf[0..16].copy_from_slice(&[
                0, 0, 0, 0,
                128, 128, 128, 255,
                128, 128, 128, 255,
                128, 128, 128, 255,
            ]);
            // Offset 512: normals + gloss (rough = 1 - gloss = 0.50 -> gloss ~ 0.50)
            let n1 = pack_norm(0.50, [0.0, 0.0, 1.0]);
            let n2 = if same_normal { n1 } else { pack_norm(0.50, [1.0, 0.0, 0.0]) };
            let n3 = pack_norm(0.50, [0.0, 1.0, 0.0]);
            buf[512..528].copy_from_slice(&[
                0, 0, 0, 0,
                n1[0], n1[1], n1[2], n1[3],
                n2[0], n2[1], n2[2], n2[3],
                n3[0], n3[1], n3[2], n3[3],
            ]);
            // Offset 1024: specular
            buf[1024..1040].copy_from_slice(&[
                0, 0, 0, 0,
                128, 128, 128, 255,
                128, 128, 128, 255,
                128, 128, 128, 255,
            ]);
            // Offset 1536: hit_in RGBA16F (4 pixels * 8 bytes = 32 bytes): [10000.0, 12.0, 200.0, -10000.0]
            let values = if native { [0.0, 0.0, 12.0, 65504.0] } else { [10000.0, 12.0, 200.0, -10000.0] };
            for (i, &val) in values.iter().enumerate() {
                let hbits = f32_to_f16(val).to_le_bytes();
                buf[1536 + i * 8..1536 + i * 8 + 2].copy_from_slice(&hbits);
            }
            // Offset 2048: depth_in R32F. First texel is sky in either convention.
            for (i, rz) in [0.0, depths[0], depths[1], depths[1]].into_iter().enumerate() {
                let z = if inverted { rz } else { 1.0 - rz };
                buf[2048 + i * 4..2048 + i * 4 + 4].copy_from_slice(&z.to_le_bytes());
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
                                Width: w,
                                Height: h,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            };
            copy_in(&albedo, DXGI_FORMAT_R8G8B8A8_UNORM, 0);
            copy_in(&normals, DXGI_FORMAT_R8G8B8A8_UNORM, 512);
            copy_in(&specular, DXGI_FORMAT_R8G8B8A8_UNORM, 1024);
            copy_in(&hit_in, DXGI_FORMAT_R16G16B16A16_FLOAT, 1536);
            copy_in(&depth_in, DXGI_FORMAT_R32_FLOAT, 2048);
            list.ResourceBarrier(&[
                crate::host::transition(&albedo, D3D12_RESOURCE_STATE_COPY_DEST, READ),
                crate::host::transition(&normals, D3D12_RESOURCE_STATE_COPY_DEST, READ),
                crate::host::transition(&specular, D3D12_RESOURCE_STATE_COPY_DEST, READ),
                crate::host::transition(&hit_in, D3D12_RESOURCE_STATE_COPY_DEST, READ),
                crate::host::transition(&depth_in, D3D12_RESOURCE_STATE_COPY_DEST, READ),
            ]);

            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + i * step };
            let srv = |fmt: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: fmt,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            };
            device.CreateShaderResourceView(Some(&albedo), Some(&srv(DXGI_FORMAT_R8G8B8A8_UNORM)), at(0));
            device.CreateShaderResourceView(Some(&normals), Some(&srv(DXGI_FORMAT_R8G8B8A8_UNORM)), at(1));
            device.CreateShaderResourceView(Some(&specular), Some(&srv(DXGI_FORMAT_R8G8B8A8_UNORM)), at(2));
            device.CreateShaderResourceView(Some(&hit_in), Some(&srv(DXGI_FORMAT_R16G16B16A16_FLOAT)), at(3));
            device.CreateShaderResourceView(Some(&depth_in), Some(&srv(DXGI_FORMAT_R32_FLOAT)), at(4));
            wet_views(&device, at, None);
            for (i, (tex, fmt)) in [
                (&out_albedo, DXGI_FORMAT_R16G16B16A16_FLOAT),
                (&out_norm, DXGI_FORMAT_R16G16B16A16_FLOAT),
                (&out_spec, DXGI_FORMAT_R16G16B16A16_FLOAT),
                (&out_hit, DXGI_FORMAT_R16_FLOAT),
            ]
            .into_iter()
            .enumerate()
            {
                let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: fmt,
                    ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
                    },
                };
                device.CreateUnorderedAccessView(Some(tex), None::<&ID3D12Resource>, Some(&uav), at(7 + i));
            }

            let id_cam = [
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            ];
            let flags = 1 | (u32::from(inverted) << 1) | 4
                | ((HitFilter::Bilateral3 as u32) << 3) | (u32::from(native) << 6);
            let words = pack_constants([w, h], flags, planes, [w, h], &id_cam);

            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&pass.root);
            list.SetPipelineState(&pass.pso);
            list.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
            list.Dispatch(1, 1, 1);

            list.ResourceBarrier(&[crate::host::transition(
                &out_hit,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&readback),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R16_FLOAT,
                            Width: w,
                            Height: h,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&out_hit),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            list.Close().unwrap();

            let cmd: ID3D12CommandList = windows::core::Interface::cast(&list).unwrap();
            queue.ExecuteCommandLists(&[Some(cmd)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }

            let mut rb_ptr = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut rb_ptr)).unwrap();
            let raw = std::slice::from_raw_parts(rb_ptr.cast::<u16>(), 4);
            let got: [f32; 4] = std::array::from_fn(|i| f16_to_f32(raw[i]));
            readback.Unmap(0, None);

            got
        }
    }

    #[test]
    fn sky_miss_hit_distance_maps_to_max_hit_and_a_depth_sky_texel_to_fp16_max_on_d3d12() {
        let device = crate::host::test_device();
        let pass = make_for_device(&device, 1.0).expect("rrdecode PSO");

        // 5x1 layout (depth z=20 m on surface pixels, roughness=0.05 / smoothness=0.95):
        //   px 1: surface normal=+Z, rough=0.05, hit=+10000.0 (sky miss)        -> max_hit (1000.0 >= 500.0)
        //   px 2: surface normal=+X, rough=0.05, hit=-10000.0 (sky miss)        -> max_hit (1000.0 >= 500.0)
        //   px 3: surface normal=+Y, rough=0.05, hit=100.0 m (adj px4 miss)     -> 100.0 m (miss never smears real hit!)
        //   px 4: surface normal=+Y, rough=0.05, hit=-10000.0 (adj px3 hit)     -> max_hit 1000.0 m (center miss never 0.0!)
        // Verified under BOTH Bilateral3 (far=1000.0) and Nearest (far=0.0 infinite reverse-Z -> 1000.0).
        let w = 5u32;
        let h = 1u32;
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
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .unwrap();

            let make_tex = |fmt: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let mut tex: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: u64::from(w),
                            Height: h,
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

            let albedo = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let normals = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let specular = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let hit_in = make_tex(DXGI_FORMAT_R16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let depth_in = make_tex(DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

            let out_albedo = make_tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let out_norm = make_tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let out_spec = make_tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let out_hit = make_tex(DXGI_FORMAT_R16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

            let upload = make_buf(D3D12_HEAP_TYPE_UPLOAD, 4096, D3D12_RESOURCE_STATE_GENERIC_READ);
            let readback = make_buf(D3D12_HEAP_TYPE_READBACK, 2048, D3D12_RESOURCE_STATE_COPY_DEST);

            let encode_norm = |smooth: f32, n: [f32; 3]| -> [u8; 4] {
                let t = title_oct24(n);
                [
                    (smooth.clamp(0.0, 1.0) * 255.0).round() as u8,
                    (t[1] * 255.0).round() as u8,
                    (t[2] * 255.0).round() as u8,
                    (t[3] * 255.0).round() as u8,
                ]
            };
            let n_z = encode_norm(0.95, [0.0, 0.0, 1.0]);
            let n_x = encode_norm(0.95, [1.0, 0.0, 0.0]);
            let n_y = encode_norm(0.95, [0.0, 1.0, 0.0]);

            // Reverse-Z depth for z=20 m with near=0.1, far=1000.0: rz = (0.1*(1000-20))/(20*(1000-0.1))
            let rz_20 = (0.1_f32 * (1000.0 - 20.0)) / (20.0 * (1000.0 - 0.1));
            let depths: [f32; 5] = [0.0, rz_20, rz_20, rz_20, rz_20];
            let hits: [u16; 5] = [
                f32_to_f16(10000.0),
                f32_to_f16(10000.0),
                f32_to_f16(-10000.0),
                f32_to_f16(100.0),
                f32_to_f16(-10000.0),
            ];

            let mut ptr = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut ptr)).unwrap();
            let buf = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), 4096);
            buf.fill(0);
            // Offsets: albedo@0, normals@512, specular@1024, hit@1536, depth@2048
            let albedos: [[u8; 4]; 5] = [[0, 0, 0, 0], [30, 35, 45, 255], [30, 35, 45, 255], [30, 35, 45, 255], [30, 35, 45, 255]];
            let norms: [[u8; 4]; 5] = [[0, 0, 0, 0], n_z, n_x, n_y, n_y];
            let specs: [[u8; 4]; 5] = [[0, 0, 0, 0], [180, 180, 180, 255], [180, 180, 180, 255], [180, 180, 180, 255], [180, 180, 180, 255]];
            for i in 0..5 {
                buf[i * 4..i * 4 + 4].copy_from_slice(&albedos[i]);
                buf[512 + i * 4..512 + i * 4 + 4].copy_from_slice(&norms[i]);
                buf[1024 + i * 4..1024 + i * 4 + 4].copy_from_slice(&specs[i]);
                buf[1536 + i * 2..1536 + i * 2 + 2].copy_from_slice(&hits[i].to_le_bytes());
                buf[2048 + i * 4..2048 + i * 4 + 4].copy_from_slice(&depths[i].to_le_bytes());
            }
            upload.Unmap(0, None);

            let copy_in = |dst: &ID3D12Resource, fmt: DXGI_FORMAT, off: u64| {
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
                            Offset: off,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: fmt,
                                Width: w,
                                Height: h,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            };
            copy_in(&albedo, DXGI_FORMAT_R8G8B8A8_UNORM, 0);
            copy_in(&normals, DXGI_FORMAT_R8G8B8A8_UNORM, 512);
            copy_in(&specular, DXGI_FORMAT_R8G8B8A8_UNORM, 1024);
            copy_in(&hit_in, DXGI_FORMAT_R16_FLOAT, 1536);
            copy_in(&depth_in, DXGI_FORMAT_R32_FLOAT, 2048);

            let to_srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            list.ResourceBarrier(&[
                crate::host::transition(&albedo, D3D12_RESOURCE_STATE_COPY_DEST, to_srv),
                crate::host::transition(&normals, D3D12_RESOURCE_STATE_COPY_DEST, to_srv),
                crate::host::transition(&specular, D3D12_RESOURCE_STATE_COPY_DEST, to_srv),
                crate::host::transition(&hit_in, D3D12_RESOURCE_STATE_COPY_DEST, to_srv),
                crate::host::transition(&depth_in, D3D12_RESOURCE_STATE_COPY_DEST, to_srv),
            ]);

            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let base = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + i * step };
            let srv = |fmt: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: fmt,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            };
            device.CreateShaderResourceView(Some(&albedo), Some(&srv(DXGI_FORMAT_R8G8B8A8_UNORM)), at(0));
            device.CreateShaderResourceView(Some(&normals), Some(&srv(DXGI_FORMAT_R8G8B8A8_UNORM)), at(1));
            device.CreateShaderResourceView(Some(&specular), Some(&srv(DXGI_FORMAT_R8G8B8A8_UNORM)), at(2));
            device.CreateShaderResourceView(Some(&hit_in), Some(&srv(DXGI_FORMAT_R16_FLOAT)), at(3));
            device.CreateShaderResourceView(Some(&depth_in), Some(&srv(DXGI_FORMAT_R32_FLOAT)), at(4));
            wet_views(&device, at, None);
            for (i, (tex, fmt)) in [
                (&out_albedo, DXGI_FORMAT_R16G16B16A16_FLOAT),
                (&out_norm, DXGI_FORMAT_R16G16B16A16_FLOAT),
                (&out_spec, DXGI_FORMAT_R16G16B16A16_FLOAT),
                (&out_hit, DXGI_FORMAT_R16_FLOAT),
            ]
            .into_iter()
            .enumerate()
            {
                let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: fmt,
                    ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
                    },
                };
                device.CreateUnorderedAccessView(Some(tex), None::<&ID3D12Resource>, Some(&uav), at(7 + i));
            }

            let id_cam = [
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            ];
            let copy_hit_to = |offset: u64| {
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: offset,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R16_FLOAT,
                                Width: w,
                                Height: h,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&out_hit),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            };

            // Pass 0: Bilateral3 with far_plane = 1000.0
            let flags_bilat = 1u32 | (1u32 << 1) | (1u32 << 2) | ((HitFilter::Bilateral3 as u32) << 3);
            let words = pack_constants([w, h], flags_bilat, [0.1, 1000.0], [w, h], &id_cam);

            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&pass.root);
            list.SetPipelineState(&pass.pso);
            list.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
            list.Dispatch(1, 1, 1);

            list.ResourceBarrier(&[crate::host::transition(
                &out_hit,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            copy_hit_to(0);

            // Pass 1: Nearest with far_plane = 0.0 (infinite reverse-Z -> fallback 1000.0 m)
            list.ResourceBarrier(&[crate::host::transition(
                &out_hit,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            let flags_near = 1u32 | (1u32 << 1) | (1u32 << 2) | ((HitFilter::Nearest as u32) << 3);
            let words = pack_constants([w, h], flags_near, [0.1, f32::INFINITY], [w, h], &id_cam);
            list.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
            list.Dispatch(1, 1, 1);

            list.ResourceBarrier(&[crate::host::transition(
                &out_hit,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            copy_hit_to(512);
            list.Close().unwrap();

            let cmd: ID3D12CommandList = windows::core::Interface::cast(&list).unwrap();
            queue.ExecuteCommandLists(&[Some(cmd)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }

            let mut rb_ptr = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut rb_ptr)).unwrap();
            let rb = std::slice::from_raw_parts(rb_ptr.cast::<u8>(), 1024);
            let read_row = |base: usize| -> [f32; 5] {
                std::array::from_fn(|i| {
                    let o = base + i * 2;
                    f16_to_f32(u16::from_le_bytes([rb[o], rb[o + 1]]))
                })
            };
            let bilat = read_row(0);
            let near = read_row(512);
            readback.Unmap(0, None);

            // Bilateral3 invariants
            assert_eq!(bilat[0], 65504.0, "a sky texel by depth must write FP16 max, got {bilat:?}");
            assert!(bilat[1] >= 500.0 && (bilat[1] - 1000.0).abs() < 1.0, "surface +10000 miss -> max_hit, got {bilat:?}");
            assert!(bilat[2] >= 500.0 && (bilat[2] - 1000.0).abs() < 1.0, "surface -10000 miss -> max_hit, got {bilat:?}");
            assert!((bilat[3] - 100.0).abs() < 1.0, "real 100m hit adjacent to sky miss must stay 100.0m (no miss smear), got {bilat:?}");
            assert!(bilat[4] >= 500.0 && (bilat[4] - 1000.0).abs() < 1.0, "center sky miss adjacent to 100m hit must output max_hit (1000.0m), got {bilat:?}");

            // Nearest + infinite reverse-Z (far_plane=0.0 -> 1000.0 m) invariants
            assert_eq!(near[0], 65504.0, "a nearest sky texel by depth must write FP16 max, got {near:?}");
            assert!(near[1] >= 500.0 && (near[1] - 1000.0).abs() < 1.0, "nearest +10000 miss -> 1000.0, got {near:?}");
            assert!(near[2] >= 500.0 && (near[2] - 1000.0).abs() < 1.0, "nearest -10000 miss -> 1000.0, got {near:?}");
            assert!((near[3] - 100.0).abs() < 1.0, "nearest valid 100m hit preserved, got {near:?}");
            assert!(near[4] >= 500.0 && (near[4] - 1000.0).abs() < 1.0, "nearest -10000 miss -> 1000.0, got {near:?}");
        }
    }

    #[test]
    fn toksvig_plane_test_rejects_silhouette_edge_and_filters_coplanar_neighbour_with_reversed_planes_on_d3d12() {
        let device = crate::host::test_device();
        let pass = make_for_device(&device, 1.0).expect("rrdecode PSO");

        let w = 3u32;
        let h = 1u32;
        let near = 0.15_f32;
        let far = 5000.0_f32;
        let rz_for = |z: f32| (near * far / z - near) / (far - near);
        let rz_10 = rz_for(10.0);
        let rz_200 = rz_for(200.0);
        let normalize3 = |v: [f32; 3]| {
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            [v[0] / l, v[1] / l, v[2] / l]
        };
        let n_centre = normalize3([0.0, 0.75, -0.661_437_8]);
        let n_neighbour = normalize3([0.0, 0.92, -0.391_918_36]);
        let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        let pack_norm = |smooth: f32, n: [f32; 3]| -> [u8; 4] {
            let t = title_oct24(n);
            [to_u8(smooth), to_u8(t[1]), to_u8(t[2]), to_u8(t[3])]
        };
        let px_centre = pack_norm(0.90, n_centre);
        let px_neighbour = pack_norm(0.90, n_neighbour);
        let decoded_centre = oct24(px_centre.map(|b| f32::from(b) / 255.0));
        let decoded_neighbour = oct24(px_neighbour.map(|b| f32::from(b) / 255.0));
        let decoded_rough = 1.0 - f32::from(px_centre[0]) / 255.0;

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
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .unwrap();

            let make_tex = |fmt: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let mut tex: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: u64::from(w),
                            Height: h,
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

            let albedo = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let normals = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let specular = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let depth_in = make_tex(DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

            let out_albedo = make_tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let out_norm = make_tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let out_spec = make_tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let out_hit = make_tex(DXGI_FORMAT_R16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

            let upload = make_buf(D3D12_HEAP_TYPE_UPLOAD, 3072, D3D12_RESOURCE_STATE_GENERIC_READ);
            let readback = make_buf(D3D12_HEAP_TYPE_READBACK, 1024, D3D12_RESOURCE_STATE_COPY_DEST);

            let mut ptr = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut ptr)).unwrap();
            let buf = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), 3072);
            buf.fill(0);
            let albedos = [[0, 0, 0, 0], [128, 128, 128, 255], [128, 128, 128, 255]];
            let norms = [[0, 0, 0, 0], px_centre, px_neighbour];
            let specs = [[0, 0, 0, 0], [128, 128, 128, 255], [128, 128, 128, 255]];
            let depths_edge = [0.0_f32, rz_10, rz_200];
            let depths_same = [0.0_f32, rz_10, rz_10];
            for i in 0..3 {
                buf[i * 4..i * 4 + 4].copy_from_slice(&albedos[i]);
                buf[512 + i * 4..512 + i * 4 + 4].copy_from_slice(&norms[i]);
                buf[1024 + i * 4..1024 + i * 4 + 4].copy_from_slice(&specs[i]);
                buf[1536 + i * 4..1536 + i * 4 + 4].copy_from_slice(&depths_edge[i].to_le_bytes());
                buf[2048 + i * 4..2048 + i * 4 + 4].copy_from_slice(&depths_same[i].to_le_bytes());
            }
            upload.Unmap(0, None);

            let copy_in = |dst: &ID3D12Resource, fmt: DXGI_FORMAT, off: u64| {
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
                            Offset: off,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: fmt,
                                Width: w,
                                Height: h,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            };
            copy_in(&albedo, DXGI_FORMAT_R8G8B8A8_UNORM, 0);
            copy_in(&normals, DXGI_FORMAT_R8G8B8A8_UNORM, 512);
            copy_in(&specular, DXGI_FORMAT_R8G8B8A8_UNORM, 1024);
            copy_in(&depth_in, DXGI_FORMAT_R32_FLOAT, 1536);

            let to_srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            list.ResourceBarrier(&[
                crate::host::transition(&albedo, D3D12_RESOURCE_STATE_COPY_DEST, to_srv),
                crate::host::transition(&normals, D3D12_RESOURCE_STATE_COPY_DEST, to_srv),
                crate::host::transition(&specular, D3D12_RESOURCE_STATE_COPY_DEST, to_srv),
                crate::host::transition(&depth_in, D3D12_RESOURCE_STATE_COPY_DEST, to_srv),
            ]);

            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let base = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + i * step };
            let srv = |fmt: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: fmt,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            };
            device.CreateShaderResourceView(Some(&albedo), Some(&srv(DXGI_FORMAT_R8G8B8A8_UNORM)), at(0));
            device.CreateShaderResourceView(Some(&normals), Some(&srv(DXGI_FORMAT_R8G8B8A8_UNORM)), at(1));
            device.CreateShaderResourceView(Some(&specular), Some(&srv(DXGI_FORMAT_R8G8B8A8_UNORM)), at(2));
            device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&srv(DXGI_FORMAT_R16G16B16A16_FLOAT)), at(3));
            device.CreateShaderResourceView(Some(&depth_in), Some(&srv(DXGI_FORMAT_R32_FLOAT)), at(4));
            wet_views(&device, at, None);
            for (i, (tex, fmt)) in [
                (&out_albedo, DXGI_FORMAT_R16G16B16A16_FLOAT),
                (&out_norm, DXGI_FORMAT_R16G16B16A16_FLOAT),
                (&out_spec, DXGI_FORMAT_R16G16B16A16_FLOAT),
                (&out_hit, DXGI_FORMAT_R16_FLOAT),
            ]
            .into_iter()
            .enumerate()
            {
                let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: fmt,
                    ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
                    },
                };
                device.CreateUnorderedAccessView(Some(tex), None::<&ID3D12Resource>, Some(&uav), at(7 + i));
            }

            let id_cam = [
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            ];
            let flags = (1u32 << 1) | (1u32 << 2);
            let words = pack_constants([w, h], flags, [far, near], [0, 0], &id_cam);
            let copy_norm_to = |offset: u64| {
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: offset,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                                Width: w,
                                Height: h,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&out_norm),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            };

            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&pass.root);
            list.SetPipelineState(&pass.pso);
            list.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
            list.Dispatch(1, 1, 1);

            list.ResourceBarrier(&[crate::host::transition(
                &out_norm,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            copy_norm_to(0);

            list.ResourceBarrier(&[
                crate::host::transition(&out_norm, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                crate::host::transition(&depth_in, to_srv, D3D12_RESOURCE_STATE_COPY_DEST),
            ]);
            copy_in(&depth_in, DXGI_FORMAT_R32_FLOAT, 2048);
            list.ResourceBarrier(&[crate::host::transition(&depth_in, D3D12_RESOURCE_STATE_COPY_DEST, to_srv)]);
            list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
            list.Dispatch(1, 1, 1);

            list.ResourceBarrier(&[crate::host::transition(
                &out_norm,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            copy_norm_to(512);
            list.Close().unwrap();

            let cmd: ID3D12CommandList = windows::core::Interface::cast(&list).unwrap();
            queue.ExecuteCommandLists(&[Some(cmd)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }

            let mut rb_ptr = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut rb_ptr)).unwrap();
            let rb = std::slice::from_raw_parts(rb_ptr.cast::<u8>(), 1024);
            let read_px1 = |base: usize| -> [f32; 4] {
                std::array::from_fn(|c| {
                    let o = base + 8 + c * 2;
                    f16_to_f32(u16::from_le_bytes([rb[o], rb[o + 1]]))
                })
            };
            let edge = read_px1(0);
            let same = read_px1(512);
            readback.Unmap(0, None);

            for c in 0..3 {
                assert!(
                    (edge[c] - decoded_centre[c]).abs() < 2e-3,
                    "10m centre next to 200m silhouette must stay unchanged on channel {c}: got={edge:?} want={decoded_centre:?}"
                );
            }
            assert!(
                (edge[3] - decoded_rough).abs() < 2e-3,
                "10m centre roughness next to 200m silhouette must stay unchanged: got={} want={decoded_rough}",
                edge[3]
            );
            let dot3 = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            assert!(
                same[1] > decoded_centre[1] + 0.015 && same[1] < decoded_neighbour[1],
                "10m centre next to 10m neighbour must filter toward neighbour: got={same:?} centre={decoded_centre:?} neighbour={decoded_neighbour:?}"
            );
            assert!(
                dot3([same[0], same[1], same[2]], decoded_neighbour) > dot3(decoded_centre, decoded_neighbour) + 0.005,
                "filtered normal must move closer to neighbour: got={same:?} centre={decoded_centre:?} neighbour={decoded_neighbour:?}"
            );
        }
    }

    #[test]
    #[ignore = "needs a D3D12 host device"]
    fn one_output_set_is_kept_per_size_and_a_new_size_replaces_it() {
        crate::cardmem::isolated_gpu_test_env(
            concat!(module_path!(), "::one_output_set_is_kept_per_size_and_a_new_size_replaces_it"),
            None,
            &[],
            || {
                let device = &crate::host::host().expect("D3D12 host").device;
                let sharpen = || crate::hostmem::now().pools[crate::hostmem::Pool::Sharpen as usize][0];
                let first = outputs_of(device, [256, 128]).unwrap();
                let one_set = sharpen();
                assert!(one_set > 0);
                assert!(Arc::ptr_eq(&first, &outputs_of(device, [256, 128]).unwrap()));
                assert_eq!(sharpen(), one_set);
                let other = outputs_of(device, [128, 256]).unwrap();
                assert!(!Arc::ptr_eq(&first, &other));
                assert!(sharpen() > one_set, "a list that still holds the old set keeps it alive");
                drop(first);
                assert_eq!(sharpen(), one_set);
            },
        );
    }
}
