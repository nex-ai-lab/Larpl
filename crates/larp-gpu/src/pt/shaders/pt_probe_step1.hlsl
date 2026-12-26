#define PT_NO_BIN_DIAG
#define PT_NO_STOCK_OUTPUT
#define PT_REUSE_META
#include "pt_gi_shared.hlsli"
#include "pt_reservoir.hlsli"

cbuffer Step1Params : register(b2, space1) {
    float step1_cam_num;
    float step1_cam_bias;
    float step1_clear_depth;
    uint  step1_flags;
    uint  step1_tile_reject_enable;
    uint  step1_half_width;
    uint  step1_half_height;
    uint  step1_pad0;
};

static const uint STEP1_FLAG_HAS_OCT_NORMALS     = 1u;
static const uint STEP1_FLAG_HAS_HALF_RES        = 2u;
static const uint STEP1_FLAG_HAS_TILE_REJECT     = 4u;
static const uint STEP1_FLAG_HAS_DIFFUSE_OUT     = 8u;
static const uint STEP1_FLAG_HAS_TRANSLUCENT_OUT = 16u;
static const uint STEP1_FLAG_USE_CAM_LINEAR_Z    = 128u;
static const uint STEP1_FLAG_HAS_ALBEDO          = 256u;

static const uint STEP1_STAT_DISPATCHES          = 0u;
static const uint STEP1_STAT_SIGNED_DEPTH_PIXELS = 1u;
static const uint STEP1_STAT_BIT2_PIXELS         = 2u;
static const uint STEP1_STAT_BIT2_RAYS           = 3u;
static const uint STEP1_STAT_BIT2_HITS           = 4u;
static const uint STEP1_STAT_BIT2_MISSES         = 5u;
static const uint STEP1_STAT_BIT2_IC_FALLBACK    = 6u;
static const uint STEP1_STAT_TRANSLUCENT_PIXELS  = 7u;
static const uint STEP1_STAT_HALF_RES_PIXELS     = 8u;
static const uint STEP1_STAT_REJECTED_OR_SKY     = 9u;
static const uint STEP1_STAT_ROUGHNESS_BINS      = 10u;
static const uint STEP1_STATS                    = 14u;

Texture2D<uint2>      in_stencil       : register(t0, space2);
Texture2D<uint>       in_tile_reject   : register(t1, space2);
Texture2D<float4>     in_albedo        : register(t2, space2);

RWTexture2D<float>    out_signed_depth : register(u0, space2);
RWTexture2D<uint>     out_meta         : register(u1, space2);
RWTexture2D<float2>   out_oct_normals  : register(u2, space2);
RWTexture2D<uint>     out_spec_hist    : register(u3, space2);
RWTexture2D<float3>   out_spec_spatial : register(u4, space2);
RWTexture2D<uint>     out_translucent  : register(u5, space2);
RWTexture2D<uint>     out_diffuse      : register(u6, space2);
RWTexture2D<uint>     out_half_res     : register(u7, space2);

RWStructuredBuffer<GiReservoir> gi_final : register(u0, space3);
RWStructuredBuffer<uint> filtered_radiance : register(u1, space3);

static const float STEP1_REUSE_ALPHA = 0.25;

struct Step1Reused {
    float3 diffuse;
    float3 specular;
    bool found;
};

Step1Reused Step1Reuse(uint2 px, float3 P, float3 N, float3 Ng, float z, float3 V, float a2, bool has_spec) {
    Step1Reused reused = (Step1Reused)0;
    if (!isfinite(z) || !(z > 0.0)) return reused;
    uint2 half_size = (size + 1u) >> 1u;
    uint phase = frame_index & 3u;
    uint2 offset = uint2((phase ^ (phase >> 1u)) & 1u, phase & 1u);
    int2 first = (int2(px) - int2(offset)) >> 1;
    float plane_limit = max(0.025, 0.015 * z);
    float NoV = max(dot(N, V), 1e-4);
    float total = 0.0;
    [unroll] for (uint k = 0u; k < 4u; ++k) {
        int2 block = first + int2(k & 1u, k >> 1u);
        if (any(block < 0) || any(block >= int2(half_size))) continue;
        uint at = uint(block.y) * half_size.x + uint(block.x);
        GiReservoir s = gi_final[at];
        uint2 tap = min(uint2(block) * 2u + offset, size - 1u);
        float tap_z = asfloat(s.seed);
        if (!(tap_z > 0.0) || !(abs(dot(Position(tap, tap_z) - P, N)) <= plane_limit)) continue;
        float2 apart = abs(float2(px) - float2(tap)) * 0.5;
        float weight = max(1.0 - apart.x, 0.125) * max(1.0 - apart.y, 0.125);
        float3 tap_N = DecodeTitleNormal(in_normal.Load(int3(tap, 0)).yzw);
        weight *= saturate((dot(N, tap_N) - 0.8) * 5.0);
        total += weight;
        reused.diffuse += weight * pt_unpack_rgb9e5(filtered_radiance[at]);
        if (!has_spec || !(s.weight > 0.0) || !(weight > 0.0)) continue;
        float3 L = s.normal_oct == PT_GI_SKY ? s.position : normalize(s.position - (P + pt_eye));
        float NoL = dot(N, L);
        if (!(NoL > 0.0) || !(dot(Ng, L) > 0.0)) continue;
        float3 H = normalize(V + L);
        float lobe = PtGgxD(N, H, saturate(dot(N, H)), a2) * PtSmithG2(NoV, NoL, a2) / (4.0 * NoV);
        float3 specular = (weight * lobe * s.weight) * pt_unpack_rgb9e5(s.radiance);
        if (PtFinite3(specular)) reused.specular += specular;
    }
    reused.found = total > 0.0;
    if (reused.found) {
        reused.diffuse *= PT_GI_RADIANCE_SCALE / total;
        reused.specular *= PT_GI_RADIANCE_SCALE / total;
    }
    return reused;
}

#define PT_PROBE_STEP1_ROOT \
    "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), " \
    SCENE_ROOT \
    "DescriptorTable(SRV(t0, " VIEW_FLAGS ")), " \
    "DescriptorTable(SRV(t1, " VIEW_FLAGS ")), " \
    "DescriptorTable(SRV(t0, space=2, " VIEW_FLAGS ")), " \
    "DescriptorTable(SRV(t1, space=2, " VIEW_FLAGS ")), " \
    "DescriptorTable(SRV(t2, space=2, " VIEW_FLAGS ")), " \
    "DescriptorTable(UAV(u0, space=2, " VIEW_FLAGS ")), " \
    "DescriptorTable(UAV(u1, space=2, " VIEW_FLAGS ")), " \
    "DescriptorTable(UAV(u2, space=2, " VIEW_FLAGS ")), " \
    "DescriptorTable(UAV(u3, space=2, " VIEW_FLAGS ")), " \
    "DescriptorTable(UAV(u4, space=2, " VIEW_FLAGS ")), " \
    "DescriptorTable(UAV(u5, space=2, " VIEW_FLAGS ")), " \
    "DescriptorTable(UAV(u6, space=2, " VIEW_FLAGS ")), " \
    "DescriptorTable(UAV(u7, space=2, " VIEW_FLAGS ")), " \
    "UAV(u2, space=1, flags=DATA_VOLATILE), " \
    "UAV(u3, space=1, flags=DATA_VOLATILE), " \
    "UAV(u4, space=1, flags=DATA_VOLATILE), " \
    "CBV(b1, space=1), " \
    "SRV(t2, space=1, flags=DATA_VOLATILE), " \
    "SRV(t3, space=1, flags=DATA_VOLATILE), " \
    "SRV(t4, space=1, flags=DATA_VOLATILE), " \
    "SRV(t5, space=1, flags=DATA_VOLATILE), " \
    "UAV(u5, space=1, flags=DATA_VOLATILE), " \
    "CBV(b2, space=1), " \
    "UAV(u0, space=3, flags=DATA_VOLATILE), " \
    "UAV(u1, space=3, flags=DATA_VOLATILE), " \
    "StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP, addressW=TEXTURE_ADDRESS_CLAMP), " \
    "StaticSampler(s1, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_WRAP, addressV=TEXTURE_ADDRESS_WRAP, addressW=TEXTURE_ADDRESS_WRAP)"

uint Step1PackRgb9e5(float3 c) {
    c = clamp(select(isfinite(c), c, 0.0), 0.0, 65408.0);
    float peak = max(asfloat(0x37800000u), max(c.r, max(c.g, c.b)));
    uint b = (asuint(peak) + 0x07804000u) & 0x7f800000u;
    precise float3 biased = c + asfloat(b);
    uint3 m = asuint(biased) & 511u;
    return m.x | (m.y << 9u) | (m.z << 18u) | ((b << 4u) + 0x10000000u);
}

float2 Step1EncodeOctUnorm(float3 n) {
    float inv_l1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-12);
    float2 oct = n.xy * inv_l1;
    float neg_z = saturate(-n.z * inv_l1);
    oct += select(oct >= 0.0, neg_z, -neg_z);
    return saturate(oct * 0.5 + 0.5);
}

uint Step1PackHalfRes16(float3 c) {
    uint p0 = (uint)(63.0 * saturate(c.x));
    uint p1 = (uint)(31.0 * saturate(c.y));
    uint p2 = (uint)(31.0 * saturate(c.z));
    return p0 | (p1 << 6u) | (p2 << 11u);
}

uint Step1RoughnessBin(float roughness) {
    return dot(uint3(roughness >= float3(0.2, 0.35, 0.5)), 1u);
}

void Step1Flush(uint c[STEP1_STATS]) {
    [unroll] for (uint i = 1u; i < STEP1_STATS; ++i) {
        uint sum = WaveActiveSum(c[i]);
        if (WaveIsFirstLane() && sum != 0u) {
            stats.InterlockedAdd(4u * i, sum);
        }
    }
}

[RootSignature(PT_PROBE_STEP1_ROOT)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x == 0u && id.y == 0u) {
        stats.InterlockedAdd(4u * STEP1_STAT_DISPATCHES, 1u);
        stats.InterlockedAdd(4u * STAT_TICK, 1u);
    }

    uint c[STEP1_STATS] = (uint[STEP1_STATS])0;
    uint2 px = id.xy;
    bool in_bounds = all(px < size);

    if (in_bounds) {
        float depth = in_depth.Load(int3(px, 0));
        bool do_clear = !isfinite(depth) || (depth == 0.0);
        if (!do_clear && (step1_flags & STEP1_FLAG_HAS_TILE_REJECT) != 0u && step1_tile_reject_enable != 0u) {
            do_clear = (in_tile_reject.Load(int3(px >> 4u, 0)) != 0u);
        }

        if (do_clear) {
            out_signed_depth[px] = step1_clear_depth;
            if ((step1_flags & STEP1_FLAG_HAS_OCT_NORMALS) != 0u) {
                out_oct_normals[px] = float2(0.0, 0.0);
            }
            if ((step1_flags & STEP1_FLAG_HAS_DIFFUSE_OUT) != 0u) {
                out_diffuse[px] = 0u;
            }
            if ((step1_flags & STEP1_FLAG_HAS_TRANSLUCENT_OUT) != 0u) {
                out_translucent[px] = 0u;
            }
            if ((step1_flags & STEP1_FLAG_HAS_HALF_RES) != 0u && (((px.x | px.y) & 1u) == 0u)) {
                uint2 half_px = px >> 1u;
                if (half_px.x < step1_half_width && half_px.y < step1_half_height) {
                    out_half_res[half_px] = 0u;
                    c[STEP1_STAT_HALF_RES_PIXELS] = 1u;
                }
            }
            c[STEP1_STAT_SIGNED_DEPTH_PIXELS] = 1u;
            c[STEP1_STAT_REJECTED_OR_SKY] = 1u;
        } else {
            float raw_z = ((step1_flags & STEP1_FLAG_USE_CAM_LINEAR_Z) != 0u)
                ? (step1_cam_num / ((step1_cam_bias + 1.0) - depth))
                : LinearZ(depth);
            float linear_z = clamp(isfinite(raw_z) ? abs(raw_z) : step1_clear_depth, 0.0, 65504.0);

            uint gi_flags = in_stencil.Load(int3(px, 0)).y;
            bool has_spec = ((gi_flags >> 2u) & 1u) != 0u;
            bool has_trans = (gi_flags & 8u) != 0u;

            out_signed_depth[px] = has_spec ? -linear_z : linear_z;
            c[STEP1_STAT_SIGNED_DEPTH_PIXELS] = 1u;

            float4 norm_texel = in_normal.Load(int3(px, 0));
            float3 Ns = DecodeTitleNormal(norm_texel.yzw);
            float roughness = saturate(1.0 - norm_texel.x);

            if ((step1_flags & STEP1_FLAG_HAS_OCT_NORMALS) != 0u) {
                out_oct_normals[px] = Step1EncodeOctUnorm(Ns);
            }

            uint rough_bits3 = min(7u, (uint)(roughness * 7.0 + 0.5));
            uint rough2_packed = min(3u, (uint)(0.428571463 * (float)rough_bits3));
            uint surface_class = has_trans ? 3u : (has_spec ? 1u : 0u);
            out_meta[px] = ((surface_class & 3u) << 6u) | ((rough2_packed & 3u) << 4u) | 1u;

            bool exp_valid = false;
            float exp_scale = ReadExposureWord(EXPOSURE_STOCK_FROM_SHADED, exp_valid);
            PtIcHandle ic = (PtIcHandle)0;
            bool ic_usable = false;
            float shaded_from_cache = 0.0;
            if ((pt_scene_flags & PT_SCENE_FLAG_IC_BOUND) != 0u) {
                ic = ResolveBindlessIc();
                bool ic_exp_valid = false;
                shaded_from_cache = ic.valid ? ReadExposureWord(EXPOSURE_SHADED_FROM_CACHE, ic_exp_valid) : 0.0;
                ic_usable = ic.valid && ic_exp_valid;
            }

            float3 P = Position(int2(px), linear_z);
            float3 Ng = GeometricNormal(int2(px), linear_z, P, Ns);
            float3 surf_ic = 0.0;
            float3 V = -normalize(ViewRay(int2(px)));
            float alpha = max(STEP1_REUSE_ALPHA, roughness * roughness);
            float reuse_z = LinearZ(depth);
            Step1Reused reused = (Step1Reused)0;
            if (exp_valid) reused = Step1Reuse(px, Position(px, reuse_z), Ns, Ng, reuse_z, V, alpha * alpha, has_spec);

            if ((step1_flags & STEP1_FLAG_HAS_DIFFUSE_OUT) != 0u) {
                float3 diff_out = 0.0;
                if (exp_valid && reused.found) {
                    surf_ic = reused.diffuse;
                    diff_out = clamp(surf_ic * exp_scale, 0.0, 65408.0);
                } else [branch] if (exp_valid && ic_usable) {
                    float3 ic_irrad;
                    float3 lookup = P + Ng * max(0.05, 0.0018 * linear_z);
                    if (PtSampleBindlessIc(ic, lookup, Ns, ic_irrad)) {
                        surf_ic = max(shaded_from_cache * ic_irrad * PT_INV_PI, 0.0);
                        diff_out = clamp(surf_ic * exp_scale, 0.0, 65408.0);
                    }
                }
                out_diffuse[px] = Step1PackRgb9e5(diff_out);
            }

            if ((step1_flags & STEP1_FLAG_HAS_TRANSLUCENT_OUT) != 0u) {
                float3 trans_out = 0.0;
                [branch] if (has_trans) {
                    c[STEP1_STAT_TRANSLUCENT_PIXELS] = 1u;
                    if (exp_valid && ic_usable) {
                        float3 ic_back;
                        float3 back_lookup = P - Ns * max(0.05, 0.0018 * linear_z);
                        if (PtSampleBindlessIc(ic, back_lookup, -Ns, ic_back)) {
                            trans_out = clamp(max(shaded_from_cache * ic_back * PT_INV_PI, 0.0) * exp_scale, 0.0, 65408.0);
                        } else if (any(surf_ic > 0.0)) {
                            trans_out = clamp(surf_ic * exp_scale, 0.0, 65408.0);
                        }
                    }
                }
                out_translucent[px] = has_trans ? Step1PackRgb9e5(trans_out) : 0u;
            }

            [branch] if (has_spec) {
                c[STEP1_STAT_BIT2_PIXELS] = 1u;
                c[STEP1_STAT_ROUGHNESS_BINS + Step1RoughnessBin(roughness)] = 1u;
                float3 spec_final = exp_valid
                    ? clamp((reused.found ? reused.specular : surf_ic) * exp_scale, 0.0, 65408.0)
                    : 0.0;
                out_spec_hist[px] = Step1PackRgb9e5(spec_final);
                out_spec_spatial[px] = spec_final;
            }

            if ((step1_flags & STEP1_FLAG_HAS_HALF_RES) != 0u && (((px.x | px.y) & 1u) == 0u)) {
                uint2 half_px = px >> 1u;
                if (half_px.x < step1_half_width && half_px.y < step1_half_height) {
                    float3 aux = 0.0;
                    if ((step1_flags & STEP1_FLAG_HAS_ALBEDO) != 0u) {
                        aux = saturate(in_albedo.Load(int3(px, 0)).rgb);
                    } else if (any(surf_ic > 0.0)) {
                        aux = saturate(surf_ic / (1.0 + surf_ic));
                    }
                    out_half_res[half_px] = Step1PackHalfRes16(aux);
                    c[STEP1_STAT_HALF_RES_PIXELS] = 1u;
                }
            }
        }
    }

    Step1Flush(c);
}
