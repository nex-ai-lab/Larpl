#include "pt_gi_shared.hlsli"

bool IncomingDiffuse(
    uint2 pixel,
    float3 P,
    float3 Ng,
    float3 Ns,
    inout uint counts[STAT_WORDS],
    inout uint reasons[PT_UNKNOWN_REASONS],
    inout uint oob_subcases[PT_OOB_SUBCASES],
    out float3 value
) {
    value = float3(0.0, 0.0, 0.0);
    bool full_est = (pt_scene_flags & PT_SCENE_FLAG_FULL_ESTIMATOR) != 0u;
    float z = length(P);
    float3 origin = BiasedOrigin(P, Ng, z);
    float3 T, B;
    Basis(Ns, T, B);

    uint state = SeedPixel(pixel, frame_index ^ 0x9E3779B9u);
    uint seed_x = NextUint(state);
    uint2 seeds = uint2(seed_x, NextUint(state));
    uint samples = clamp(spp, 1u, 8u);

    bool sun_refused = false;
    float3 live_sun = ResolveBounceLiveSun(sun_refused);
    if (sun_refused) {
        counts[STAT_REAL_SUN_REFUSED] += 1u;
    }
    bool has_sun = any(live_sun > 0.0) && dot(to_sun, to_sun) > 0.5;
    bool has_lights = (pt_scene_flags & PT_SCENE_FLAG_LIGHTS_BOUND) != 0u && pt_pc_light_count > 0u;

    PtIcHandle ic = (PtIcHandle)0;
    bool ic_usable = false;
    float shaded_from_cache = 0.0;
    if (full_est && (pt_scene_flags & PT_SCENE_FLAG_IC_BOUND) != 0u) {
        ic = ResolveBindlessIc();
        bool ic_exp_valid = false;
        shaded_from_cache = ic.valid ? ReadExposureWord(EXPOSURE_SHADED_FROM_CACHE, ic_exp_valid) : 0.0;
        ic_usable = ic.valid && ic_exp_valid;
    }
    float fb_albedo = saturate(bounce_albedo > 0.0 ? bounce_albedo : 0.5);
    float3 sky_fallback = (full_est && (pt_scene_flags & PT_SCENE_FLAG_SKY_FALLBACK) != 0u && PtFinite3(float3(pt_sky_r, pt_sky_g, pt_sky_b)))
        ? max(float3(pt_sky_r, pt_sky_g, pt_sky_b), 0.0)
        : float3(0.0, 0.0, 0.0);

    float3 sum_rad = float3(0.0, 0.0, 0.0);
    uint valid_samples = 0u;

    for (uint i = 0u; i < samples; ++i) {
        float3 dir = CosineHemisphere(Ns, T, B, OwenSobol2(i, seeds));
        counts[STAT_REAL_TOTAL] += 1u;
        if (dot(dir, Ng) <= 0.0) {
            counts[STAT_REAL_BELOW_HORIZON] += 1u;
            continue;
        }
        Surface hit;
        uint status = TraceSurface(origin, dir, RAY_START, NEAR_RAY, DIFFUSE_MASK, hit);
        if (status == PT_STATUS_MISS) {
            counts[STAT_REAL_MISS] += 1u;
            if (full_est) {
                float3 L_sky = sky_fallback;
                [branch] if (ic_usable) {
                    float3 ic_irrad;
                    if (PtSampleBindlessIc(ic, origin, dir, ic_irrad)) {
                        L_sky = max(shaded_from_cache * ic_irrad * PT_INV_PI, 0.0);
                    }
                }
                sum_rad += L_sky;
            }
            continue;
        }
        if (status != PT_STATUS_HIT) {
            if (full_est && status == PT_STATUS_INVALID) {
                counts[STAT_REAL_INVALID] += 1u;
                RecordReason(pt_unknown_reason, reasons, oob_subcases);
            } else {
                CountUnknown(pt_unknown_reason, counts, reasons, oob_subcases);
            }
            [branch] if (full_est && ic_usable) {
                float3 ic_irrad;
                float3 lookup = hit.P + hit.Ng * max(0.05, 0.0018 * length(hit.P));
                if (PtSampleBindlessIc(ic, lookup, hit.Ng, ic_irrad)) {
                    counts[STAT_REAL_IC_FALLBACK] += 1u;
                    sum_rad += max(shaded_from_cache * ic_irrad * (fb_albedo * PT_INV_PI), 0.0);
                }
            }
            continue;
        }

        float3 V_hit = -dir;
        float3 L_out = max(hit.Le, 0.0);
        bool drop_legacy = false;

        if (has_sun) {
            float NoL_sun = dot(hit.Ns, to_sun);
            if (NoL_sun > 0.0 && dot(hit.Ng, to_sun) > 0.0) {
                float vis = 0.0;
                float3 sun_orig = hit.P + hit.Ng * max(0.015, 0.0018 * length(hit.P));
                uint vst = TraceVisibility(sun_orig, to_sun, NEAR_RAY, SUN_MASK, vis);
                if (vst == PT_STATUS_UNKNOWN) {
                    if (full_est) {
                        counts[STAT_REAL_VIS_UNKNOWN] += 1u;
                    } else {
                        CountUnknown(PT_UNKNOWN_LIGHT_RAY, counts, reasons, oob_subcases);
                        drop_legacy = true;
                    }
                } else if (vis > 0.0) {
                    counts[STAT_REAL_SUN_LIT] += 1u;
                    L_out += EvalBSDF(hit, V_hit, to_sun) * live_sun * (NoL_sun * vis);
                }
            }
        }

        if (!drop_legacy && has_lights) {
            bool ris_unknown = false;
            float3 local_rad = EstimateLocalRIS(hit, V_hit, state, ris_unknown);
            if (ris_unknown) {
                if (full_est) {
                    counts[STAT_REAL_VIS_UNKNOWN] += 1u;
                } else {
                    CountUnknown(PT_UNKNOWN_LIGHT_RAY, counts, reasons, oob_subcases);
                    drop_legacy = true;
                }
            } else if (any(local_rad > 0.0)) {
                counts[STAT_REAL_RIS_LIT] += 1u;
                L_out += local_rad;
            }
        }

        if (drop_legacy) {
            continue;
        }
        counts[STAT_REAL_HIT] += 1u;

        [branch] if (full_est && ic_usable) {
            float3 ic_irrad;
            float3 lookup = hit.P + hit.Ng * max(0.05, 0.0018 * length(hit.P));
            if (PtSampleBindlessIc(ic, lookup, hit.Ns, ic_irrad)) {
                L_out += PtDiffuseAlbedo(hit) * PT_INV_PI * (shaded_from_cache * ic_irrad);
            }
        }

        if (all(isfinite(L_out))) {
            sum_rad += max(L_out, 0.0);
            valid_samples += 1u;
        }
    }

    if (full_est) {
        value = sum_rad / float(samples);
        return all(isfinite(value));
    }
    if (valid_samples == 0u) {
        return false;
    }
    value = sum_rad / float(valid_samples);
    return all(isfinite(value));
}

[RootSignature(PT_SCENE_BINDLESS_ROOT)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint2 px = id.xy;
    if (any(px >= size)) return;

    float4 stock = in_stock.Load(int3(px, 0));
    float depth = DepthAt(px);
    gi_out[px] = stock;
    if (IsSky(depth) || LeftOfDivider(px)) return;

    if (gi_override == OVERRIDE_ZERO) {
        gi_out[px] = float4(0.0, 0.0, 0.0, stock.a);
        return;
    }
    if (gi_override != 0u) return;

    uint counts[STAT_WORDS] = (uint[STAT_WORDS])0;
    uint reasons[PT_UNKNOWN_REASONS] = (uint[PT_UNKNOWN_REASONS])0;
    uint oob_subcases[PT_OOB_SUBCASES] = (uint[PT_OOB_SUBCASES])0;
    bool exp_valid;
    float exp_scale = ReadExposureWord(EXPOSURE_STOCK_FROM_SHADED, exp_valid);
    if (exp_valid) {
        counts[STAT_REAL_EXPOSURE] = 1u;
        float z = LinearZ(depth);
        float3 P = Position(px, z);
        float3 Ns = DecodeTitleNormal(in_normal.Load(int3(px, 0)).yzw);
        float3 Ng = GeometricNormal(px, z, P, Ns);
        float3 incoming;
        if (IncomingDiffuse(px, P, Ng, Ns, counts, reasons, oob_subcases, incoming)) {
            counts[STAT_REAL_REPLACED] = 1u;
            float3 out_rgb = clamp(incoming * exp_scale, 0.0, 65504.0);
            gi_out[px] = float4(out_rgb, stock.a);
        } else {
            counts[STAT_REAL_FALLBACK] = 1u;
        }
    } else {
        counts[STAT_REAL_NO_EXPOSURE] = 1u;
        counts[STAT_REAL_FALLBACK] = 1u;
    }

    FlushCounts(counts, reasons);
    FlushOobSubcases(oob_subcases);
}
