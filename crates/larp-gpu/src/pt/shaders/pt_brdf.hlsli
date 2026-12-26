#ifndef PT_BRDF_HLSLI
#define PT_BRDF_HLSLI

static const float PT_PI     = 3.14159265359;
static const float PT_INV_PI = 0.31830988618;

// 96-byte uncapped PC light record (6 x 16 bytes, no 2048 or 8-per-cell console cap).
static const uint PT_PC_LIGHT_BYTES = 96u;
static const uint PT_PC_LIGHT_TYPE_SPOT = 2u;

struct PtPcLight {
    float3 pos;
    float  radius;
    float3 dir;
    float  cosOuter;
    float3 basis;
    float  invWidth;
    float3 linearRgb;
    float  intensity;
    float4 clipPlane;
    uint   type;
    uint   flags;
    uint   stableId;
    uint   cookieSlot;
};

PtPcLight PtLoadPcLight(ByteAddressBuffer buf, uint idx) {
    uint off = idx * PT_PC_LIGHT_BYTES;
    float4 g0 = asfloat(buf.Load4(off + 0u));
    float4 g1 = asfloat(buf.Load4(off + 16u));
    float4 g2 = asfloat(buf.Load4(off + 32u));
    float4 g3 = asfloat(buf.Load4(off + 48u));
    float4 g4 = asfloat(buf.Load4(off + 64u));
    uint4  g5 = buf.Load4(off + 80u);
    PtPcLight l;
    l.pos        = g0.xyz;
    l.radius     = g0.w;
    l.dir        = g1.xyz;
    l.cosOuter   = g1.w;
    l.basis      = g2.xyz;
    l.invWidth   = g2.w;
    l.linearRgb  = g3.xyz;
    l.intensity  = g3.w;
    l.clipPlane  = g4;
    l.type       = g5.x;
    l.flags      = g5.y;
    l.stableId   = g5.z;
    l.cookieSlot = g5.w;
    return l;
}

// Verified Phase 19 light attenuation: edge * cone * plane * intensity / softened_dist2.
float3 PtEvalPcLightRadiance(PtPcLight light, float3 P, out float3 L, out float dist) {
    float3 d = light.pos - P;
    float r2 = dot(d, d);
    dist = sqrt(max(r2, 1e-12));
    L = d / dist;
    if (!(light.radius > 1e-6) || r2 >= light.radius * light.radius || !(light.intensity > 0.0)) {
        return float3(0.0, 0.0, 0.0);
    }
    float u = r2 / (light.radius * light.radius);
    float edge_base = saturate(1.0 - u * u);
    float edge = edge_base * edge_base;
    float cone = 1.0;
    if (light.type == PT_PC_LIGHT_TYPE_SPOT) {
        float c = saturate((saturate(dot(light.dir, -L)) - light.cosOuter) * light.invWidth);
        float c2 = c * c;
        cone = c * (c2 * c2 * (3.0 - 2.0 * c2) + c - c2);
    }
    float plane = 1.0;
    if (any(light.clipPlane.xyz != 0.0)) {
        float p = saturate(dot(light.clipPlane.xyz, -d) + light.clipPlane.w);
        plane = p * p;
    }
    float rank = edge * cone * plane * light.intensity;
    float denom = r2 + 0.01;
    return light.linearRgb * (rank / denom);
}

float PtBrdfLuma(float3 c) {
    return dot(max(c, 0.0), float3(0.2126, 0.7152, 0.0722));
}

float PtAlpha(Surface s) {
    float r = saturate(s.roughness);
    return max(1e-3, r * r);
}

float3 PtF0(Surface s) {
    return lerp(float3(0.04, 0.04, 0.04), saturate(s.baseColor), saturate(s.metal));
}

float3 PtDiffuseAlbedo(Surface s) {
    return saturate(s.baseColor) * (1.0 - saturate(s.metal));
}

float3 PtSchlickF(float VoH, float3 F0) {
    float x = saturate(1.0 - VoH);
    float x2 = x * x;
    return F0 + (1.0 - F0) * (x2 * x2 * x);
}

// Cancellation-free FP32 GGX NDF via Lagrange identity: sin^2(theta_h) = |N x H|^2.
float PtGgxD(float3 Ns, float3 H, float NoH, float a2) {
    float3 NxH = cross(Ns, H);
    float sin2H = dot(NxH, NxH);
    float d = NoH * NoH * a2 + sin2H;
    return a2 / max(PT_PI * d * d, 1e-20);
}

float PtSmithLambda(float NoX, float a2) {
    float NoX2 = max(NoX * NoX, 1e-12);
    return 0.5 * (sqrt(1.0 + a2 * max(1.0 - NoX2, 0.0) / NoX2) - 1.0);
}

float PtSmithG1(float NoX, float a2) {
    return 1.0 / (1.0 + PtSmithLambda(NoX, a2));
}

float PtSmithG2(float NoV, float NoL, float a2) {
    return 1.0 / (1.0 + PtSmithLambda(NoV, a2) + PtSmithLambda(NoL, a2));
}

float PtSpecLobeWeight(Surface s, float NoV) {
    float3 F0 = PtF0(s);
    float3 kd = PtDiffuseAlbedo(s);
    float f_spec = PtBrdfLuma(PtSchlickF(NoV, F0));
    float f_diff = PtBrdfLuma(kd) * (1.0 - f_spec);
    float total = f_spec + f_diff;
    if (!(total > 1e-6)) return 1.0;
    if (PtBrdfLuma(kd) <= 1e-6) return 1.0;
    return clamp(f_spec / total, 0.05, 0.99);
}

// Evaluates physically-based GGX + energy-aware diffuse BSDF (zero below geometric horizon).
float3 EvalBSDF(Surface s, float3 V, float3 L) {
    if (dot(V, s.Ng) <= 0.0 || dot(L, s.Ng) <= 0.0) {
        return float3(0.0, 0.0, 0.0);
    }
    float NoV = dot(s.Ns, V);
    float NoL = dot(s.Ns, L);
    if (NoV <= 0.0 || NoL <= 0.0) {
        return float3(0.0, 0.0, 0.0);
    }
    float3 H_raw = V + L;
    float H_len2 = dot(H_raw, H_raw);
    if (!(H_len2 > 1e-12)) {
        return float3(0.0, 0.0, 0.0);
    }
    float3 H = H_raw * rsqrt(H_len2);
    float NoH = saturate(dot(s.Ns, H));
    float VoH = saturate(dot(V, H));

    float alpha = PtAlpha(s);
    float a2 = alpha * alpha;
    float3 F0 = PtF0(s);
    float D = PtGgxD(s.Ns, H, NoH, a2);
    float G2 = PtSmithG2(NoV, NoL, a2);
    float3 F = PtSchlickF(VoH, F0);

    float3 f_spec = (D * G2 / max(4.0 * NoV * NoL, 1e-12)) * F;
    // Energy-conserving, Helmholtz-reciprocal dielectric diffuse transmission coupling.
    float3 T_v = 1.0 - PtSchlickF(NoV, F0);
    float3 T_l = 1.0 - PtSchlickF(NoL, F0);
    float3 f_diff = PtDiffuseAlbedo(s) * T_v * T_l * PT_INV_PI;
    return max(f_diff + f_spec, 0.0);
}

// Full mixture PDF matching SampleVNDF (zero below geometric horizon, never renormalized).
float PdfBSDF(Surface s, float3 V, float3 L) {
    if (dot(V, s.Ng) <= 0.0 || dot(L, s.Ng) <= 0.0) {
        return 0.0;
    }
    float NoV = dot(s.Ns, V);
    float NoL = dot(s.Ns, L);
    if (NoV <= 0.0 || NoL <= 0.0) {
        return 0.0;
    }
    float3 H_raw = V + L;
    float H_len2 = dot(H_raw, H_raw);
    if (!(H_len2 > 1e-12)) {
        return 0.0;
    }
    float3 H = H_raw * rsqrt(H_len2);
    float NoH = saturate(dot(s.Ns, H));

    float alpha = PtAlpha(s);
    float a2 = alpha * alpha;
    float D = PtGgxD(s.Ns, H, NoH, a2);
    float G1V = PtSmithG1(NoV, a2);
    // pH = D(H) * G1(V) * VoH / NoV ; pL = pH / (4 * VoH) = D(H) * G1(V) / (4 * NoV)
    float p_spec = D * G1V / max(4.0 * NoV, 1e-12);
    float p_diff = NoL * PT_INV_PI;
    float w_spec = PtSpecLobeWeight(s, NoV);
    return w_spec * p_spec + (1.0 - w_spec) * p_diff;
}

// Heitz 2018 exact GGX VNDF microfacet normal sampling in local tangent space (Z = Ns).
float3 PtSampleGgxVndfLocal(float3 Ve, float alpha, float2 u) {
    float3 Vh = normalize(float3(alpha * Ve.x, alpha * Ve.y, Ve.z));
    float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
    float3 T1 = lensq > 1e-12 ? float3(-Vh.y, Vh.x, 0.0) * rsqrt(lensq) : float3(1.0, 0.0, 0.0);
    float3 T2 = cross(Vh, T1);
    float r = sqrt(saturate(u.x));
    float phi = TWO_PI * u.y;
    float t1 = r * cos(phi);
    float t2 = r * sin(phi);
    float s_blend = 0.5 * (1.0 + Vh.z);
    t2 = (1.0 - s_blend) * sqrt(max(1.0 - t1 * t1, 0.0)) + s_blend * t2;
    float3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
    return normalize(float3(alpha * Nh.x, alpha * Nh.y, max(0.0, Nh.z)));
}

// Samples the full GGX VNDF + cosine-diffuse mixture BSDF.
// Returns false if sampled direction falls below geometric/shading horizon (NO PDF renormalization).
bool SampleVNDF(Surface s, float3 V, float2 u, out float3 L, out float pdf) {
    L = float3(0.0, 0.0, 0.0);
    pdf = 0.0;
    if (dot(V, s.Ng) <= 0.0) {
        return false;
    }
    float NoV = dot(s.Ns, V);
    if (NoV <= 0.0) {
        return false;
    }

    float3 T, B;
    Basis(s.Ns, T, B);
    float w_spec = PtSpecLobeWeight(s, NoV);

    if (u.x < w_spec) {
        float u1 = saturate(u.x / max(w_spec, 1e-6));
        float3 Ve = float3(dot(V, T), dot(V, B), NoV);
        // Uses continuous alpha = max(1e-3, r*r) so PdfBSDF(s, V, L) always matches EvalBSDF(s, V, L)
        // with zero delta-PDF / finite-lobe blowup at r -> 0.
        float3 H_local = PtSampleGgxVndfLocal(Ve, PtAlpha(s), float2(u1, u.y));
        float3 H = normalize(T * H_local.x + B * H_local.y + s.Ns * H_local.z);
        L = normalize(reflect(-V, H));
    } else {
        float u1 = saturate((u.x - w_spec) / max(1.0 - w_spec, 1e-6));
        L = CosineHemisphere(s.Ns, T, B, float2(u1, u.y));
    }

    if (dot(L, s.Ng) <= 0.0 || dot(L, s.Ns) <= 0.0) {
        return false;
    }
    pdf = PdfBSDF(s, V, L);
    return pdf > 0.0 && isfinite(pdf);
}

// M-candidate RIS over the uncapped PC light stream with full-support uniform proposal q = 1/N.
// Zero-weight candidates are strictly counted in M.
float3 EstimateLocalRISWithM(
    Surface hit,
    float3 V,
    ByteAddressBuffer lights_buf,
    uint light_count,
    uint M,
    uint vis_mask,
    inout uint rng,
    out bool had_unknown
) {
    had_unknown = false;
    if (light_count == 0u || M == 0u) {
        return float3(0.0, 0.0, 0.0);
    }
    float inv_q = float(light_count); // 1 / q where q = 1 / light_count
    float sum_w = 0.0;
    float chosen_p_hat = 0.0;
    float3 chosen_F = float3(0.0, 0.0, 0.0);
    float3 chosen_L = float3(0.0, 0.0, 1.0);
    float chosen_dist = 0.0;

    for (uint i = 0u; i < M; ++i) {
        uint idx = NextUint(rng) % light_count;
        PtPcLight light = PtLoadPcLight(lights_buf, idx);
        float3 L;
        float dist;
        float3 rad = PtEvalPcLightRadiance(light, hit.P, L, dist);
        float NoL = dot(hit.Ns, L);
        float3 F = float3(0.0, 0.0, 0.0);
        if (NoL > 0.0 && dot(hit.Ng, L) > 0.0 && any(rad > 0.0)) {
            F = EvalBSDF(hit, V, L) * rad * NoL;
        }
        float p_hat = PtBrdfLuma(F);
        float w = p_hat * inv_q;
        if (w > 0.0 && isfinite(w)) {
            sum_w += w;
            float u_sel = ToUnit(NextUint(rng));
            if (u_sel * sum_w < w) {
                chosen_p_hat = p_hat;
                chosen_F = F;
                chosen_L = L;
                chosen_dist = dist;
            }
        }
    }

    if (!(sum_w > 0.0) || !(chosen_p_hat > 0.0) || !isfinite(sum_w)) {
        return float3(0.0, 0.0, 0.0);
    }

    float vis = 1.0;
#ifndef PT_BRDF_NO_TRACE
    float t_max = max(chosen_dist - 0.05, RAY_START);
    if (t_max > RAY_START) {
        float3 vis_origin = hit.P + hit.Ng * max(0.015, 0.0018 * length(hit.P));
        uint vst = TraceVisibility(vis_origin, chosen_L, t_max, vis_mask, vis);
        if (vst == PT_STATUS_UNKNOWN) {
            had_unknown = true;
            return float3(0.0, 0.0, 0.0);
        }
    }
#endif
    return (sum_w / float(M)) * chosen_F * (vis / chosen_p_hat);
}

#ifndef PT_BRDF_NO_TRACE
float3 EstimateLocalRIS(Surface hit, float3 V, inout uint rng, out bool had_unknown) {
    return EstimateLocalRISWithM(hit, V, pt_pc_lights, pt_pc_light_count, 8u, 0xDAu, rng, had_unknown);
}
#endif

#endif // PT_BRDF_HLSLI
