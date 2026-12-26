#define PT_BRDF_NO_TRACE 1
#include "pt_common.hlsli"

struct Surface {
    float3 P;
    float3 Ng;
    float3 Ns;
    float3 baseColor;
    float3 Le;
    float2 uv;
    float  roughness;
    float  metal;
    uint   bin;
};

#include "pt_brdf.hlsli"

cbuffer BrdfTestParams : register(b0, space1) {
    uint  test_mode;      // 0 = white furnace, 1 = roughness ramp, 2 = mirror detector, 3 = RIS
    uint  sample_count;   // MC samples per thread (or RIS M)
    uint  light_count;    // number of lights in t0 space2
    uint  flags_test;     // bit 0: force fake mirror at roughness >= 0.5 (falsification)
    float param_nov;      // NoV
    float param_rough;    // perceptual roughness
    float param_metal;    // 0 = dielectric, 1 = metal
    float param_extra;    // extra scalar (e.g. occluder enable)
    float3 param_n;       // surface normal
    float  param_pad0;
    float3 param_v;       // view direction
    float  param_pad1;
};

ByteAddressBuffer   test_lights : register(t0, space2);
RWByteAddressBuffer test_out    : register(u0, space2);

#define BRDF_TEST_ROOT "CBV(b0, space=1), SRV(t0, space=2, flags=DATA_VOLATILE), UAV(u0, space=2, flags=DATA_VOLATILE)"

[RootSignature(BRDF_TEST_ROOT)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint tid = id.x;

    if (test_mode == 0u) {
        // White Furnace: 16 threads = 4 NoV x 4 roughness, or single parameterized sweep across tid.
        if (tid >= 32u) return;
        const float novs[4] = { 1.0, 0.5, 0.1, 0.02 };
        const float roughs[4] = { 0.05, 0.3, 0.6, 1.0 };
        uint metal_i = tid / 16u;
        uint rem = tid % 16u;
        uint nov_i = rem / 4u;
        uint r_i = rem % 4u;

        float NoV = novs[nov_i];
        float sinV = sqrt(max(1.0 - NoV * NoV, 0.0));
        Surface s = (Surface)0;
        s.Ng = float3(0.0, 0.0, 1.0);
        s.Ns = float3(0.0, 0.0, 1.0);
        s.baseColor = float3(1.0, 1.0, 1.0);
        s.roughness = roughs[r_i];
        s.metal = float(metal_i);
        float3 V = float3(sinV, 0.0, NoV);

        uint rng = SeedPixel(uint2(tid, 17u), 1337u);
        uint N = max(sample_count, 1u);
        float sum = 0.0;
        float sum2 = 0.0;
        uint bad = 0u;
        for (uint i = 0u; i < N; ++i) {
            float2 u = WhiteNoise2(rng);
            float3 L;
            float pdf;
            float val = 0.0;
            if (SampleVNDF(s, V, u, L, pdf)) {
                float NoL = saturate(dot(s.Ns, L));
                float3 f = EvalBSDF(s, V, L);
                float est = PtBrdfLuma(f) * NoL / pdf;
                if (!isfinite(est) || est < 0.0) {
                    bad += 1u;
                } else {
                    val = est;
                }
            }
            sum += val;
            sum2 += val * val;
        }
        float mean = sum / float(N);
        float var = max(sum2 / float(N) - mean * mean, 0.0);
        float se = sqrt(var / float(N));
        test_out.Store4(16u * tid, uint4(asuint(mean), asuint(se), bad, N));
        return;
    }

    if (test_mode == 1u) {
        // Roughness ramp: 7 roughness values x 64 polar angles = 448 threads -> EvalBSDF & PdfBSDF
        if (tid >= 448u) return;
        const float roughs[7] = { 0.02, 0.05, 0.15, 0.3, 0.5, 0.75, 1.0 };
        uint r_i = tid / 64u;
        uint a_i = tid % 64u;
        Surface s = (Surface)0;
        s.Ng = float3(0.0, 0.0, 1.0);
        s.Ns = float3(0.0, 0.0, 1.0);
        s.baseColor = float3(1.0, 1.0, 1.0);
        s.roughness = roughs[r_i];
        s.metal = param_metal;
        // View at 30 degrees from normal; sweep L around specular reflection direction (-30 deg).
        float tv = 0.5235987756; // 30 deg
        float3 V = float3(sin(tv), 0.0, cos(tv));
        float tl = -tv + (float(a_i) - 32.0) * (1.0 / 32.0);
        float3 L = float3(sin(tl), 0.0, cos(tl));
        float3 f = EvalBSDF(s, V, L);
        float pdf = PdfBSDF(s, V, L);
        test_out.Store4(16u * tid, uint4(asuint(PtBrdfLuma(f)), asuint(pdf), asuint(tl), asuint(roughs[r_i])));
        return;
    }

    if (test_mode == 2u) {
        // Mirror detector: 64 threads average samples against a bright green patch at reflect(-V, N),
        // red off-axis decoy, and optional black occluder.
        if (tid >= 64u) return;
        Surface s = (Surface)0;
        s.Ng = normalize(param_n);
        s.Ns = normalize(param_n);
        s.baseColor = float3(1.0, 1.0, 1.0);
        s.roughness = param_rough;
        s.metal = 1.0;
        float3 V = normalize(param_v);
        float3 R_exact = normalize(reflect(-V, s.Ns));
        // Off-axis decoy 40 degrees away from R_exact in tangent plane
        float3 T, B;
        Basis(R_exact, T, B);
        float3 D_decoy = normalize(R_exact * cos(0.7) + T * sin(0.7));
        bool occluder = param_extra > 0.5;
        bool force_fake_mirror = (flags_test & 1u) != 0u;

        uint rng = SeedPixel(uint2(tid, 99u), 4242u);
        uint N = max(sample_count, 1u);
        float3 sum_rgb = float3(0.0, 0.0, 0.0);
        uint hit_patch = 0u;
        uint hit_decoy = 0u;
        for (uint i = 0u; i < N; ++i) {
            float2 u = WhiteNoise2(rng);
            float3 L;
            float pdf;
            bool ok;
            if (force_fake_mirror) {
                L = R_exact;
                pdf = 1.0;
                ok = true;
            } else {
                ok = SampleVNDF(s, V, u, L, pdf);
            }
            if (!ok) continue;
            // Small bright green patch of half-angle 0.04 rad (~2.3 deg) centered at R_exact
            float cos_patch = dot(L, R_exact);
            float cos_decoy = dot(L, D_decoy);
            if (cos_patch >= 0.9992) {
                if (!occluder) {
                    sum_rgb += float3(0.0, 10.0, 0.0);
                    hit_patch += 1u;
                }
            } else if (cos_decoy >= 0.996) {
                sum_rgb += float3(10.0, 0.0, 0.0);
                hit_decoy += 1u;
            }
        }
        float3 avg = sum_rgb / float(N);
        test_out.Store4(16u * tid, uint4(asuint(avg.x), asuint(avg.y), hit_patch, hit_decoy));
        return;
    }

    if (test_mode == 3u) {
        // RIS unbiasedness: 64 threads each run sample_count trials of EstimateLocalRISWithM(M)
        if (tid >= 64u) return;
        Surface hit = (Surface)0;
        hit.P = float3(0.0, 0.0, 0.0);
        hit.Ng = float3(0.0, 0.0, 1.0);
        hit.Ns = float3(0.0, 0.0, 1.0);
        hit.baseColor = float3(0.8, 0.7, 0.6);
        hit.roughness = param_rough;
        hit.metal = param_metal;
        float3 V = float3(0.0, 0.0, 1.0);
        uint M = max(flags_test, 1u);
        uint trials = max(sample_count, 1u);
        uint rng = SeedPixel(uint2(tid, M), 7777u);
        float3 sum = float3(0.0, 0.0, 0.0);
        for (uint t = 0u; t < trials; ++t) {
            bool unused_unk = false;
            sum += EstimateLocalRISWithM(hit, V, test_lights, light_count, M, 0xDAu, rng, unused_unk);
        }
        float3 mean = sum / float(trials);
        test_out.Store4(16u * tid, uint4(asuint(mean.x), asuint(mean.y), asuint(mean.z), trials));
    }
}
