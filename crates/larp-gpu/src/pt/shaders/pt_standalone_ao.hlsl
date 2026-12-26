#define STANDALONE_OCCLUSION
#include "pt_common.hlsli"

#define OCCLUDER_RAY (RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_NON_OPAQUE)

static const float CONTACT_NEAR = 0.05;

static const uint STAT_HIT = 0u;
static const uint STAT_MISS = 1u;
static const uint STAT_TOTAL = 2u;

float NearestOccluder(float3 origin, float3 dir) {
    RayQuery<OCCLUDER_RAY> query;
    query.TraceRayInline(near_scene, RAY_FLAG_CULL_BACK_FACING_TRIANGLES, contact_mask, MakeRay(origin, dir, RAY_START, gi_radius));
    while (query.Proceed()) {}
    return query.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? query.CommittedRayT() : gi_radius;
}

float Occlusion(float t, float cosine) {
    return (1.0 - smoothstep(CONTACT_NEAR, gi_radius, t)) * smoothstep(0.0, horizon_width, cosine);
}

#ifndef HALF_RES_TRACE

Texture2D<float4>   in_stock : register(t2);
RWTexture2D<float4> gi_out   : register(u0);

[RootSignature(PT_ROOT)]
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
    float z = LinearZ(depth);
    float3 P = Position(px, z);
    float strength = gi_strength * (1.0 - smoothstep(live_fade_begin, live_fade_end, length(P)));
    if (!(strength > 0.0)) return;
    float3 Ns = DecodeTitleNormal(in_normal.Load(int3(px, 0)).yzw);
    float3 Ng = GeometricNormal(px, z, P, Ns);
    float3 origin = BiasedOrigin(P, Ng, z);
    float3 t, bt;
    Basis(Ns, t, bt);
    uint state = SeedPixel(px, frame_index ^ 0x9E3779B9u);
    uint seed_x = NextUint(state);
    uint2 seeds = uint2(seed_x, NextUint(state));
    uint samples = clamp(spp, 1u, 8u);
    uint hits = 0u;
    float occluded = 0.0;
    for (uint i = 0u; i < samples; ++i) {
        float3 dir = CosineHemisphere(Ns, t, bt, OwenSobol2(i, seeds));
        float cosine = dot(dir, Ng);
        if (!(cosine > 0.0)) continue;
        float nearest = NearestOccluder(origin, dir);
        if (nearest < gi_radius) ++hits;
        occluded += Occlusion(nearest, cosine);
    }
    gi_out[px] = float4(stock.rgb * (1.0 - strength * occluded / float(samples)), stock.a);
    if (Counts(px)) {
        uint counts[STAT_WORDS] = (uint[STAT_WORDS])0;
        counts[STAT_HIT] = hits;
        counts[STAT_MISS] = samples - hits;
        counts[STAT_TOTAL] = samples;
        AddCounts(counts);
    }
}

#else

ByteAddressBuffer   ao_ext     : register(t2, space1);
Texture2D<float2>   in_history : register(t2);
RWTexture2D<float2> half_out   : register(u0);

static const uint AO_SR_HISTORY = 2048u;
static const uint STAT_SKIPPED = 3u;

#define PT_AO_TRACE_ROOT \
    "CBV(b0), SRV(t0, space=1, flags=DATA_VOLATILE), SRV(t2, space=1, flags=DATA_VOLATILE), UAV(u1, flags=DATA_VOLATILE), " \
    "DescriptorTable(SRV(t0, " VIEW_FLAGS ")), " \
    "DescriptorTable(SRV(t1, " VIEW_FLAGS ")), " \
    "DescriptorTable(SRV(t2, " VIEW_FLAGS ")), " \
    "DescriptorTable(UAV(u0, " VIEW_FLAGS "))"

uint2 PrevBlockOffset(uint frame) {
    uint slot = (frame - 1u) & 3u;
    if (slot == 0u) return uint2(0u, 0u);
    if (slot == 1u) return uint2(1u, 1u);
    if (slot == 2u) return uint2(1u, 0u);
    return uint2(0u, 1u);
}

void RecordTraceStats(bool traced, bool hit, bool skipped) {
    uint w_traced = WaveActiveCountBits(traced);
    uint w_hit = WaveActiveCountBits(hit);
    uint w_miss = w_traced - w_hit;
    uint w_skipped = WaveActiveCountBits(skipped);
    if (WaveIsFirstLane()) {
        if (w_hit != 0u) stats.InterlockedAdd(4u * STAT_HIT, w_hit);
        if (w_miss != 0u) stats.InterlockedAdd(4u * STAT_MISS, w_miss);
        if (w_traced != 0u) stats.InterlockedAdd(4u * STAT_TOTAL, w_traced);
        if (w_skipped != 0u) stats.InterlockedAdd(4u * STAT_SKIPPED, w_skipped);
        stats.InterlockedMax(4u * STAT_TICK, frame_index);
    }
}

[RootSignature(PT_AO_TRACE_ROOT)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint2 trace_size = ao_ext.Load2(8u);
    uint2 b = id.xy;
    if (any(b >= trace_size)) return;
    uint2 block_offset = ao_ext.Load2(16u);
    uint2 px = min(b * 2u + block_offset, size - 1u);
    float depth = DepthAt(int2(px));
    bool traced = false;
    bool hit = false;
    float out_occ = 0.0;
    float out_z = 0.0;
    if (!IsSky(depth) && !LeftOfDivider(px) && gi_override == 0u) {
        float z = LinearZ(depth);
        if (isfinite(z) && z > 0.0) {
            out_z = min(z, 65504.0);
            float3 P = Position(int2(px), z);
            float ao_begin = asfloat(ao_ext.Load(0u));
            float ao_end = asfloat(ao_ext.Load(4u));
            float fade = (isfinite(ao_begin) && isfinite(ao_end) && ao_begin >= 0.0 && ao_begin < ao_end)
                ? (1.0 - smoothstep(ao_begin, ao_end, length(P)))
                : 0.0;
            if (fade > 0.0) {
                float3 Ns = DecodeTitleNormal(in_normal.Load(int3(px, 0)).yzw);
                float3 Ng = GeometricNormal(int2(px), z, P, Ns);
                float3 origin = BiasedOrigin(P, Ng, z);
                float3 t, bt;
                Basis(Ns, t, bt);
                uint state = SeedPixel(px, 0x9E3779B9u);
                uint sx = NextUint(state);
                uint2 seeds = uint2(sx, NextUint(state));
                float3 dir = CosineHemisphere(Ns, t, bt, OwenSobol2(frame_index >> 2u, seeds));
                float cosine = dot(dir, Ng);
                if (cosine > 0.0) {
                    traced = true;
                    float nearest = NearestOccluder(origin, dir);
                    hit = nearest < gi_radius;
                    float occ = hit ? Occlusion(nearest, cosine) * fade : 0.0;
                    uint hist_frames = (flags >> 12u) & 15u;
                    if (Has(AO_SR_HISTORY) && hist_frames > 0u) {
                        float2 prev = in_history.Load(int3(b, 0));
                        uint2 prev_off = PrevBlockOffset(frame_index);
                        uint2 prev_px = min(b * 2u + prev_off, size - 1u);
                        float prev_px_d = DepthAt(int2(prev_px));
                        float prev_px_z = !IsSky(prev_px_d) ? LinearZ(prev_px_d) : 0.0;
                        float3 prev_n = DecodeTitleNormal(in_normal.Load(int3(prev_px, 0)).yzw);
                        float z_tol = max(0.025, 0.015 * z);
                        bool z_ok = prev.y > 0.0 && isfinite(prev.y) && isfinite(prev.x)
                            && abs(prev.y - z) <= z_tol
                            && abs(prev_px_z - z) <= z_tol;
                        bool n_ok = dot(Ns, prev_n) >= 0.8;
                        if (z_ok && n_ok) {
                            float alpha = 1.0 / float(min(hist_frames + 1u, 8u));
                            occ = lerp(prev.x, occ, alpha);
                        }
                    }
                    out_occ = occ;
                }
            }
        }
    }
    half_out[b] = float2(out_occ, out_z);
    RecordTraceStats(traced, hit, !traced);
}

#endif
