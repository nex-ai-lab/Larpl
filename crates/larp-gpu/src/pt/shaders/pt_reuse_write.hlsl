#include "pt_reuse_live.hlsli"

#if PT_LIVE_MODE & 1
RWStructuredBuffer<GiReservoir> gi_final : register(u1, space2);
#else
RWStructuredBuffer<uint> path_radiance : register(u0, space2);
#endif

bool Incoming(uint2 px, float depth, out float3 incoming) {
    incoming = 0.0;
#if PT_LIVE_MODE & 1
    float z = LinearZ(depth);
    if (!isfinite(z) || !(z > 0.0)) return false;
    float3 P = Position(px, z);
    float3 N = DecodeTitleNormal(in_normal.Load(int3(px, 0)).yzw);
    uint2 offset = PtBlockOffset();
    int2 center = int2(px >> 1u);
    float plane_limit = max(0.025, 0.015 * z);
    float weight_sum = 0.0;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int2 block = center + int2(dx, dy);
            if (any(block < 0) || any(block >= int2(PtHalfSize()))) continue;
            uint2 tap = PtBlockPixel(uint2(block), offset);
            float2 dpx = abs(float2(px) - float2(tap));
            float tent = max(0.0, 1.0 - dpx.x * 0.25) * max(0.0, 1.0 - dpx.y * 0.25);
            if (!(tent > 0.0)) continue;
            uint tap_index = PtHalfIndex(uint2(block));
            float tap_z = asfloat(gi_final[tap_index].seed);
            if (!(tap_z > 0.0) || !isfinite(tap_z)) continue;
            float3 tap_P = Position(tap, tap_z);
            float plane_dist = abs(dot(tap_P - P, N));
            if (!(plane_dist <= plane_limit)) continue;
            float3 tap_N = DecodeTitleNormal(in_normal.Load(int3(tap, 0)).yzw);
            float normal_weight = saturate((dot(N, tap_N) - 0.8) * 5.0);
            float weight = normal_weight * tent;
            if (weight > 0.0) {
                incoming += weight * pt_unpack_rgb9e5(filtered_radiance[tap_index]);
                weight_sum += weight;
            }
        }
    }
    if (!(weight_sum > 0.0)) return false;
    incoming *= PT_GI_RADIANCE_SCALE / weight_sum;
#else
    incoming = pt_unpack_rgb9e5(path_radiance[px.y * size.x + px.x]) * PT_GI_RADIANCE_SCALE;
#endif
    return PtFinite3(incoming);
}

[RootSignature(PT_REUSE_SCENE_ROOT)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint2 px = id.xy;
    if (any(px >= size)) return;
    PtClearTally();
    if (all(px == 0u)) {
        PtTally(TALLY_WRITE);
        pt_diag.Store(4u * TALLIES, pt_serial);
    }

    float4 stock = in_stock.Load(int3(px, 0));
    float4 shown = stock;
    uint counts[STAT_WORDS] = (uint[STAT_WORDS])0;
    float depth = DepthAt(px);
    // If the earlier list was cancelled, its per-slot marker cannot match.
    bool ready = (pt_reuse_flags & REUSE_SPLIT) == 0u || pt_diag.Load(4u * SPLIT_SERIAL_WORD) == pt_serial;
    if (ready && !IsSky(depth) && !LeftOfDivider(px)) {
        bool exposure_known;
        float exposed = ReadExposureWord(EXPOSURE_STOCK_FROM_SHADED, exposure_known);
        if (gi_override == OVERRIDE_ZERO) {
            shown = float4(0.0, 0.0, 0.0, stock.a);
        } else if (gi_override == 0u) {
            float3 incoming = 0.0;
            bool usable = exposure_known && Incoming(px, depth, incoming);
            counts[STAT_REAL_EXPOSURE] = exposure_known ? 1u : 0u;
            counts[STAT_REAL_NO_EXPOSURE] = exposure_known ? 0u : 1u;
            counts[STAT_REAL_REPLACED] = usable ? 1u : 0u;
            counts[STAT_REAL_FALLBACK] = usable ? 0u : 1u;
            if (usable) shown = float4(clamp(incoming * exposed, 0.0, 65504.0), stock.a);
            if (usable && any(incoming > 0.0)) PtTally(TALLY_LIT_PIXELS);
        }
    }
    gi_out[px] = shown;
    PtFlushTally();
    uint reasons[PT_UNKNOWN_REASONS] = (uint[PT_UNKNOWN_REASONS])0;
    FlushCounts(counts, reasons);
}
