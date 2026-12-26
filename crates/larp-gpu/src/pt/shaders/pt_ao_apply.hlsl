#define STANDALONE_OCCLUSION
#include "pt_common.hlsli"

ByteAddressBuffer   ao_ext     : register(t2, space1);
Texture2D<float4>   in_stock   : register(t2);
Texture2D<float2>   in_half_ao : register(t3);
RWTexture2D<float4> gi_out     : register(u0);

#define PT_AO_APPLY_ROOT \
    "CBV(b0), SRV(t2, space=1, flags=DATA_VOLATILE), " \
    "DescriptorTable(SRV(t0, " VIEW_FLAGS ")), " \
    "DescriptorTable(SRV(t1, " VIEW_FLAGS ")), " \
    "DescriptorTable(SRV(t2, " VIEW_FLAGS ")), " \
    "DescriptorTable(SRV(t3, " VIEW_FLAGS ")), " \
    "DescriptorTable(UAV(u0, " VIEW_FLAGS "))"

[RootSignature(PT_AO_APPLY_ROOT)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint2 px = id.xy;
    if (any(px >= size)) return;
    float4 stock = in_stock.Load(int3(px, 0));
    float depth = DepthAt(int2(px));
    if (IsSky(depth) || LeftOfDivider(px)) {
        gi_out[px] = stock;
        return;
    }
    if (gi_override == OVERRIDE_ZERO) {
        gi_out[px] = float4(0.0, 0.0, 0.0, stock.a);
        return;
    }
    if (gi_override != 0u || !(gi_strength > 0.0)) {
        gi_out[px] = stock;
        return;
    }
    float z = LinearZ(depth);
    if (!isfinite(z) || !(z > 0.0)) {
        gi_out[px] = stock;
        return;
    }
    float3 P = Position(int2(px), z);
    float3 N = DecodeTitleNormal(in_normal.Load(int3(px, 0)).yzw);
    uint2 trace_size = ao_ext.Load2(8u);
    uint2 block_offset = ao_ext.Load2(16u);
    int2 center_b = int2(px >> 1u);
    float plane_limit = max(0.025, 0.015 * z);
    float occ_sum = 0.0;
    float w_sum = 0.0;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int2 tap_b = center_b + int2(dx, dy);
            if (any(tap_b < 0) || any(tap_b >= int2(trace_size))) continue;
            float2 tap = in_half_ao.Load(int3(tap_b, 0));
            float tap_occ = tap.x;
            float tap_z = tap.y;
            if (!(tap_z > 0.0) || !isfinite(tap_z) || !isfinite(tap_occ)) continue;
            uint2 tap_px = min(uint2(tap_b) * 2u + block_offset, size - 1u);
            float3 tap_P = Position(int2(tap_px), tap_z);
            float plane_dist = abs(dot(tap_P - P, N));
            if (!(plane_dist <= plane_limit)) continue;
            float3 tap_N = DecodeTitleNormal(in_normal.Load(int3(tap_px, 0)).yzw);
            float w_norm = saturate((dot(N, tap_N) - 0.8) * 5.0);
            float2 dpx = abs(float2(px) - float2(tap_px));
            float w_tent = max(0.0, 1.0 - dpx.x * 0.25) * max(0.0, 1.0 - dpx.y * 0.25);
            float w = w_tent * w_norm;
            if (w > 0.0) {
                occ_sum += tap_occ * w;
                w_sum += w;
            }
        }
    }
    if (!(w_sum > 0.0)) {
        gi_out[px] = stock;
        return;
    }
    float occlusion = saturate(occ_sum / w_sum);
    gi_out[px] = float4(stock.rgb * (1.0 - gi_strength * occlusion), stock.a);
}
