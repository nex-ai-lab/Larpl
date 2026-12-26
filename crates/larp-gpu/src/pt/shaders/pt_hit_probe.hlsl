#include "pt_scene.hlsli"

Texture2D<float4>   in_stock : register(t2);
RWTexture2D<float4> gi_out   : register(u0);

static const uint PROBE_MASK = 0xDAu;
static const uint PROBE_MODE_ALBEDO  = 0u;
static const uint PROBE_MODE_NORMAL  = 1u;
static const uint PROBE_MODE_UV      = 2u;
static const uint PROBE_MODE_BIN     = 3u;
static const uint PROBE_MODE_MIRROR  = 4u;

static const uint STAT_PROBE_HIT     = 0u;
static const uint STAT_PROBE_MISS    = 1u;
static const uint STAT_PROBE_UNKNOWN = 2u;
static const uint STAT_PROBE_INVALID = 3u;

[RootSignature(PT_SCENE_BINDLESS_ROOT)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint2 px = id.xy;
    if (any(px >= size)) return;

    float4 stock = in_stock.Load(int3(px, 0));
    float depth = DepthAt(px);
    gi_out[px] = stock;
    if (IsSky(depth) || LeftOfDivider(px)) return;

    float z = LinearZ(depth);
    float3 P = Position(px, z);
    float3 Ns = DecodeTitleNormal(in_normal.Load(int3(px, 0)).yzw);
    float3 Ng = GeometricNormal(px, z, P, Ns);
    float3 V = normalize(-P);

    float3 origin, dir;
    if (pt_probe_mode == PROBE_MODE_MIRROR) {
        origin = BiasedOrigin(P, Ng, z);
        dir = normalize(reflect(-V, Ns));
    } else {
        origin = float3(0.0, 0.0, 0.0);
        dir = normalize(P);
    }

    Surface hit;
    uint status = TraceSurface(origin, dir, RAY_START, NEAR_RAY, PROBE_MASK, hit);

    if (status == PT_STATUS_HIT) {
        float3 out_rgb = hit.baseColor;
        if (pt_probe_mode == PROBE_MODE_NORMAL) {
            out_rgb = hit.Ns * 0.5 + 0.5;
        } else if (pt_probe_mode == PROBE_MODE_UV) {
            float2 c = frac(hit.uv * 8.0);
            float checker = ((c.x < 0.5) != (c.y < 0.5)) ? 1.0 : 0.25;
            out_rgb = float3(frac(hit.uv), checker);
        } else if (pt_probe_mode == PROBE_MODE_BIN) {
            float b = float(hit.bin) / 15.0;
            out_rgb = float3(b, 1.0 - b, frac(b * 4.0));
        }
        gi_out[px] = float4(out_rgb, stock.a);
    } else {
        // Explicit fallback to stock on MISS/UNKNOWN/INVALID — never invent albedo!
        gi_out[px] = stock;
    }

    if (Counts(px)) {
        uint counts[STAT_WORDS] = (uint[STAT_WORDS])0;
        if (status == PT_STATUS_HIT) counts[STAT_PROBE_HIT] = 1u;
        else if (status == PT_STATUS_MISS) counts[STAT_PROBE_MISS] = 1u;
        else if (status == PT_STATUS_UNKNOWN) counts[STAT_PROBE_UNKNOWN] = 1u;
        else counts[STAT_PROBE_INVALID] = 1u;
        AddCounts(counts);
    }
}
