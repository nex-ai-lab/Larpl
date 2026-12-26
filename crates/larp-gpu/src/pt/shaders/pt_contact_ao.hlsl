#include "pt_common.hlsli"

Texture2D<float4>   in_stock : register(t2);
RWTexture2D<float4> gi_out   : register(u0);

#define OCCLUDER_RAY (RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH)

static const uint  DIFFUSE_MASK = 0x58u;
static const float CONTACT_NEAR = 0.05;
static const float CONTACT_FADE_START = 60.0;
static const float CONTACT_FADE_END = 100.0;
static const float CONTACT_FLOOR = 0.6;

static const uint STAT_HIT = 0u;
static const uint STAT_MISS = 1u;
static const uint STAT_TOTAL = 2u;

float Reach(float u) {
    return lerp(CONTACT_NEAR, gi_radius, 0.5 - sin(asin(1.0 - 2.0 * u) / 3.0));
}

bool Occluded(float3 origin, float3 dir, float reach) {
    RayQuery<OCCLUDER_RAY> query;
    query.TraceRayInline(near_scene, RAY_FLAG_CULL_BACK_FACING_TRIANGLES, DIFFUSE_MASK, MakeRay(origin, dir, RAY_START, reach));
    while (query.Proceed()) {}
    return query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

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
    float strength = gi_strength * (1.0 - smoothstep(CONTACT_FADE_START, CONTACT_FADE_END, length(P)));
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
    for (uint i = 0u; i < samples; ++i) {
        float3 dir = CosineHemisphere(Ns, t, bt, OwenSobol2(i, seeds));
        float reach = Reach((float(i) + ToUnit(NextUint(state))) / float(samples));
        if (dot(dir, Ng) > 0.0 && Occluded(origin, dir, reach)) ++hits;
    }
    float open = 1.0 - float(hits) / float(samples);
    float kept = max(lerp(1.0, MultiBounce(open, bounce_albedo), strength), CONTACT_FLOOR);
    gi_out[px] = float4(stock.rgb * kept, stock.a);
    if (Counts(px)) {
        uint counts[STAT_WORDS] = (uint[STAT_WORDS])0;
        counts[STAT_HIT] = hits;
        counts[STAT_MISS] = samples - hits;
        counts[STAT_TOTAL] = samples;
        AddCounts(counts);
    }
}
