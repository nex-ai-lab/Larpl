#include "pt_common.hlsli"

Texture2D<float>   in_hit  : register(t2);
RWTexture2D<float> hit_out : register(u0);

#define GLOSSY_RAY (RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_BACK_FACING_TRIANGLES)

static const uint  SPECULAR_MASK = 0xD5u;
static const float FAR_RAY = 10000.0;
static const float HOLE = 0.001;

static const uint FOUND_NOTHING = 0u;
static const uint FOUND_OPAQUE = 1u;
static const uint FOUND_UNKNOWN = 2u;

static const uint STAT_HIT = 0u;
static const uint STAT_MISS = 1u;
static const uint STAT_TOTAL = 2u;
static const uint STAT_UNKNOWN = 3u;

uint Nearest(RaytracingAccelerationStructure scene, RayDesc ray, out float t) {
    RayQuery<GLOSSY_RAY> query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, SPECULAR_MASK, ray);
    float uncertain = ray.TMax;
    while (query.Proceed()) {
        uncertain = min(uncertain, query.CandidateTriangleRayT());
    }
    bool hit = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    t = hit ? query.CommittedRayT() : ray.TMax;
    return uncertain < t ? FOUND_UNKNOWN : hit ? FOUND_OPAQUE : FOUND_NOTHING;
}

[RootSignature(PT_ROOT)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint2 px = id.xy;
    if (any(px >= size)) return;
    float stock = Has(STOCK_HITS) ? in_hit.Load(int3(px, 0)) : 0.0;
    float depth = DepthAt(px);
    hit_out[px] = stock;
    if (LeftOfDivider(px)) return;
    if (IsSky(depth)) {
        hit_out[px] = SKY_HIT;
        return;
    }
    float4 surface = in_normal.Load(int3(px, 0));
    float roughness = saturate(surface.w);
    float len2 = dot(surface.xyz, surface.xyz);
    if (!(roughness < glossy_roughness) || stock > HOLE || !(len2 > 0.25)) return;

    float z = LinearZ(depth);
    float3 P = Position(px, z);
    float3 N = surface.xyz / sqrt(len2);
    float3 to_eye = -normalize(P);
    if (!(dot(to_eye, N) > 0.0)) return;
    float3 dir = reflect(-to_eye, N);
    float3 Ng = GeometricNormal(px, z, P, N);
    if (!(dot(dir, Ng) > 0.0)) return;
    float3 origin = BiasedOrigin(P, Ng, z);
    float hit_t;
    uint found = Nearest(near_scene, MakeRay(origin, dir, RAY_START, NEAR_RAY), hit_t);
    if (found == FOUND_NOTHING && Has(FAR_BOUND)) {
        found = Nearest(far_scene, MakeRay(origin, dir, SphereExit(origin, dir), FAR_RAY), hit_t);
    }
    if (found == FOUND_OPAQUE) hit_out[px] = hit_t;
    if (found == FOUND_NOTHING) hit_out[px] = SKY_HIT;
    if (Counts(px)) {
        uint counts[STAT_WORDS] = (uint[STAT_WORDS])0;
        counts[found == FOUND_OPAQUE ? STAT_HIT : found == FOUND_UNKNOWN ? STAT_UNKNOWN : STAT_MISS] = 1u;
        counts[STAT_TOTAL] = 1u;
        AddCounts(counts);
    }
}
