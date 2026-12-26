#include "pt_reservoir.hlsli"

RWStructuredBuffer<GiReservoir> gi_current : register(u0, space2);
RWStructuredBuffer<GiReservoir> gi_previous : register(u1, space2);
StructuredBuffer<GiReservoir> initial : register(t0, space2);
StructuredBuffer<PtGiSurface> surfaces : register(t1, space2);
StructuredBuffer<PtGiSurface> previous_surfaces : register(t2, space2);
RaytracingAccelerationStructure scene : register(t3, space2);
RWStructuredBuffer<uint> counts : register(u7, space2);
RWStructuredBuffer<float4> output : register(u8, space2);

cbuffer Params : register(b0, space2) {
    uint width;
    uint height;
    uint frame;
    uint flags;
    uint stage;
    uint instance_mask;
    uint neighbors;
};

bool in_frame(int2 pixel) {
    return all(pixel >= 0) && all(uint2(pixel) < uint2(width, height));
}

bool similar(PtGiSurface center, PtGiSurface peer) {
    return peer.valid != 0u &&
        abs(center.depth - peer.depth) <= max(0.02, abs(center.depth) * 0.04) &&
        dot(center.normal, peer.normal) >= 0.9 &&
        abs(center.roughness - peer.roughness) <= 0.1;
}

bool visible(PtGiSurface surface, float3 hit) {
    float3 origin = surface.position + surface.normal * 0.001;
    float3 delta = hit - origin;
    float distance = length(delta);
    if (!(distance > 0.002))
        return false;
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = delta / distance;
    ray.TMin = 0.0;
    ray.TMax = distance - 0.001;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, instance_mask, ray);
    while (query.Proceed()) {}
    return query.CommittedStatus() == COMMITTED_NOTHING;
}

float3 contribution(PtGiSurface surface, GiReservoir candidate) {
    float3 delta = candidate.position - surface.position;
    float squared = dot(delta, delta);
    if (!(squared > 1e-10))
        return 0.0;
    float3 direction = delta * rsqrt(squared);
    if (!(dot(pt_decode_oct(candidate.normal_oct), -direction) > 0.0))
        return 0.0;
    return pt_unpack_rgb9e5(candidate.radiance) * (max(dot(surface.normal, direction), 0.0) / 3.141592653589793);
}

void offer_gi(
    PtGiSurface center, GiReservoir sample, uint count, float jacobian,
    inout PtReservoirDraw draw, inout GiReservoir selected, inout uint rng
) {
    if (count == 0u)
        return;
    float target = pt_luma(contribution(center, sample));
    if (pt_offer(draw, rng, count, target * sample.weight * float(count) * jacobian, target))
        selected = sample;
}

float jacobian_at(PtGiSurface center, PtGiSurface peer, GiReservoir sample) {
    return pt_reconnection(peer.position, center.position, sample.position, pt_decode_oct(sample.normal_oct));
}

GiReservoir temporal(uint index, PtGiSurface center, inout uint rng) {
    GiReservoir selected = (GiReservoir)0;
    PtReservoirDraw draw = (PtReservoirDraw)0;
    GiReservoir fresh = initial[index];
    offer_gi(center, fresh, min(fresh.count_age_flags & 255u, 1u), 1.0, draw, selected, rng);

    if ((flags & 1u) != 0u && in_frame(center.previous_pixel)) {
        uint2 old_pixel = pt_permute(uint2(center.previous_pixel), frame);
        if (in_frame(int2(old_pixel))) {
            uint old_index = old_pixel.y * width + old_pixel.x;
            PtGiSurface peer = previous_surfaces[old_index];
            if (similar(center, peer)) {
                GiReservoir sample = gi_previous[old_index];
                uint count = min(sample.count_age_flags & 255u, 20u - draw.count);
                float jacobian = sample.weight > 0.0 ? jacobian_at(center, peer, sample) : 1.0;
                if (count != 0u && jacobian > 0.0) {
                    uint age = min(((sample.count_age_flags >> 8) & 255u) + 1u, 255u);
                    sample.count_age_flags = count | (age << 8);
                    if (sample.weight > 0.0 && !visible(center, sample.position)) {
                        sample.weight = 0.0;
                        InterlockedAdd(counts[2], 1u);
                    }
                    offer_gi(center, sample, count, jacobian, draw, selected, rng);
                } else if (count != 0u) {
                    InterlockedAdd(counts[3], 1u);
                }
            }
        }
    }
    selected.weight = pt_finish(draw);
    selected.count_age_flags = (selected.count_age_flags & 0xff00u) | draw.count;
    return selected;
}

GiReservoir spatial(uint2 pixel, uint index, PtGiSurface center, inout uint rng) {
    GiReservoir selected = (GiReservoir)0;
    PtReservoirDraw draw = (PtReservoirDraw)0;
    GiReservoir local = gi_current[index];
    uint count = local.count_age_flags & 255u;
    uint attempts = (flags & 2u) != 0u ? clamp(neighbors, 2u, 3u) : 0u;
    offer_gi(center, local, min(count, 20u - attempts), 1.0, draw, selected, rng);

    int2 offsets[4] = { int2(1, 0), int2(0, 1), int2(-1, 0), int2(0, -1) };
    uint rotation = uint(pt_random(rng) * 4.0);
    uint visited = 0u;
    for (uint i = 0u; i < 4u && visited < attempts; ++i) {
        int2 neighbor = int2(pixel) + offsets[(rotation + i) & 3u];
        if (!in_frame(neighbor))
            continue;
        uint peer_index = uint(neighbor.y) * width + uint(neighbor.x);
        PtGiSurface peer = surfaces[peer_index];
        if (!similar(center, peer))
            continue;
        ++visited;
        GiReservoir sample = initial[peer_index];
        float jacobian = sample.weight > 0.0 ? jacobian_at(center, peer, sample) : 1.0;
        if (jacobian == 0.0) {
            InterlockedAdd(counts[3], 1u);
            continue;
        }
        offer_gi(center, sample, min(sample.count_age_flags & 255u, 1u), jacobian, draw, selected, rng);
    }
    selected.weight = pt_finish(draw);
    selected.count_age_flags = (selected.count_age_flags & 0xff00u) | draw.count;
    return selected;
}

[RootSignature(PT_OFFLINE_ROOT)]
[numthreads(8, 8, 1)]
void main(uint3 thread : SV_DispatchThreadID) {
    if (thread.x >= width || thread.y >= height)
        return;

    uint index = thread.y * width + thread.x;
    if (stage == 2u) {
        gi_current[index] = (GiReservoir)0;
        gi_previous[index] = (GiReservoir)0;
        return;
    }

    PtGiSurface center = surfaces[index];
    GiReservoir result = (GiReservoir)0;
    uint rng = pt_hash(index ^ pt_hash(frame ^ (stage * 0x3dab1831u)));
    if (stage == 0u) {
        if (center.valid != 0u)
            result = temporal(index, center, rng);
        gi_current[index] = result;
        return;
    }

    float3 radiance = 0.0;
    if (center.valid != 0u) {
        result = spatial(thread.xy, index, center, rng);
        if (result.weight > 0.0) {
            if (visible(center, result.position))
                radiance = contribution(center, result) * result.weight;
            else
                InterlockedAdd(counts[2], 1u);
        }
    }
    output[index] = float4(radiance, float(result.count_age_flags & 255u));
}
