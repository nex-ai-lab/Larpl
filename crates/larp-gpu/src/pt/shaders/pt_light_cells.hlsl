#include "pt_reservoir.hlsli"

RWStructuredBuffer<LightReservoir> light_current : register(u2, space2);
RWStructuredBuffer<LightReservoir> light_previous : register(u3, space2);
StructuredBuffer<PtCellLight> lights : register(t0, space2);
RWStructuredBuffer<uint> counts : register(u7, space2);

cbuffer Params : register(b0, space2) {
    uint cell_count;
    uint light_count;
    uint frame;
    uint flags;
    float3 minimum;
    float cell_width;
    uint grid_x;
    uint grid_y;
    uint candidate_count;
    uint truncated_lights;
};

uint light_by_id(uint stable_id, uint length) {
    uint lo = 0u;
    uint hi = length;
    while (lo < hi) {
        uint mid = lo + (hi - lo) / 2u;
        if (lights[mid].stable_id < stable_id)
            lo = mid + 1u;
        else
            hi = mid;
    }
    return lo < length && lights[lo].stable_id == stable_id ? lo : length;
}

float target_at(PtCellLight light, float3 center) {
    float3 distance = light.position - center;
    return max(pt_luma(light.emission), 0.0) / (1.0 + dot(distance, distance));
}

[RootSignature(PT_OFFLINE_ROOT)]
[numthreads(64, 1, 1)]
void main(uint3 thread : SV_DispatchThreadID) {
    uint index = thread.x;
    if (index / 16u >= cell_count)
        return;

    uint length = min(light_count, 40000u);
    if (index == 0u)
        InterlockedAdd(counts[0], truncated_lights + (light_count - length));

    LightReservoir result = (LightReservoir)0;
    if (length != 0u) {
        uint cell = index / 16u;
        uint row = cell / grid_x;
        float3 center = minimum + (float3(cell % grid_x, row % grid_y, row / grid_y) + 0.5) * cell_width;
        uint seed = pt_hash(frame ^ pt_hash(index));
        PtReservoirDraw draw = (PtReservoirDraw)0;
        uint candidates = clamp(candidate_count, 8u, 16u);

        for (uint i = 0u; i < candidates; ++i) {
            uint chosen = min(uint(pt_random(seed) * float(length)), length - 1u);
            PtCellLight light = lights[chosen];
            float target = target_at(light, center);
            if (pt_offer(draw, seed, 1u, target * float(length), target)) {
                result.light = chosen;
                result.stable_id = light.stable_id;
            }
        }

        if ((flags & 1u) != 0u) {
            LightReservoir previous = light_previous[index];
            uint previous_count = min(previous.count_flags & 65535u, 64u);
            if (previous_count != 0u && previous.weight == 0.0) {
                draw.count += previous_count;
            } else if (previous_count != 0u) {
                uint chosen = light_by_id(previous.stable_id, length);
                if (chosen < length) {
                    float target = target_at(lights[chosen], center);
                    if (pt_offer(draw, seed, previous_count, target * previous.weight * float(previous_count), target)) {
                        result.light = chosen;
                        result.stable_id = previous.stable_id;
                    }
                } else {
                    InterlockedAdd(counts[1], 1u);
                }
            }
        }
        result.weight = pt_finish(draw);
        result.count_flags = draw.count;
    }
    light_current[index] = result;
}
