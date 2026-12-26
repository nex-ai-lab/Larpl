#ifndef PT_RADIANCE_CACHE_HLSLI
#define PT_RADIANCE_CACHE_HLSLI

#include "pt_reservoir.hlsli"

struct PtCacheVertex {
    float3 position;
    float distance_to_eye;
    float3 normal;
    float roughness;
    float3 radiance;
    float footprint;
    float maximum_cell_width;
    uint flags;
    uint2 padding;
};

RWByteAddressBuffer cache_keys : register(u4, space2);
RWStructuredBuffer<uint4> cache_accumulated : register(u5, space2);
RWStructuredBuffer<float4> cache_resolved : register(u6, space2);

static const uint PT_PROBES = 8u;
static const uint PT_CACHE_EXPIRY = 16u;
static const uint PT_CACHE_COUNT_LIMIT = 65535u;
static const float PT_CACHE_SCALE = 512.0;
static const uint64_t PT_KEY_MASK = (uint64_t(1u) << 56u) - 1u;

uint pt_normal_bucket(float3 normal) {
    float3 magnitudes = abs(normal);
    uint axis = magnitudes.y > magnitudes.x ? 1u : 0u;
    axis = magnitudes.z > magnitudes[axis] ? 2u : axis;
    return axis * 2u + uint(normal[axis] < 0.0);
}

uint64_t pt_cache_key(PtCacheVertex vertex, bool query) {
    if (!(vertex.roughness >= 0.3) || !(dot(vertex.normal, vertex.normal) > 0.0) ||
        !all(isfinite(vertex.position)) || !isfinite(vertex.distance_to_eye))
        return 0u;

    const float base_width = 0.0625;
    float requested_width = min(max(vertex.distance_to_eye, 0.0) / 32.0, vertex.maximum_cell_width);
    if (!(vertex.maximum_cell_width >= base_width))
        return 0u;

    uint level = uint(clamp(floor(log2(max(requested_width / base_width, 1.0))), 0.0, 15.0));
    float cell_width = base_width * exp2(float(level));
    if (query && !(vertex.footprint > cell_width))
        return 0u;

    uint bucket = pt_normal_bucket(vertex.normal);
    uint seed = pt_hash(level | (bucket << 4u));
    float phase_x = pt_random(seed);
    float phase_y = pt_random(seed);
    float3 phase = float3(phase_x, phase_y, pt_random(seed));
    float3 grid = floor(vertex.position / cell_width + phase);
    if (any(grid < -32768.0) || any(grid > 32767.0))
        return 0u;

    uint3 cell = uint3(grid + 32768.0);
    return uint64_t(cell.x) | (uint64_t(cell.y) << 16u) | (uint64_t(cell.z) << 32u) |
        (uint64_t(level) << 48u) | (uint64_t(bucket) << 52u) | (uint64_t(1u) << 55u);
}

uint pt_cache_hash(uint64_t key) {
    return pt_hash(uint(key) ^ pt_hash(uint(key >> 32u)));
}

uint pt_cache_age(uint64_t stored, uint frame) {
    return (frame - uint(stored >> 56u)) & 255u;
}

uint pt_cache_lookup(uint64_t key, uint entries) {
    uint start = pt_cache_hash(key);
    for (uint probe = 0u; probe < min(PT_PROBES, entries); ++probe) {
        uint slot = (start + probe) & (entries - 1u);
        if ((cache_keys.Load<uint64_t>(slot * 8u) & PT_KEY_MASK) == key)
            return slot;
    }
    return entries;
}

uint pt_cache_claim(uint64_t key, uint entries, uint frame) {
    uint start = pt_cache_hash(key);
    uint replacement = entries;
    uint oldest = 0u;
    uint64_t before = 0u;
    uint64_t desired = key | (uint64_t(frame & 255u) << 56u);
    for (uint probe = 0u; probe < min(PT_PROBES, entries); ++probe) {
        uint slot = (start + probe) & (entries - 1u);
        uint64_t value;
        cache_keys.InterlockedCompareExchange64(slot * 8u, uint64_t(0u), uint64_t(0u), value);
        if ((value & PT_KEY_MASK) == key) {
            if (value != desired) {
                uint64_t observed;
                cache_keys.InterlockedCompareExchange64(slot * 8u, value, desired, observed);
                if ((observed & PT_KEY_MASK) != key)
                    return 3u;
            }
            return 0u;
        }

        uint age = value != 0u ? pt_cache_age(value, frame) : 256u;
        if (age > oldest) {
            replacement = slot;
            oldest = age;
            before = value;
        }
    }

    if (replacement == entries)
        return 2u;

    uint64_t observed;
    cache_keys.InterlockedCompareExchange64(replacement * 8u, before, desired, observed);
    if (observed != before)
        return (observed & PT_KEY_MASK) == key ? 0u : 3u;

    cache_resolved[replacement] = 0.0;
    cache_accumulated[replacement] = 0u;
    return before == 0u ? 0u : 1u;
}

bool pt_cache_accumulate(uint slot, float3 radiance) {
    uint sequence;
    InterlockedAdd(cache_accumulated[slot].w, 1u, sequence);
    if (sequence >= PT_CACHE_COUNT_LIMIT)
        return false;
    uint3 encoded = uint3(round(clamp(radiance * PT_CACHE_SCALE, 0.0, 65535.0)));
    InterlockedAdd(cache_accumulated[slot].x, encoded.x);
    InterlockedAdd(cache_accumulated[slot].y, encoded.y);
    InterlockedAdd(cache_accumulated[slot].z, encoded.z);
    return true;
}

void pt_cache_resolve(uint slot, uint frame) {
    uint64_t key = cache_keys.Load<uint64_t>(slot * 8u);
    if (key == 0u)
        return;

    uint4 summed = cache_accumulated[slot];
    cache_accumulated[slot] = 0u;
    float4 previous = cache_resolved[slot];
    if (summed.w != 0u) {
        float3 mean = float3(summed.xyz) / (PT_CACHE_SCALE * float(min(summed.w, PT_CACHE_COUNT_LIMIT)));
        cache_resolved[slot] = float4(previous.w > 0.0 ? lerp(mean, previous.xyz, 0.65) : mean, 1.0);
    } else if (pt_cache_age(key, frame) < PT_CACHE_EXPIRY) {
        cache_resolved[slot] = float4(previous.xyz * 0.65, previous.w);
    } else {
        cache_resolved[slot] = 0.0;
        cache_keys.Store<uint64_t>(slot * 8u, 0u);
    }
}

#endif
