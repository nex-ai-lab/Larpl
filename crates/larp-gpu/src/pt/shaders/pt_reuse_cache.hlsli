#ifndef PT_REUSE_CACHE_HLSLI
#define PT_REUSE_CACHE_HLSLI

#include "pt_reuse_live.hlsli"
#include "pt_radiance_cache.hlsli"

static const float PT_CACHE_WIDEST_CELL = 2.0;
static const float PT_CACHE_KEEP = 0.65;
static const float PT_CACHE_MOST_EXPOSED = 127.0;
static const uint PT_CACHE_FRESH = 8u;
static const uint PT_CACHE_IDLE_SHIFT = 27u;
static const uint PT_CACHE_ADDED_MASK = (1u << PT_CACHE_IDLE_SHIFT) - 1u;

bool PtCacheReady() {
    return pt_cache_epoch != 0u && cache_keys.Load(pt_cache_entries * 8u) == pt_cache_epoch;
}

float PtCacheTag(uint64_t key) {
    return float(1u + (pt_hash(uint(key >> 24u) ^ pt_hash(uint(key) ^ 0x5bd1e995u)) & 0x3FFFFFu));
}

PtCacheVertex PtCacheVertexAt(float3 X, float3 P, float3 normal, float roughness, float footprint) {
    PtCacheVertex v = (PtCacheVertex)0;
    v.position = X;
    v.distance_to_eye = length(P);
    v.normal = normal;
    v.roughness = roughness;
    v.footprint = footprint;
    v.maximum_cell_width = PT_CACHE_WIDEST_CELL;
    return v;
}

bool PtCacheQuery(PtCacheVertex v, out float3 value) {
    value = 0.0;
    uint64_t key = pt_cache_key(v, true);
    if (key == 0u) {
        PtTally(TALLY_CACHE_REFUSED);
        return false;
    }
    uint start = pt_cache_hash(key);
    for (uint probe = 0u; probe < PT_PROBES; ++probe) {
        uint slot = (start + probe) & (pt_cache_entries - 1u);
        uint64_t stored = cache_keys.Load<uint64_t>(slot * 8u);
        if ((stored & PT_KEY_MASK) != key) continue;
        float4 resolved = cache_resolved[slot];
        if (resolved.w != PtCacheTag(key) || pt_cache_age(stored, pt_serial) > PT_CACHE_FRESH) break;
        value = resolved.xyz;
        PtTally(TALLY_CACHE_HIT);
        return true;
    }
    PtTally(TALLY_CACHE_MISS);
    return false;
}

bool PtCacheClaim(uint64_t key, out uint slot) {
    uint start = pt_cache_hash(key);
    uint64_t desired = key | (uint64_t(pt_serial & 255u) << 56u);
    uint oldest = 0u;
    uint64_t before = 0u;
    uint replacement = pt_cache_entries;
    for (uint probe = 0u; probe < PT_PROBES; ++probe) {
        slot = (start + probe) & (pt_cache_entries - 1u);
        uint64_t stored;
        cache_keys.InterlockedCompareExchange64(slot * 8u, uint64_t(0u), uint64_t(0u), stored);
        if ((stored & PT_KEY_MASK) == key) {
            if (stored == desired) return true;
            uint64_t observed;
            cache_keys.InterlockedCompareExchange64(slot * 8u, stored, desired, observed);
            if ((observed & PT_KEY_MASK) == key) return true;
            PtTally(TALLY_CACHE_CONTENDED);
            return false;
        }
        uint age = stored != 0u ? pt_cache_age(stored, pt_serial) : 256u;
        if (age > oldest) {
            oldest = age;
            before = stored;
            replacement = slot;
        }
    }
    slot = replacement;
    if (replacement == pt_cache_entries) {
        PtTally(TALLY_CACHE_FULL);
        return false;
    }
    uint64_t observed;
    cache_keys.InterlockedCompareExchange64(replacement * 8u, before, desired, observed);
    if (observed != before) {
        if ((observed & PT_KEY_MASK) == key) return true;
        PtTally(TALLY_CACHE_CONTENDED);
        return false;
    }
    if (before != 0u) PtTally(TALLY_CACHE_EVICTED);
    return true;
}

void PtCacheTrain(PtCacheVertex v, float3 radiance, float exposed, inout uint state) {
    if (!PtFinite3(radiance)) return;
    uint64_t key = pt_cache_key(v, false);
    uint slot;
    if (key == 0u || !PtCacheClaim(key, slot)) return;
    float3 scaled = clamp(radiance * exposed, 0.0, PT_CACHE_MOST_EXPOSED) * PT_CACHE_SCALE;
    uint3 encoded = uint3(floor(scaled + ToUnit(NextUint(state))));
    InterlockedAdd(cache_accumulated[slot].x, encoded.x);
    InterlockedAdd(cache_accumulated[slot].y, encoded.y);
    InterlockedAdd(cache_accumulated[slot].z, encoded.z);
    InterlockedAdd(cache_accumulated[slot].w, 1u);
    PtTally(TALLY_CACHE_TRAINED);
}

void PtCacheResolveEntry(uint slot, float exposed) {
    uint64_t stored = cache_keys.Load<uint64_t>(slot * 8u);
    if (stored == 0u) return;
    if (pt_cache_age(stored, pt_serial) >= PT_CACHE_EXPIRY) {
        cache_keys.Store<uint64_t>(slot * 8u, uint64_t(0u));
        cache_accumulated[slot] = 0u;
        cache_resolved[slot] = 0.0;
        PtTally(TALLY_CACHE_EXPIRED);
        return;
    }
    PtTally(TALLY_CACHE_ENTRIES);
    uint4 summed = cache_accumulated[slot];
    uint added = summed.w & PT_CACHE_ADDED_MASK;
    uint idle = summed.w >> PT_CACHE_IDLE_SHIFT;
    if (added == 0u) {
        cache_accumulated[slot] = uint4(0u, 0u, 0u, min(idle + 1u, 31u) << PT_CACHE_IDLE_SHIFT);
        return;
    }
    float3 mean = float3(summed.xyz) / (PT_CACHE_SCALE * float(added) * exposed);
    float tag = PtCacheTag(stored & PT_KEY_MASK);
    float4 previous = cache_resolved[slot];
    float keep = previous.w == tag ? pow(PT_CACHE_KEEP, float(idle + 1u)) : 0.0;
    cache_resolved[slot] = float4(lerp(mean, previous.xyz, keep), tag);
    cache_accumulated[slot] = 0u;
}

#endif
