#include "pt_radiance_cache.hlsli"

StructuredBuffer<PtCacheVertex> vertices : register(t0, space2);
RWStructuredBuffer<uint> counts : register(u7, space2);
RWStructuredBuffer<float4> output : register(u8, space2);

cbuffer Params : register(b0, space2) {
    uint entries;
    uint vertex_count;
    uint frame;
    uint stage;
};

[RootSignature(PT_OFFLINE_ROOT)]
[numthreads(64, 1, 1)]
void main(uint3 thread : SV_DispatchThreadID) {
    uint index = thread.x + thread.y * 65536u;
    if (stage == 0u || stage == 3u) {
        if (index >= entries)
            return;
        if (stage == 0u) {
            cache_keys.Store<uint64_t>(index * 8u, 0u);
            cache_accumulated[index] = 0u;
            cache_resolved[index] = 0.0;
        } else {
            pt_cache_resolve(index, frame);
        }
        return;
    }

    if (index >= vertex_count)
        return;

    PtCacheVertex vertex = vertices[index];
    uint64_t key = pt_cache_key(vertex, stage == 4u);
    if (stage == 4u) {
        uint slot = key != 0u ? pt_cache_lookup(key, entries) : entries;
        output[index] = slot < entries ? cache_resolved[slot] : 0.0;
        return;
    }
    if (key == 0u || (vertex.flags & 1u) == 0u || !all(isfinite(vertex.radiance)))
        return;

    if (stage == 1u) {
        uint status = pt_cache_claim(key, entries, frame);
        if (status != 0u)
            InterlockedAdd(counts[3u + status], 1u);
    } else {
        uint slot = pt_cache_lookup(key, entries);
        if (slot == entries)
            InterlockedAdd(counts[7], 1u);
        else if (!pt_cache_accumulate(slot, vertex.radiance))
            InterlockedAdd(counts[8], 1u);
    }
}
