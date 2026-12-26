#include "pt_reuse_cache.hlsli"

[RootSignature(PT_REUSE_SCENE_ROOT)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint slot = id.x + id.y * 65536u;
    if (slot >= pt_cache_entries) return;
    PtClearTally();
#ifdef PT_CLEAR_CACHE
    cache_keys.Store<uint64_t>(slot * 8u, uint64_t(0u));
    cache_accumulated[slot] = 0u;
    cache_resolved[slot] = 0.0;
    if (slot == 0u) {
        cache_keys.Store(pt_cache_entries * 8u, pt_cache_epoch);
        PtTally(TALLY_CACHE_RESET);
    }
#else
    bool exposure_known;
    float exposed = ReadExposureWord(EXPOSURE_STOCK_FROM_SHADED, exposure_known);
    if (exposure_known && PtCacheReady()) PtCacheResolveEntry(slot, exposed);
    if (slot == 0u) {
        PtTally(TALLY_RESOLVE);
        if ((pt_reuse_flags & REUSE_SPLIT) != 0u) pt_diag.Store(4u * SPLIT_SERIAL_WORD, pt_serial);
    }
#endif
    PtFlushTally();
}
