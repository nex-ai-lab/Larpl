#define PT_USES_RESERVOIRS ((PT_LIVE_MODE & 1) != 0)
#define PT_USES_CACHE ((PT_LIVE_MODE & 2) != 0)

#if PT_USES_CACHE
#include "pt_reuse_cache.hlsli"
#else
#include "pt_reuse_live.hlsli"
#endif

#if PT_USES_RESERVOIRS
RWStructuredBuffer<GiReservoir> gi_current : register(u0, space2);
RWStructuredBuffer<LightReservoir> light_current : register(u2, space2);
#else
RWStructuredBuffer<uint> path_radiance : register(u0, space2);
#endif

struct PathLight {
    float3 sun;
    bool has_sun;
    bool has_lights;
    PtIcHandle probes;
    bool has_probes;
    float shaded_from_probes;
    float3 sky;
    bool cached;
    float exposed;
};

struct PathSample {
    float3 radiance;
    float3 trainable;
    float3 dir;
    float3 hit;
    float3 normal;
    bool hit_something;
    bool known;
};

PathLight LightOfTheFrame(float exposed, inout uint counts[STAT_WORDS]) {
    PathLight light = (PathLight)0;
    bool sun_refused = false;
    light.sun = ResolveBounceLiveSun(sun_refused);
    if (sun_refused) counts[STAT_REAL_SUN_REFUSED] += 1u;
    light.has_sun = any(light.sun > 0.0) && dot(to_sun, to_sun) > 0.5;
    light.has_lights = (pt_scene_flags & PT_SCENE_FLAG_LIGHTS_BOUND) != 0u && pt_pc_light_count > 0u;
    if ((pt_scene_flags & PT_SCENE_FLAG_IC_BOUND) != 0u) {
        light.probes = ResolveBindlessIc();
        bool exposure_known = false;
        light.shaded_from_probes = light.probes.valid ? ReadExposureWord(EXPOSURE_SHADED_FROM_CACHE, exposure_known) : 0.0;
        light.has_probes = light.probes.valid && exposure_known;
    }
    float3 sky = float3(pt_sky_r, pt_sky_g, pt_sky_b);
    if ((pt_scene_flags & PT_SCENE_FLAG_SKY_FALLBACK) != 0u && PtFinite3(sky)) light.sky = max(sky, 0.0);
    light.exposed = exposed;
#if PT_USES_CACHE
    light.cached = PtCacheReady();
#endif
    return light;
}

#if PT_USES_RESERVOIRS
bool LocalLightFromCell(Surface hit, float3 V, inout uint state, out float3 value, out bool unknown) {
    static const uint DRAWS = 8u;
    value = 0.0;
    unknown = false;
    uint cell;
    if (!PtCellOf(hit.P + pt_eye, cell)) {
        PtTally(TALLY_CELL_OUTSIDE);
        return false;
    }
    float sum = 0.0;
    float chosen_target = 0.0;
    float chosen_distance = 0.0;
    float3 chosen_value = 0.0;
    float3 chosen_dir = 0.0;
    uint first = NextUint(state) & 1u;
    for (uint i = 0u; i < DRAWS; ++i) {
        LightReservoir offered = light_current[cell * PT_CELL_RESERVOIRS + 2u * i + first];
        if (!(offered.weight > 0.0) || offered.light >= pt_pc_light_count) continue;
        float3 L;
        float apart;
        float3 arriving = PtEvalPcLightRadiance(PtLoadPcLight(pt_pc_lights, offered.light), hit.P, L, apart);
        float NoL = dot(hit.Ns, L);
        if (!(NoL > 0.0) || !(dot(hit.Ng, L) > 0.0) || !any(arriving > 0.0)) continue;
        float3 seen = EvalBSDF(hit, V, L) * arriving * NoL;
        float target = PtBrdfLuma(seen);
        float weight = target * offered.weight;
        if (!(weight > 0.0) || !isfinite(sum + weight)) continue;
        sum += weight;
        if (ToUnit(NextUint(state)) * sum < weight) {
            chosen_target = target;
            chosen_distance = apart;
            chosen_value = seen;
            chosen_dir = L;
        }
    }
    if (!(chosen_target > 0.0)) return true;
    float visible = 1.0;
    float most = max(chosen_distance - 0.05, RAY_START);
    if (most > RAY_START) {
        float3 origin = hit.P + hit.Ng * max(0.015, 0.0018 * length(hit.P));
        if (TraceVisibility(origin, chosen_dir, most, DIFFUSE_MASK, visible) == PT_STATUS_UNKNOWN) {
            unknown = true;
            return true;
        }
    }
    value = chosen_value * (visible * sum / (float(DRAWS) * chosen_target));
    if (any(value > 0.0)) PtTally(TALLY_CELL_LIT);
    return true;
}
#endif

float3 DirectLight(PathLight light, Surface hit, float3 V, inout uint state, inout uint counts[STAT_WORDS]) {
    float3 sum = max(hit.Le, 0.0);
    float NoL = dot(hit.Ns, to_sun);
    if (light.has_sun && NoL > 0.0 && dot(hit.Ng, to_sun) > 0.0) {
        float visible = 0.0;
        float3 origin = hit.P + hit.Ng * max(0.015, 0.0018 * length(hit.P));
        if (TraceVisibility(origin, to_sun, NEAR_RAY, SUN_MASK, visible) == PT_STATUS_UNKNOWN) {
            counts[STAT_REAL_VIS_UNKNOWN] += 1u;
        } else if (visible > 0.0) {
            counts[STAT_REAL_SUN_LIT] += 1u;
            sum += EvalBSDF(hit, V, to_sun) * light.sun * (NoL * visible);
        }
    }
    if (light.has_lights) {
        bool unknown = false;
        float3 local = 0.0;
#if PT_USES_RESERVOIRS
        if (!LocalLightFromCell(hit, V, state, local, unknown)) local = EstimateLocalRIS(hit, V, state, unknown);
#else
        local = EstimateLocalRIS(hit, V, state, unknown);
#endif
        if (unknown) {
            counts[STAT_REAL_VIS_UNKNOWN] += 1u;
        } else if (any(local > 0.0)) {
            counts[STAT_REAL_RIS_LIT] += 1u;
            sum += local;
        }
    }
    return sum;
}

float3 ProbeLight(PathLight light, float3 P, float3 Ng, float3 normal, out bool found) {
    float3 irradiance;
    float3 at = P + Ng * max(0.05, 0.0018 * length(P));
    found = PtSampleBindlessIc(light.probes, at, normal, irradiance);
    return found ? max(light.shaded_from_probes * irradiance * PT_INV_PI, 0.0) : 0.0;
}

bool CachedLight(PathLight light, Surface hit, float3 from, float3 dir, float pdf, out float3 value) {
    value = 0.0;
#if PT_USES_CACHE
    if (!light.cached) return false;
    float reach = length(hit.P - from);
    float cosine = max(dot(hit.Ng, -dir), 1e-3);
    float footprint = reach / sqrt(max(pdf * cosine, 1e-6));
    return PtCacheQuery(PtCacheVertexAt(hit.P + pt_eye, hit.P, hit.Ns, hit.roughness, footprint), value);
#else
    return false;
#endif
}

PathSample TracePath(
    PathLight light,
    PtReceiver r,
    inout uint state,
    inout uint counts[STAT_WORDS],
    inout uint reasons[PT_UNKNOWN_REASONS],
    inout uint oob_subcases[PT_OOB_SUBCASES],
    out Surface hit
) {
    PathSample path = (PathSample)0;
    path.known = true;
    hit = (Surface)0;
    float3 T, B;
    Basis(r.Ns, T, B);
    uint seed_x = NextUint(state);
    uint2 seeds = uint2(seed_x, NextUint(state));
    path.dir = CosineHemisphere(r.Ns, T, B, OwenSobol2(0u, seeds));
    counts[STAT_REAL_TOTAL] += 1u;
    if (dot(path.dir, r.Ng) <= 0.0) {
        counts[STAT_REAL_BELOW_HORIZON] += 1u;
        return path;
    }
    float3 origin = BiasedOrigin(r.P, r.Ng, length(r.P));
    uint status = TraceSurface(origin, path.dir, RAY_START, NEAR_RAY, DIFFUSE_MASK, hit);
    if (status == PT_STATUS_MISS) {
        counts[STAT_REAL_MISS] += 1u;
        path.radiance = light.sky;
        path.trainable = light.sky;
        [branch] if (light.has_probes) {
            float3 irradiance;
            if (PtSampleBindlessIc(light.probes, origin, path.dir, irradiance)) {
                path.radiance = max(light.shaded_from_probes * irradiance * PT_INV_PI, 0.0);
            }
        }
        return path;
    }
    path.hit_something = true;
    path.hit = hit.P;
    path.normal = hit.Ng;
    if (status != PT_STATUS_HIT) {
        path.known = false;
        if (status == PT_STATUS_INVALID) {
            counts[STAT_REAL_INVALID] += 1u;
            RecordReason(pt_unknown_reason, reasons, oob_subcases);
        } else {
            CountUnknown(pt_unknown_reason, counts, reasons, oob_subcases);
        }
        [branch] if (light.has_probes) {
            bool found;
            float3 arriving = ProbeLight(light, hit.P, hit.Ng, hit.Ng, found);
            if (found) {
                counts[STAT_REAL_IC_FALLBACK] += 1u;
                path.radiance = arriving * saturate(bounce_albedo > 0.0 ? bounce_albedo : 0.5);
            }
        }
        return path;
    }
    counts[STAT_REAL_HIT] += 1u;
    float3 direct = DirectLight(light, hit, -path.dir, state, counts);
    float3 cached;
    float pdf = max(dot(path.dir, r.Ns), 0.0) * PT_INV_PI;
    bool from_cache = CachedLight(light, hit, r.P, path.dir, pdf, cached);
    path.trainable = direct + PtDiffuseAlbedo(hit) * cached;
    path.radiance = path.trainable;
    [branch] if (!from_cache && light.has_probes) {
        bool found;
        path.radiance += PtDiffuseAlbedo(hit) * ProbeLight(light, hit.P, hit.Ng, hit.Ns, found);
    }
    if (!PtFinite3(path.radiance)) path.radiance = 0.0;
    path.radiance = max(path.radiance, 0.0);
    return path;
}

#if PT_USES_CACHE
void TrainAtReceiver(PathLight light, PtReceiver r, PathSample path, inout uint state) {
    if (!path.known || (NextUint(state) & 3u) != 0u) return;
    PtCacheTrain(PtCacheVertexAt(r.X, r.P, r.Ns, r.roughness, 0.0), path.trainable, light.exposed, state);
}

bool TileTrainsAtHit(uint2 group) {
    return ((pt_hash(group.x ^ pt_hash(group.y)) + frame_index) & 7u) == 0u;
}

void TrainAtHit(PathLight light, PathSample path, Surface hit, inout uint state) {
    if (!path.known || !path.hit_something) return;
    float3 T, B;
    Basis(hit.Ns, T, B);
    float3 dir = CosineHemisphere(hit.Ns, T, B, WhiteNoise2(state));
    float3 arriving = 0.0;
    if (dot(dir, hit.Ng) > 0.0) {
        Surface next;
        uint status = TraceSurface(BiasedOrigin(hit.P, hit.Ng, length(hit.P)), dir, RAY_START, NEAR_RAY, DIFFUSE_MASK, next);
        if (status == PT_STATUS_MISS) {
            arriving = light.sky;
        } else if (status == PT_STATUS_HIT) {
            uint unreported[STAT_WORDS] = (uint[STAT_WORDS])0;
            float3 cached;
            arriving = DirectLight(light, next, -dir, state, unreported);
            CachedLight(light, next, hit.P, dir, max(dot(dir, hit.Ns), 0.0) * PT_INV_PI, cached);
            arriving += PtDiffuseAlbedo(next) * cached;
        } else {
            return;
        }
    }
    PtCacheTrain(PtCacheVertexAt(hit.P + pt_eye, hit.P, hit.Ns, hit.roughness, 0.0), arriving, light.exposed, state);
}
#endif

[RootSignature(PT_REUSE_SCENE_ROOT)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
#if PT_USES_RESERVOIRS
    if (any(id.xy >= PtHalfSize())) return;
    uint2 px = PtBlockPixel(id.xy, PtBlockOffset());
    uint at = PtHalfIndex(id.xy);
#else
    uint2 px = id.xy;
    if (any(px >= size)) return;
    uint at = px.y * size.x + px.x;
#endif
    PtClearTally();
    uint counts[STAT_WORDS] = (uint[STAT_WORDS])0;
    uint reasons[PT_UNKNOWN_REASONS] = (uint[PT_UNKNOWN_REASONS])0;
    uint oob_subcases[PT_OOB_SUBCASES] = (uint[PT_OOB_SUBCASES])0;

    PathSample path = (PathSample)0;
    bool exposure_known;
    float exposed = ReadExposureWord(EXPOSURE_STOCK_FROM_SHADED, exposure_known);
    PtReceiver r = PtReceiverAt(px);
    bool traced = r.valid && exposure_known;
    if (traced) {
        uint state = SeedPixel(px, frame_index ^ 0x9E3779B9u);
        PathLight light = LightOfTheFrame(exposed, counts);
        Surface hit;
        path = TracePath(light, r, state, counts, reasons, oob_subcases, hit);
#if PT_USES_CACHE
        if (light.cached) {
            TrainAtReceiver(light, r, path, state);
            [branch] if (TileTrainsAtHit(id.xy >> 3u)) TrainAtHit(light, path, hit, state);
        }
#endif
    }

    uint packed = pt_pack_rgb9e5(path.radiance * (1.0 / PT_GI_RADIANCE_SCALE));
#if PT_USES_RESERVOIRS
    GiReservoir fresh = (GiReservoir)0;
    if (traced) {
        fresh.position = path.hit_something ? path.hit + pt_eye : path.dir;
        fresh.normal_oct = path.hit_something ? PtEncodeHitNormal(path.normal) : PT_GI_SKY;
        fresh.radiance = packed;
        float reach;
        float cosine = dot(PtSampleDirection(r.X, fresh, reach), r.Ns);
        fresh.weight = any(path.radiance > 0.0) && cosine > 1e-6 ? PT_PI / cosine : 0.0;
        fresh.count_age_flags = PtPackReceiver(r.Ns, r.roughness, 1u, 0u);
        fresh.seed = asuint(r.z);
    }
    gi_current[at] = fresh;
#else
    path_radiance[at] = packed;
#endif
    if (at == 0u) PtTally(TALLY_INITIAL);
    PtFlushTally();
    FlushCounts(counts, reasons);
    FlushOobSubcases(oob_subcases);
}
