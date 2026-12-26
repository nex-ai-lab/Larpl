#ifndef PT_GI_SHARED_HLSLI
#define PT_GI_SHARED_HLSLI

#include "pt_scene.hlsli"
#include "pt_brdf.hlsli"

#ifndef PT_NO_STOCK_OUTPUT
Texture2D<float4>   in_stock : register(t2);
RWTexture2D<float4> gi_out   : register(u0);
#endif

static const uint DIFFUSE_MASK = 0xDAu;
static const uint SUN_MASK     = 0xE5u;

static const uint EXPOSURE_STOCK_FROM_SHADED = 4u;
static const uint EXPOSURE_SHADED_FROM_CACHE = 8u;

static const uint STAT_REAL_HIT           = 0u;
static const uint STAT_REAL_MISS          = 1u;
static const uint STAT_REAL_UNKNOWN       = 2u;
static const uint STAT_REAL_FALLBACK      = 3u;
static const uint STAT_REAL_SUN_LIT       = 4u;
static const uint STAT_REAL_RIS_LIT       = 5u;
static const uint STAT_REAL_TOTAL         = 6u;
static const uint STAT_REAL_EXPOSURE      = 7u;
static const uint STAT_REAL_REPLACED      = 8u;
static const uint STAT_REAL_NO_EXPOSURE   = 9u;
static const uint STAT_REAL_INVALID       = 10u;
static const uint STAT_REAL_BELOW_HORIZON = 11u;
static const uint STAT_REAL_VIS_UNKNOWN   = 12u;
static const uint STAT_REAL_IC_FALLBACK   = 13u;
static const uint STAT_REAL_SUN_REFUSED   = 14u;
static const uint STAT_REAL_REASONS       = 16u;
static const uint STAT_REAL_OOB_SUBCASES  = STAT_REAL_REASONS + PT_UNKNOWN_REASONS;

static const uint PT_IC_RESOLUTION      = 1420u;
static const uint PT_IC_CENTRES         = 1428u;
static const uint PT_IC_HALF_HEIGHTS    = 1520u;
static const uint PT_IC_BIASES          = 1588u;
static const uint PT_IC_SCALES_Z        = 1680u;
static const uint PT_IC_INV_ATLAS       = 1748u;
static const uint PT_IC_COUNT           = 1840u;
static const uint PT_IC_MOST            = 5u;
static const uint PT_IC_EMPTY           = 0xFFFFFFFFu;
static const uint PT_IC_SKIPPED         = 1u << 29u;
static const uint PT_IC_RECORD_BYTES    = 56u;
static const float PT_IC_VIS_FLOOR      = 0.001;
static const float PT_IC_LEAST_WEIGHT   = 0.01;

struct PtIcHandle {
    bool valid;
    uint consts_bias;
    uint table_elems;
    uint sh_bias;
    uint sh_len;
};

float ReadExposureWord(uint offset, out bool valid) {
    valid = false;
    if ((pt_scene_flags & PT_SCENE_FLAG_EXPOSURE_BOUND) == 0u) {
        return 1.0;
    }
    float e = asfloat(pt_exposure.Load(pt_exposure_word_offset + offset));
    if (!isfinite(e) || !(e > 0.0) || !(e < 65504.0)) {
        return 1.0;
    }
    valid = true;
    return e;
}

PtIcHandle ResolveBindlessIc() {
    PtIcHandle h = (PtIcHandle)0;
    if ((pt_scene_flags & PT_SCENE_FLAG_IC_BOUND) == 0u) {
        return h;
    }
    uint consts_bias, consts_len;
    uint table_stride, table_len;
    uint sh_bias, sh_len;
    uint depth_bias, depth_len;
    if (!PtValidateSlot(pt_ic_consts_slot, PT_SLOT_KIND_RAW_BUFFER, PT_DIAG_BINS - 1u, consts_bias, consts_len)) return h;
    if (!PtValidateSlot(pt_ic_table_slot, PT_SLOT_KIND_TYPED_UINT, PT_DIAG_BINS - 1u, table_stride, table_len)) return h;
    if (!PtValidateSlot(pt_ic_sh_slot, PT_SLOT_KIND_RAW_BUFFER, PT_DIAG_BINS - 1u, sh_bias, sh_len)) return h;
    if (!PtValidateSlot(pt_ic_depth_slot, PT_SLOT_KIND_TEX2D, PT_DIAG_BINS - 1u, depth_bias, depth_len)) return h;
    if (ic_consts_shift > consts_len || consts_len - ic_consts_shift < PT_IC_COUNT + 4u) return h;
    if (ic_sh_shift >= sh_len) return h;
    h.valid = true;
    h.consts_bias = consts_bias + ic_consts_shift;
    h.table_elems = table_len / max(table_stride, 1u);
    h.sh_bias = sh_bias + ic_sh_shift;
    h.sh_len = sh_len - ic_sh_shift;
    return h;
}

float2 PtIcOctahedral(float3 dir) {
    float3 q = float3(dir.xy, -dir.z);
    float2 a = abs(q.xy);
    float phi = atan2(a.y, max(a.x, 1e-20)) / (0.5 * 3.14159265359);
    float r = sqrt(max(1.0 - abs(q.z), 0.0));
    float2 oct = float2(r - phi * r, phi * r);
    oct = q.z > 0.0 ? 1.0 - oct.yx : oct;
    return select(q.xy < 0.0, -oct, oct);
}

float4 PtIcHalf4(ByteAddressBuffer sh_buf, uint at) {
    uint2 words = sh_buf.Load2(at);
    return float4(f16tof32(words.x), f16tof32(words.x >> 16u), f16tof32(words.y), f16tof32(words.y >> 16u));
}

bool PtSampleBindlessIc(PtIcHandle h, float3 p, float3 n, out float3 irradiance) {
    irradiance = 0.0;
    if (!h.valid) return false;
    ByteAddressBuffer ic_consts = ResourceDescriptorHeap[pt_ic_consts_slot];
    Buffer<uint> ic_table = ResourceDescriptorHeap[pt_ic_table_slot];
    ByteAddressBuffer ic_sh = ResourceDescriptorHeap[pt_ic_sh_slot];
    Texture2D<float> ic_depth = ResourceDescriptorHeap[pt_ic_depth_slot];

    uint count = min(ic_consts.Load(h.consts_bias + PT_IC_COUNT), PT_IC_MOST);
    uint2 res = ic_consts.Load2(h.consts_bias + PT_IC_RESOLUTION);
    if (count == 0u || res.x == 0u || res.y == 0u) return false;

    uint cascade = 0u;
    float4 bias4 = asfloat(ic_consts.Load4(h.consts_bias + PT_IC_BIASES));
    float sz = asfloat(ic_consts.Load(h.consts_bias + PT_IC_SCALES_Z));
    float3 clip = float3(bias4.w * p.xy + bias4.xy, sz * p.z + bias4.z);
    while (any(abs(clip) >= 1.0) && cascade + 1u < count) {
        ++cascade;
        bias4 = asfloat(ic_consts.Load4(h.consts_bias + PT_IC_BIASES + 16u * cascade));
        sz = asfloat(ic_consts.Load(h.consts_bias + PT_IC_SCALES_Z + 16u * cascade));
        clip = float3(bias4.w * p.xy + bias4.xy, sz * p.z + bias4.z);
    }
    if (!all(abs(clip) < 1.0)) return false;

    float2 inv_atlas = asfloat(ic_consts.Load2(h.consts_bias + PT_IC_INV_ATLAS));
    float4 centre4 = asfloat(ic_consts.Load4(h.consts_bias + PT_IC_CENTRES + 16u * cascade));
    float half_h = asfloat(ic_consts.Load(h.consts_bias + PT_IC_HALF_HEIGHTS + 16u * cascade));
    float3 extent = float3(res.x, res.x, res.y);
    float3 grid = extent * (clip * 0.5 + 0.5) - 0.5;
    int3 base = int3(floor(grid));
    float3 f = min(frac(grid), 0.99999994);
    float3 sum = 0.0;
    float total = 0.0;
    for (uint k = 0u; k < 8u; ++k) {
        int3 corner = int3(k >> 2u, (k >> 1u) & 1u, k & 1u);
        int3 cell = base + corner;
        if (any(cell < 0) || any(cell >= int3(extent))) continue;
        uint index = uint(cell.z) + res.y * (uint(cell.y) + res.x * (uint(cell.x) + res.x * cascade));
        if (index >= h.table_elems) continue;
        uint probe = ic_table[index];
        if (probe == PT_IC_EMPTY || (probe & PT_IC_SKIPPED) != 0u) continue;
        uint sh_idx = probe & 0x1FFFFu;
        uint sh_off = sh_idx * PT_IC_RECORD_BYTES;
        if (sh_off + PT_IC_RECORD_BYTES > h.sh_len) continue;

        float3 cell_clip = (float3(cell) + 0.5) / extent * 2.0 - 1.0;
        float3 probe_pos = float3(centre4.w * cell_clip.xy + centre4.xy, half_h * cell_clip.z + centre4.z);
        float3 to_point = p - probe_pos;
        float apart = length(to_point);
        float facing = max(0.0, 0.5 - 0.5 * dot(to_point * rsqrt(max(dot(to_point, to_point), 1e-12)), n));
        facing = facing < 0.2 ? 25.0 * facing * facing * facing : facing;
        float3 near_corner = lerp(1.0 - f, f, float3(corner));
        float weight = facing * near_corner.x * near_corner.y * near_corner.z;
        if (!(weight > 0.0)) continue;

        uint2 tile = uint2(probe & 127u, (probe >> 7u) & 1023u);
        float2 oct = apart > 0.0 ? PtIcOctahedral(to_point / apart) : 0.0;
        float2 uv = (4.0 * oct + 5.0 + 10.0 * float2(tile)) * inv_atlas;
        float2 vf = min(frac(4.0 * oct + 3.5), 0.99999994);
        float4 seen = float4(abs(ic_depth.GatherRed(pt_linear_clamp, uv)) >= apart);
        float visible = max(lerp(lerp(seen.w, seen.z, vf.x), lerp(seen.x, seen.y, vf.x), vf.y), PT_IC_VIS_FLOOR);
        weight *= visible;

        uint at = h.sh_bias + sh_off;
        float4 s0 = PtIcHalf4(ic_sh, at);
        float4 s1 = PtIcHalf4(ic_sh, at + 8u);
        float4 s2 = PtIcHalf4(ic_sh, at + 16u);
        float4 s3 = PtIcHalf4(ic_sh, at + 24u);
        float4 s4 = PtIcHalf4(ic_sh, at + 32u);
        float4 s5 = PtIcHalf4(ic_sh, at + 40u);
        float3 s6 = PtIcHalf4(ic_sh, at + 48u).xyz;
        float3 e = 0.886227548 * s0.xyz
                 + 1.023327708 * (n.x * float3(s0.w, s1.w, s2.w) + n.y * s1.xyz + n.z * s2.xyz)
                 + 0.858085215 * (n.x * n.z * s3.xyz + n.y * n.z * s4.xyz + n.x * n.y * s5.xyz)
                 + 0.429042608 * (n.x * n.x - n.y * n.y) * float3(s3.w, s4.w, s5.w)
                 + (0.743124902 * n.z * n.z - 0.247708291) * s6;
        sum += weight * sqrt(max(e, 0.0));
        total += weight;
    }
    if (!(total >= PT_IC_LEAST_WEIGHT)) return false;
    float3 root = sum / total;
    irradiance = root * root;
    return PtFinite3(irradiance);
}

float3 ResolveBounceLiveSun(out bool refused) {
    refused = false;
    bool has_dir = dot(to_sun, to_sun) > 0.5;
    bool has_live_terms = Has(SUN_LIGHT_BOUND) || Has(SUN_SCALE_BOUND) || Has(SUN_CLOUDS_BOUND);
    bool enabled = has_dir && (Has(BOUNCE_SUN) || any(sun_color > 0.0) || has_live_terms);
    if (!enabled) return 0.0;

    bool terms_valid = true;
    float3 light_rgb = 1.0;
    if (Has(SUN_LIGHT_BOUND)) {
        uint bias, len;
        if (PtValidateSlot(pt_sun_light_slot, PT_SLOT_KIND_RAW_BUFFER, PT_DIAG_BINS - 1u, bias, len)
            && sun_light_shift <= len && len - sun_light_shift >= PT_SUN_LIGHT_RGB + 12u) {
            ByteAddressBuffer buf = ResourceDescriptorHeap[pt_sun_light_slot];
            light_rgb = asfloat(buf.Load3(bias + sun_light_shift + PT_SUN_LIGHT_RGB));
        } else {
            terms_valid = false;
        }
    }
    float scale_factor = 1.0;
    if (Has(SUN_SCALE_BOUND)) {
        uint bias, len;
        if (PtValidateSlot(pt_sun_scale_slot, PT_SLOT_KIND_RAW_BUFFER, PT_DIAG_BINS - 1u, bias, len)
            && sun_scale_shift <= len && len - sun_scale_shift >= PT_SUN_SCALE_FACTOR + 4u) {
            ByteAddressBuffer buf = ResourceDescriptorHeap[pt_sun_scale_slot];
            scale_factor = asfloat(buf.Load(bias + sun_scale_shift + PT_SUN_SCALE_FACTOR));
        } else {
            terms_valid = false;
        }
    }
    float through = 1.0;
    if (Has(SUN_CLOUDS_BOUND)) {
        uint bias, len;
        if (PtValidateSlot(pt_sun_clouds_slot, PT_SLOT_KIND_RAW_BUFFER, PT_DIAG_BINS - 1u, bias, len)
            && sun_clouds_shift <= len && len - sun_clouds_shift >= PT_SUN_CLOUD_VISIBILITY + 4u) {
            ByteAddressBuffer buf = ResourceDescriptorHeap[pt_sun_clouds_slot];
            bool clouds_ok = false;
            through = PtSunThroughCloudsBuf(buf, bias + sun_clouds_shift, clouds_ok);
            terms_valid = terms_valid && clouds_ok;
        } else {
            terms_valid = false;
        }
    }
    float3 live = PtFoldLiveSunColor(
        true, sun_color, Has(SUN_LIGHT_BOUND), light_rgb, Has(SUN_SCALE_BOUND), scale_factor,
        Has(SUN_CLOUDS_BOUND), through, terms_valid, refused
    );
    if (refused) return 0.0;
    if ((pt_scene_flags & PT_SCENE_FLAG_SUN_AIR_BOUND) != 0u) {
        uint bias, len;
        if (PtValidateSlot(pt_sun_air_slot, PT_SLOT_KIND_TEX2D, PT_DIAG_BINS - 1u, bias, len)) {
            Texture1D<float4> air_tex = ResourceDescriptorHeap[pt_sun_air_slot];
            bool air_ok = false;
            float3 air = PtSampleSunAir(air_tex, pt_linear_clamp, air_ok);
            if (!air_ok) {
                refused = true;
                return 0.0;
            }
            live *= air;
        } else {
            refused = true;
            return 0.0;
        }
    }
    if (!PtFinite3(live)) {
        refused = true;
        return 0.0;
    }
    return live;
}

static const uint PT_PACKED53_SAMPLE_AT = 4u * 40u;

void CapturePacked53Failure(HitKey k, uint predicate) {
    uint claimed;
    stats.InterlockedCompareExchange(PT_PACKED53_SAMPLE_AT, 0u, predicate, claimed);
    if (claimed != 0u) return;
    uint index = (k.contribution & PT_HIT_CONTRIBUTION_MASK) + (k.geometry & 0x00FFFFFFu);
    uint record = index * PT_HIT_RECORD_BYTES;
    uint dw1 = pt_hit_records.Load(record + 4u);
    uint dw3 = pt_hit_records.Load(record + 12u);
    uint dw6 = pt_hit_records.Load(record + 24u);
    uint slot = dw3 & PT_HIT_SLOT_MASK;
    uint3 meta = pt_slot_meta.Load3(12u * slot);
    ByteAddressBuffer ib = ResourceDescriptorHeap[NonUniformResourceIndex(slot)];
    uint descriptor_bytes;
    ib.GetDimensions(descriptor_bytes);
    uint2 header = ib.Load2(meta.y);
    stats.Store4(PT_PACKED53_SAMPLE_AT + 4u, uint4(k.partition, k.instanceIndex, k.contribution, k.geometry));
    stats.Store4(PT_PACKED53_SAMPLE_AT + 20u, uint4(k.primitive, index, dw1, dw3));
    stats.Store4(PT_PACKED53_SAMPLE_AT + 36u, uint4(dw6, meta.y, meta.z, header.x));
    stats.Store4(PT_PACKED53_SAMPLE_AT + 52u, uint4(header.y, meta.x, descriptor_bytes, k.instanceID));
}

void RecordReason(
    uint reason,
    inout uint reasons[PT_UNKNOWN_REASONS],
    inout uint oob_subcases[PT_OOB_SUBCASES]
) {
    if (reason < PT_UNKNOWN_REASONS) reasons[reason] += 1u;
    if (reason == PT_UNKNOWN_INDEX_RANGE && pt_oob_subcase < PT_OOB_SUBCASES) {
        oob_subcases[pt_oob_subcase] += 1u;
        if (pt_oob_subcase >= PT_OOB_P53_F_GT_LEN) {
            oob_subcases[PT_OOB_PACKED53_TRI] += 1u;
            [branch] if ((pt_scene_flags & PT_SCENE_FLAG_PACKED53_SAMPLE) != 0u) {
                CapturePacked53Failure(pt_failed_key, pt_oob_subcase);
            }
        }
    }
    bool slot = reason == PT_UNKNOWN_GEOMETRY_SLOT || reason == PT_UNKNOWN_TEXTURE_SLOT;
    if (slot && pt_unknown_slot < PT_UNKNOWN_REASONS) reasons[pt_unknown_slot] += 1u;
}

void CountUnknown(
    uint reason,
    inout uint counts[STAT_WORDS],
    inout uint reasons[PT_UNKNOWN_REASONS],
    inout uint oob_subcases[PT_OOB_SUBCASES]
) {
    counts[STAT_REAL_UNKNOWN] += 1u;
    RecordReason(reason, reasons, oob_subcases);
}

void FlushOobSubcases(uint oob_subcases[PT_OOB_SUBCASES]) {
    [unroll] for (uint s = 0u; s < PT_OOB_SUBCASES; ++s) {
        uint found = WaveActiveSum(oob_subcases[s]);
        if (WaveIsFirstLane() && found != 0u) stats.InterlockedAdd(4u * (STAT_REAL_OOB_SUBCASES + s), found);
    }
}

void FlushCounts(uint counts[STAT_WORDS], uint reasons[PT_UNKNOWN_REASONS]) {
    [unroll] for (uint i = 0u; i <= STAT_REAL_SUN_REFUSED; ++i) {
        counts[i] = WaveActiveSum(counts[i]);
    }
    [unroll] for (uint r = 0u; r < PT_UNKNOWN_REASONS; ++r) {
        uint found = WaveActiveSum(reasons[r]);
        if (WaveIsFirstLane() && found != 0u) stats.InterlockedAdd(4u * (STAT_REAL_REASONS + r), found);
    }
    if (WaveIsFirstLane()) AddCounts(counts);
}

#endif
