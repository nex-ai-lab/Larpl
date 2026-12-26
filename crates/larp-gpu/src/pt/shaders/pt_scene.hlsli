#ifndef PT_SCENE_HLSLI
#define PT_SCENE_HLSLI

#define PT_SHARED_SUN_HELPER
#include "pt_common.hlsli"

// Explicit hit-core return statuses (never guess 0.3 albedo on UNKNOWN/INVALID).
static const uint PT_STATUS_HIT     = 0u;
static const uint PT_STATUS_MISS    = 1u;
static const uint PT_STATUS_UNKNOWN = 2u;
static const uint PT_STATUS_INVALID = 3u;

// Slot metadata kinds & residency flags published by CPU before GPU indexing.
static const uint PT_SLOT_KIND_INVALID    = 0u;
static const uint PT_SLOT_KIND_RAW_BUFFER = 1u;
static const uint PT_SLOT_KIND_TEX2D      = 2u;
static const uint PT_SLOT_KIND_TYPED_UINT = 3u;
static const uint PT_SLOT_FLAG_RESIDENT   = 1u;

// Hit record layout (116 bytes = 29 dwords per record).
static const uint PT_HIT_RECORD_BYTES = 116u;
// Early-return / special layouts in dw1 that are rejected cleanly.
static const uint PT_HIT_SPECIAL_LAYOUT_MASK = 0x138u;
// Corner 0<->2 winding swap flag (dw1 bit 6 / build stride bit 15 parity).
static const uint PT_HIT_CORNER_SWAP_BIT = 0x40u;
// dw6 value selecting packed format-53 index decode in the ordinary path.
static const uint PT_HIT_PACKED_53_TAG = 0x80000000u;
static const uint PT_HIT_SLOT_MASK = 0x07FFFFFFu;
static const uint PT_HIT_CONTRIBUTION_MASK = 0x3FFFu;
static const uint PT_HIT_NO_MATERIAL_BIN = 0x3FFu;
static const uint PT_HIT_KEEPS_MATERIAL_MASK = 0x2C000u;

static const uint PT_UNKNOWN_RECORD_RANGE  = 0u;
static const uint PT_UNKNOWN_BIN_OR_FLAGS  = 1u;
static const uint PT_UNKNOWN_GEOMETRY_SLOT = 2u;
static const uint PT_UNKNOWN_INDEX_RANGE   = 3u;
static const uint PT_UNKNOWN_VERTEX_RANGE  = 4u;
static const uint PT_UNKNOWN_MATERIAL_RANGE = 5u;
static const uint PT_UNKNOWN_NO_TEXTURES   = 6u;
static const uint PT_UNKNOWN_TEXTURE_SLOT  = 7u;
static const uint PT_UNKNOWN_ALPHA         = 8u;
static const uint PT_UNKNOWN_LIGHT_RAY     = 9u;
static const uint PT_UNKNOWN_SLOT_MISSING  = 10u;
static const uint PT_UNKNOWN_SLOT_STALE    = 11u;
static const uint PT_UNKNOWN_SLOT_KIND     = 12u;
static const uint PT_UNKNOWN_REASONS       = 13u;

static const uint PT_OOB_PLAIN_IB          = 0u;
static const uint PT_OOB_PACKED53_TRI      = 1u;
static const uint PT_OOB_PACKED53_BLK      = 2u;
static const uint PT_OOB_NONINDEXED        = 3u;
static const uint PT_OOB_NULL_IB           = 4u;
static const uint PT_OOB_P53_F_GT_LEN      = 5u;
static const uint PT_OOB_P53_PRIM_GE_WORDS = 6u;
static const uint PT_OOB_P53_PRIM_GT_CAP   = 7u;
static const uint PT_OOB_P53_WORDS_GT_CAP  = 8u;
static const uint PT_OOB_SUBCASES          = 9u;

static uint pt_unknown_reason = PT_UNKNOWN_REASONS;
static uint pt_unknown_slot = PT_UNKNOWN_REASONS;
static uint pt_oob_subcase = PT_OOB_SUBCASES;

uint PtUnknown(uint reason) {
    pt_unknown_reason = reason;
    return PT_STATUS_UNKNOWN;
}

uint PtInvalid(uint reason) {
    pt_unknown_reason = reason;
    return PT_STATUS_INVALID;
}

uint PtIndexOob(uint subcase) {
    pt_oob_subcase = subcase;
    return PtInvalid(PT_UNKNOWN_INDEX_RANGE);
}
// dw1 bit 8 indicating alpha-cutout candidate evaluation is required.
static const uint PT_HIT_ALPHA_TEST_BIT = 0x1000u;

// Positions pool missing sentinel (matches pt_irradiance_cache.hlsli).
static const uint PT_POSITIONS_MISSING = 0x7FFF0000u;

// Per-bin diagnostic counters (16 bins x 10 counters = 160 dwords in pt_diag UAV).
static const uint PT_DIAG_BINS           = 16u;
static const uint PT_DIAG_STRIDE         = 10u;
static const uint PT_DIAG_ATTEMPTED      = 0u;
static const uint PT_DIAG_SUCCEEDED      = 1u;
static const uint PT_DIAG_ALPHA_ACCEPTED = 2u;
static const uint PT_DIAG_ALPHA_REJECTED = 3u;
static const uint PT_DIAG_INVALID        = 4u;
static const uint PT_DIAG_UNKNOWN        = 5u;
static const uint PT_DIAG_STALE          = 6u;
static const uint PT_DIAG_WRONG_KIND     = 7u;
static const uint PT_DIAG_MISSING        = 8u;
static const uint PT_DIAG_OOB            = 9u;

// Scene metadata cbuffer (b1, space1).
cbuffer PtSceneMeta : register(b1, space1) {
    uint  pt_hit_record_count;
    uint  pt_slot_meta_count;
    uint  pt_material_buf_slot;
    uint  pt_pc_light_count;
    float pt_near_radius;
    float pt_far_overlap_scale;
    uint  pt_probe_mode;
    uint  pt_diag_enabled;
    uint  pt_exposure_word_offset;
    uint  pt_scene_flags;
    uint  pt_ic_consts_slot;
    uint  pt_ic_table_slot;
    uint  pt_ic_sh_slot;
    uint  pt_ic_depth_slot;
    uint  pt_sun_light_slot;
    uint  pt_sun_scale_slot;
    uint  pt_sun_clouds_slot;
    uint  pt_sun_air_slot;
    float pt_sky_r;
    float pt_sky_g;
    float pt_sky_b;
    uint  pt_scene_pad0;
    uint  pt_scene_pad1;
    uint  pt_scene_pad2;
    uint4 pt_supported_bins[8];
#ifdef PT_REUSE_META
    float3 pt_eye;              uint pt_serial;
    float3 pt_prev_eye;         uint pt_prev_serial;
    float3 pt_prev_ray_x;       float pt_prev_jitter_x;
    float3 pt_prev_ray_y;       float pt_prev_jitter_y;
    float3 pt_prev_ray_z;       float pt_cell_width;
    int3   pt_cell_first;       uint pt_prev_light_count;
    int3   pt_cell_shift;       uint pt_prev_cells_serial;
    uint   pt_cache_epoch;      uint pt_cache_entries;
    uint   pt_remap_offset;     uint pt_disturbed_offset;
    uint   pt_disturbed_count;  uint pt_reuse_flags;
    uint2  pt_prev_offset;
#endif
};

static const uint PT_SCENE_FLAG_POSITIONS_NEAR = 1u;
static const uint PT_SCENE_FLAG_POSITIONS_FAR  = 2u;
static const uint PT_SCENE_FLAG_EXPOSURE_BOUND = 4u;
static const uint PT_SCENE_FLAG_LIGHTS_BOUND   = 8u;
static const uint PT_SCENE_FLAG_FULL_ESTIMATOR = 16u;
static const uint PT_SCENE_FLAG_IC_BOUND       = 32u;
static const uint PT_SCENE_FLAG_SKY_FALLBACK   = 64u;
static const uint PT_SCENE_FLAG_SUN_AIR_BOUND  = 128u;
static const uint PT_SCENE_FLAG_PACKED53_SAMPLE = 256u;

RWByteAddressBuffer pt_rt_pool     : register(u2, space1);
RWByteAddressBuffer pt_rt_near     : register(u3, space1);
RWByteAddressBuffer pt_rt_far      : register(u4, space1);
ByteAddressBuffer   pt_hit_records : register(t2, space1);
ByteAddressBuffer   pt_slot_meta   : register(t3, space1);
ByteAddressBuffer   pt_pc_lights   : register(t4, space1);
ByteAddressBuffer   pt_exposure    : register(t5, space1);
RWByteAddressBuffer pt_diag        : register(u5, space1);

SamplerState pt_linear_clamp : register(s0);
SamplerState pt_linear_wrap  : register(s1);

#define PT_SCENE_BINDLESS_ROOT \
    "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), " \
    SCENE_ROOT TEXTURE_ROOT \
    ", UAV(u2, space=1, flags=DATA_VOLATILE)" \
    ", UAV(u3, space=1, flags=DATA_VOLATILE)" \
    ", UAV(u4, space=1, flags=DATA_VOLATILE)" \
    ", CBV(b1, space=1)" \
    ", SRV(t2, space=1, flags=DATA_VOLATILE)" \
    ", SRV(t3, space=1, flags=DATA_VOLATILE)" \
    ", SRV(t4, space=1, flags=DATA_VOLATILE)" \
    ", SRV(t5, space=1, flags=DATA_VOLATILE)" \
    ", UAV(u5, space=1, flags=DATA_VOLATILE)" \
    ", StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP, addressW=TEXTURE_ADDRESS_CLAMP)" \
    ", StaticSampler(s1, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_WRAP, addressV=TEXTURE_ADDRESS_WRAP, addressW=TEXTURE_ADDRESS_WRAP)"

struct HitKey {
    uint partition;
    uint instanceIndex;
    uint instanceID;
    uint contribution;
    uint geometry;
    uint primitive;
};

static HitKey pt_failed_key = (HitKey)0;

struct Surface {
    float3 P;
    float3 Ng;
    float3 Ns;
    float3 baseColor;
    float3 Le;
    float2 uv;
    float  roughness;
    float  metal;
    uint   bin;
};

#ifdef PT_SUN_ALPHA
#define PT_ACTIVE_SLOT_COUNT sun_slot_meta_count
#define PT_ACTIVE_RECORD_COUNT sun_hit_record_count
#else
#define PT_ACTIVE_SLOT_COUNT pt_slot_meta_count
#define PT_ACTIVE_RECORD_COUNT pt_hit_record_count
#endif

void PtDiagAdd(uint bin, uint metric, uint delta) {
#if !defined(PT_SUN_ALPHA) && !defined(PT_REUSE_META) && !defined(PT_NO_BIN_DIAG)
    if (pt_diag_enabled == 0u || delta == 0u) return;
    uint b = min(bin, PT_DIAG_BINS - 1u);
    pt_diag.InterlockedAdd(4u * (b * PT_DIAG_STRIDE + metric), delta);
#endif
}

// Validates a descriptor slot against CPU-published residency, kind, raw_bias, and byte_length.
// NEVER dereferences ResourceDescriptorHeap on failure.
bool PtValidateSlot(uint slot, uint expected_kind, uint bin, out uint raw_bias, out uint byte_length) {
    raw_bias = 0u;
    byte_length = 0u;
    if (slot == 0u || slot >= PT_ACTIVE_SLOT_COUNT) {
        pt_unknown_slot = PT_UNKNOWN_SLOT_MISSING;
        PtDiagAdd(bin, PT_DIAG_MISSING, 1u);
        return false;
    }
    uint3 meta = pt_slot_meta.Load3(12u * slot);
    uint kind = meta.x >> 24u;
    uint sflags = (meta.x >> 16u) & 0xFFu;
    if ((sflags & PT_SLOT_FLAG_RESIDENT) == 0u) {
        pt_unknown_slot = PT_UNKNOWN_SLOT_STALE;
        PtDiagAdd(bin, PT_DIAG_STALE, 1u);
        return false;
    }
    if (kind != expected_kind) {
        pt_unknown_slot = PT_UNKNOWN_SLOT_KIND;
        PtDiagAdd(bin, PT_DIAG_WRONG_KIND, 1u);
        return false;
    }
    raw_bias = meta.y;
    byte_length = meta.z;
    return true;
}

uint PtLoadU16Raw(ByteAddressBuffer buf, uint bias, uint byte_off) {
    uint a = bias + byte_off;
    uint w = buf.Load(a & ~3u);
    return (w >> ((a & 2u) * 8u)) & 0xFFFFu;
}

bool PtBinSupported(uint raw_bin) {
    if (raw_bin >= 1024u) return false;
    uint word = pt_supported_bins[raw_bin >> 7u][(raw_bin >> 5u) & 3u];
    return ((word >> (raw_bin & 31u)) & 1u) != 0u;
}

bool PtResolveRecordOffset(HitKey k, out uint rec_off, out uint raw_bin, out uint diag_bin) {
    rec_off = 0u;
    raw_bin = PT_HIT_NO_MATERIAL_BIN;
    diag_bin = PT_DIAG_BINS - 1u;
    uint high = (k.contribution >> 24u) | (k.geometry >> 24u);
    uint idx = (k.contribution & PT_HIT_CONTRIBUTION_MASK) + (k.geometry & 0x00FFFFFFu);
    if (high != 0u || idx >= PT_ACTIVE_RECORD_COUNT) {
        PtDiagAdd(diag_bin, PT_DIAG_OOB, 1u);
        PtDiagAdd(diag_bin, PT_DIAG_INVALID, 1u);
        pt_unknown_reason = PT_UNKNOWN_RECORD_RANGE;
        return false;
    }
    rec_off = PT_HIT_RECORD_BYTES * idx;
    uint dw0 = pt_hit_records.Load(rec_off);
    raw_bin = dw0 >> 22u;
    diag_bin = min(raw_bin, PT_DIAG_BINS - 1u);
    return true;
}

bool PtLoadTypedUint(uint slot, uint element, uint bin, out uint value) {
    value = 0u;
    uint element_bytes, byte_length;
    if (!PtValidateSlot(slot, PT_SLOT_KIND_TYPED_UINT, bin, element_bytes, byte_length)) return false;
    if (element >= byte_length / max(element_bytes, 1u)) {
        PtDiagAdd(bin, PT_DIAG_OOB, 1u);
        return false;
    }
    Buffer<uint> typed = ResourceDescriptorHeap[NonUniformResourceIndex(slot)];
    value = typed.Load(element);
    return true;
}

uint PtPacked53TriangleFailure(uint F, uint ib_len, uint primitive, uint words) {
    if (F > ib_len) return PT_OOB_P53_F_GT_LEN;
    if (primitive >= words) return PT_OOB_P53_PRIM_GE_WORDS;
    if (primitive >= (ib_len - F) / 4u) return PT_OOB_P53_PRIM_GT_CAP;
    return PT_OOB_SUBCASES;
}

uint PtDecodeIndices(uint ib_slot, uint dw1, uint dw6, uint primitive, uint bin, out uint3 verts) {
    verts = uint3(0u, 0u, 0u);
    pt_oob_subcase = PT_OOB_SUBCASES;
    bool swap_corners = (dw1 & PT_HIT_CORNER_SWAP_BIT) != 0u;
    if ((dw6 & PT_HIT_PACKED_53_TAG) != 0u) {
        uint ib_bias, ib_len;
        if (!PtValidateSlot(ib_slot, PT_SLOT_KIND_RAW_BUFFER, bin, ib_bias, ib_len)) {
            return PtUnknown(PT_UNKNOWN_GEOMETRY_SLOT);
        }
        ByteAddressBuffer ib = ResourceDescriptorHeap[NonUniformResourceIndex(ib_slot)];
        if (ib_len < 12u) {
            PtDiagAdd(bin, PT_DIAG_OOB, 1u);
            return PtIndexOob(PT_OOB_NULL_IB);
        }
        uint2 hdr = ib.Load2(ib_bias);
        uint blocks = hdr.x & 0x1FFFFu;
        uint words = hdr.y;
        uint F = 12u + 16u * blocks;
        uint triangle_failure = PtPacked53TriangleFailure(F, ib_len, primitive, words);
        if (triangle_failure != PT_OOB_SUBCASES) {
            PtDiagAdd(bin, PT_DIAG_OOB, 1u);
            return PtIndexOob(triangle_failure);
        }
        uint T = ib.Load(ib_bias + F + 4u * primitive);
        uint blk = T >> 21u;
        if (blk >= blocks || (blk + 1u) > (ib_len - 12u) / 16u) {
            PtDiagAdd(bin, PT_DIAG_OOB, 1u);
            return PtIndexOob(PT_OOB_PACKED53_BLK);
        }
        uint2 d = ib.Load2(ib_bias + 12u + 16u * blk);
        uint base = (((d.x >> 14u) & 1u) << 16u) | (d.y & 0xFFFFu);
        uint c0 = T & 0x7Fu;
        uint c1 = (T >> 7u) & 0x7Fu;
        uint c2 = (T >> 14u) & 0x7Fu;
        if (swap_corners) {
            uint tmp = c0; c0 = c2; c2 = tmp;
        }
        if (words > (ib_len - F) / 4u) {
            PtDiagAdd(bin, PT_DIAG_OOB, 1u);
            return PtIndexOob(PT_OOB_P53_WORDS_GT_CAP);
        }
        uint idx_base = F + 4u * words;
        uint avail_u16 = (ib_len - idx_base) / 2u;
        if (base + c0 >= avail_u16 || base + c1 >= avail_u16 || base + c2 >= avail_u16) {
            PtDiagAdd(bin, PT_DIAG_OOB, 1u);
            return PtIndexOob(PT_OOB_PACKED53_BLK);
        }
        verts = uint3(
            PtLoadU16Raw(ib, ib_bias, idx_base + 2u * (base + c0)),
            PtLoadU16Raw(ib, ib_bias, idx_base + 2u * (base + c1)),
            PtLoadU16Raw(ib, ib_bias, idx_base + 2u * (base + c2))
        );
        return PT_STATUS_HIT;
    }

    uint first_idx = dw6 & 0x7FFFFFFFu;
    bool overflow = primitive > 0x2AAAAAA9u || first_idx > (0x7FFFFFFDu - 3u * primitive);
    if (ib_slot == 0u) {
        if (overflow) {
            PtDiagAdd(bin, PT_DIAG_OOB, 1u);
            return PtIndexOob(PT_OOB_NONINDEXED);
        }
        uint i0 = first_idx + 3u * primitive;
        verts = swap_corners ? uint3(i0 + 2u, i0 + 1u, i0) : uint3(i0, i0 + 1u, i0 + 2u);
        return PT_STATUS_HIT;
    }
    if (overflow) {
        PtDiagAdd(bin, PT_DIAG_OOB, 1u);
        return PtIndexOob(PT_OOB_PLAIN_IB);
    }
    uint i0 = first_idx + 3u * primitive;
    uint3 at = swap_corners ? uint3(i0 + 2u, i0 + 1u, i0) : uint3(i0, i0 + 1u, i0 + 2u);
    pt_unknown_slot = PT_UNKNOWN_REASONS;
    uint element_bytes, byte_length;
    if (!PtValidateSlot(ib_slot, PT_SLOT_KIND_TYPED_UINT, bin, element_bytes, byte_length)) {
        return PtUnknown(PT_UNKNOWN_GEOMETRY_SLOT);
    }
    if (element_bytes == 0u || byte_length == 0u) {
        PtDiagAdd(bin, PT_DIAG_OOB, 1u);
        return PtIndexOob(PT_OOB_NULL_IB);
    }
    uint max_elems = byte_length / element_bytes;
    if (at.x >= max_elems || at.y >= max_elems || at.z >= max_elems) {
        PtDiagAdd(bin, PT_DIAG_OOB, 1u);
        return PtIndexOob(PT_OOB_PLAIN_IB);
    }
    Buffer<uint> typed = ResourceDescriptorHeap[NonUniformResourceIndex(ib_slot)];
    verts = uint3(typed.Load(at.x), typed.Load(at.y), typed.Load(at.z));
    return PT_STATUS_HIT;
}

float3 PtDecode101010Normal(uint word) {
    float3 c = float3(
        float(word & 0x3FFu),
        float((word >> 10u) & 0x3FFu),
        float((word >> 20u) & 0x3FFu)
    );
    return c * (2.0 / 1023.0) - 1.0;
}

float3 PtDecodeOct10Normal(uint word) {
    float2 oct = float2(float(word & 0x3FFu), float((word >> 10u) & 0x3FFu)) * (2.0 / 1023.0) - 1.0;
    float3 n = float3(oct, 1.0 - abs(oct.x) - abs(oct.y));
    float t = saturate(-n.z);
    n.xy += select(n.xy >= 0.0, -t, t);
    return n;
}

float3 PtDecodeOct8Normal(uint word) {
    float2 oct = float2(float(word & 0xFFu), float((word >> 8u) & 0xFFu)) * (2.0 / 255.0) - 1.0;
    float3 n = float3(oct, 1.0 - abs(oct.x) - abs(oct.y));
    float t = saturate(-n.z);
    n.xy += select(n.xy >= 0.0, -t, t);
    return n;
}

float3 PtDecodeTaggedOctNormal(uint word) {
    return (word & 0x80000000u) != 0u ? PtDecodeOct10Normal(word) : PtDecodeOct8Normal(word);
}

// Exact dw7-dw12 normal branches matching disassembled standard resolve.
bool PtDecodeVertexNormal(
    ByteAddressBuffer vb,
    uint vb_bias,
    uint vb_len,
    uint dw5,
    uint dw7,
    uint dw8,
    uint dw9,
    uint dw10,
    uint dw11,
    uint dw12,
    uint vertex,
    uint bin,
    out float3 n_obj
) {
    n_obj = float3(0.0, 0.0, 1.0);
    if (dw12 != 0u || (dw12 == 0u && dw5 == 0u && dw11 == 0u)) {
        uint off = dw9 + vertex * dw10;
        if (off + 4u > vb_len) {
            PtDiagAdd(bin, PT_DIAG_OOB, 1u);
            return false;
        }
        n_obj = PtDecode101010Normal(vb.Load(vb_bias + off));
        return true;
    }
    if (dw5 != 0u) {
        uint w;
        if (!PtLoadTypedUint(dw5, (dw7 + vertex) * dw8, bin, w)) {
            return false;
        }
        n_obj = (dw11 == 2u) ? PtDecodeTaggedOctNormal(w) : PtDecodeOct10Normal(w);
        return true;
    }
    if (dw11 == 1u) {
        n_obj = float3(0.0, 0.0, 1.0);
        return true;
    }
    uint off = dw9 + vertex * dw10;
    if (off + 4u > vb_len) {
        PtDiagAdd(bin, PT_DIAG_OOB, 1u);
        return false;
    }
    n_obj = PtDecodeTaggedOctNormal(vb.Load(vb_bias + off));
    return true;
}

// Exact VB+12 UV0 header decode matching standard resolve 2536-2827.
bool PtDecodeVertexUV0(
    ByteAddressBuffer vb,
    uint vb_bias,
    uint vb_len,
    uint vertex,
    uint bin,
    out float2 uv
) {
    uv = float2(0.0, 0.0);
    if (vb_len < 16u) {
        PtDiagAdd(bin, PT_DIAG_OOB, 1u);
        return false;
    }
    uint H = vb.Load(vb_bias + 12u);
    uint base_off = (H >> 7u) & 0x01FFFFFCu;
    uint stride = (H >> 3u) & 60u;
    uint addr = base_off + vertex * stride;
    if ((H & 15u) == 2u) {
        if (addr + 8u > vb_len) {
            PtDiagAdd(bin, PT_DIAG_OOB, 1u);
            return false;
        }
        uv = asfloat(vb.Load2(vb_bias + addr));
        return true;
    }
    if (addr + 4u > vb_len || vb_len < 128u) {
        PtDiagAdd(bin, PT_DIAG_OOB, 1u);
        return false;
    }
    uint packed = vb.Load(vb_bias + addr);
    int sx = (int(packed << 16u)) >> 16;
    int sy = int(packed) >> 16;
    float scale = asfloat(vb.Load(vb_bias + 124u));
    uv = clamp(float2(float(sx), float(sy)) * (1.0 / 32767.0), -1.0, 1.0) * scale;
    return true;
}

// Geometric normal from pinned positions pool (reusing verified rt_pool layout).
bool PtGeometricNormal(HitKey k, float3x4 worldToObject, float3 ray_dir, out float3 Ng) {
    Ng = -ray_dir;
    bool has_pos = (k.partition == 0u)
        ? ((pt_scene_flags & PT_SCENE_FLAG_POSITIONS_NEAR) != 0u)
        : ((pt_scene_flags & PT_SCENE_FLAG_POSITIONS_FAR) != 0u);
    if (!has_pos) return false;
    uint at = (k.partition == 0u)
        ? pt_rt_near.Load(4u * k.instanceIndex)
        : pt_rt_far.Load(4u * k.instanceIndex);
    if (at >= PT_POSITIONS_MISSING) return false;
    uint geometries = pt_rt_pool.Load(at);
    if (k.geometry >= geometries) return false;
    uint tri_at = pt_rt_pool.Load(at + 4u * (k.geometry + 1u)) + k.primitive;
    if (tri_at >= pt_rt_pool.Load(at + 4u * (geometries + 1u))) return false;
    uint corner = at + 4u * (geometries + 2u) + 36u * tri_at;
    float3 a = asfloat(pt_rt_pool.Load3(corner));
    float3 b = asfloat(pt_rt_pool.Load3(corner + 12u));
    float3 c = asfloat(pt_rt_pool.Load3(corner + 24u));
    float3 n = mul(cross(b - a, c - a), (float3x3)worldToObject);
    float len = length(n);
    if (!(len > 1e-20) || !all(isfinite(n))) return false;
    n /= len;
    Ng = dot(n, ray_dir) > 0.0 ? -n : n;
    return true;
}

// Evaluates alpha cutout for non-opaque triangle candidates inside RayQuery::Proceed().
// Returns PT_STATUS_HIT (accept), PT_STATUS_MISS (reject), PT_STATUS_UNKNOWN, or PT_STATUS_INVALID.
uint AlphaCandidate(HitKey k, float2 bary, float coneWidth) {
    uint rec_off, raw_bin, bin;
    if (!PtResolveRecordOffset(k, rec_off, raw_bin, bin)) {
        return PT_STATUS_INVALID;
    }
    if ((pt_hit_records.Load(rec_off) & 0x3DA00u) != 0u) {
        PtDiagAdd(bin, PT_DIAG_ALPHA_REJECTED, 1u);
        return PT_STATUS_MISS;
    }
    uint4 r0 = pt_hit_records.Load4(rec_off + 0u);
    uint4 r1 = pt_hit_records.Load4(rec_off + 16u);
    uint4 r3 = pt_hit_records.Load4(rec_off + 48u);
    uint4 r4 = pt_hit_records.Load4(rec_off + 64u);
    uint4 r5 = pt_hit_records.Load4(rec_off + 80u);

    uint dw1 = r0.y;
    if ((dw1 & PT_HIT_SPECIAL_LAYOUT_MASK) != 0u) {
        PtDiagAdd(bin, PT_DIAG_UNKNOWN, 1u);
        return PT_STATUS_UNKNOWN;
    }
    uint alpha_slot = r3.y & PT_HIT_SLOT_MASK; // dw13
    float threshold = asfloat(r5.y); // dw21
    if (alpha_slot == 0u || !isfinite(threshold)) {
        PtDiagAdd(bin, PT_DIAG_UNKNOWN, 1u);
        return PT_STATUS_UNKNOWN;
    }
    uint ib_slot = r0.w & PT_HIT_SLOT_MASK;
    uint vb_slot = r1.x & PT_HIT_SLOT_MASK;
    uint vb_bias, vb_len, tex_bias, tex_len;
    if (!PtValidateSlot(vb_slot, PT_SLOT_KIND_RAW_BUFFER, bin, vb_bias, vb_len)
        || !PtValidateSlot(alpha_slot, PT_SLOT_KIND_TEX2D, bin, tex_bias, tex_len))
    {
        PtDiagAdd(bin, PT_DIAG_UNKNOWN, 1u);
        return PT_STATUS_UNKNOWN;
    }
    ByteAddressBuffer vb = ResourceDescriptorHeap[NonUniformResourceIndex(vb_slot)];
    uint3 verts;
    uint indexed = PtDecodeIndices(ib_slot, dw1, r1.z, k.primitive, bin, verts);
    if (indexed != PT_STATUS_HIT) {
        PtDiagAdd(bin, indexed == PT_STATUS_UNKNOWN ? PT_DIAG_UNKNOWN : PT_DIAG_INVALID, 1u);
        return indexed;
    }
    float2 uv0, uv1, uv2;
    if (!PtDecodeVertexUV0(vb, vb_bias, vb_len, verts.x, bin, uv0)
        || !PtDecodeVertexUV0(vb, vb_bias, vb_len, verts.y, bin, uv1)
        || !PtDecodeVertexUV0(vb, vb_bias, vb_len, verts.z, bin, uv2))
    {
        PtDiagAdd(bin, PT_DIAG_INVALID, 1u);
        return PT_STATUS_INVALID;
    }
    float w0 = 1.0 - bary.x - bary.y;
    float2 uv = uv0 * w0 + uv1 * bary.x + uv2 * bary.y;
    // Transform UV by dw17-dw20 (scale.xy in dw17-18, bias.xy in dw19-20).
    float2 scale = asfloat(uint2(r4.y, r4.z));
    float2 bias  = asfloat(uint2(r4.w, r5.x));
    float2 uv_alpha = uv * scale + bias;
#ifdef PT_SUN_ALPHA
    float mip = 0.0;
#else
    float mip = clamp(log2(max(coneWidth * 64.0, 1.0)), 0.0, 8.0);
#endif
    Texture2D<float4> alpha_tex = ResourceDescriptorHeap[NonUniformResourceIndex(alpha_slot)];
    float alpha = alpha_tex.SampleLevel(pt_linear_wrap, uv_alpha, mip).a;
    if (alpha >= threshold) {
        PtDiagAdd(bin, PT_DIAG_ALPHA_ACCEPTED, 1u);
        return PT_STATUS_HIT;
    }
    PtDiagAdd(bin, PT_DIAG_ALPHA_REJECTED, 1u);
    return PT_STATUS_MISS;
}

// Loads decoded surface attributes (Ns, UV, baseColor, roughness, metal, Le, bin)
// from a committed hit without ever guessing 0.3 albedo on unsupported bins.
uint LoadTriangle(HitKey k, float2 bary, float3x4 worldToObject, out Surface s) {
    s = (Surface)0;
    s.roughness = 0.7;
    pt_unknown_slot = PT_UNKNOWN_REASONS;
    pt_oob_subcase = PT_OOB_SUBCASES;
    uint rec_off, raw_bin, bin;
    if (!PtResolveRecordOffset(k, rec_off, raw_bin, bin)) {
        return PT_STATUS_INVALID;
    }
    s.bin = raw_bin;
    PtDiagAdd(bin, PT_DIAG_ATTEMPTED, 1u);

    if (!PtBinSupported(raw_bin)) {
        PtDiagAdd(bin, PT_DIAG_UNKNOWN, 1u);
        return PtUnknown(PT_UNKNOWN_BIN_OR_FLAGS);
    }

    uint4 r0 = pt_hit_records.Load4(rec_off + 0u);  // dw0..dw3
    uint4 r1 = pt_hit_records.Load4(rec_off + 16u); // dw4..dw7
    uint4 r2 = pt_hit_records.Load4(rec_off + 32u); // dw8..dw11
    uint4 r3 = pt_hit_records.Load4(rec_off + 48u); // dw12..dw15
    uint4 r4 = pt_hit_records.Load4(rec_off + 64u); // dw16..dw19

    uint dw1 = r0.y;
    bool no_material = (r0.x >> 22u) == PT_HIT_NO_MATERIAL_BIN && (r0.x & PT_HIT_KEEPS_MATERIAL_MASK) == 0u;
    if ((dw1 & PT_HIT_SPECIAL_LAYOUT_MASK) != 0u || no_material) {
        PtDiagAdd(bin, PT_DIAG_UNKNOWN, 1u);
        return PtUnknown(PT_UNKNOWN_BIN_OR_FLAGS);
    }

    uint ib_slot = r0.w & PT_HIT_SLOT_MASK; // dw3
    uint vb_slot = r1.x & PT_HIT_SLOT_MASK; // dw4
    uint alt_vb  = r1.y & PT_HIT_SLOT_MASK; // dw5
    uint dw6     = r1.z;
    uint vb_bias, vb_len;
    if (!PtValidateSlot(vb_slot, PT_SLOT_KIND_RAW_BUFFER, bin, vb_bias, vb_len)) {
        PtDiagAdd(bin, PT_DIAG_UNKNOWN, 1u);
        return PtUnknown(PT_UNKNOWN_GEOMETRY_SLOT);
    }

    ByteAddressBuffer vb = ResourceDescriptorHeap[NonUniformResourceIndex(vb_slot)];
    uint3 verts;
    uint indexed = PtDecodeIndices(ib_slot, dw1, dw6, k.primitive, bin, verts);
    if (indexed != PT_STATUS_HIT) {
        PtDiagAdd(bin, indexed == PT_STATUS_UNKNOWN ? PT_DIAG_UNKNOWN : PT_DIAG_INVALID, 1u);
        return indexed;
    }

    float3 n0, n1, n2;
    if (!PtDecodeVertexNormal(vb, vb_bias, vb_len, alt_vb, r1.w, r2.x, r2.y, r2.z, r2.w, r3.x, verts.x, bin, n0)
        || !PtDecodeVertexNormal(vb, vb_bias, vb_len, alt_vb, r1.w, r2.x, r2.y, r2.z, r2.w, r3.x, verts.y, bin, n1)
        || !PtDecodeVertexNormal(vb, vb_bias, vb_len, alt_vb, r1.w, r2.x, r2.y, r2.z, r2.w, r3.x, verts.z, bin, n2))
    {
        PtDiagAdd(bin, PT_DIAG_UNKNOWN, 1u);
        return PtUnknown(pt_unknown_slot == PT_UNKNOWN_REASONS
            ? PT_UNKNOWN_VERTEX_RANGE : PT_UNKNOWN_GEOMETRY_SLOT);
    }

    float2 uv0, uv1, uv2;
    if (!PtDecodeVertexUV0(vb, vb_bias, vb_len, verts.x, bin, uv0)
        || !PtDecodeVertexUV0(vb, vb_bias, vb_len, verts.y, bin, uv1)
        || !PtDecodeVertexUV0(vb, vb_bias, vb_len, verts.z, bin, uv2))
    {
        PtDiagAdd(bin, PT_DIAG_UNKNOWN, 1u);
        return PtUnknown(pt_unknown_slot == PT_UNKNOWN_REASONS
            ? PT_UNKNOWN_VERTEX_RANGE : PT_UNKNOWN_GEOMETRY_SLOT);
    }

    float w0 = 1.0 - bary.x - bary.y;
    s.uv = uv0 * w0 + uv1 * bary.x + uv2 * bary.y;
    float3 n_obj = n0 * w0 + n1 * bary.x + n2 * bary.y;
    float3 n_world = mul(n_obj, (float3x3)worldToObject);
    float n_len = length(n_world);
    if (!(n_len > 1e-12) || !all(isfinite(n_world))) {
        PtDiagAdd(bin, PT_DIAG_INVALID, 1u);
        return PtInvalid(PT_UNKNOWN_VERTEX_RANGE);
    }
    s.Ns = n_world / n_len;

    uint mat_bias, mat_len;
    if (!PtValidateSlot(pt_material_buf_slot, PT_SLOT_KIND_RAW_BUFFER, bin, mat_bias, mat_len)) {
        PtDiagAdd(bin, PT_DIAG_UNKNOWN, 1u);
        return PtUnknown(PT_UNKNOWN_MATERIAL_RANGE);
    }
    uint texture_table = r4.x;
    if (texture_table == 0u) {
        PtDiagAdd(bin, PT_DIAG_UNKNOWN, 1u);
        return PtUnknown(PT_UNKNOWN_NO_TEXTURES);
    }
    if (mat_len < 4u || texture_table > mat_len - 4u) {
        PtDiagAdd(bin, PT_DIAG_OOB, 1u);
        return PtUnknown(PT_UNKNOWN_MATERIAL_RANGE);
    }
    ByteAddressBuffer mat_buf = ResourceDescriptorHeap[pt_material_buf_slot];
    uint base_tex_slot = mat_buf.Load(mat_bias + texture_table) & PT_HIT_SLOT_MASK;
    uint tex_bias, tex_len;
    if (!PtValidateSlot(base_tex_slot, PT_SLOT_KIND_TEX2D, bin, tex_bias, tex_len)) {
        PtDiagAdd(bin, PT_DIAG_UNKNOWN, 1u);
        return PtUnknown(PT_UNKNOWN_TEXTURE_SLOT);
    }
    Texture2D<float4> base_tex = ResourceDescriptorHeap[NonUniformResourceIndex(base_tex_slot)];
    s.baseColor = saturate(base_tex.SampleLevel(pt_linear_wrap, s.uv, 0.0).rgb);
    PtDiagAdd(bin, PT_DIAG_SUCCEEDED, 1u);
    return PT_STATUS_HIT;
}

float PtFarIntervalStart(float3 O, float3 D, float tMin) {
    float overlap = isfinite(pt_far_overlap_scale) && pt_far_overlap_scale > 0.0
        ? pt_far_overlap_scale : 0.92195445; // sqrt(0.85)
    float far_radius = LiveNearRadius() * overlap;
    float far_radius2 = far_radius * far_radius;
    float d2 = dot(O, O);
    if (!isfinite(far_radius2) || !(d2 < far_radius2)) {
        return tMin;
    }
    float along = dot(O, D);
    float disc = along * along + (far_radius2 - d2);
    float exit_t = sqrt(max(disc, 0.0)) - along;
    return max(tMin, exit_t);
}

uint PtTracePartition(
    RaytracingAccelerationStructure scene,
    uint partition,
    float3 O,
    float3 D,
    float tMin,
    float tMax,
    uint mask,
    inout float best_t,
    inout float closest_unknown_t,
    inout HitKey best_key,
    inout float2 best_bary,
    inout float3x4 best_w2o,
    inout bool found_hit
) {
    if (!(tMin < tMax)) return PT_STATUS_MISS;
    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    uint faces = partition == 0u ? RAY_FLAG_CULL_BACK_FACING_TRIANGLES : RAY_FLAG_NONE;
    q.TraceRayInline(scene, faces, mask, MakeRay(O, D, tMin, tMax));
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            float cand_t = q.CandidateTriangleRayT();
            if (cand_t >= best_t) continue;
            HitKey ck;
            ck.partition = partition;
            ck.instanceIndex = q.CandidateInstanceIndex();
            ck.instanceID = q.CandidateInstanceID();
            ck.contribution = q.CandidateInstanceContributionToHitGroupIndex();
            ck.geometry = q.CandidateGeometryIndex();
            ck.primitive = q.CandidatePrimitiveIndex();
            uint st = AlphaCandidate(ck, q.CandidateTriangleBarycentrics(), cand_t * inv_size.y);
            if (st == PT_STATUS_HIT) {
                q.CommitNonOpaqueTriangleHit();
            } else if (st == PT_STATUS_UNKNOWN || st == PT_STATUS_INVALID) {
                closest_unknown_t = min(closest_unknown_t, cand_t);
            }
        }
    }
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        float t = q.CommittedRayT();
        if (t < best_t) {
            best_t = t;
            found_hit = true;
            best_key.partition = partition;
            best_key.instanceIndex = q.CommittedInstanceIndex();
            best_key.instanceID = q.CommittedInstanceID();
            best_key.contribution = q.CommittedInstanceContributionToHitGroupIndex();
            best_key.geometry = q.CommittedGeometryIndex();
            best_key.primitive = q.CommittedPrimitiveIndex();
            best_bary = q.CommittedTriangleBarycentrics();
            best_w2o = q.CommittedWorldToObject3x4();
        }
        return PT_STATUS_HIT;
    }
    return PT_STATUS_MISS;
}

// Queries both near and far TLAS over overlapping intervals and returns the nearest accepted hit.
// An UNKNOWN candidate behind an accepted closer hit is harmless; one in front returns PT_STATUS_UNKNOWN.
uint TraceSurface(float3 O, float3 D, float tMin, float tMax, uint mask, out Surface s) {
    s = (Surface)0;
    float best_t = tMax;
    float closest_unknown_t = tMax + 1.0;
    HitKey best_key = (HitKey)0;
    float2 best_bary = float2(0.0, 0.0);
    float3x4 best_w2o = (float3x4)0;
    bool found_hit = false;

    PtTracePartition(
        near_scene, 0u, O, D, tMin, best_t, mask,
        best_t, closest_unknown_t, best_key, best_bary, best_w2o, found_hit
    );

    if (Has(FAR_BOUND)) {
        float far_start = PtFarIntervalStart(O, D, tMin);
        if (far_start < best_t) {
            PtTracePartition(
                far_scene, 1u, O, D, far_start, best_t, mask,
                best_t, closest_unknown_t, best_key, best_bary, best_w2o, found_hit
            );
        }
    }

    if (closest_unknown_t < best_t) {
        s.P = O + D * closest_unknown_t;
        s.Ng = -D;
        s.Ns = -D;
        return PtUnknown(PT_UNKNOWN_ALPHA);
    }
    if (!found_hit) {
        return PT_STATUS_MISS;
    }

    uint load_status = LoadTriangle(best_key, best_bary, best_w2o, s);
    s.P = O + D * best_t;
    float3 Ng;
    bool has_ng = PtGeometricNormal(best_key, best_w2o, D, Ng);
    if (load_status != PT_STATUS_HIT) {
        pt_failed_key = best_key;
        s.Ng = has_ng ? Ng : -D;
        s.Ns = s.Ng;
        return load_status;
    }
    if (!has_ng) {
        Ng = dot(s.Ns, D) > 0.0 ? -s.Ns : s.Ns;
    }
    s.Ng = Ng;
    if (dot(s.Ns, s.Ng) < 0.0) {
        s.Ns = -s.Ns;
    }
    return PT_STATUS_HIT;
}

bool PtOccludedIn(
    RaytracingAccelerationStructure scene,
    uint partition,
    float3 O,
    float3 D,
    float tMin,
    float tMax,
    uint mask,
    inout bool unknown
) {
    if (!(tMin < tMax)) return false;
    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    uint faces = partition == 0u ? RAY_FLAG_CULL_BACK_FACING_TRIANGLES : RAY_FLAG_NONE;
    q.TraceRayInline(scene, faces, mask, MakeRay(O, D, tMin, tMax));
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            HitKey ck;
            ck.partition = partition;
            ck.instanceIndex = q.CandidateInstanceIndex();
            ck.instanceID = q.CandidateInstanceID();
            ck.contribution = q.CandidateInstanceContributionToHitGroupIndex();
            ck.geometry = q.CandidateGeometryIndex();
            ck.primitive = q.CandidatePrimitiveIndex();
            uint st = AlphaCandidate(ck, q.CandidateTriangleBarycentrics(), q.CandidateTriangleRayT() * inv_size.y);
            if (st == PT_STATUS_HIT) {
                q.CommitNonOpaqueTriangleHit();
            } else if (st == PT_STATUS_UNKNOWN || st == PT_STATUS_INVALID) {
                unknown = true;
            }
        }
    }
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

uint TraceVisibility(float3 O, float3 D, float tMax, uint mask, out float V) {
    V = 1.0;
    if (!(RAY_START < tMax)) return PT_STATUS_HIT;
    bool unknown = false;
    bool occluded = PtOccludedIn(near_scene, 0u, O, D, RAY_START, tMax, mask, unknown);
    if (!occluded && Has(FAR_BOUND)) {
        occluded = PtOccludedIn(far_scene, 1u, O, D, PtFarIntervalStart(O, D, RAY_START), tMax, mask, unknown);
    }
    if (occluded || unknown) V = 0.0;
    return occluded ? PT_STATUS_HIT : unknown ? PT_STATUS_UNKNOWN : PT_STATUS_MISS;
}

#endif // PT_SCENE_HLSLI
