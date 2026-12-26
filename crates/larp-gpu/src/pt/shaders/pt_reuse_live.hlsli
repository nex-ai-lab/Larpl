#ifndef PT_REUSE_LIVE_HLSLI
#define PT_REUSE_LIVE_HLSLI

#define PT_REUSE_META
#include "pt_gi_shared.hlsli"
#include "pt_reservoir.hlsli"

#define PT_REUSE_SCENE_ROOT PT_SCENE_BINDLESS_ROOT ", " PT_REUSE_ROOT ", UAV(u7, space=2, flags=DATA_VOLATILE)"

RWStructuredBuffer<uint> filtered_radiance : register(u7, space2);

static const uint TALLY_CELLS             = 0u;
static const uint TALLY_INITIAL           = 1u;
static const uint TALLY_TEMPORAL          = 2u;
static const uint TALLY_SPATIAL           = 3u;
static const uint TALLY_RESOLVE           = 4u;
static const uint TALLY_WRITE             = 5u;
static const uint TALLY_CACHE_RESET       = 6u;
static const uint TALLY_RESERVOIR_RESET   = 7u;
static const uint TALLY_CACHE_HIT         = 8u;
static const uint TALLY_CACHE_MISS        = 9u;
static const uint TALLY_JACOBIAN_REJECT   = 10u;
static const uint TALLY_STALE_REFUSED     = 11u;
static const uint TALLY_TEMPORAL_REUSED   = 12u;
static const uint TALLY_TEMPORAL_REJECTED = 13u;
static const uint TALLY_TEMPORAL_OCCLUDED = 14u;
static const uint TALLY_SPATIAL_REUSED    = 15u;
static const uint TALLY_SPATIAL_OCCLUDED  = 16u;
static const uint TALLY_LIGHT_REUSED      = 17u;
static const uint TALLY_LIGHT_VANISHED    = 18u;
static const uint TALLY_CELL_LIT          = 19u;
static const uint TALLY_CELL_OUTSIDE      = 20u;
static const uint TALLY_CACHE_TRAINED     = 21u;
static const uint TALLY_CACHE_EVICTED     = 22u;
static const uint TALLY_CACHE_FULL        = 23u;
static const uint TALLY_CACHE_CONTENDED   = 24u;
static const uint TALLY_CACHE_ENTRIES     = 25u;
static const uint TALLY_CACHE_EXPIRED     = 26u;
static const uint TALLY_DIRTY_CELLS       = 27u;
static const uint TALLY_LIT_PIXELS        = 28u;
static const uint TALLY_CACHE_REFUSED     = 29u;
static const uint TALLY_HISTORY_COUNT     = 30u;
static const uint TALLIES                 = 31u;
static const uint SPLIT_SERIAL_WORD       = 32u;
static const uint REUSE_SPLIT              = 2u;

static const uint3 PT_CELL_GRID           = uint3(64u, 64u, 16u);
static const uint PT_CELL_RESERVOIRS      = 16u;
static const uint PT_ALL_CELL_RESERVOIRS  = 64u * 64u * 16u * 16u;
static const uint PT_CELL_DIRTY           = 0x80000000u;
static const uint PT_REUSE_FLAG_ALL_DIRTY = 1u;
static const uint PT_GI_COUNT_LIMIT       = 20u;
static const uint PT_GI_UNSURE_LIMIT      = 4u;
static const uint PT_GI_OLD               = 24u;

static uint pt_tally[TALLIES];

void PtClearTally() {
    [unroll] for (uint i = 0u; i < TALLIES; ++i) pt_tally[i] = 0u;
}

void PtTally(uint index) {
    pt_tally[index] += 1u;
}

void PtFlushTally() {
    [unroll] for (uint i = 0u; i < TALLIES; ++i) {
        uint found = WaveActiveSum(pt_tally[i]);
        if (WaveIsFirstLane() && found != 0u) pt_diag.InterlockedAdd(4u * i, found);
    }
}

struct PtReceiver {
    float3 P;
    float  z;
    float3 X;
    float  roughness;
    float3 Ns;
    bool   valid;
    float3 Ng;
};

PtReceiver PtReceiverAt(uint2 px) {
    PtReceiver r = (PtReceiver)0;
    float depth = DepthAt(px);
    if (IsSky(depth) || LeftOfDivider(px) || gi_override != 0u) return r;
    float4 surface = in_normal.Load(int3(px, 0));
    r.z = LinearZ(depth);
    r.P = Position(px, r.z);
    r.X = r.P + pt_eye;
    r.roughness = saturate(1.0 - surface.x);
    r.Ns = DecodeTitleNormal(surface.yzw);
    r.Ng = GeometricNormal(px, r.z, r.P, r.Ns);
    r.valid = PtFinite3(r.X) && PtFinite3(r.Ns) && r.z > 0.0;
    return r;
}

uint2 PtHalfSize() {
    return (size + 1u) >> 1u;
}

uint2 PtBlockPixel(uint2 block, uint2 offset) {
    return min(block * 2u + offset, size - 1u);
}

uint2 PtBlockOffset() {
    uint phase = frame_index & 3u;
    return uint2((phase ^ (phase >> 1u)) & 1u, phase & 1u);
}

uint PtHalfIndex(uint2 block) {
    return block.y * PtHalfSize().x + block.x;
}

uint PtHalfPixels() {
    return PtHalfSize().x * PtHalfSize().y;
}

struct PtStoredReceiver {
    float3 X;
    float  z;
    float3 N;
    float  roughness;
    uint   count;
    uint   age;
};

uint PtPackReceiver(float3 normal, float roughness, uint count, uint age) {
    uint oct = pt_encode_oct(normal);
    uint coarse = ((oct & 0xFFFFu) * 255u + 32767u) / 65535u | (((oct >> 16u) * 255u + 32767u) / 65535u << 8u);
    uint rough = uint(round(saturate(roughness) * 63.0));
    return min(count, 31u) | (min(age, 31u) << 5u) | (rough << 10u) | (coarse << 16u);
}

PtStoredReceiver PtUnpackReceiver(GiReservoir stored, float3 ray, float3 eye) {
    PtStoredReceiver r;
    uint bits = stored.count_age_flags;
    r.count = bits & 31u;
    r.age = (bits >> 5u) & 31u;
    r.roughness = float((bits >> 10u) & 63u) * (1.0 / 63.0);
    uint coarse = bits >> 16u;
    r.N = pt_decode_oct((coarse & 255u) * 257u | ((coarse >> 8u) * 257u << 16u));
    r.z = asfloat(stored.seed);
    r.X = ray * r.z + eye;
    return r;
}

bool PtSimilar(PtReceiver center, PtStoredReceiver peer) {
    if (peer.count == 0u || !(peer.z > 0.0)) return false;
    float slack = 0.02 + 0.01 * center.z;
    return abs(dot(center.Ng, peer.X - center.X)) <= slack
        && abs(center.z - peer.z) <= 0.02 + 0.1 * center.z
        && dot(center.Ns, peer.N) >= 0.9
        && abs(center.roughness - peer.roughness) <= 0.1;
}

uint PtEncodeHitNormal(float3 normal) {
    uint bits = pt_encode_oct(normal);
    return bits == PT_GI_SKY ? 0x0000FFFFu : bits;
}

float3 PtSampleRadiance(GiReservoir s) {
    return pt_unpack_rgb9e5(s.radiance) * PT_GI_RADIANCE_SCALE;
}

float3 PtSampleDirection(float3 X, GiReservoir s, out float reach) {
    reach = NEAR_RAY;
    if (s.normal_oct == PT_GI_SKY) return s.position;
    float3 delta = s.position - X;
    reach = length(delta);
    return reach > 1e-5 ? delta / reach : 0.0;
}

float3 PtSampleLight(PtReceiver r, GiReservoir s) {
    float reach;
    float3 dir = PtSampleDirection(r.X, s, reach);
    float cosine = dot(r.Ns, dir);
    if (!(cosine > 0.0) || !(dot(r.Ng, dir) > 0.0)) return 0.0;
    if (s.normal_oct != PT_GI_SKY && !(dot(pt_decode_oct(s.normal_oct), dir) < 0.0)) return 0.0;
    return PtSampleRadiance(s) * (cosine * PT_INV_PI);
}

float PtShift(PtStoredReceiver from, PtReceiver to, GiReservoir s) {
    if (s.normal_oct == PT_GI_SKY) return 1.0;
    return pt_reconnection(from.X, to.X, s.position, pt_decode_oct(s.normal_oct));
}

float PtTargetFrom(PtStoredReceiver from, PtReceiver to, GiReservoir s) {
    float jacobian = PtShift(from, to, s);
    float reach;
    float cosine = dot(from.N, PtSampleDirection(from.X, s, reach));
    return jacobian > 0.0 && cosine > 0.0 ? pt_luma(PtSampleRadiance(s)) * cosine * PT_INV_PI / jacobian : 0.0;
}

bool PtSampleVisible(PtReceiver r, GiReservoir s) {
    float3 origin = BiasedOrigin(r.P, r.Ng, r.z);
    float reach;
    float3 dir = PtSampleDirection(origin + pt_eye, s, reach);
    float most = s.normal_oct == PT_GI_SKY ? NEAR_RAY : reach - max(0.05, 0.004 * reach);
    if (!(most > RAY_START)) return true;
    float visible;
    TraceVisibility(origin, dir, most, DIFFUSE_MASK, visible);
    return visible > 0.0;
}

bool PtCellOf(float3 X, out uint cell) {
    int3 at = int3(floor(X / pt_cell_width)) - pt_cell_first;
    cell = 0u;
    if (any(at < 0) || any(at >= int3(PT_CELL_GRID))) return false;
    cell = uint(at.x) + PT_CELL_GRID.x * (uint(at.y) + PT_CELL_GRID.y * uint(at.z));
    return true;
}

#endif
