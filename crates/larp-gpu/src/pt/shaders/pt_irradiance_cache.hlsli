ByteAddressBuffer   ic_consts   : register(t3);
Buffer<uint>        ic_table    : register(t4);
ByteAddressBuffer   ic_sh       : register(t5);
Texture2D<float>    ic_depth    : register(t6);
Texture2D<float4>   in_albedo   : register(t7);
ByteAddressBuffer   in_exposure : register(t8);
Texture1D<float4>   sun_air     : register(t9);
ByteAddressBuffer   in_sun_light  : register(t10);
ByteAddressBuffer   in_sun_scale  : register(t11);
ByteAddressBuffer   in_sun_clouds : register(t12);
RWByteAddressBuffer rt_pool     : register(u2, space1);
RWByteAddressBuffer rt_near     : register(u3, space1);
RWByteAddressBuffer rt_far      : register(u4, space1);
SamplerState        linear_clamp : register(s0);

#define IC_ROOT ", UAV(u2, space=1, flags=DATA_VOLATILE), UAV(u3, space=1, flags=DATA_VOLATILE), UAV(u4, space=1, flags=DATA_VOLATILE), " \
    "DescriptorTable(SRV(t3, " VIEW_FLAGS ")), DescriptorTable(SRV(t4, " VIEW_FLAGS ")), DescriptorTable(SRV(t5, " VIEW_FLAGS ")), " \
    "DescriptorTable(SRV(t6, " VIEW_FLAGS ")), DescriptorTable(SRV(t7, " VIEW_FLAGS ")), DescriptorTable(SRV(t8, " VIEW_FLAGS ")), " \
    "DescriptorTable(SRV(t9, " VIEW_FLAGS ")), DescriptorTable(SRV(t10, " VIEW_FLAGS ")), DescriptorTable(SRV(t11, " VIEW_FLAGS ")), " \
    "DescriptorTable(SRV(t12, " VIEW_FLAGS ")), " \
    "StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP, addressW=TEXTURE_ADDRESS_CLAMP)"

static const uint IC_RESOLUTION = 1420u;
static const uint IC_CENTRES = 1428u;
static const uint IC_HALF_HEIGHTS = 1520u;
static const uint IC_BIASES = 1588u;
static const uint IC_SCALES_Z = 1680u;
static const uint IC_INV_ATLAS = 1748u;
static const uint IC_COUNT = 1840u;
static const uint IC_MOST = 5u;
static const uint IC_EMPTY = 0xFFFFFFFFu;
static const uint IC_SKIPPED = 1u << 29u;
static const uint IC_RECORD_BYTES = 56u;
static const float IC_VISIBILITY_FLOOR = 0.001;
static const float IC_LEAST_WEIGHT = 0.01;
static const uint POSITIONS_MISSING = 0x7FFF0000u;

static const uint IC_LIT = 0u;
static const uint IC_OUTSIDE = 1u;
static const uint IC_UNLIT = 2u;

float4 IcF4(uint at) { return asfloat(ic_consts.Load4(ic_consts_shift + at)); }
float2 IcF2(uint at) { return asfloat(ic_consts.Load2(ic_consts_shift + at)); }
float  IcF1(uint at) { return asfloat(ic_consts.Load(ic_consts_shift + at)); }

float3 IcClip(uint cascade, float3 p) {
    float4 a = IcF4(IC_BIASES + 16u * cascade);
    return float3(a.w * p.xy + a.xy, IcF1(IC_SCALES_Z + 16u * cascade) * p.z + a.z);
}

float3 IcCentre(uint cascade, float3 clip) {
    float4 a = IcF4(IC_CENTRES + 16u * cascade);
    return float3(a.w * clip.xy + a.xy, IcF1(IC_HALF_HEIGHTS + 16u * cascade) * clip.z + a.z);
}

float4 IcHalf4(uint at) {
    uint2 words = ic_sh.Load2(ic_sh_shift + at);
    return float4(f16tof32(words.x), f16tof32(words.x >> 16u), f16tof32(words.y), f16tof32(words.y >> 16u));
}

float3 IcIrradiance(uint probe, float3 n) {
    uint at = probe * IC_RECORD_BYTES;
    float4 s0 = IcHalf4(at);
    float4 s1 = IcHalf4(at + 8u);
    float4 s2 = IcHalf4(at + 16u);
    float4 s3 = IcHalf4(at + 24u);
    float4 s4 = IcHalf4(at + 32u);
    float4 s5 = IcHalf4(at + 40u);
    float3 s6 = IcHalf4(at + 48u).xyz;
    float3 e = 0.886227548 * s0.xyz
             + 1.023327708 * (n.x * float3(s0.w, s1.w, s2.w) + n.y * s1.xyz + n.z * s2.xyz)
             + 0.858085215 * (n.x * n.z * s3.xyz + n.y * n.z * s4.xyz + n.x * n.y * s5.xyz)
             + 0.429042608 * (n.x * n.x - n.y * n.y) * float3(s3.w, s4.w, s5.w)
             + (0.743124902 * n.z * n.z - 0.247708291) * s6;
    return max(e, 0.0);
}

float2 IcOctahedral(float3 dir) {
    float3 q = float3(dir.xy, -dir.z);
    float2 a = abs(q.xy);
    float phi = atan2(a.y, max(a.x, 1e-20)) / (0.5 * 3.14159265359);
    float r = sqrt(max(1.0 - abs(q.z), 0.0));
    float2 oct = float2(r - phi * r, phi * r);
    oct = q.z > 0.0 ? 1.0 - oct.yx : oct;
    return select(q.xy < 0.0, -oct, oct);
}

float IcVisibility(uint2 tile, float3 probe_to_point) {
    float apart = length(probe_to_point);
    float2 oct = apart > 0.0 ? IcOctahedral(probe_to_point / apart) : 0.0;
    float2 uv = (4.0 * oct + 5.0 + 10.0 * float2(tile)) * IcF2(IC_INV_ATLAS);
    float2 f = min(frac(4.0 * oct + 3.5), 0.99999994);
    float4 seen = float4(abs(ic_depth.GatherRed(linear_clamp, uv)) >= apart);
    return max(lerp(lerp(seen.w, seen.z, f.x), lerp(seen.x, seen.y, f.x), f.y), IC_VISIBILITY_FLOOR);
}

uint IcSample(float3 p, float3 n, inout uint tested, inout uint hidden, out float3 irradiance) {
    irradiance = 0.0;
    uint count = min(ic_consts.Load(ic_consts_shift + IC_COUNT), IC_MOST);
    uint2 res = ic_consts.Load2(ic_consts_shift + IC_RESOLUTION);
    uint cascade = 0u;
    float3 clip = IcClip(0u, p);
    while (any(abs(clip) >= 1.0) && cascade + 1u < count) {
        ++cascade;
        clip = IcClip(cascade, p);
    }
    if (count == 0u || !all(abs(clip) < 1.0)) return IC_OUTSIDE;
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
        uint probe = ic_table[index];
        if (probe == IC_EMPTY || (probe & IC_SKIPPED) != 0u) continue;
        float3 to_point = p - IcCentre(cascade, (float3(cell) + 0.5) / extent * 2.0 - 1.0);
        float facing = max(0.0, 0.5 - 0.5 * dot(to_point * rsqrt(max(dot(to_point, to_point), 1e-12)), n));
        facing = facing < 0.2 ? 25.0 * facing * facing * facing : facing;
        float3 near_corner = lerp(1.0 - f, f, float3(corner));
        float weight = facing * near_corner.x * near_corner.y * near_corner.z;
        if (!(weight > 0.0)) continue;
        float visible = IcVisibility(uint2(probe & 127u, (probe >> 7u) & 1023u), to_point);
        tested += 1u;
        hidden += visible <= IC_VISIBILITY_FLOOR ? 1u : 0u;
        weight *= visible;
        sum += weight * sqrt(IcIrradiance(probe & 0x1FFFFu, n));
        total += weight;
    }
    if (!(total >= IC_LEAST_WEIGHT)) return IC_UNLIT;
    float3 root = sum / total;
    irradiance = root * root;
    return IC_LIT;
}

struct Struck {
    float t;
    uint instance;
    uint geometry;
    uint primitive;
    float3x4 to_object;
    bool far;
};

bool HitNormal(RWByteAddressBuffer instances, Struck hit, float3 dir, out float3 normal) {
    normal = -dir;
    uint at = instances.Load(4u * hit.instance);
    if (at >= POSITIONS_MISSING) return false;
    uint geometries = rt_pool.Load(at);
    if (hit.geometry >= geometries) return false;
    uint triangle_at = rt_pool.Load(at + 4u * (hit.geometry + 1u)) + hit.primitive;
    if (triangle_at >= rt_pool.Load(at + 4u * (geometries + 1u))) return false;
    uint corner = at + 4u * (geometries + 2u) + 36u * triangle_at;
    float3 a = asfloat(rt_pool.Load3(corner));
    float3 b = asfloat(rt_pool.Load3(corner + 12u));
    float3 c = asfloat(rt_pool.Load3(corner + 24u));
    float3 n = mul(cross(b - a, c - a), (float3x3)hit.to_object);
    float len = length(n);
    if (!(len > 1e-20)) return false;
    n /= len;
    normal = dot(n, dir) > 0.0 ? -n : n;
    return true;
}
