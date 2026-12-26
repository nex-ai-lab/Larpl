cbuffer PtFrame : register(b0, space0) {
    float3 ray_x;       float depth_num;
    float3 ray_y;       float depth_mul;
    float3 ray_z;       float depth_add;
    float2 inv_size;    float2 jitter;
    float3 to_sun;      float cone_height;
    uint2  size;        uint  frame_index;  uint flags;
    uint   spp;         float divider_x;    float gi_radius;  float gi_strength;
    uint   sun_override; uint gi_override;  float glossy_roughness; float bounce_strength;
    uint   ic_consts_shift; uint ic_sh_shift; uint exposure_shift;  float bounce_albedo;
    float3 sun_color;   float gi_bounce_radius;
    uint   sun_light_shift; uint sun_scale_shift; uint sun_clouds_shift; uint sun_hit_record_count;
    float  live_fade_begin; float live_fade_end;
#ifdef PT_SUN_ALPHA
    uint   sun_slot_meta_count; uint sun_bias_bound;
    uint   sun_surface_depth_slot; uint sun_height_slot; uint sun_flags_slot; uint sun_instance_bytes;
    uint   sun_projection_bytes;
#endif
#ifdef STANDALONE_OCCLUSION
    float  horizon_width;   uint contact_mask;
#endif
};

static const uint DEPTH_INVERTED = 1u;
static const uint FAR_BOUND      = 2u;
static const uint STOCK_HITS     = 4u;
static const uint IC_BOUND       = 8u;
static const uint ALBEDO_BOUND   = 16u;
static const uint NEAR_POSITIONS = 32u;
static const uint FAR_POSITIONS  = 64u;
static const uint BOUNCE_SUN     = 128u;
static const uint SUN_LIGHT_BOUND  = 256u;
static const uint SUN_SCALE_BOUND  = 512u;
static const uint SUN_CLOUDS_BOUND = 1024u;
static const uint OVERRIDE_ZERO  = 1u;
static const uint OVERRIDE_ONE   = 2u;

static const float SKY_HIT       = 65504.0;
static const float NEAR_RAY      = 10000.0;
static const float RAY_START     = 0.02;
static const float TWO_PI        = 6.28318530718;

#define VIEW_FLAGS "flags=DESCRIPTORS_VOLATILE | DATA_VOLATILE"
#define SCENE_ROOT "CBV(b0), SRV(t0, space=1, flags=DATA_VOLATILE), SRV(t1, space=1, flags=DATA_VOLATILE), UAV(u1, flags=DATA_VOLATILE), "
#define TEXTURE_ROOT "DescriptorTable(SRV(t0, " VIEW_FLAGS ")), DescriptorTable(SRV(t1, " VIEW_FLAGS ")), DescriptorTable(SRV(t2, " VIEW_FLAGS ")), DescriptorTable(UAV(u0, " VIEW_FLAGS "))"
#define PT_ROOT SCENE_ROOT TEXTURE_ROOT
#define PT_BINDLESS_FLAGS "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), "
#define PT_BINDLESS_ROOT PT_BINDLESS_FLAGS PT_ROOT

RaytracingAccelerationStructure near_scene : register(t0, space1);
RaytracingAccelerationStructure far_scene  : register(t1, space1);
Texture2D<float>    in_depth : register(t0);
Texture2D<float4>   in_normal : register(t1);
RWByteAddressBuffer stats : register(u1);

static const uint STAT_WORDS = 16u;
static const uint STAT_TICK = 15u;

bool  Has(uint flag)     { return (flags & flag) != 0u; }
bool  LeftOfDivider(uint2 px) { return float(px.x) < divider_x; }
float DepthAt(int2 px)   { return abs(in_depth.Load(int3(px, 0))); }
float LinearZ(float d)   { return depth_num / (depth_mul * d + depth_add); }
bool  IsSky(float d)     { return Has(DEPTH_INVERTED) ? !(d > 0.0) : !(d < 1.0); }

float3 ViewRay(int2 px) {
    float2 uv = (float2(px) + 0.5 - jitter) * inv_size;
    return ray_x * (2.0 * uv.x - 1.0) + ray_y * (1.0 - 2.0 * uv.y) + ray_z;
}

float3 Position(int2 px, float z) { return ViewRay(px) * z; }

float3 NearestStep(int2 px, int2 axis, float z, float3 P) {
    int2 before = px - axis;
    int2 after = px + axis;
    float z_before = all(before >= 0) ? LinearZ(DepthAt(before)) : 1e30;
    float z_after = all(after < int2(size)) ? LinearZ(DepthAt(after)) : 1e30;
    return abs(z_after - z) < abs(z_before - z) ? Position(after, z_after) - P : P - Position(before, z_before);
}

float3 GeometricNormal(int2 px, float z, float3 P, float3 fallback) {
    float3 dx = NearestStep(px, int2(1, 0), z, P);
    float3 dy = NearestStep(px, int2(0, 1), z, P);
    float3 n = cross(dx / max(length(dx), 1e-12), dy / max(length(dy), 1e-12));
    float len = length(n);
    n = len > 1e-4 ? n / len : fallback;
    return dot(n, P) > 0.0 ? -n : n;
}

float3 DecodeTitleNormal(float3 packed) {
    uint3 bytes = uint3(255.0 * packed + 0.5);
    uint bits = bytes.x | (bytes.y << 8u) | (bytes.z << 16u);
    float2 oct = float2(bits & 0xFFFu, (bits >> 12u) & 0xFFFu) * (2.0 / 4095.0) - 1.0;
    float3 n = float3(oct, 1.0 - abs(oct.x) - abs(oct.y));
    float t = saturate(-n.z);
    n.xy += select(n.xy >= 0.0, -t, t);
    return normalize(n);
}

float3 BiasedOrigin(float3 P, float3 Ng, float z) {
    return P * 0.9995 + Ng * max(0.015, 0.0018 * z);
}

float LiveNearRadius() {
    return isfinite(live_fade_end) && live_fade_end > 0.0 ? live_fade_end : 0.0;
}

float SphereExit(float3 origin, float3 dir) {
    float radius = LiveNearRadius();
    float along = dot(origin, dir);
    float inside = radius * radius - dot(origin, origin);
    return isfinite(inside) && inside > 0.0 ? max(sqrt(along * along + inside) - along, RAY_START) : RAY_START;
}

float NearWeight(float3 P) {
    float radius = LiveNearRadius();
    if (!(isfinite(live_fade_begin) && live_fade_begin >= 0.0 && live_fade_begin < radius)) return 0.0;
    return 1.0 - smoothstep(live_fade_begin, radius, length(P));
}

bool Counts(uint2 px) { return all((px & 15u) == 0u); }

void AddCounts(uint counts[STAT_WORDS]) {
    for (uint i = 0u; i < STAT_TICK; ++i) {
        if (counts[i] != 0u) stats.InterlockedAdd(4u * i, counts[i]);
    }
    stats.InterlockedMax(4u * STAT_TICK, frame_index);
}

RayDesc MakeRay(float3 origin, float3 dir, float least, float most) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = least;
    ray.TMax = most;
    return ray;
}

uint XxHash32(uint p) {
    const uint P2 = 2246822519u, P3 = 3266489917u, P4 = 668265263u, P5 = 374761393u;
    uint h = p + P5;
    h = P4 * ((h << 17u) | (h >> 15u));
    h = P2 * (h ^ (h >> 15u));
    h = P3 * (h ^ (h >> 13u));
    return h ^ (h >> 16u);
}

uint SeedPixel(uint2 pixel, uint frame) {
    return XxHash32(pixel.x + XxHash32(pixel.y + XxHash32(frame)));
}

uint NextUint(inout uint state) {
    state = XxHash32(state);
    return state;
}

float ToUnit(uint bits) { return float(bits >> 8u) * (1.0 / 16777216.0); }

float2 WhiteNoise2(inout uint state) {
    float x = ToUnit(NextUint(state));
    return float2(x, ToUnit(NextUint(state)));
}

uint OwenScramble(uint reversed, uint seed) {
    reversed += seed;
    reversed ^= reversed * 0x6C50B47Cu;
    reversed ^= reversed * 0xB82F1E52u;
    reversed ^= reversed * 0xC7AFE638u;
    reversed ^= reversed * 0x8D22F6E6u;
    return reversebits(reversed);
}

uint SobolSecondReversed(uint index) {
    uint bits = 0u;
    for (uint v = 0x80000000u; index != 0u; index >>= 1u, v ^= v >> 1u) {
        if (index & 1u) bits ^= v;
    }
    return reversebits(bits);
}

float2 OwenSobol2(uint index, uint2 seeds) {
    return float2(ToUnit(OwenScramble(index, seeds.x)), ToUnit(OwenScramble(SobolSecondReversed(index), seeds.y)));
}

void Basis(float3 n, out float3 t, out float3 bt) {
    float s = n.z >= 0.0 ? 1.0 : -1.0;
    float k = -1.0 / (s + n.z);
    float m = n.x * n.y * k;
    t  = float3(1.0 + s * n.x * n.x * k, s * m, -s * n.x);
    bt = float3(m, s + n.y * n.y * k, -n.y);
}

float3 CosineHemisphere(float3 n, float3 t, float3 bt, float2 u) {
    float r = sqrt(u.x);
    float phi = TWO_PI * u.y;
    return normalize(t * (r * cos(phi)) + bt * (r * sin(phi)) + n * sqrt(max(1.0 - u.x, 0.0)));
}

float MultiBounce(float open, float albedo) {
    float a = 2.0404 * albedo - 0.3324;
    float b = -4.7951 * albedo + 0.6417;
    float c = 2.7552 * albedo + 0.6903;
    return max(open, ((open * a + b) * open + c) * open);
}

#ifdef PT_SHARED_SUN_HELPER
static const uint PT_SUN_LIGHT_RGB = 0x12Cu;
static const uint PT_SUN_SCALE_FACTOR = 0x54u;
static const uint PT_SUN_CLOUD_SHARE = 0x114u;
static const uint PT_SUN_CLOUD_VISIBILITY = 0x244u;
static const float PT_SUN_AIR_HEIGHT = 0.25;

bool PtFinite1(float v) { return (asuint(v) & 0x7F800000u) != 0x7F800000u; }
bool PtFinite3(float3 v) { return all((asuint(v) & 0x7F800000u) != 0x7F800000u); }

float PtSunThroughCloudsRaw(float share, float visibility, out bool valid) {
    valid = PtFinite1(share) && PtFinite1(visibility);
    if (!valid) return 0.0;
    return saturate(1.0 - share * (1.0 - visibility));
}

float PtSunThroughCloudsBuf(ByteAddressBuffer clouds_buf, uint shift, out bool valid) {
    float share = asfloat(clouds_buf.Load(shift + PT_SUN_CLOUD_SHARE));
    float visibility = asfloat(clouds_buf.Load(shift + PT_SUN_CLOUD_VISIBILITY));
    return PtSunThroughCloudsRaw(share, visibility, valid);
}

float3 PtFoldLiveSunColor(
    bool enabled,
    float3 base_sun,
    bool has_light,
    float3 light_rgb,
    bool has_scale,
    float scale_factor,
    bool has_clouds,
    float cloud_through,
    bool terms_valid,
    out bool refused
) {
    refused = false;
    if (!enabled) return 0.0;
    if (!terms_valid) {
        refused = true;
        return 0.0;
    }
    float3 color = base_sun;
    if (has_light) color *= light_rgb;
    if (has_scale) color *= scale_factor;
    float through = has_clouds ? cloud_through : 1.0;
    if (!PtFinite1(through) || !PtFinite3(color)) {
        refused = true;
        return 0.0;
    }
    float3 result = max(color * saturate(through), 0.0);
    if (!PtFinite3(result)) {
        refused = true;
        return 0.0;
    }
    return result;
}

float3 PtSampleSunAir(Texture1D<float4> air_tex, SamplerState samp, out bool valid) {
    float3 air = air_tex.SampleLevel(samp, PT_SUN_AIR_HEIGHT, 0.0).rgb;
    valid = PtFinite3(air);
    if (!valid) return 0.0;
    return max(air, 0.0);
}
#endif
