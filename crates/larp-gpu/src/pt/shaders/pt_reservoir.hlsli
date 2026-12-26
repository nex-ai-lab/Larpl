#ifndef PT_RESERVOIR_HLSLI
#define PT_RESERVOIR_HLSLI

#define PT_REUSE_ROOT \
    "UAV(u0,space=2), UAV(u1,space=2), UAV(u2,space=2), UAV(u3,space=2)," \
    "UAV(u4,space=2), UAV(u5,space=2), UAV(u6,space=2)"

#define PT_OFFLINE_ROOT PT_REUSE_ROOT \
    ", RootConstants(num32BitConstants=16,b0,space=2)," \
    "SRV(t0,space=2), SRV(t1,space=2), SRV(t2,space=2), SRV(t3,space=2)," \
    "UAV(u7,space=2), UAV(u8,space=2)"

struct LightReservoir {
    uint light;
    uint stable_id;
    float weight;
    uint count_flags;
};

static const float PT_GI_RADIANCE_SCALE = 64.0;
static const uint PT_GI_SKY = 0xFFFFFFFFu;

struct GiReservoir {
    float3 position;
    uint normal_oct;
    uint radiance;
    float weight;
    uint count_age_flags;
    uint seed;
};

struct PtCellLight {
    float3 position;
    uint stable_id;
    float3 emission;
    uint flags;
};

struct PtGiSurface {
    float3 position;
    float depth;
    float3 normal;
    float roughness;
    int2 previous_pixel;
    uint valid;
    uint padding;
};

struct PtReservoirDraw {
    float sum;
    float target;
    uint count;
};

uint pt_hash(uint value) {
    value ^= value >> 16;
    value *= 0x852b4f93u;
    value ^= value >> 13;
    value *= 0xbb4e6bc3u;
    return value ^ (value >> 16);
}

float pt_random(inout uint seed) {
    seed = pt_hash(seed + 0x618b3a21u);
    return float(seed >> 8) * (1.0 / 16777216.0);
}

bool pt_offer(inout PtReservoirDraw draw, inout uint seed, uint count, float weight, float target) {
    draw.count += count;
    float combination = draw.sum + weight;
    if (!(weight > 0.0) || !isfinite(combination))
        return false;

    draw.sum = combination;
    if (pt_random(seed) * combination >= weight)
        return false;

    draw.target = target;
    return true;
}

float pt_finish(PtReservoirDraw draw) {
    float weight = draw.target > 0.0 ? (draw.sum / draw.target) / float(draw.count) : 0.0;
    return isfinite(weight) ? weight : 0.0;
}

float pt_luma(float3 radiance) {
    return dot(radiance, float3(0.2126, 0.7152, 0.0722));
}

float3 pt_unpack_rgb9e5(uint bits) {
    uint3 mantissa = (bits >> uint3(0, 9, 18)) & 511u;
    return float3(mantissa) * exp2(float(bits >> 27) - 24.0);
}

uint pt_pack_rgb9e5(float3 radiance) {
    radiance = min(max(radiance, 0.0), 65408.0);
    float peak = max(radiance.x, max(radiance.y, radiance.z));
    uint exponent = uint(clamp(floor(log2(max(peak, exp2(-24.0)))) + 16.0, 0.0, 31.0));
    float scale = exp2(24.0 - float(exponent));
    if (floor(peak * scale + 0.5) >= 512.0 && exponent < 31u) {
        ++exponent;
        scale *= 0.5;
    }
    uint3 mantissa = min(uint3(floor(radiance * scale + 0.5)), 511u);
    return (exponent << 27) | (mantissa.z << 18) | (mantissa.y << 9) | mantissa.x;
}

float2 pt_oct_wrap(float2 value) {
    return (1.0 - abs(value.yx)) * float2(value.x >= 0.0 ? 1.0 : -1.0, value.y >= 0.0 ? 1.0 : -1.0);
}

float3 pt_decode_oct(uint bits) {
    float2 uv = float2(bits & 65535u, bits >> 16) * (2.0 / 65535.0) - 1.0;
    float z = 1.0 - abs(uv.x) - abs(uv.y);
    return normalize(float3(z < 0.0 ? pt_oct_wrap(uv) : uv, z));
}

uint pt_encode_oct(float3 normal) {
    normal /= dot(abs(normal), 1.0.xxx);
    float2 uv = normal.z < 0.0 ? pt_oct_wrap(normal.xy) : normal.xy;
    uint2 bits = uint2(round(saturate(uv * 0.5 + 0.5) * 65535.0));
    return bits.x | (bits.y << 16);
}

float pt_reconnection(float3 from, float3 to, float3 hit, float3 hit_normal) {
    float3 source = from - hit;
    float3 destination = to - hit;
    float source2 = dot(source, source);
    float destination2 = dot(destination, destination);
    if (!(min(source2, destination2) > 1e-10))
        return 0.0;
    float source_cos = dot(hit_normal, source) * rsqrt(source2);
    float destination_cos = dot(hit_normal, destination) * rsqrt(destination2);
    if (!(min(source_cos, destination_cos) > 0.0))
        return 0.0;
    float jacobian = (destination_cos * source2) / (source_cos * destination2);
    return jacobian >= 0.1 && jacobian <= 10.0 ? jacobian : 0.0;
}

uint2 pt_permute(uint2 pixel, uint frame) {
    uint2 block = pixel >> 2;
    uint mask = pt_hash(frame ^ pt_hash(block.x ^ pt_hash(block.y))) % 9u;
    return pixel ^ uint2(1u + mask % 3u, 1u + mask / 3u);
}

#endif
