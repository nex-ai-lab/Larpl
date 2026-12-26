#ifndef LARP_STEADY_PC_ROOT_INCLUDED
#define LARP_STEADY_PC_ROOT_INCLUDED

cbuffer TonemapBank : register(b0, space0) { uint4 tonemapRows[48]; };
cbuffer TileBank : register(b1, space0) { uint4 tileRows[160]; };
cbuffer MainBank : register(b3, space0) { uint4 mainRows[48]; };
cbuffer InlineWords : register(b4, space0) { uint4 inlineRows[3]; };
cbuffer PassWords : register(b5, space0) { uint4 passRows[9]; };
cbuffer PreviousViewBank : register(b9, space0) { uint4 previousViewRows[32]; };

SamplerState s0 : register(s2, space0);
SamplerState s1 : register(s3, space0);

typedef Texture2D<uint4> BitsTexture;

Texture2D<float4> depthTex : register(t0, space4);
ByteAddressBuffer camBuf : register(t1, space4);
BitsTexture tileMaskTex : register(t2, space4);
Texture2D<float4> gbufNormTex : register(t3, space4);
BitsTexture gbufRoughTex : register(t4, space4);
ByteAddressBuffer expBuf : register(t5, space4);
BitsTexture gbufMatTex : register(t6, space4);
Texture2D<float4> curDiffTex : register(t7, space4);
Texture2D<float4> mvTex : register(t8, space4);
Texture2D<float4> prevDepthTex : register(t9, space4);
Texture2D<float4> prevNormTex : register(t10, space4);
Texture2D<float4> prevMetaTex : register(t11, space4);
ByteAddressBuffer prevExpBuf : register(t12, space4);
Texture2D<float4> prevDiffTex : register(t13, space4);
Texture2D<float4> halfDepthAoTex : register(t14, space4);
BitsTexture giFlagsTex : register(t15, space4);
Texture2D<float4> curSpecTex : register(t16, space4);
Texture2D<float4> expLutTex : register(t17, space4);
Texture2D<float4> prevSpecTex : register(t18, space4);
Texture2D<float4> curTransTex : register(t19, space4);
Texture2D<float4> prevTransTex : register(t20, space4);
BitsTexture curHalfTex : register(t21, space4);
BitsTexture prevHalfTex : register(t22, space4);

RWTexture2D<float4> outDiffP : register(u0, space4);
RWTexture2D<float4> outSpecP : register(u1, space4);
RWTexture2D<float4> outDiffU : register(u2, space4);
RWTexture2D<float4> outSpecU : register(u3, space4);
RWTexture2D<float4> outLinearDepth : register(u4, space4);
RWTexture2D<float4> outNormalOct : register(u5, space4);
RWTexture2D<float4> outMeta : register(u6, space4);
RWTexture2D<float4> outSpec2P : register(u7, space4);
RWTexture2D<float4> outSpec2U : register(u8, space4);
RWTexture2D<float4> outSpecAlways : register(u9, space4);
RWTexture2D<float4> outHalfTex : register(u10, space4);

#define CONSTANT_ROWS(type, rows) \
    struct type \
    { \
        uint Load(uint at) { return rows[at >> 4u][(at >> 2u) & 3u]; } \
        uint2 Load2(uint at) { return uint2(Load(at), Load(at + 4u)); } \
        uint3 Load3(uint at) { return uint3(Load2(at), Load(at + 8u)); } \
        uint4 Load4(uint at) { return uint4(Load2(at), Load2(at + 8u)); } \
    }

CONSTANT_ROWS(TonemapRows, tonemapRows);
CONSTANT_ROWS(TileRows, tileRows);
CONSTANT_ROWS(MainRows, mainRows);
CONSTANT_ROWS(PreviousViewRows, previousViewRows);

static TonemapRows cbTonemap;
static TileRows cbTile;
static MainRows cbMain;
static PreviousViewRows cbPrevVP;

static const uint RAW_MAX_OFFSET = 2147483584u;
static const uint RAW_MAX_BIAS = 2147418112u;
static const uint cbTonemapBase = 0u;
static const uint cbTileBase = 0u;
static const uint cbMainBase = 0u;
static const uint cbPrevVPBase = 0u;
static const uint camBase = min(passRows[1].z, RAW_MAX_BIAS);
static const uint expBase = min(inlineRows[0].y, RAW_MAX_BIAS);
static const uint prevExpBase = min(inlineRows[1].x, RAW_MAX_BIAS);

uint raw_off(uint base_off, uint off)
{
    return base_off + off;
}

#define HEAP_TEXTURE(name, slot)
#define HEAP_IMAGE(name, slot)
#define HEAP_CONSTANTS(name, base, word)
#define HEAP_RAW(name, base, word)
#define TABLE_BASE(name, word)
#define TABLE_WORDS(type, name, load, offset)

#endif
