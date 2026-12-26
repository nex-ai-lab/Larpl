#ifndef LARP_STEADY_HEAP_ROOT_INCLUDED
#define LARP_STEADY_HEAP_ROOT_INCLUDED

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);

#include "steady_heap_layout.hlsli"

static const uint NULL_VIEW_SLOT = NULL_SLOT;
static const uint SHIFT_MAX_SLOT = NULL_SLOT;
static const uint RAW_MAX_OFFSET = 2147483584u;

uint table_word_at(uint table_dw_base, uint entry_byte_off)
{
    return t_tables.Load(table_dw_base + (entry_byte_off >> 3u));
}

ByteAddressBuffer open_cbv_word(uint w, out uint base_off)
{
    bool hi = (w >> 31u) != 0u;
    base_off = select(hi, w << 4u, 0u);
    uint slot = min(select(hi, HEAP_VIEW_SLOT, w), NULL_VIEW_SLOT);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

ByteAddressBuffer open_raw_word(uint w, out uint base_off)
{
    bool hi = (w >> 31u) != 0u;
    uint sh = t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2u);
    base_off = select(hi, w << 4u, sh);
    uint slot = min(select(hi, HEAP_VIEW_SLOT, w), NULL_VIEW_SLOT);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

uint raw_off(uint base_off, uint off)
{
    uint sum = base_off + off;
    return min(select(sum < base_off, off, sum), RAW_MAX_OFFSET);
}

typedef Texture2D<float4> BitsTexture;

#define HEAP_TEXTURE(name, slot) Texture2D<float4> name = ResourceDescriptorHeap[min(slot, NULL_VIEW_SLOT)]
#define HEAP_IMAGE(name, slot) RWTexture2D<float4> name = ResourceDescriptorHeap[min(slot, NULL_VIEW_SLOT)]
#define HEAP_CONSTANTS(name, base, word) uint base; ByteAddressBuffer name = open_cbv_word(word, base)
#define HEAP_RAW(name, base, word) uint base; ByteAddressBuffer name = open_raw_word(word, base)
#define TABLE_BASE(name, word) const uint name = (ud[1].word >> 5u) << 2u
#define TABLE_WORDS(type, name, load, offset) type name = t_tables.load(offset)

#endif
