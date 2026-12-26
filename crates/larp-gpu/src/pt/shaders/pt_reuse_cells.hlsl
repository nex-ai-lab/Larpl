#include "pt_reuse_live.hlsli"

RWStructuredBuffer<LightReservoir> light_current : register(u2, space2);
RWStructuredBuffer<LightReservoir> light_previous : register(u3, space2);

static const uint CANDIDATES = 8u;
static const uint MOST_PREVIOUS = 256u;
static const uint LIGHT_IS_NEW = 0x80000000u;
static const uint LIGHT_IS_GONE = 0xFFFFFFFFu;
static const float REACH_MARGIN = 2.0;

float HalfDiagonal() {
    return 0.8660254 * pt_cell_width;
}

float TargetAt(float3 center, uint light) {
    uint at = light * PT_PC_LIGHT_BYTES;
    float4 pos_radius = asfloat(pt_pc_lights.Load4(at));
    float4 rgb_intensity = asfloat(pt_pc_lights.Load4(at + 48u));
    float3 apart = pos_radius.xyz - center;
    float squared = dot(apart, apart);
    float reach = pos_radius.w + HalfDiagonal() + REACH_MARGIN;
    if (!(squared < reach * reach)) return 0.0;
    float power = pt_luma(max(rgb_intensity.xyz, 0.0)) * max(rgb_intensity.w, 0.0);
    return power / (HalfDiagonal() * HalfDiagonal() + squared);
}

bool Disturbed(float3 center) {
    if ((pt_reuse_flags & PT_REUSE_FLAG_ALL_DIRTY) != 0u) return true;
    for (uint i = 0u; i < pt_disturbed_count; ++i) {
        float4 sphere = asfloat(pt_pc_lights.Load4(pt_disturbed_offset + 16u * i));
        float3 apart = sphere.xyz - center;
        float reach = sphere.w + HalfDiagonal();
        if (dot(apart, apart) < reach * reach) return true;
    }
    return false;
}

[RootSignature(PT_REUSE_SCENE_ROOT)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint index = id.x;
    if (index >= PT_ALL_CELL_RESERVOIRS) return;
    PtClearTally();

    uint cell = index / PT_CELL_RESERVOIRS;
    uint place = index % PT_CELL_RESERVOIRS;
    int3 at = int3(cell % PT_CELL_GRID.x, (cell / PT_CELL_GRID.x) % PT_CELL_GRID.y, cell / (PT_CELL_GRID.x * PT_CELL_GRID.y));
    float3 center = (float3(pt_cell_first + at) + 0.5) * pt_cell_width - pt_eye;

    LightReservoir result = (LightReservoir)0;
    PtReservoirDraw draw = (PtReservoirDraw)0;
    uint seed = pt_hash(pt_serial ^ pt_hash(index));
    uint could_have = 0u;

    if (pt_pc_light_count != 0u) {
        bool chosen_is_new = false;
        for (uint i = 0u; i < CANDIDATES; ++i) {
            uint light = min(uint(pt_random(seed) * float(pt_pc_light_count)), pt_pc_light_count - 1u);
            float target = TargetAt(center, light);
            if (pt_offer(draw, seed, 1u, target * float(pt_pc_light_count), target)) {
                uint2 meta = pt_pc_lights.Load2(light * PT_PC_LIGHT_BYTES + 84u);
                result.light = light;
                result.stable_id = meta.y;
                chosen_is_new = (meta.x & LIGHT_IS_NEW) != 0u;
            }
        }
        could_have = draw.count;

        int3 before = at + pt_cell_shift;
        bool kept = pt_prev_cells_serial != 0u
            && light_previous[PT_ALL_CELL_RESERVOIRS].stable_id == pt_prev_cells_serial
            && all(before >= 0) && all(before < int3(PT_CELL_GRID));
        if (kept) {
            uint old_cell = uint(before.x) + PT_CELL_GRID.x * (uint(before.y) + PT_CELL_GRID.y * uint(before.z));
            LightReservoir previous = light_previous[old_cell * PT_CELL_RESERVOIRS + place];
            uint count = min(previous.count_flags & 0xFFFFu, MOST_PREVIOUS);
            uint light = LIGHT_IS_GONE;
            if (count != 0u && previous.weight > 0.0) {
                if (previous.light < pt_prev_light_count) light = pt_pc_lights.Load(pt_remap_offset + 4u * previous.light);
                if (light < pt_pc_light_count) PtTally(TALLY_LIGHT_REUSED);
                else PtTally(TALLY_LIGHT_VANISHED);
            }
            float target = light < pt_pc_light_count ? TargetAt(center, light) : 0.0;
            if (pt_offer(draw, seed, count, target * previous.weight * float(count), target)) {
                result.light = light;
                result.stable_id = previous.stable_id;
                chosen_is_new = false;
            }
        }
        if (!chosen_is_new) could_have = draw.count;
    }

    float weight = draw.target > 0.0 ? draw.sum / (draw.target * float(could_have)) : 0.0;
    result.weight = isfinite(weight) ? weight : 0.0;
    result.count_flags = draw.count;
    if (place == 0u && Disturbed(center)) {
        result.count_flags |= PT_CELL_DIRTY;
        PtTally(TALLY_DIRTY_CELLS);
    }
    light_current[index] = result;

    if (index == 0u) {
        LightReservoir stamp = (LightReservoir)0;
        stamp.stable_id = pt_serial;
        light_current[PT_ALL_CELL_RESERVOIRS] = stamp;
        PtTally(TALLY_CELLS);
    }
    PtFlushTally();
}
