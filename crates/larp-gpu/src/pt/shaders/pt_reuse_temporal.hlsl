#include "pt_reuse_live.hlsli"

RWStructuredBuffer<GiReservoir> gi_current : register(u0, space2);
RWStructuredBuffer<GiReservoir> gi_previous : register(u1, space2);
RWStructuredBuffer<LightReservoir> light_current : register(u2, space2);

float3 PreviousRay(uint2 px) {
    float2 uv = (float2(px) + 0.5 - float2(pt_prev_jitter_x, pt_prev_jitter_y)) * inv_size;
    return pt_prev_ray_x * (2.0 * uv.x - 1.0) + pt_prev_ray_y * (1.0 - 2.0 * uv.y) + pt_prev_ray_z;
}

bool PreviousPixel(float3 X, out uint2 px) {
    px = 0u;
    float3 from_eye = X - pt_prev_eye;
    float z = dot(from_eye, pt_prev_ray_z) / dot(pt_prev_ray_z, pt_prev_ray_z);
    if (!(z > 1e-4)) return false;
    float across = dot(from_eye, pt_prev_ray_x) / (dot(pt_prev_ray_x, pt_prev_ray_x) * z);
    float up = dot(from_eye, pt_prev_ray_y) / (dot(pt_prev_ray_y, pt_prev_ray_y) * z);
    float2 at = float2(0.5 + 0.5 * across, 0.5 - 0.5 * up) * float2(size) + float2(pt_prev_jitter_x, pt_prev_jitter_y);
    if (!all(at >= 0.0) || !all(at < float2(size))) return false;
    px = uint2(at);
    return true;
}

bool InDisturbedLight(GiReservoir s) {
    uint cell;
    if (s.normal_oct == PT_GI_SKY || !PtCellOf(s.position, cell)) return (pt_reuse_flags & PT_REUSE_FLAG_ALL_DIRTY) != 0u;
    return (light_current[cell * PT_CELL_RESERVOIRS].count_flags & PT_CELL_DIRTY) != 0u;
}

bool FindHistory(PtReceiver r, out GiReservoir found, out PtStoredReceiver peer) {
    found = (GiReservoir)0;
    peer = (PtStoredReceiver)0;
    uint2 straight;
    if (!PreviousPixel(r.X, straight)) return false;
    uint2 tries[2] = { pt_permute(straight, pt_serial), straight };
    for (uint i = 0u; i < 2u; ++i) {
        if (any(tries[i] >= size)) continue;
        uint2 block = tries[i] >> 1u;
        found = gi_previous[PtHalfIndex(block)];
        uint2 tap = PtBlockPixel(block, pt_prev_offset);
        peer = PtUnpackReceiver(found, PreviousRay(tap), pt_prev_eye);
        if (PtSimilar(r, peer)) return true;
    }
    return false;
}

[RootSignature(PT_REUSE_SCENE_ROOT)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= PtHalfSize())) return;
    uint2 px = PtBlockPixel(id.xy, PtBlockOffset());
    PtClearTally();
    uint at = PtHalfIndex(id.xy);
    bool has_history = pt_prev_serial != 0u && gi_previous[PtHalfPixels()].seed == pt_prev_serial;
    if (at == 0u) {
        GiReservoir stamp = (GiReservoir)0;
        stamp.seed = pt_serial;
        gi_current[PtHalfPixels()] = stamp;
        PtTally(TALLY_TEMPORAL);
        if (pt_prev_serial == 0u) PtTally(TALLY_RESERVOIR_RESET);
        else if (!has_history) PtTally(TALLY_STALE_REFUSED);
    }

    GiReservoir fresh = gi_current[at];
    PtReceiver r = (PtReceiver)0;
    if (has_history && (fresh.count_age_flags & 31u) != 0u) r = PtReceiverAt(px);
    if (r.valid) {
        GiReservoir old;
        PtStoredReceiver peer;
        if (!FindHistory(r, old, peer)) {
            PtTally(TALLY_TEMPORAL_REJECTED);
        } else {
            PtTally(TALLY_TEMPORAL_REUSED);
            uint seed = pt_hash(at ^ pt_hash(pt_serial ^ 0x2f1c6d35u));
            uint count = min(peer.count, PT_GI_COUNT_LIMIT - 1u);
            bool disturbed = old.weight > 0.0 && InDisturbedLight(old);
            if (disturbed || peer.age >= PT_GI_OLD) count = min(count, PT_GI_UNSURE_LIMIT);

            float jacobian = PtShift(peer, r, old);
            if (old.weight > 0.0 && !(jacobian > 0.0)) PtTally(TALLY_JACOBIAN_REJECT);
            float old_target = old.weight > 0.0 && jacobian > 0.0 ? pt_luma(PtSampleLight(r, old)) : 0.0;
            if (disturbed && old_target > 0.0 && !PtSampleVisible(r, old)) {
                old_target = 0.0;
                PtTally(TALLY_TEMPORAL_OCCLUDED);
            }
            float fresh_target = pt_luma(PtSampleLight(r, fresh));
            float old_share = float(count) * PtTargetFrom(peer, r, old);
            float old_weight = old_target > 0.0 ? old_share / (old_target + old_share) * old_target * old.weight * jacobian : 0.0;
            float fresh_share = float(count) * PtTargetFrom(peer, r, fresh);
            float fresh_weight = fresh_target > 0.0 ? fresh_target / (fresh_target + fresh_share) * fresh_target * fresh.weight : 0.0;

            PtReservoirDraw draw = (PtReservoirDraw)0;
            GiReservoir kept = fresh;
            uint age = 0u;
            pt_offer(draw, seed, 1u, fresh_weight, fresh_target);
            if (pt_offer(draw, seed, count, old_weight, old_target)) {
                kept = old;
                age = peer.age + 1u;
            }
            kept.weight = draw.target > 0.0 && isfinite(draw.sum / draw.target) ? draw.sum / draw.target : 0.0;
            kept.count_age_flags = PtPackReceiver(r.Ns, r.roughness, draw.count, age);
            kept.seed = asuint(r.z);
            gi_current[at] = kept;
            pt_tally[TALLY_HISTORY_COUNT] += count;
        }
    }
    PtFlushTally();
}
