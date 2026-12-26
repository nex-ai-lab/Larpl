#include "pt_reuse_live.hlsli"

RWStructuredBuffer<GiReservoir> gi_current : register(u0, space2);
RWStructuredBuffer<GiReservoir> gi_previous : register(u1, space2);

static const uint NEIGHBOURS = 2u;
static const float REACH = 8.0;

[RootSignature(PT_REUSE_SCENE_ROOT)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint2 block = id.xy;
    if (any(block >= PtHalfSize())) return;
    uint2 offset = PtBlockOffset();
    uint2 px = PtBlockPixel(block, offset);
    PtClearTally();
    uint at = PtHalfIndex(block);
    if (at == 0u) {
        gi_previous[PtHalfPixels()] = (GiReservoir)0;
        PtTally(TALLY_SPATIAL);
    }

    GiReservoir kept = gi_current[at];
    uint own_count = kept.count_age_flags & 31u;
    PtReceiver r = (PtReceiver)0;
    if (own_count != 0u) r = PtReceiverAt(px);
    if (r.valid) {
        uint seed = pt_hash(at ^ pt_hash(pt_serial ^ 0x71a94e0bu));
        GiReservoir offers[NEIGHBOURS + 1u];
        PtStoredReceiver peers[NEIGHBOURS + 1u];
        offers[0] = kept;
        peers[0] = PtUnpackReceiver(kept, ViewRay(int2(px)), pt_eye);
        bool offered_by[NEIGHBOURS + 1u] = { true, false, false };
        int2 accepted = int2(-1, -1);
        [unroll] for (uint i = 0u; i < NEIGHBOURS; ++i) {
            float radius = REACH * sqrt(pt_random(seed));
            float angle = TWO_PI * pt_random(seed);
            int2 near = int2(block) + int2(round(radius * float2(cos(angle), sin(angle))));
            if (any(near < 0) || any(near >= int2(PtHalfSize())) || all(near == int2(block)) || all(near == accepted)) continue;
            GiReservoir offer = gi_current[PtHalfIndex(uint2(near))];
            if ((offer.count_age_flags & 31u) == 0u) continue;
            uint2 tap = PtBlockPixel(uint2(near), offset);
            PtStoredReceiver peer = PtUnpackReceiver(offer, ViewRay(int2(tap)), pt_eye);
            if (!PtSimilar(r, peer)) continue;
            offers[i + 1u] = offer;
            peers[i + 1u] = peer;
            offered_by[i + 1u] = true;
            accepted = near;
            PtTally(TALLY_SPATIAL_REUSED);
        }

        PtReservoirDraw draw = (PtReservoirDraw)0;
        [unroll] for (uint n = 0u; n <= NEIGHBOURS; ++n) {
            if (!offered_by[n]) continue;
            GiReservoir offered = offers[n];
            float weight = 0.0;
            float target = 0.0;
            if (offered.weight > 0.0) {
                float jacobian = n == 0u ? 1.0 : PtShift(peers[n], r, offered);
                if (!(jacobian > 0.0)) PtTally(TALLY_JACOBIAN_REJECT);
                else target = pt_luma(PtSampleLight(r, offered));
                if (target > 0.0) {
                    float own_share = float(own_count) * target;
                    float share = own_share;
                    float all_shares = own_share;
                    [unroll] for (uint m = 1u; m <= NEIGHBOURS; ++m) {
                        if (!offered_by[m]) continue;
                        float peer_share = float(peers[m].count) * PtTargetFrom(peers[m], r, offered);
                        if (m == n) share = peer_share;
                        all_shares += peer_share;
                    }
                    weight = share / all_shares * target * offered.weight * jacobian;
                }
            }
            if (pt_offer(draw, seed, peers[n].count, weight, target)) kept = offered;
        }
        kept.weight = draw.target > 0.0 && isfinite(draw.sum / draw.target) ? draw.sum / draw.target : 0.0;
        if (kept.weight > 0.0 && !PtSampleVisible(r, kept)) {
            kept.weight = 0.0;
            PtTally(TALLY_SPATIAL_OCCLUDED);
        }
        kept.count_age_flags = PtPackReceiver(r.Ns, r.roughness, min(draw.count, PT_GI_COUNT_LIMIT), 0u);
        kept.seed = asuint(r.z);
    }
    float3 radiance = r.valid && kept.weight > 0.0 ? PtSampleLight(r, kept) * kept.weight : 0.0;
    filtered_radiance[at] = pt_pack_rgb9e5(radiance / PT_GI_RADIANCE_SCALE);
    gi_previous[at] = kept;
    PtFlushTally();
}
