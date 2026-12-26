// Clean-room SM 6.5 compute shader simulating 32-byte GPU-culled meshlet argument records.
// Compile: dxc -T cs_6_5 -E main -O3 -Fo mesh_cull_sim_cs.dxil mesh_cull_sim_cs.hlsl
cbuffer CullCounts : register(b0, space0)
{
    uint4 g_counts_lo; // slots 1..4
    uint4 g_counts_hi; // slots 5..8
};

RWByteAddressBuffer g_args : register(u0, space0);

[numthreads(9, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint slot = tid.x;
    if (slot >= 9u) return;

    uint base_off = slot * 32u;
    g_args.Store4(base_off, uint4(0u, 1u, 1u, 0u));

    if (slot == 0u) return;

    uint count = 0u;
    uint idx = slot - 1u;
    if (idx == 0u) count = g_counts_lo.x;
    else if (idx == 1u) count = g_counts_lo.y;
    else if (idx == 2u) count = g_counts_lo.z;
    else if (idx == 3u) count = g_counts_lo.w;
    else if (idx == 4u) count = g_counts_hi.x;
    else if (idx == 5u) count = g_counts_hi.y;
    else if (idx == 6u) count = g_counts_hi.z;
    else if (idx == 7u) count = g_counts_hi.w;

    for (uint k = 0u; k < count; ++k)
    {
        uint prev;
        g_args.InterlockedAdd(base_off, 1u, prev);
    }
}
