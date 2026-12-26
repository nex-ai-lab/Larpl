// Clean-room SM 6.5 mesh shader for multi-draw ExecuteIndirect hardware parity tests.
// Compile: dxc -T ms_6_5 -E main -O3 -Fo mesh_multidraw_ms.dxil mesh_multidraw_ms.hlsl
cbuffer DrawCbv : register(b0, space0)
{
    uint4 g_cbv; // (cbv_tag, cbv_weight, cbv_xor, cbv_bias)
};

cbuffer DrawConst : register(b1, space0)
{
    uint4 g_const; // (draw_slot, draw_seed, draw_tag, draw_flags)
};

RWByteAddressBuffer g_out : register(u0, space0);

struct MeshVert
{
    float4 pos : SV_Position;
    nointerpolation uint4 color : TEXCOORD0;
};

[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(
    uint3 gid : SV_GroupID,
    out vertices MeshVert verts[4],
    out indices uint3 tris[2])
{
    uint slot = g_const.x & 15u;
    uint grp  = gid.x & 3u;

    uint4 value;
    value.x = (slot << 16u) | (gid.x & 0xFFFFu);
    value.y = (g_const.y ^ g_cbv.z) + g_cbv.x;
    value.z = (g_const.z * 31u + g_const.w) ^ (g_cbv.y * (gid.x + 1u));
    value.w = 0xA55A0000u | ((g_cbv.w + slot + gid.x) & 0xFFFFu);

    uint payload_off = (slot * 4u + grp) * 16u;
    g_out.Store4(payload_off, value);

    uint ignored;
    g_out.InterlockedAdd(1024u + slot * 4u, 1u, ignored);
    g_out.InterlockedAdd(1088u, 1u, ignored);

    float x0 = -1.0f + (float(slot) / 16.0f) * 2.0f;
    float x1 = -1.0f + (float(slot + 1u) / 16.0f) * 2.0f;
    float y_top = 1.0f - (float(grp) / 4.0f) * 2.0f;
    float y_bot = 1.0f - (float(grp + 1u) / 4.0f) * 2.0f;

    SetMeshOutputCounts(4, 2);

    verts[0].pos = float4(x0, y_top, 0.5f, 1.0f);
    verts[0].color = value;
    verts[1].pos = float4(x1, y_top, 0.5f, 1.0f);
    verts[1].color = value;
    verts[2].pos = float4(x1, y_bot, 0.5f, 1.0f);
    verts[2].color = value;
    verts[3].pos = float4(x0, y_bot, 0.5f, 1.0f);
    verts[3].color = value;

    tris[0] = uint3(0, 1, 2);
    tris[1] = uint3(0, 2, 3);
}
