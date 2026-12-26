cbuffer Records : register(b5) { uint4 rows[4096]; };

RWByteAddressBuffer g_out : register(u0, space0);

struct MeshVert
{
    float4 pos : SV_Position;
    nointerpolation uint4 color : TEXCOORD0;
};

[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void ms(
    uint3 gid : SV_GroupID,
    out vertices MeshVert verts[4],
    out indices uint3 tris[2])
{
    uint4 title = rows[0];
    Buffer<uint4> geometry = ResourceDescriptorHeap[rows[1].x];
    Buffer<uint> materials = ResourceDescriptorHeap[rows[1].y];
    uint4 view = geometry[0];
    uint material = materials[0];
    uint slot = title.x & 15;
    uint grp = gid.x & 3;
    uint4 value = uint4((slot << 16) | gid.x,
        (title.y ^ view.z) + view.x,
        (title.z * 31 + (title.w ^ material)) ^ (view.y * (gid.x + 1)),
        0xA55A0000 | ((view.w + slot + gid.x) & 0xffff));

    g_out.Store4((slot * 4u + grp) * 16u, value);
    uint ignored;
    g_out.InterlockedAdd(1024u + slot * 4u, 1u, ignored);
    g_out.InterlockedAdd(1088u, 1u, ignored);

    float x0 = -1.0f + (float(slot) / 16.0f) * 2.0f;
    float x1 = -1.0f + (float(slot + 1u) / 16.0f) * 2.0f;
    float y_top = 1.0f - (float(grp) / 4.0f) * 2.0f;
    float y_bot = 1.0f - (float(grp + 1u) / 4.0f) * 2.0f;

    value.z ^= material ^ title.y;
    SetMeshOutputCounts(4, 2);
    verts[0].pos = float4(x0, y_top, 0.5f, 1.0f);
    verts[1].pos = float4(x1, y_top, 0.5f, 1.0f);
    verts[2].pos = float4(x1, y_bot, 0.5f, 1.0f);
    verts[3].pos = float4(x0, y_bot, 0.5f, 1.0f);
    verts[0].color = value;
    verts[1].color = value;
    verts[2].color = value;
    verts[3].color = value;
    tris[0] = uint3(0, 1, 2);
    tris[1] = uint3(0, 2, 3);
}

uint4 ps(MeshVert input) : SV_Target
{
    uint4 value = input.color;
    Buffer<uint> materials = ResourceDescriptorHeap[rows[1].y];
    value.z ^= materials[0] ^ rows[0].y;
    return value;
}
