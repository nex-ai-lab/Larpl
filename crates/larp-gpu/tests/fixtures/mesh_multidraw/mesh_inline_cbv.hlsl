cbuffer Records : register(b5) { uint4 rows[4096]; };

RWByteAddressBuffer g_out : register(u0, space0);

struct MeshVert
{
    float4 pos : SV_Position;
    nointerpolation uint4 color : TEXCOORD0;
};

uint4 record_row(uint at) { return rows[at]; }

uint4 draw_salt() { return record_row(3); }

uint material() { return record_row(4).x ^ record_row(5).y; }

[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void ms(
    uint3 gid : SV_GroupID,
    out vertices MeshVert verts[4],
    out indices uint3 tris[2])
{
    uint4 title = record_row(0);
    uint4 view = record_row(1) ^ record_row(2) ^ draw_salt();
    uint slot = title.x & 15;
    uint grp = gid.x & 3;
    uint4 value = uint4((slot << 16) | gid.x,
        (title.y ^ view.z) + view.x,
        (title.z * 31 + (title.w ^ material())) ^ (view.y * (gid.x + 1)),
        0xA55A0000 | ((view.w + slot + gid.x) & 0xffff));

    g_out.Store4((slot * 4u + grp) * 16u, value);
    uint ignored;
    g_out.InterlockedAdd(1024u + slot * 4u, 1u, ignored);
    g_out.InterlockedAdd(1088u, 1u, ignored);

    float x0 = -1.0f + (float(slot) / 16.0f) * 2.0f;
    float x1 = -1.0f + (float(slot + 1u) / 16.0f) * 2.0f;
    float y_top = 1.0f - (float(grp) / 4.0f) * 2.0f;
    float y_bot = 1.0f - (float(grp + 1u) / 4.0f) * 2.0f;

    value.z ^= material();
    value ^= draw_salt();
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
    uint4 value = input.color ^ draw_salt();
    value.z ^= material();
    return value;
}

[numthreads(1, 1, 1)]
void cs(uint3 id : SV_DispatchThreadID)
{
    uint slot = id.x;
    uint4 view = uint4(101 + slot, 3 * slot, 17 ^ slot, 27 + slot);
    uint4 mixed = uint4(7 * slot + 3, 11 * slot + 5, 13 * slot + 9, 0x5a5a0000 | slot);
    uint4 salt = 31 * mixed + 17;
    g_out.Store4(slot * 256, 0xDEADBEEF);
    g_out.Store4(slot * 256 + 16, view ^ mixed ^ salt);
    g_out.Store4(slot * 256 + 32, 0xDEADBEEF);
    g_out.Store4(slot * 256 + 48, mixed);
    g_out.Store4(slot * 256 + 64, salt);
}
