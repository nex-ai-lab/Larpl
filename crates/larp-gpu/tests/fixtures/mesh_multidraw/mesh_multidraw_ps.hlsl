// Clean-room SM 6.5 pixel shader for multi-draw ExecuteIndirect hardware parity tests.
// Compile: dxc -T ps_6_5 -E main -O3 -Fo mesh_multidraw_ps.dxil mesh_multidraw_ps.hlsl
struct MeshVert
{
    float4 pos : SV_Position;
    nointerpolation uint4 color : TEXCOORD0;
};

uint4 main(MeshVert inp) : SV_Target0
{
    return inp.color;
}
