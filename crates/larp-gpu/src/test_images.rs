use std::sync::Arc;

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::core::{IUnknown, Interface, s};

use crate::host::{Host, HostList, transition};
use crate::object::This;
use crate::resource::HostTexture;

pub(crate) fn texture(format: DXGI_FORMAT, size: [u32; 2], flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: flags,
        ..Default::default()
    };
    crate::dlssfg::texture(&desc, state).expect("test texture")
}

pub(crate) fn filled<const N: usize>(
    host: &Host,
    list: &HostList,
    format: DXGI_FORMAT,
    size: [u32; 2],
    flags: D3D12_RESOURCE_FLAGS,
    after: D3D12_RESOURCE_STATES,
    texel: impl Fn(u32, u32) -> [u8; N],
) -> ID3D12Resource {
    let texture = texture(format, size, flags, D3D12_RESOURCE_STATE_COPY_DEST);
    fill(host, list, &texture, texel);
    if after != D3D12_RESOURCE_STATE_COPY_DEST {
        unsafe { list.list().ResourceBarrier(&[transition(&texture, D3D12_RESOURCE_STATE_COPY_DEST, after)]) };
    }
    texture
}

fn fill<const N: usize>(host: &Host, list: &HostList, texture: &ID3D12Resource, texel: impl Fn(u32, u32) -> [u8; N]) {
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0;
    unsafe {
        host.device.GetCopyableFootprints(&texture.GetDesc(), 0, 1, 0, Some(&mut footprint), None, None, Some(&mut total));
    }
    let (upload, bytes) = list.upload(host, total).expect("upload buffer");
    for y in 0..footprint.Footprint.Height {
        for x in 0..footprint.Footprint.Width {
            let at = footprint.Offset as usize + (y * footprint.Footprint.RowPitch) as usize + x as usize * N;
            unsafe { bytes.add(at).cast::<[u8; N]>().write_unaligned(texel(x, y)) };
        }
    }
    unsafe {
        let into = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&upload),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        list.list().CopyTextureRegion(&into, 0, 0, 0, &from, None);
    }
    list.mark_work();
}

pub(crate) struct Image {
    buffer: ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
}

pub(crate) fn read(host: &Host, list: &HostList, texture: &ID3D12Resource, state: D3D12_RESOURCE_STATES) -> Image {
    let turn = |from, to| {
        if from != to {
            unsafe { list.list().ResourceBarrier(&[transition(texture, from, to)]) };
        }
    };
    turn(state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    let (buffer, footprint) = crate::capture::read_back(&host.device, list.list(), texture).expect("read back");
    turn(D3D12_RESOURCE_STATE_COPY_SOURCE, state);
    list.mark_work();
    Image { buffer, footprint }
}

impl Image {
    pub(crate) fn texels<const N: usize>(&self) -> Vec<Vec<[u8; N]>> {
        let of = &self.footprint.Footprint;
        let mut bytes = std::ptr::null_mut();
        unsafe { self.buffer.Map(0, None, Some(&mut bytes)) }.expect("map read back");
        let rows = (0..of.Height)
            .map(|y| {
                (0..of.Width)
                    .map(|x| {
                        let at = self.footprint.Offset as usize + (y * of.RowPitch) as usize + x as usize * N;
                        unsafe { bytes.cast::<u8>().add(at).cast::<[u8; N]>().read_unaligned() }
                    })
                    .collect()
            })
            .collect();
        unsafe { self.buffer.Unmap(0, None) };
        rows
    }
}

pub(crate) struct TitleTarget {
    owner: IUnknown,
    pub(crate) host: Arc<HostTexture>,
}

impl TitleTarget {
    pub(crate) fn new(size: [u32; 2]) -> Self {
        Self::of(DXGI_FORMAT_R8G8B8A8_UNORM, size, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)
    }

    pub(crate) fn of(format: DXGI_FORMAT, size: [u32; 2], flags: D3D12_RESOURCE_FLAGS) -> Self {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            CreationNodeMask: 1,
            VisibleNodeMask: 1,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: flags,
            ..Default::default()
        };
        let mut raw = std::ptr::null();
        let made = crate::resource::create_committed(
            std::ptr::null(),
            std::ptr::from_ref(&heap).cast(),
            0,
            std::ptr::from_ref(&desc).cast(),
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            std::ptr::null(),
            &crate::resource::PAGEABLE_IIDS[0],
            &mut raw,
        );
        assert_eq!(made, crate::object::S_OK);
        let owner = unsafe { IUnknown::from_raw(raw.cast_mut().cast()) };
        let host = crate::resource::host_copy(raw).expect("host texture");
        TitleTarget { owner, host }
    }

    pub(crate) fn this(&self) -> This {
        self.owner.as_raw() as This
    }

    fn turn(&self, list: &HostList, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) {
        unsafe { list.list().ResourceBarrier(&[transition(&self.host.texture, from, to)]) };
    }

    pub(crate) fn fill(&self, host: &Host, list: &HostList, texel: impl Fn(u32, u32) -> [u8; 4]) {
        self.turn(list, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        fill(host, list, &self.host.texture, texel);
        self.turn(list, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
    }

    pub(crate) fn drawn(&self, list: &HostList, draw: impl FnOnce()) {
        self.turn(list, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET);
        draw();
        self.turn(list, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COMMON);
    }

    pub(crate) fn read(&self, host: &Host, list: &HostList) -> Image {
        read(host, list, &self.host.texture, D3D12_RESOURCE_STATE_COMMON)
    }
}

const COMPOSITE: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility=SHADER_VISIBILITY_PIXEL)"
Texture2D<float4> interface_colour : register(t0);
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position
{
    return float4(float(i & 1u) * 4.0 - 1.0, float(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
[RootSignature(RS)]
float4 shade(float4 at : SV_Position) : SV_Target
{
    return interface_colour.Load(int3(at.xy, 0));
}
"#;

pub(crate) struct Composite {
    size: [u32; 2],
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    views: ID3D12DescriptorHeap,
    _interface: ID3D12Resource,
}

impl Composite {
    pub(crate) fn of(host: &Host, interface: &ID3D12Resource, size: [u32; 2]) -> Self {
        let vs = crate::host::compile(COMPOSITE, s!("corner"), s!("vs_5_1")).unwrap();
        let ps = crate::host::compile(COMPOSITE, s!("shade"), s!("ps_5_1")).unwrap();
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: true.into(),
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &ps[..]).unwrap();
            let pso = host
                .device
                .CreateGraphicsPipelineState(&D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    VS: code(&vs[..]),
                    PS: code(&ps[..]),
                    BlendState: blend,
                    SampleMask: u32::MAX,
                    RasterizerState: D3D12_RASTERIZER_DESC {
                        FillMode: D3D12_FILL_MODE_SOLID,
                        CullMode: D3D12_CULL_MODE_NONE,
                        DepthClipEnable: true.into(),
                        ..Default::default()
                    },
                    PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                    NumRenderTargets: 1,
                    RTVFormats: formats,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                })
                .unwrap();
            let views: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .unwrap();
            host.device.CreateShaderResourceView(interface, None, views.GetCPUDescriptorHandleForHeapStart());
            Composite { size, root, pso, views, _interface: interface.clone() }
        }
    }

    pub(crate) fn bind(&self, list: &HostList) {
        let [width, height] = self.size;
        let list = list.list();
        unsafe {
            list.SetDescriptorHeaps(&[Some(self.views.clone())]);
            list.SetGraphicsRootSignature(&self.root);
            list.SetGraphicsRootDescriptorTable(0, self.views.GetGPUDescriptorHandleForHeapStart());
            list.SetPipelineState(&self.pso);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.RSSetViewports(&[D3D12_VIEWPORT { Width: width as f32, Height: height as f32, MaxDepth: 1.0, ..Default::default() }]);
            list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: width as i32, bottom: height as i32 }]);
        }
    }

    pub(crate) fn draw(&self, list: &HostList) {
        unsafe { list.list().DrawInstanced(3, 1, 0, 0) };
    }
}

pub(crate) fn premultiplied_interface(x: u32, y: u32) -> [u8; 4] {
    let alpha = if x < 8 { 0 } else { (x * 5 + y * 3) as u8 };
    let of = |share: u32| (u32::from(alpha) * share / 255) as u8;
    [of(x * 5 % 256), of(y * 7 % 256), of(200), alpha]
}

pub(crate) fn over(interface: [u8; 4], under: [f32; 4]) -> [f32; 4] {
    let through = 1.0 - f32::from(interface[3]) / 255.0;
    std::array::from_fn(|i| f32::from(interface[i]) + through * under[i])
}

pub(crate) fn assert_close(found: &[Vec<[u8; 4]>], expected: impl Fn(u32, u32) -> [f32; 4], tolerance: f32) {
    for (y, row) in found.iter().enumerate() {
        for (x, texel) in row.iter().enumerate() {
            let expected = expected(x as u32, y as u32);
            let close = texel.iter().zip(expected).all(|(&got, want)| (f32::from(got) - want).abs() <= tolerance);
            assert!(close, "({x}, {y}): {texel:?} is not {expected:?}");
        }
    }
}
