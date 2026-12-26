use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{PCSTR, s};

use crate::host::{Host, HostList, transition};
use crate::hudless::Hud;

const SOURCE: &str = r#"
#define RS "DescriptorTable(SRV(t0, numDescriptors=2), visibility=SHADER_VISIBILITY_PIXEL)"
Texture2D<float4> title : register(t0);
Texture2D<float4> painted : register(t1);

[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position
{
    return float4(float(i & 1u) * 4.0 - 1.0, float(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

[RootSignature(RS)]
float4 open(float4 at : SV_Position) : SV_Target
{
    return 0.0;
}

[RootSignature(RS)]
float coverage(float4 at : SV_Position) : SV_Target
{
    int3 p = int3(at.xy, 0);
    float4 t = title.Load(p);
    float under = max(saturate(t.a), any(t.rgb > 0.0) ? 1.0 / 255.0 : 0.0);
    return 1.0 - (1.0 - under) * (1.0 - saturate(painted.Load(p).a));
}
"#;

const VIEW_PAIRS: u32 = 32;
const COVERAGE_COUNT: usize = 6;
pub(crate) const TAG_STATE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0,
);

struct Pass {
    size: [u32; 2],
    format: DXGI_FORMAT,
    root: ID3D12RootSignature,
    open: ID3D12PipelineState,
    merge: ID3D12PipelineState,
    views: ID3D12DescriptorHeap,
    next: AtomicU32,
    painted: ID3D12Resource,
    coverage: Vec<Arc<ID3D12Resource>>,
}

unsafe impl Send for Pass {}
unsafe impl Sync for Pass {}

type Made = (([u32; 2], DXGI_FORMAT), Option<Arc<Pass>>);
static PASS: Mutex<Option<Made>> = Mutex::new(None);

pub(crate) struct Open {
    pass: Arc<Pass>,
    title: Option<Arc<ID3D12Resource>>,
    coverage: Arc<ID3D12Resource>,
}

fn texture(like: &D3D12_RESOURCE_DESC, format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let mut desc = *like;
    desc.Format = format;
    desc.Flags = flags;
    desc.Alignment = 0;
    crate::dlssfg::texture(&desc, state)
}

fn pipeline(device: &ID3D12Device, root: &ID3D12RootSignature, entry: PCSTR, format: DXGI_FORMAT, mask: u8) -> windows::core::Result<ID3D12PipelineState> {
    let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1"))?;
    let ps = crate::host::compile(SOURCE, entry, s!("ps_5_1"))?;
    let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() };
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0].RenderTargetWriteMask = mask;
    let mut formats = [DXGI_FORMAT_UNKNOWN; 8];
    formats[0] = format;
    let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: unsafe { std::mem::transmute_copy(root) },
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
    };
    unsafe { device.CreateGraphicsPipelineState(&desc) }
}

impl Pass {
    fn new(host: &Host, back: &ID3D12Resource, format: DXGI_FORMAT, size: [u32; 2]) -> Option<Pass> {
        let make = || -> windows::core::Result<_> {
            let ps = crate::host::compile(SOURCE, s!("coverage"), s!("ps_5_1"))?;
            let root: ID3D12RootSignature = unsafe { host.device.CreateRootSignature(0, &ps[..])? };
            let open = pipeline(&host.device, &root, s!("open"), format, D3D12_COLOR_WRITE_ENABLE_ALPHA.0 as u8)?;
            let merge = pipeline(&host.device, &root, s!("coverage"), DXGI_FORMAT_R8_UNORM, D3D12_COLOR_WRITE_ENABLE_RED.0 as u8)?;
            let views: ID3D12DescriptorHeap = unsafe {
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: VIEW_PAIRS * 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })?
            };
            Ok((root, open, merge, views))
        };
        let (root, open, merge, views) =
            make().inspect_err(|e| tracing::warn!(error = %e, "interface coverage: no pass, none is tagged")).ok()?;
        let like = unsafe { back.GetDesc() };
        let painted = texture(&like, format, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST)?;
        let coverage = (0..COVERAGE_COUNT)
            .map(|_| texture(&like, DXGI_FORMAT_R8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, TAG_STATE).map(Arc::new))
            .collect::<Option<Vec<_>>>()?;
        Some(Pass { size, format, root, open, merge, views, next: AtomicU32::new(0), painted, coverage })
    }

    fn fill(&self, host: &Host, list: &ID3D12GraphicsCommandList, target: &ID3D12Resource, pipeline: &ID3D12PipelineState) {
        let [width, height] = self.size;
        let rtv = host.rtv(0, Some(target), None);
        unsafe {
            list.SetGraphicsRootSignature(&self.root);
            list.SetPipelineState(pipeline);
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            list.RSSetViewports(&[D3D12_VIEWPORT { Width: width as f32, Height: height as f32, MaxDepth: 1.0, ..Default::default() }]);
            list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: width as i32, bottom: height as i32 }]);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        }
    }

    fn view_pair(&self, host: &Host, title: Option<&ID3D12Resource>) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        let step = unsafe { host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
        let at = self.next.fetch_add(1, Ordering::Relaxed) % VIEW_PAIRS * 2;
        let view = |format| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
        };
        unsafe {
            let cpu = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: self.views.GetCPUDescriptorHandleForHeapStart().ptr + ((at + i) * step) as usize,
            };
            host.device.CreateShaderResourceView(title, Some(&view(DXGI_FORMAT_R8G8B8A8_UNORM)), cpu(0));
            host.device.CreateShaderResourceView(&self.painted, Some(&view(self.format)), cpu(1));
            D3D12_GPU_DESCRIPTOR_HANDLE { ptr: self.views.GetGPUDescriptorHandleForHeapStart().ptr + u64::from(at * step) }
        }
    }
}

pub(crate) fn vram_bytes() -> u64 {
    let slot = PASS.lock().unwrap_or_else(|e| e.into_inner());
    slot.as_ref().and_then(|(_, pass)| pass.as_ref()).map_or(0, |pass| {
        u64::from(pass.size[0]) * u64::from(pass.size[1]) * (4 + pass.coverage.len() as u64)
    })
}

pub(crate) fn release() {
    *PASS.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

pub(crate) fn supported(format: DXGI_FORMAT) -> bool {
    matches!(format, DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM)
}

pub(crate) fn open(host: &Host, copy: &HostList, back: &ID3D12Resource, format: DXGI_FORMAT, size: [u32; 2], hud: Hud) -> Option<Open> {
    let title = match hud {
        Hud::Unknown => return None,
        Hud::Absent => None,
        Hud::Drawn(title) => Some(title),
    };
    if !supported(format) {
        return None;
    }
    let pass = {
        let mut slot = PASS.lock().unwrap_or_else(|e| e.into_inner());
        let wanted = (size, format);
        if slot.as_ref().is_none_or(|(made, _)| *made != wanted) {
            *slot = Some((wanted, Pass::new(host, back, format, size).map(Arc::new)));
        }
        slot.as_ref()?.1.clone()?
    };
    let coverage = pass.coverage.iter().find(|t| Arc::strong_count(t) == 1).cloned()?;
    pass.fill(host, copy.list(), back, &pass.open);
    unsafe { copy.list().DrawInstanced(3, 1, 0, 0) };
    Some(Open { pass, title, coverage })
}

impl Open {
    pub(crate) fn finish(self, host: &Host, copy: &HostList, back: &ID3D12Resource) -> Arc<ID3D12Resource> {
        let Open { pass, title, coverage } = self;
        let list = copy.list();
        let table = pass.view_pair(host, title.as_deref());
        unsafe {
            list.CopyResource(&pass.painted, back);
            list.ResourceBarrier(&[
                transition(&pass.painted, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                transition(&coverage, TAG_STATE, D3D12_RESOURCE_STATE_RENDER_TARGET),
            ]);
            list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
            pass.fill(host, list, &coverage, &pass.merge);
            list.SetGraphicsRootDescriptorTable(0, table);
            list.DrawInstanced(3, 1, 0, 0);
            list.ResourceBarrier(&[
                transition(&pass.painted, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
                transition(&coverage, D3D12_RESOURCE_STATE_RENDER_TARGET, TAG_STATE),
            ]);
        }
        copy.hold(Box::new((pass, title, coverage.clone())));
        coverage
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_images::{Image, filled, read};

    const SIZE: [u32; 2] = [40, 24];
    const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;

    fn scene(x: u32, y: u32) -> [u8; 4] {
        [(x * 6) as u8, (y * 10) as u8, (x + y) as u8, 255]
    }

    fn presented(hud: impl FnOnce(&Host, &HostList) -> Hud, painted: &[([f32; 4], RECT)]) -> [Image; 3] {
        let host = crate::host::host().unwrap();
        let list = host.new_list().unwrap();
        let target = D3D12_RESOURCE_STATE_RENDER_TARGET;
        let back = filled(host, &list, FORMAT, SIZE, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, target, scene);
        let hud = hud(host, &list);
        let opened = open(host, &list, &back, FORMAT, SIZE, hud).expect("a coverage pass");
        let cleared = read(host, &list, &back, target);
        for (colour, rect) in painted {
            unsafe { list.list().ClearRenderTargetView(host.rtv(0, Some(&back), None), colour, Some(&[*rect])) };
        }
        unsafe { list.list().ResourceBarrier(&[transition(&back, target, D3D12_RESOURCE_STATE_COPY_SOURCE)]) };
        let coverage = opened.finish(host, &list, &back);
        let shown = read(host, &list, &back, D3D12_RESOURCE_STATE_COPY_SOURCE);
        let coverage = read(host, &list, &coverage, TAG_STATE);
        list.close();
        host.execute(&[&list]);
        unsafe { host.device.GetDeviceRemovedReason() }.expect("device removed");
        [cleared, shown, coverage]
    }

    fn band(left: i32, right: i32) -> RECT {
        RECT { left, top: 0, right, bottom: SIZE[1] as i32 }
    }

    fn every_pixel<T>(value: impl Fn(u32, u32) -> T) -> Vec<Vec<T>> {
        (0..SIZE[1]).map(|y| (0..SIZE[0]).map(|x| value(x, y)).collect()).collect()
    }

    #[test]
    fn opening_clears_only_the_back_buffer_s_alpha() {
        let [cleared, shown, _] = presented(|_, _| Hud::Absent, &[]);
        let [r, g, b] = [0, 1, 2].map(|i| move |x, y| scene(x, y)[i]);
        let expected = every_pixel(|x, y| [r(x, y), g(x, y), b(x, y), 0]);
        assert_eq!(cleared.texels::<4>(), expected);
        assert_eq!(shown.texels::<4>(), expected);
    }

    #[test]
    fn coverage_joins_the_title_s_alpha_with_what_we_painted() {
        let title = |x: u32, _| match x / 8 {
            0 => [0, 0, 0, 0],
            1 => [64, 64, 64, 128],
            2 => [9, 0, 0, 0],
            3 => [255, 255, 255, 255],
            _ => [0, 0, 0, 0],
        };
        let half = [0.0, 0.0, 0.0, 128.0 / 255.0];
        let drawn = |host: &Host, list: &HostList| {
            let state = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
            Hud::Drawn(Arc::new(filled(host, list, FORMAT, SIZE, D3D12_RESOURCE_FLAG_NONE, state, title)))
        };
        let [_, _, coverage] = presented(drawn, &[(half, band(4, 12)), ([1.0; 4], band(36, 40))]);
        let expected = every_pixel(|x, _| {
            [match x {
                0..4 => 0,
                4..8 => 128,
                8..12 => 192,
                12..16 => 128,
                16..24 => 1,
                24..32 => 255,
                32..36 => 0,
                _ => 255,
            }]
        });
        assert_eq!(coverage.texels::<1>(), expected);
    }

    #[test]
    fn a_frame_without_interface_or_overlay_covers_nothing() {
        let [_, _, coverage] = presented(|_, _| Hud::Absent, &[]);
        assert_eq!(coverage.texels::<1>(), every_pixel(|_, _| [0]));
    }

    #[test]
    fn an_unknown_interface_or_another_format_opens_nothing() {
        let host = crate::host::host().unwrap();
        let list = host.new_list().unwrap();
        let state = D3D12_RESOURCE_STATE_RENDER_TARGET;
        let back = |format| crate::test_images::texture(format, SIZE, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, state);
        let ours = back(FORMAT);
        assert!(open(host, &list, &ours, FORMAT, SIZE, Hud::Unknown).is_none());
        for format in [DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT] {
            assert!(open(host, &list, &back(format), format, SIZE, Hud::Absent).is_none(), "{format:?}");
        }
        assert!(open(host, &list, &ours, FORMAT, SIZE, Hud::Absent).is_some());
        list.close();
    }
}
