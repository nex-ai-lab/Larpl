use std::any::Any;
use std::mem::ManuallyDrop;

use larp_ui::blur::{BlurPlan, level_sizes};
use larp_ui::primitives::{FramePacket, OutputSpec, Stamp};
use larp_ui::resolve::OutputMode;
use larp_ui::shade::UiParams;
use larp_ui::text::{ATLAS_SIZE, GlyphAtlas};
use windows::Win32::Foundation::{E_INVALIDARG, RECT};
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::constants::{GlassConstants, ResolveConstants, UiConstants};
use crate::device::Gpu;
use crate::frame::{FrameCore, FrameError};
use crate::pass::{Exec, FrameSource, Res, St, TargetPass, Transition, plan_for, record};
use crate::retain::{Disposition, Retention};
use crate::ring::{TOTAL_BYTES, UiGate, UploadRing};
use crate::shaders;
use crate::upload::{Footprint, UploadError, copy_rows_in, copy_rows_out};

const GLASS_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;

const SRV_SCRATCH: u32 = 0;
const SRV_A: u32 = 1;
const UAV_A: u32 = 2;
const SRV_B: u32 = 3;
const UAV_B: u32 = 4;
const UAV_C: u32 = 5;
const SRV_ATLAS: u32 = 6;
const SRV_C: u32 = 7;
const SRV_ATLAS_NO_GLASS: u32 = 8;
const SRV_NULL: u32 = 9;
const TARGET_SRVS: usize = 4;
const RETAINED_FENCE: u64 = u64::MAX - 1;
const SRV_TARGET: u32 = 10;
const DESCRIPTORS: u32 = SRV_TARGET + TARGET_SRVS as u32;

pub const RTV_FORMATS: [DXGI_FORMAT; 3] = [
    DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
    DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
    DXGI_FORMAT_R16G16B16A16_FLOAT,
];

#[derive(Debug)]
pub enum RenderError {
    Device(windows::core::Error),
    Frame(FrameError),
    Upload(UploadError),
    UnsupportedFormat(DXGI_FORMAT),
    UnsupportedState(D3D12_RESOURCE_STATES),
    ModeMismatch {
        format: DXGI_FORMAT,
        mode: OutputMode,
    },
    TargetSize {
        expected: (u32, u32),
        got: (u32, u32),
    },
    NoScratch,
}

impl std::fmt::Display for RenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for RenderError {}

impl From<windows::core::Error> for RenderError {
    fn from(e: windows::core::Error) -> Self {
        Self::Device(e)
    }
}

impl From<FrameError> for RenderError {
    fn from(e: FrameError) -> Self {
        Self::Frame(e)
    }
}

impl From<UploadError> for RenderError {
    fn from(e: UploadError) -> Self {
        Self::Upload(e)
    }
}

pub type Result<T> = std::result::Result<T, RenderError>;

pub(crate) fn heap(kind: D3D12_HEAP_TYPE) -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: kind,
        ..Default::default()
    }
}

pub(crate) fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    }
}

pub(crate) fn texture_desc(
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: width as u64,
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: flags,
        ..Default::default()
    }
}

pub(crate) fn committed(
    device: &ID3D12Device,
    kind: D3D12_HEAP_TYPE,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let mut made: Option<ID3D12Resource> = None;
    unsafe {
        device.CreateCommittedResource(
            &heap(kind),
            D3D12_HEAP_FLAG_NONE,
            desc,
            state,
            None,
            &mut made,
        )?
    };
    made.ok_or_else(windows::core::Error::empty)
}

pub(crate) fn transition(
    res: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(res) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

pub(crate) fn state(s: St) -> D3D12_RESOURCE_STATES {
    match s {
        St::Present => D3D12_RESOURCE_STATE_COMMON,
        St::CopySource => D3D12_RESOURCE_STATE_COPY_SOURCE,
        St::CopyDest => D3D12_RESOURCE_STATE_COPY_DEST,
        St::RenderTarget => D3D12_RESOURCE_STATE_RENDER_TARGET,
        St::ComputeRead => D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        St::PixelRead => D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        St::Unordered => D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    }
}

fn external_state(s: D3D12_RESOURCE_STATES) -> Result<St> {
    match s {
        D3D12_RESOURCE_STATE_COMMON => Ok(St::Present),
        D3D12_RESOURCE_STATE_COPY_DEST => Ok(St::CopyDest),
        D3D12_RESOURCE_STATE_COPY_SOURCE => Ok(St::CopySource),
        D3D12_RESOURCE_STATE_RENDER_TARGET => Ok(St::RenderTarget),
        other => Err(RenderError::UnsupportedState(other)),
    }
}

fn code(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE {
        pShaderBytecode: bytes.as_ptr().cast(),
        BytecodeLength: bytes.len(),
    }
}

pub(crate) fn copy_location_sub(res: &ID3D12Resource) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(res) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    }
}

pub(crate) fn copy_location_buffer(
    res: &ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(res) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: footprint,
        },
    }
}

pub(crate) fn bytes_per_pixel(format: DXGI_FORMAT) -> Result<u32> {
    match format {
        DXGI_FORMAT_R8_UNORM => Ok(1),
        DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        | DXGI_FORMAT_R8G8B8A8_TYPELESS
        | DXGI_FORMAT_B8G8R8A8_UNORM
        | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
        | DXGI_FORMAT_B8G8R8A8_TYPELESS
        | DXGI_FORMAT_R10G10B10A2_UNORM => Ok(4),
        DXGI_FORMAT_R16G16B16A16_FLOAT => Ok(8),
        DXGI_FORMAT_R32G32B32A32_FLOAT => Ok(16),
        other => Err(RenderError::UnsupportedFormat(other)),
    }
}

pub(crate) fn footprint_of(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
) -> Result<(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, Footprint)> {
    let mut placed = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut rows = 0u32;
    let mut total = 0u64;
    unsafe {
        device.GetCopyableFootprints(
            desc,
            0,
            1,
            0,
            Some(&mut placed),
            Some(&mut rows),
            None,
            Some(&mut total),
        );
    }
    let fp = Footprint {
        offset: placed.Offset,
        row_pitch: placed.Footprint.RowPitch,
        width: placed.Footprint.Width,
        height: rows,
        bytes_per_pixel: bytes_per_pixel(desc.Format)?,
        total,
    };
    if total == u64::MAX || fp.width as u64 != desc.Width || rows != desc.Height {
        return Err(RenderError::Device(windows::core::Error::new(
            E_INVALIDARG,
            "copyable footprint does not cover the resource",
        )));
    }
    Ok((placed, fp))
}

pub(crate) struct MappedBuffer {
    res: ID3D12Resource,
    ptr: *mut u8,
    len: usize,
}

impl MappedBuffer {
    pub(crate) fn new(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, len: u64) -> Result<Self> {
        let state = if kind == D3D12_HEAP_TYPE_READBACK {
            D3D12_RESOURCE_STATE_COPY_DEST
        } else {
            D3D12_RESOURCE_STATE_GENERIC_READ
        };
        let res = committed(device, kind, &buffer_desc(len), state)?;
        let mut p = std::ptr::null_mut();
        unsafe { res.Map(0, None, Some(&mut p))? };
        if p.is_null() {
            return Err(RenderError::Device(windows::core::Error::empty()));
        }
        Ok(Self {
            res,
            ptr: p.cast(),
            len: usize::try_from(len).map_err(|_| UploadError::Overflow)?,
        })
    }

    pub(crate) fn resource(&self) -> &ID3D12Resource {
        &self.res
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    pub(crate) fn gpu_va(&self) -> u64 {
        unsafe { self.res.GetGPUVirtualAddress() }
    }
}

impl Drop for MappedBuffer {
    fn drop(&mut self) {
        unsafe { self.res.Unmap(0, None) };
    }
}

pub struct OneShot {
    pub allocator: ID3D12CommandAllocator,
    pub list: ID3D12GraphicsCommandList,
}

impl OneShot {
    pub fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        unsafe {
            let allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
            Ok(Self { allocator, list })
        }
    }

    pub fn reset(&self) -> windows::core::Result<()> {
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)
        }
    }

    pub fn run_keeping(
        self,
        gpu: &mut Gpu,
        keep: impl Any,
        submitted: impl FnOnce(),
    ) -> windows::core::Result<()> {
        self.run_with(gpu, keep, submitted, |gpu, list| gpu.execute(list))
    }

    fn run_with(
        self,
        gpu: &mut Gpu,
        keep: impl Any,
        submitted: impl FnOnce(),
        execute: impl FnOnce(&mut Gpu, &ID3D12GraphicsCommandList) -> windows::core::Result<u64>,
    ) -> windows::core::Result<()> {
        unsafe { self.list.Close()? };
        let executed = execute(gpu, &self.list);
        submitted();
        let fence = match executed {
            Ok(fence) => fence,
            Err(e) => {
                gpu.retire_unfenced((self, keep));
                return Err(e);
            }
        };
        if let Err(e) = gpu.wait(fence) {
            gpu.retire_after(fence, (self, keep));
            return Err(e);
        }
        Ok(())
    }
}

pub(crate) fn upload_texture(
    gpu: &mut Gpu,
    dst: &ID3D12Resource,
    rows: &[u8],
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> Result<()> {
    let mut state = before;
    upload_tracked(gpu, dst, rows, &mut state, after, || {})
}

fn upload_tracked(
    gpu: &mut Gpu,
    dst: &ID3D12Resource,
    rows: &[u8],
    state: &mut D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
    on_submit: impl FnOnce(),
) -> Result<()> {
    let before = *state;
    let device = gpu.device.clone();
    let desc = unsafe { dst.GetDesc() };
    let (placed, fp) = footprint_of(&device, &desc)?;
    let mut staging = MappedBuffer::new(&device, D3D12_HEAP_TYPE_UPLOAD, fp.total)?;
    copy_rows_in(staging.bytes_mut(), &fp, rows)?;
    let shot = OneShot::new(&device)?;
    unsafe {
        if before != D3D12_RESOURCE_STATE_COPY_DEST {
            shot.list
                .ResourceBarrier(&[transition(dst, before, D3D12_RESOURCE_STATE_COPY_DEST)]);
        }
        shot.list.CopyTextureRegion(
            &copy_location_sub(dst),
            0,
            0,
            0,
            &copy_location_buffer(staging.resource(), placed),
            None,
        );
        if after != D3D12_RESOURCE_STATE_COPY_DEST {
            shot.list
                .ResourceBarrier(&[transition(dst, D3D12_RESOURCE_STATE_COPY_DEST, after)]);
        }
    }
    let keep = (staging, dst.clone());
    shot.run_keeping(gpu, keep, || {
        *state = after;
        on_submit();
    })?;
    Ok(())
}

pub(crate) fn read_texture(
    gpu: &mut Gpu,
    src: &ID3D12Resource,
    rest: D3D12_RESOURCE_STATES,
    out: &mut [u8],
) -> Result<()> {
    let device = gpu.device.clone();
    let desc = unsafe { src.GetDesc() };
    let (placed, fp) = footprint_of(&device, &desc)?;
    let back = MappedBuffer::new(&device, D3D12_HEAP_TYPE_READBACK, fp.total)?;
    let shot = OneShot::new(&device)?;
    unsafe {
        if rest != D3D12_RESOURCE_STATE_COPY_SOURCE {
            shot.list
                .ResourceBarrier(&[transition(src, rest, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        }
        shot.list.CopyTextureRegion(
            &copy_location_buffer(back.resource(), placed),
            0,
            0,
            0,
            &copy_location_sub(src),
            None,
        );
        if rest != D3D12_RESOURCE_STATE_COPY_SOURCE {
            shot.list
                .ResourceBarrier(&[transition(src, D3D12_RESOURCE_STATE_COPY_SOURCE, rest)]);
        }
    }
    let back = std::rc::Rc::new(back);
    shot.run_keeping(gpu, (std::rc::Rc::clone(&back), src.clone()), || {})?;
    copy_rows_out(back.bytes(), &fp, out)?;
    Ok(())
}

fn scratch_formats(rtv: DXGI_FORMAT) -> Result<(DXGI_FORMAT, DXGI_FORMAT)> {
    match rtv {
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => Ok((
            DXGI_FORMAT_R8G8B8A8_TYPELESS,
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        )),
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => Ok((
            DXGI_FORMAT_B8G8R8A8_TYPELESS,
            DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
        )),
        DXGI_FORMAT_R16G16B16A16_FLOAT => Ok((
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        )),
        other => Err(RenderError::UnsupportedFormat(other)),
    }
}

fn pso_index(rtv: DXGI_FORMAT) -> Result<usize> {
    RTV_FORMATS
        .iter()
        .position(|f| *f == rtv)
        .ok_or(RenderError::UnsupportedFormat(rtv))
}

fn check_mode(rtv: DXGI_FORMAT, mode: OutputMode) -> Result<()> {
    let ok = match rtv {
        TEN_BIT => matches!(mode, OutputMode::SdrUnorm | OutputMode::Pq { .. }),
        DXGI_FORMAT_R16G16B16A16_FLOAT => {
            matches!(mode, OutputMode::LinearSdr | OutputMode::Scrgb { .. })
        }
        _ => mode == OutputMode::SdrUnorm,
    };
    if ok {
        Ok(())
    } else {
        Err(RenderError::ModeMismatch { format: rtv, mode })
    }
}

/// A caller-owned render target the UI is composited into, such as a swapchain
/// backbuffer; it is left in `final_state` when the recorded commands finish.
#[derive(Clone, Copy)]
pub struct ExternalTarget<'a> {
    pub resource: &'a ID3D12Resource,
    pub rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    pub rtv_format: DXGI_FORMAT,
    pub width: u32,
    pub height: u32,
    pub initial_state: D3D12_RESOURCE_STATES,
    pub final_state: D3D12_RESOURCE_STATES,
    pub supports_srv: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Recorded {
    pub commands: u32,
    pub draws: u32,
    pub slot: Option<usize>,
    pub replay: bool,
    pub stamp: Option<Stamp>,
    pub drawn_mask: u32,
}

struct Scratch {
    res: ID3D12Resource,
    rtv_format: DXGI_FORMAT,
    #[cfg(feature = "probe-hooks")]
    clear_rtv: ID3D12DescriptorHeap,
}

struct Views {
    heap: ID3D12DescriptorHeap,
    cpu_uavs: ID3D12DescriptorHeap,
    step: u32,
}

impl Views {
    fn cpu(&self, i: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: unsafe { self.heap.GetCPUDescriptorHandleForHeapStart() }.ptr
                + (i * self.step) as usize,
        }
    }

    fn gpu(&self, i: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: unsafe { self.heap.GetGPUDescriptorHandleForHeapStart() }.ptr
                + (i * self.step) as u64,
        }
    }

    fn cpu_only_uav(&self, level: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: unsafe { self.cpu_uavs.GetCPUDescriptorHandleForHeapStart() }.ptr
                + (level * self.step) as usize,
        }
    }
}

fn srv_desc(format: DXGI_FORMAT) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    }
}

fn uav_desc(format: DXGI_FORMAT) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV::default(),
        },
    }
}

fn descriptor_heap(
    device: &ID3D12Device,
    kind: D3D12_DESCRIPTOR_HEAP_TYPE,
    count: u32,
    visible: bool,
) -> windows::core::Result<ID3D12DescriptorHeap> {
    unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: count,
            Flags: if visible {
                D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE
            } else {
                D3D12_DESCRIPTOR_HEAP_FLAG_NONE
            },
            NodeMask: 0,
        })
    }
}

fn clear_view(
    device: &ID3D12Device,
    res: &ID3D12Resource,
    format: DXGI_FORMAT,
) -> Result<ID3D12DescriptorHeap> {
    let heap = descriptor_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, false)?;
    unsafe {
        device.CreateRenderTargetView(
            res,
            Some(&D3D12_RENDER_TARGET_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                ..Default::default()
            }),
            heap.GetCPUDescriptorHandleForHeapStart(),
        );
    }
    Ok(heap)
}

const TEN_BIT: DXGI_FORMAT = DXGI_FORMAT_R10G10B10A2_UNORM;

#[derive(Clone)]
struct TenBit {
    ui: ID3D12Resource,
    rtv: ID3D12DescriptorHeap,
    scene: ID3D12Resource,
    output: ID3D12Resource,
    pass: ResolvePass,
    bounds: [D3D12_BOX; crate::ring::SLOTS],
}

impl TenBit {
    fn new(gpu: &Gpu, spec: OutputSpec) -> Result<Self> {
        let texture = |format, flags, rest| {
            committed(
                &gpu.device,
                D3D12_HEAP_TYPE_DEFAULT,
                &texture_desc(spec.width, spec.height, format, flags),
                state(rest),
            )
        };
        let ui = texture(
            GLASS_FORMAT,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            St::RenderTarget,
        )?;
        let rtv = clear_view(&gpu.device, &ui, GLASS_FORMAT)?;
        let scene = texture(TEN_BIT, D3D12_RESOURCE_FLAG_NONE, St::ComputeRead)?;
        let output = texture(
            TEN_BIT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            St::Unordered,
        )?;
        let pass = ResolvePass::new(gpu)?;
        pass.bind(
            gpu,
            &ResolveViews {
                ui_tile: (&ui, GLASS_FORMAT),
                scene: (&scene, TEN_BIT),
                output: (&output, TEN_BIT),
            },
        );
        Ok(Self {
            ui,
            rtv,
            scene,
            output,
            pass,
            bounds: [D3D12_BOX::default(); crate::ring::SLOTS],
        })
    }

    // The resolve shader addresses the UI at tile-local coordinates and the
    // scene at absolute coordinates. Keep the origin with the pinned slot so
    // a replay never uses the rejected packet's bounds or rewrites live data.
    fn upload_tile(&mut self, slot: usize, packet: &FramePacket, ring: &mut [u8]) {
        use larp_ui::primitives::{Kind, QUAD_BYTES};
        let spec = packet.spec();
        let mut b = D3D12_BOX {
            left: spec.width,
            top: spec.height,
            back: 1,
            ..Default::default()
        };
        for q in packet.quads() {
            let [x, y, r, d] = q.raster_bounds();
            b.left = b.left.min(x.max(0) as u32);
            b.top = b.top.min(y.max(0) as u32);
            b.right = b.right.max(r.max(0) as u32).min(spec.width);
            b.bottom = b.bottom.max(d.max(0) as u32).min(spec.height);
        }
        self.bounds[slot] = b;
        let translate = |rect: &mut [f32; 4]| {
            for p in rect.as_chunks_mut::<2>().0 {
                p[0] -= b.left as f32;
                p[1] -= b.top as f32;
            }
        };
        for (i, mut quad) in packet.quads().iter().copied().enumerate() {
            translate(&mut quad.rect);
            // An encoded scene cannot feed the linear glass blur. Keep the
            // translucent tint and composite its coverage in the resolve.
            if quad.kind() == Kind::Glass {
                quad.kind = Kind::Solid as u8;
            }
            let start = UploadRing::quad_offset(slot) + i * QUAD_BYTES;
            ring[start..start + QUAD_BYTES].copy_from_slice(bytemuck::bytes_of(&quad));
        }
        for (i, mut clip) in packet.clips().iter().copied().enumerate() {
            translate(&mut clip);
            let start = UploadRing::clip_offset(slot) + i * 16;
            ring[start..start + 16].copy_from_slice(bytemuck::bytes_of(&clip));
        }
    }

    fn record(
        &self,
        r: &UiRenderer,
        list: &ID3D12GraphicsCommandList,
        frame: &crate::frame::Frame,
        target: &ExternalTarget,
    ) -> (u32, u32) {
        let slot = frame.shown.slot;
        let b = self.bounds[slot];
        let mut commands = 0;
        let mut current = target.initial_state;
        let mut move_target = |next| {
            if current == next {
                return 0;
            }
            unsafe { list.ResourceBarrier(&[transition(target.resource, current, next)]) };
            current = next;
            1
        };
        if frame.drawn_mask() == 0 || b.right <= b.left || b.bottom <= b.top {
            return (move_target(target.final_state), 0);
        }
        let size = [b.right - b.left, b.bottom - b.top];
        let rect = RECT {
            left: 0,
            top: 0,
            right: size[0] as i32,
            bottom: size[1] as i32,
        };
        let rtv = unsafe { self.rtv.GetCPUDescriptorHandleForHeapStart() };
        let tile = ExternalTarget {
            resource: &self.ui,
            rtv,
            rtv_format: GLASS_FORMAT,
            initial_state: state(St::RenderTarget),
            final_state: state(St::ComputeRead),
            supports_srv: false,
            ..*target
        };
        unsafe { list.ClearRenderTargetView(rtv, &[0.0; 4], Some(&[rect])) };
        commands += 1;
        let mut exec = D3dExec {
            r,
            list,
            target: &tile,
            slot,
            pso: &r.ui_psos[2],
            frame_view: SRV_SCRATCH,
            glass: false,
            commands: 0,
            heaps_set: false,
            compute_bound: false,
            graphics_bound: false,
        };
        let pass = TargetPass {
            width: target.width,
            height: target.height,
            initial: St::RenderTarget,
            final_state: St::ComputeRead,
            source: FrameSource::ScratchCopy,
            output_scale: 1.0,
        };
        let draws = record(frame, &BlurPlan::default(), pass, r.params, &mut exec);
        commands += exec.commands;
        commands += move_target(state(St::CopySource));
        unsafe {
            list.ResourceBarrier(&[transition(
                &self.scene,
                state(St::ComputeRead),
                state(St::CopyDest),
            )]);
            list.CopyTextureRegion(
                &copy_location_sub(&self.scene),
                b.left,
                b.top,
                0,
                &copy_location_sub(target.resource),
                Some(&b),
            );
            list.ResourceBarrier(&[transition(
                &self.scene,
                state(St::CopyDest),
                state(St::ComputeRead),
            )]);
        }
        self.pass.record(
            list,
            &ResolveConstants {
                mode: r.mode.id(),
                paper_white_nits: r.mode.paper_white_nits(),
                origin: [b.left, b.top],
                size,
                pad: [0; 2],
            },
        );
        commands += move_target(state(St::CopyDest));
        unsafe {
            list.ResourceBarrier(&[
                transition(&self.output, state(St::Unordered), state(St::CopySource)),
                transition(&self.ui, state(St::ComputeRead), state(St::RenderTarget)),
            ]);
            list.CopyTextureRegion(
                &copy_location_sub(target.resource),
                b.left,
                b.top,
                0,
                &copy_location_sub(&self.output),
                Some(&b),
            );
            list.ResourceBarrier(&[transition(
                &self.output,
                state(St::CopySource),
                state(St::Unordered),
            )]);
        }
        commands += 3 + 7 + 3 + move_target(target.final_state);
        (commands, draws)
    }
}

/// Records the glass and UI passes for one output; the output size is fixed
/// until `resize`, and every packet must be built for `spec()`.
pub struct UiRenderer {
    core: FrameCore,
    params: UiParams,
    mode: OutputMode,
    gate: UiGate,
    plan: BlurPlan,
    ui_root: ID3D12RootSignature,
    glass_root: ID3D12RootSignature,
    ui_psos: [ID3D12PipelineState; 3],
    down_pso: ID3D12PipelineState,
    up_pso: ID3D12PipelineState,
    ring: MappedBuffer,
    glass: [ID3D12Resource; 3],
    scratch: Option<Scratch>,
    ten: Option<TenBit>,
    atlas: ID3D12Resource,
    atlas_state: D3D12_RESOURCE_STATES,
    views: Views,
    target_srv_fences: [u64; TARGET_SRVS],
    next_target_srv: usize,
    pending_target_srv: Option<usize>,
    fence: ID3D12Fence,
    retention: Retention<Box<dyn Any>>,
}

impl Drop for UiRenderer {
    fn drop(&mut self) {
        let completed = unsafe { self.fence.GetCompletedValue() };
        match self.core.drop_disposition(completed) {
            Disposition::Free => {}
            Disposition::After(fence) => self.retention.after(fence, self.gpu_objects()),
            Disposition::UntilIdle => self.retention.unfenced(self.gpu_objects()),
        }
    }
}

impl UiRenderer {
    pub fn new(
        gpu: &mut Gpu,
        spec: OutputSpec,
        params: UiParams,
        mode: OutputMode,
    ) -> Result<Self> {
        let device = gpu.device.clone();
        unsafe {
            let ui_root: ID3D12RootSignature = device.CreateRootSignature(0, shaders::UI_VS)?;
            let glass_root: ID3D12RootSignature =
                device.CreateRootSignature(0, shaders::GLASS_DOWN)?;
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
            let pso = |format: DXGI_FORMAT| -> windows::core::Result<ID3D12PipelineState> {
                let mut formats = [DXGI_FORMAT(0); 8];
                formats[0] = format;
                device.CreateGraphicsPipelineState(&D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&ui_root),
                    VS: code(shaders::UI_VS),
                    PS: code(shaders::UI_PS),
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
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    ..Default::default()
                })
            };
            let ui_psos = [
                pso(RTV_FORMATS[0])?,
                pso(RTV_FORMATS[1])?,
                pso(RTV_FORMATS[2])?,
            ];
            let compute = |bytes: &[u8]| -> windows::core::Result<ID3D12PipelineState> {
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&glass_root),
                    CS: code(bytes),
                    ..Default::default()
                })
            };
            let down_pso = compute(shaders::GLASS_DOWN)?;
            let up_pso = compute(shaders::GLASS_UP)?;
            let ring = MappedBuffer::new(&device, D3D12_HEAP_TYPE_UPLOAD, TOTAL_BYTES as u64)?;
            let atlas = committed(
                &device,
                D3D12_HEAP_TYPE_DEFAULT,
                &texture_desc(
                    ATLAS_SIZE,
                    ATLAS_SIZE,
                    DXGI_FORMAT_R8_UNORM,
                    D3D12_RESOURCE_FLAG_NONE,
                ),
                D3D12_RESOURCE_STATE_COPY_DEST,
            )?;
            let views = Views {
                heap: descriptor_heap(
                    &device,
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    DESCRIPTORS,
                    true,
                )?,
                cpu_uavs: descriptor_heap(
                    &device,
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    3,
                    false,
                )?,
                step: device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV),
            };
            for i in [SRV_ATLAS, SRV_ATLAS_NO_GLASS] {
                device.CreateShaderResourceView(
                    &atlas,
                    Some(&srv_desc(DXGI_FORMAT_R8_UNORM)),
                    views.cpu(i),
                );
            }
            device.CreateShaderResourceView(
                None::<&ID3D12Resource>,
                Some(&srv_desc(GLASS_FORMAT)),
                views.cpu(SRV_NULL),
            );
            for i in 0..TARGET_SRVS as u32 {
                device.CreateShaderResourceView(
                    None::<&ID3D12Resource>,
                    Some(&srv_desc(GLASS_FORMAT)),
                    views.cpu(SRV_TARGET + i),
                );
            }
            let glass = Self::glass_textures(&device, &views, spec.width, spec.height)?;
            Ok(Self {
                core: FrameCore::new(spec),
                params,
                mode,
                gate: UiGate::new(),
                plan: BlurPlan::default(),
                ui_root,
                glass_root,
                ui_psos,
                down_pso,
                up_pso,
                ring,
                glass,
                scratch: None,
                ten: None,
                atlas,
                atlas_state: D3D12_RESOURCE_STATE_COPY_DEST,
                views,
                target_srv_fences: [0; TARGET_SRVS],
                next_target_srv: 0,
                pending_target_srv: None,
                fence: gpu.fence.clone(),
                retention: gpu.retention(),
            })
        }
    }

    fn glass_textures(
        device: &ID3D12Device,
        views: &Views,
        width: u32,
        height: u32,
    ) -> Result<[ID3D12Resource; 3]> {
        let sizes = level_sizes(width, height);
        let make = |i: usize| {
            committed(
                device,
                D3D12_HEAP_TYPE_DEFAULT,
                &texture_desc(
                    sizes[i].width,
                    sizes[i].height,
                    GLASS_FORMAT,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ),
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )
        };
        let glass = [make(0)?, make(1)?, make(2)?];
        let uav = uav_desc(GLASS_FORMAT);
        let srv = srv_desc(GLASS_FORMAT);
        unsafe {
            for (i, (s, u)) in [
                (Some(SRV_A), UAV_A),
                (Some(SRV_B), UAV_B),
                (Some(SRV_C), UAV_C),
            ]
            .into_iter()
            .enumerate()
            {
                if let Some(s) = s {
                    device.CreateShaderResourceView(&glass[i], Some(&srv), views.cpu(s));
                }
                device.CreateUnorderedAccessView(
                    &glass[i],
                    None::<&ID3D12Resource>,
                    Some(&uav),
                    views.cpu(u),
                );
                device.CreateUnorderedAccessView(
                    &glass[i],
                    None::<&ID3D12Resource>,
                    Some(&uav),
                    views.cpu_only_uav(i as u32),
                );
            }
        }
        Ok(glass)
    }

    fn gpu_objects(&self) -> Box<dyn Any> {
        Box::new((
            (
                self.ui_root.clone(),
                self.glass_root.clone(),
                self.ui_psos.clone(),
                self.down_pso.clone(),
                self.up_pso.clone(),
            ),
            (
                self.ring.res.clone(),
                self.glass.clone(),
                self.scratch.as_ref().map(|s| s.res.clone()),
                self.atlas.clone(),
                self.ten.clone(),
            ),
            (self.views.heap.clone(), self.views.cpu_uavs.clone()),
        ))
    }

    pub fn spec(&self) -> OutputSpec {
        self.core.spec()
    }

    pub fn gate(&self) -> &UiGate {
        &self.gate
    }

    pub fn mode(&self) -> OutputMode {
        self.mode
    }

    pub fn frame(&self) -> &FrameCore {
        &self.core
    }

    pub fn displayed(&self) -> Option<Stamp> {
        self.core.shown_stamp()
    }

    pub fn missed_revisions(&self) -> u64 {
        self.core.missed_revisions()
    }

    pub fn rejected_packets(&self) -> u64 {
        self.core.rejected_packets()
    }

    pub fn set_output_mode(&mut self, mode: OutputMode) {
        self.mode = mode;
    }

    pub fn prepare_target(&mut self, gpu: &mut Gpu, rtv_format: DXGI_FORMAT) -> Result<()> {
        if rtv_format == TEN_BIT {
            if self.ten.is_none() {
                gpu.idle()?;
                let ten = TenBit::new(gpu, self.core.spec())?;
                self.core.forget_shown();
                self.scratch = None;
                self.ten = Some(ten);
            }
            return Ok(());
        }
        let (resource_format, view_format) = scratch_formats(rtv_format)?;
        if self
            .scratch
            .as_ref()
            .is_some_and(|s| s.rtv_format == rtv_format)
        {
            return Ok(());
        }
        gpu.idle()?;
        let spec = self.core.spec();
        let device = gpu.device.clone();
        let res = committed(
            &device,
            D3D12_HEAP_TYPE_DEFAULT,
            &texture_desc(
                spec.width,
                spec.height,
                resource_format,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ),
            state(crate::pass::SCRATCH_REST),
        )?;
        unsafe {
            device.CreateShaderResourceView(
                &res,
                Some(&srv_desc(view_format)),
                self.views.cpu(SRV_SCRATCH),
            );
        }
        if self.ten.take().is_some() {
            self.core.forget_shown();
        }
        self.scratch = Some(Scratch {
            #[cfg(feature = "probe-hooks")]
            clear_rtv: clear_view(&device, &res, view_format)?,
            res,
            rtv_format,
        });
        Ok(())
    }

    pub fn resize(&mut self, gpu: &mut Gpu, width: u32, height: u32) -> Result<OutputSpec> {
        gpu.idle()?;
        let spec = self.core.resize(width, height)?;
        let device = gpu.device.clone();
        self.glass = Self::glass_textures(&device, &self.views, width, height)?;
        if self.ten.take().is_some() {
            self.prepare_target(gpu, TEN_BIT)?;
        }
        let scratch_format = self.scratch.take().map(|s| s.rtv_format);
        if let Some(f) = scratch_format {
            self.prepare_target(gpu, f)?;
        }
        Ok(spec)
    }

    pub fn upload_atlas(&mut self, gpu: &mut Gpu, atlas: &GlyphAtlas) -> Result<()> {
        if self.core.has_pending() {
            return Err(RenderError::Frame(FrameError::PendingFrame));
        }
        let target = self.atlas.clone();
        let generation = atlas.generation();
        let core = &mut self.core;
        upload_tracked(
            gpu,
            &target,
            atlas.pixels(),
            &mut self.atlas_state,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            || core.switch_atlas(generation),
        )?;
        Ok(())
    }

    fn pick_target_srv(&mut self, completed: u64) -> Option<usize> {
        (0..TARGET_SRVS)
            .map(|i| (self.next_target_srv + i) % TARGET_SRVS)
            .find(|&i| self.target_srv_fences[i] <= completed)
    }

    /// Records the UI for `packet` into `target`; on success the caller must
    /// call `submitted` with the fence that follows the command list,
    /// `abandon` if the list never reaches the queue, or `retain_unfenced` if
    /// execution or the fence signal failed.
    pub fn record_into_target(
        &mut self,
        gpu: &Gpu,
        list: &ID3D12GraphicsCommandList,
        packet: &FramePacket,
        target: &ExternalTarget,
        completed_fence: u64,
    ) -> Result<Recorded> {
        let spec = self.core.spec();
        if (target.width, target.height) != (spec.width, spec.height) {
            return Err(RenderError::TargetSize {
                expected: (spec.width, spec.height),
                got: (target.width, target.height),
            });
        }
        let ten_bit = target.rtv_format == TEN_BIT;
        if ten_bit != self.ten.is_some() {
            return Err(RenderError::NoScratch);
        }
        let pso = pso_index(if ten_bit {
            GLASS_FORMAT
        } else {
            target.rtv_format
        })?;
        check_mode(target.rtv_format, self.mode)?;
        let initial = external_state(target.initial_state)?;
        let final_state = external_state(target.final_state)?;
        let gate = self.gate.open();
        let Some(frame) = self
            .core
            .begin(packet, gate, completed_fence, self.ring.bytes_mut())?
        else {
            if initial == final_state {
                return Ok(Recorded::default());
            }
            unsafe {
                list.ResourceBarrier(&[transition(
                    target.resource,
                    target.initial_state,
                    target.final_state,
                )]);
            }
            return Ok(Recorded {
                commands: 1,
                ..Recorded::default()
            });
        };
        if let Some(ten) = self.ten.as_mut() {
            if !frame.replay {
                ten.upload_tile(frame.shown.slot, packet, self.ring.bytes_mut());
            }
            let (commands, draws) = self
                .ten
                .as_ref()
                .unwrap()
                .record(self, list, &frame, target);
            return Ok(Recorded {
                commands,
                draws,
                slot: Some(frame.shown.slot),
                replay: frame.replay,
                stamp: Some(frame.shown.stamp),
                drawn_mask: frame.drawn_mask(),
            });
        }
        let mut plan = self.plan;
        plan_for(&frame, spec.width, spec.height, &mut plan);
        self.plan = plan;
        let mut source = FrameSource::ScratchCopy;
        let mut frame_view = SRV_SCRATCH;
        if !plan.is_empty()
            && target.supports_srv
            && let Some(i) = self.pick_target_srv(completed_fence)
        {
            let (_, view) = match scratch_formats(target.rtv_format) {
                Ok(v) => v,
                Err(e) => {
                    self.core.cancel()?;
                    return Err(e);
                }
            };
            unsafe {
                gpu.device.CreateShaderResourceView(
                    target.resource,
                    Some(&srv_desc(view)),
                    self.views.cpu(SRV_TARGET + i as u32),
                );
            }
            self.pending_target_srv = Some(i);
            source = FrameSource::TargetSrv;
            frame_view = SRV_TARGET + i as u32;
        }
        if !plan.is_empty() && source == FrameSource::ScratchCopy {
            let ok = self.scratch.as_ref().is_some_and(|s| {
                scratch_formats(s.rtv_format).ok() == scratch_formats(target.rtv_format).ok()
            });
            if !ok {
                self.core.cancel()?;
                return Err(RenderError::NoScratch);
            }
        }
        let slot = frame.shown.slot;
        let pass = TargetPass {
            width: spec.width,
            height: spec.height,
            initial,
            final_state,
            source,
            output_scale: self.mode.ui_scale(),
        };
        let mut exec = D3dExec {
            r: self,
            list,
            target,
            slot,
            pso: &self.ui_psos[pso],
            frame_view,
            glass: !plan.is_empty(),
            commands: 0,
            heaps_set: false,
            compute_bound: false,
            graphics_bound: false,
        };
        let draws = record(&frame, &plan, pass, self.params, &mut exec);
        let commands = exec.commands;
        Ok(Recorded {
            commands,
            draws,
            slot: Some(slot),
            replay: frame.replay,
            stamp: Some(frame.shown.stamp),
            drawn_mask: frame.drawn_mask(),
        })
    }

    pub fn submitted(&mut self, fence: u64) -> Result<()> {
        self.core.commit(fence)?;
        if let Some(i) = self.pending_target_srv.take() {
            self.target_srv_fences[i] = fence;
            self.next_target_srv = (i + 1) % TARGET_SRVS;
        }
        Ok(())
    }

    pub fn abandon(&mut self) -> Result<()> {
        self.pending_target_srv = None;
        self.core.cancel()?;
        Ok(())
    }

    /// Ends a frame whose `ExecuteCommandLists` or fence signal failed: every
    /// buffer and descriptor it may read stays reserved until
    /// `release_after_idle`.
    pub fn retain_unfenced(&mut self) -> Result<()> {
        if let Some(i) = self.pending_target_srv.take() {
            self.target_srv_fences[i] = RETAINED_FENCE;
        }
        self.core.retain_unfenced()?;
        Ok(())
    }

    /// Idles the queue, then returns every retained slot and descriptor.
    pub fn release_after_idle(&mut self, gpu: &mut Gpu) -> Result<()> {
        gpu.idle()?;
        let completed = gpu.completed()?;
        self.core.release_retained(completed)?;
        for f in &mut self.target_srv_fences {
            if *f == RETAINED_FENCE {
                *f = completed;
            }
        }
        Ok(())
    }

    #[cfg(feature = "probe-hooks")]
    pub fn poison_scratch(
        &self,
        list: &ID3D12GraphicsCommandList,
        frame: [f32; 4],
        glass: [f32; 4],
    ) {
        unsafe {
            list.SetDescriptorHeaps(&[Some(self.views.heap.clone())]);
            if let Some(s) = &self.scratch {
                let rest = state(crate::pass::SCRATCH_REST);
                list.ResourceBarrier(&[transition(
                    &s.res,
                    rest,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )]);
                list.ClearRenderTargetView(
                    s.clear_rtv.GetCPUDescriptorHandleForHeapStart(),
                    &frame,
                    None,
                );
                list.ResourceBarrier(&[transition(
                    &s.res,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    rest,
                )]);
            }
            for (i, uav) in [UAV_A, UAV_B, UAV_C].into_iter().enumerate() {
                list.ClearUnorderedAccessViewFloat(
                    self.views.gpu(uav),
                    self.views.cpu_only_uav(i as u32),
                    &self.glass[i],
                    &glass,
                    &[],
                );
            }
        }
    }
}

struct D3dExec<'a> {
    r: &'a UiRenderer,
    list: &'a ID3D12GraphicsCommandList,
    target: &'a ExternalTarget<'a>,
    slot: usize,
    pso: &'a ID3D12PipelineState,
    frame_view: u32,
    glass: bool,
    commands: u32,
    heaps_set: bool,
    compute_bound: bool,
    graphics_bound: bool,
}

impl D3dExec<'_> {
    fn resource(&self, res: Res) -> Option<&ID3D12Resource> {
        match res {
            Res::Target => Some(self.target.resource),
            Res::Scratch => self.r.scratch.as_ref().map(|s| &s.res),
            Res::A => Some(&self.r.glass[0]),
            Res::B => Some(&self.r.glass[1]),
            Res::C => Some(&self.r.glass[2]),
        }
    }

    fn heaps(&mut self) {
        if !self.heaps_set {
            unsafe {
                self.list
                    .SetDescriptorHeaps(&[Some(self.r.views.heap.clone())])
            };
            self.commands += 1;
            self.heaps_set = true;
        }
    }
}

impl Exec for D3dExec<'_> {
    fn transition(&mut self, t: &[Transition]) {
        let mut present = [0usize; 4];
        let mut n = 0;
        for (i, &(res, _, _)) in t.iter().take(4).enumerate() {
            if self.resource(res).is_some() {
                present[n] = i;
                n += 1;
            }
        }
        if n == 0 {
            return;
        }
        let packed: [D3D12_RESOURCE_BARRIER; 4] = std::array::from_fn(|k| {
            let (res, from, to) = t[present[k.min(n - 1)]];
            let r = self.resource(res).unwrap_or(self.target.resource);
            transition(r, state(from), state(to))
        });
        unsafe { self.list.ResourceBarrier(&packed[..n]) };
        self.commands += 1;
    }

    fn copy_to_scratch(&mut self, rect: [i32; 4]) {
        let Some(scratch) = self.r.scratch.as_ref() else {
            return;
        };
        let b = D3D12_BOX {
            left: rect[0].max(0) as u32,
            top: rect[1].max(0) as u32,
            front: 0,
            right: (rect[2].max(0) as u32).min(self.target.width),
            bottom: (rect[3].max(0) as u32).min(self.target.height),
            back: 1,
        };
        if b.right <= b.left || b.bottom <= b.top {
            return;
        }
        unsafe {
            self.list.CopyTextureRegion(
                &copy_location_sub(&scratch.res),
                b.left,
                b.top,
                0,
                &copy_location_sub(self.target.resource),
                Some(&b),
            );
        }
        self.commands += 1;
    }

    fn blur(&mut self, level: usize, constants: &GlassConstants, groups: [u32; 3]) {
        self.heaps();
        let (src, dst) = [(self.frame_view, UAV_A), (SRV_A, UAV_B), (SRV_B, UAV_C)][level];
        let pso = if level == 2 {
            &self.r.up_pso
        } else {
            &self.r.down_pso
        };
        let dw = constants.dwords();
        unsafe {
            if !self.compute_bound {
                self.list.SetComputeRootSignature(&self.r.glass_root);
                self.compute_bound = true;
                self.commands += 1;
            }
            self.list.SetPipelineState(pso);
            self.list
                .SetComputeRoot32BitConstants(0, dw.len() as u32, dw.as_ptr().cast(), 0);
            self.list
                .SetComputeRootDescriptorTable(1, self.r.views.gpu(src));
            self.list
                .SetComputeRootDescriptorTable(2, self.r.views.gpu(dst));
            self.list.Dispatch(groups[0], groups[1], groups[2]);
        }
        self.commands += 5;
    }

    fn draw(&mut self, constants: &UiConstants, instances: u32) {
        self.heaps();
        let dw = constants.dwords();
        unsafe {
            if !self.graphics_bound {
                let viewport = D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: self.target.width as f32,
                    Height: self.target.height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                };
                let scissor = RECT {
                    left: 0,
                    top: 0,
                    right: self.target.width as i32,
                    bottom: self.target.height as i32,
                };
                self.list.SetGraphicsRootSignature(&self.r.ui_root);
                self.list.SetPipelineState(self.pso);
                self.list
                    .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                self.list.RSSetViewports(&[viewport]);
                self.list.RSSetScissorRects(&[scissor]);
                self.list
                    .OMSetRenderTargets(1, Some(&self.target.rtv), false, None);
                self.list.SetGraphicsRootShaderResourceView(
                    1,
                    self.r.ring.gpu_va() + UploadRing::quad_offset(self.slot) as u64,
                );
                self.list.SetGraphicsRootShaderResourceView(
                    2,
                    self.r.ring.gpu_va() + UploadRing::clip_offset(self.slot) as u64,
                );
                let table = if self.glass {
                    SRV_ATLAS
                } else {
                    SRV_ATLAS_NO_GLASS
                };
                self.list
                    .SetGraphicsRootDescriptorTable(3, self.r.views.gpu(table));
                self.graphics_bound = true;
                self.commands += 9;
            }
            self.list
                .SetGraphicsRoot32BitConstants(0, dw.len() as u32, dw.as_ptr().cast(), 0);
            self.list.DrawInstanced(4, instances, 0, 0);
        }
        self.commands += 2;
    }
}

/// Composites a premultiplied linear UI tile over an encoded scene and writes
/// the result encoded once for the output mode.
#[derive(Clone)]
pub struct ResolvePass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    heap: ID3D12DescriptorHeap,
    step: u32,
}

pub struct ResolveViews<'a> {
    pub ui_tile: (&'a ID3D12Resource, DXGI_FORMAT),
    pub scene: (&'a ID3D12Resource, DXGI_FORMAT),
    pub output: (&'a ID3D12Resource, DXGI_FORMAT),
}

impl ResolvePass {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        let device = &gpu.device;
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, shaders::RESOLVE)?;
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: code(shaders::RESOLVE),
                ..Default::default()
            })?;
            let heap = descriptor_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 3, true)?;
            let step =
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            Ok(Self {
                root,
                pso,
                heap,
                step,
            })
        }
    }

    fn cpu(&self, i: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: unsafe { self.heap.GetCPUDescriptorHandleForHeapStart() }.ptr
                + (i * self.step) as usize,
        }
    }

    fn gpu(&self, i: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: unsafe { self.heap.GetGPUDescriptorHandleForHeapStart() }.ptr
                + (i * self.step) as u64,
        }
    }

    pub fn bind(&self, gpu: &Gpu, v: &ResolveViews) {
        unsafe {
            gpu.device.CreateShaderResourceView(
                v.ui_tile.0,
                Some(&srv_desc(v.ui_tile.1)),
                self.cpu(0),
            );
            gpu.device
                .CreateShaderResourceView(v.scene.0, Some(&srv_desc(v.scene.1)), self.cpu(1));
            gpu.device.CreateUnorderedAccessView(
                v.output.0,
                None::<&ID3D12Resource>,
                Some(&uav_desc(v.output.1)),
                self.cpu(2),
            );
        }
    }

    pub fn submit(
        &self,
        gpu: &mut Gpu,
        shot: OneShot,
        v: &ResolveViews,
    ) -> windows::core::Result<()> {
        let keep = (
            (self.root.clone(), self.pso.clone(), self.heap.clone()),
            (v.ui_tile.0.clone(), v.scene.0.clone(), v.output.0.clone()),
        );
        shot.run_keeping(gpu, keep, || {})
    }

    pub fn record(&self, list: &ID3D12GraphicsCommandList, c: &ResolveConstants) {
        let dw = c.dwords();
        unsafe {
            list.SetDescriptorHeaps(&[Some(self.heap.clone())]);
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            list.SetComputeRoot32BitConstants(0, dw.len() as u32, dw.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, self.gpu(0));
            list.SetComputeRootDescriptorTable(2, self.gpu(2));
            list.Dispatch(c.size[0].div_ceil(8), c.size[1].div_ceil(8), 1);
        }
    }
}

#[cfg(test)]
mod engine_queue_tests {
    use std::cell::Cell;
    use std::rc::Rc;
    use std::time::Duration;

    use larp_ui::primitives::{PacketError, SLOT_ALL, SLOT_CORNER, SLOT_MIDDLE, SLOT_TOP};
    use larp_ui::text::TextSystem;
    use larp_ui::views::{Scene, SceneState, build};
    use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;

    use super::*;
    use crate::device::tests::{Stall, one_device_test_at_a_time, refs, test_engine};
    use crate::device::{AdapterKind, DeviceOwnership, EngineDevice, is_timeout};
    use crate::probe::{FloatTexture, Offscreen, OffscreenFormat, transition_all};
    use crate::ring::WAIT_BUDGET;

    const STALL_BUDGET: Duration = Duration::from_millis(50);
    const REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COMMON;

    struct Counted(Rc<Cell<u32>>);

    impl Drop for Counted {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }

    fn shared_engine() -> (EngineDevice, Gpu) {
        let engine = test_engine();
        let gpu =
            Gpu::from_queue(&engine.device, &engine.queue, DeviceOwnership::SharedEngine).unwrap();
        (engine, gpu)
    }

    fn assert_timeout<E: std::fmt::Display>(
        r: std::result::Result<(), E>,
        is: impl Fn(&E) -> bool,
    ) {
        match r {
            Err(e) => assert!(is(&e), "{e}"),
            Ok(()) => panic!("the stalled wait returned"),
        }
    }

    struct Drawn {
        renderer: UiRenderer,
        target: Offscreen,
        packet: FramePacket,
        text: TextSystem,
    }

    fn drawn_hud(gpu: &mut Gpu) -> Drawn {
        let spec = OutputSpec::new(1280, 720, 1);
        let mut text = TextSystem::new();
        let mut packet = FramePacket::with_capacity();
        build(
            Scene::IngameQuicksheetHud,
            &mut packet,
            &mut text,
            spec,
            1,
            &SceneState::default(),
        )
        .unwrap();
        let mut renderer =
            UiRenderer::new(gpu, spec, UiParams::default(), OutputMode::SdrUnorm).unwrap();
        renderer.upload_atlas(gpu, text.atlas()).unwrap();
        renderer
            .prepare_target(gpu, OffscreenFormat::Srgb8.rtv())
            .unwrap();
        let target = Offscreen::new(gpu, spec.width, spec.height, OffscreenFormat::Srgb8).unwrap();
        Drawn {
            renderer,
            target,
            packet,
            text,
        }
    }

    fn record(gpu: &Gpu, d: &mut Drawn, gate: u32) -> (OneShot, Recorded) {
        d.renderer.gate().publish(gate);
        let shot = OneShot::new(&gpu.device).unwrap();
        let completed = gpu.completed().unwrap();
        let rec = d
            .renderer
            .record_into_target(
                gpu,
                &shot.list,
                &d.packet,
                &d.target.target(REST, false),
                completed,
            )
            .unwrap();
        unsafe { shot.list.Close() }.unwrap();
        (shot, rec)
    }

    #[test]
    fn ten_bit_resolves_only_the_tile_in_linear_light() {
        use crate::upload::{f16_to_f32, f32_to_f16};
        use larp_ui::primitives::QuadInstance;
        let _one = one_device_test_at_a_time();
        let debug = std::env::var_os("LARP_D3D12_DEBUG").is_some();
        let mut gpu = Gpu::new(AdapterKind::Hardware, debug).unwrap();
        let spec = OutputSpec::new(96, 64, 1);
        let mut text = TextSystem::new();
        text.set_scale(1.0);
        let mut renderer =
            UiRenderer::new(&mut gpu, spec, UiParams::default(), OutputMode::SdrUnorm).unwrap();
        renderer.upload_atlas(&mut gpu, text.atlas()).unwrap();
        renderer.prepare_target(&mut gpu, TEN_BIT).unwrap();
        let mut packet = FramePacket::with_capacity();
        packet.reset(spec, 1);
        packet.set_atlas_generation(text.atlas().generation());
        packet.begin_slot(SLOT_CORNER).unwrap();
        packet
            .push_quad(QuadInstance {
                rect: [37., 23., 88., 55.],
                opacity: 255,
                color: [0x80ff_ffff, 0, 0],
                ..bytemuck::Zeroable::zeroed()
            })
            .unwrap();
        packet.finish();
        renderer.gate().publish(SLOT_CORNER);
        let texture = committed(
            &gpu.device,
            D3D12_HEAP_TYPE_DEFAULT,
            &texture_desc(96, 64, TEN_BIT, D3D12_RESOURCE_FLAG_NONE),
            REST,
        )
        .unwrap();
        let scene = 256u32 | (384 << 10) | (512 << 20) | (1 << 30);
        let bg = vec![scene; 96 * 64];
        let mut words = vec![0u32; bg.len()];
        for (index, mode) in [
            OutputMode::Pq {
                paper_white_nits: 203.0,
            },
            OutputMode::SdrUnorm,
        ]
        .into_iter()
        .enumerate()
        {
            renderer.set_output_mode(mode);
            upload_texture(
                &mut gpu,
                &texture,
                bytemuck::cast_slice(&bg),
                REST,
                state(St::CopySource),
            )
            .unwrap();
            let shot = OneShot::new(&gpu.device).unwrap();
            let target = ExternalTarget {
                resource: &texture,
                rtv: Default::default(),
                rtv_format: TEN_BIT,
                width: 96,
                height: 64,
                initial_state: state(St::CopySource),
                final_state: REST,
                supports_srv: false,
            };
            let rec = renderer
                .record_into_target(&gpu, &shot.list, &packet, &target, gpu.completed().unwrap())
                .unwrap();
            assert_eq!(rec.replay, index == 1);
            assert_eq!(rec.draws, 1);
            unsafe { shot.list.Close().unwrap() };
            let fence = gpu.execute(&shot.list).unwrap();
            renderer.submitted(fence).unwrap();
            gpu.wait(fence).unwrap();
            read_texture(
                &mut gpu,
                &texture,
                REST,
                bytemuck::cast_slice_mut(&mut words),
            )
            .unwrap();
            assert_eq!(words[0], scene);
            assert_eq!(words[words.len() - 1], scene);
            let alpha = f16_to_f32(f32_to_f16(128.0 / 255.0));
            let expected = larp_ui::resolve::resolve_pixel(
                mode,
                [alpha; 4],
                [256., 384., 512.].map(|x| x / 1023.0),
            )
            .map(|x| (x * 1023.0).round() as u32);
            let pixel = words[32 * 96 + 48];
            let actual = [0, 10, 20].map(|shift| (pixel >> shift) & 1023);
            eprintln!(
                "{} {mode:?} actual={actual:?} reference={expected:?}",
                gpu.adapter
            );
            assert_eq!(actual, expected);
            assert_ne!(pixel, scene);
        }
        let report = gpu.debug_report();
        eprintln!("debug={:?} {report:?}", gpu.debug_route);
        assert_eq!(report.errors, 0);
    }

    #[test]
    fn a_recorded_frame_reports_the_slots_it_actually_drew() {
        let _one = one_device_test_at_a_time();
        let (_engine, mut gpu) = shared_engine();
        let mut d = drawn_hud(&mut gpu);
        let (_shot, rec) = record(&gpu, &mut d, SLOT_CORNER);
        assert_eq!(rec.stamp, Some(d.packet.stamp()));
        assert_eq!(rec.drawn_mask, SLOT_CORNER);
        d.renderer.abandon().unwrap();
        assert_eq!(d.packet.slot_mask(), SLOT_MIDDLE | SLOT_CORNER);
        d.packet.begin_slot(SLOT_TOP).unwrap();
        d.packet.finish();
        assert_eq!(d.packet.slot_mask(), SLOT_ALL);
        let (_shot, rec) = record(&gpu, &mut d, SLOT_ALL);
        assert_eq!(rec.stamp, Some(d.packet.stamp()));
        assert_eq!(rec.drawn_mask, SLOT_MIDDLE | SLOT_CORNER);
        d.renderer.abandon().unwrap();
    }

    #[test]
    fn a_renderer_dropped_with_an_unfenced_frame_holds_everything_until_an_idle() {
        let _one = one_device_test_at_a_time();
        let (_engine, mut gpu) = shared_engine();
        let mut d = drawn_hud(&mut gpu);
        let mask = d.packet.slot_mask();
        let (shot, _rec) = record(&gpu, &mut d, mask);
        let witnesses = [d.renderer.atlas.clone(), d.renderer.ring.res.clone()];
        let live: Vec<u32> = witnesses.iter().map(refs).collect();
        let fence = gpu.execute(&shot.list).unwrap();
        d.renderer.retain_unfenced().unwrap();
        gpu.wait(fence).unwrap();
        drop(d.renderer);
        gpu.reclaim();
        assert_eq!(witnesses.iter().map(refs).collect::<Vec<_>>(), live);
        assert_eq!(gpu.retired_unfenced(), 1);
        gpu.idle().unwrap();
        let freed: Vec<u32> = live.iter().map(|n| n - 1).collect();
        assert_eq!(witnesses.iter().map(refs).collect::<Vec<_>>(), freed);
        assert_eq!(gpu.retired(), 0);
        drop((shot, d.target));
    }

    #[test]
    fn a_renderer_dropped_after_a_stalled_draw_frees_nothing_until_its_fence_completes() {
        let _one = one_device_test_at_a_time();
        let (engine, mut gpu) = shared_engine();
        let mut d = drawn_hud(&mut gpu);
        let mask = d.packet.slot_mask();
        let (shot, rec) = record(&gpu, &mut d, mask);
        assert_eq!(rec.stamp, Some(d.packet.stamp()));
        let r = &d.renderer;
        let witnesses: Vec<ID3D12Resource> = vec![
            r.atlas.clone(),
            r.ring.res.clone(),
            r.glass[0].clone(),
            r.glass[2].clone(),
            r.scratch.as_ref().unwrap().res.clone(),
        ];
        let heap = r.views.heap.clone();
        let pso = r.ui_psos[0].clone();
        let live: Vec<u32> = witnesses.iter().map(refs).collect();
        let live_heap = (refs(&heap), refs(&pso));
        let stall = Stall::new(&engine);
        gpu.set_wait_budget(STALL_BUDGET);
        let fence = gpu.execute(&shot.list).unwrap();
        d.renderer.submitted(fence).unwrap();
        assert_timeout(gpu.wait(fence), is_timeout);
        gpu.retire_after(fence, (shot, d.target));
        drop(d.renderer);
        gpu.reclaim();
        assert_eq!(witnesses.iter().map(refs).collect::<Vec<_>>(), live);
        assert_eq!((refs(&heap), refs(&pso)), live_heap);
        assert_eq!(gpu.retired(), 2);
        assert_timeout(gpu.idle(), is_timeout);
        assert_eq!(witnesses.iter().map(refs).collect::<Vec<_>>(), live);
        stall.clear();
        gpu.set_wait_budget(WAIT_BUDGET);
        gpu.wait(fence).unwrap();
        gpu.reclaim();
        assert_eq!(gpu.retired(), 0);
        let freed: Vec<u32> = live.iter().map(|n| n - 1).collect();
        assert_eq!(witnesses.iter().map(refs).collect::<Vec<_>>(), freed);
        assert_eq!(
            (refs(&heap), refs(&pso)),
            (live_heap.0 - 1, live_heap.1 - 1)
        );
        unsafe { engine.device.GetDeviceRemovedReason() }.unwrap();
    }

    #[test]
    fn an_unfenced_submission_on_a_live_shared_engine_drops_nothing_until_an_idle_is_proven() {
        let _one = one_device_test_at_a_time();
        let (engine, mut gpu) = shared_engine();
        let dst = committed(
            &engine.device,
            D3D12_HEAP_TYPE_DEFAULT,
            &texture_desc(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE),
            REST,
        )
        .unwrap();
        let shot = OneShot::new(&engine.device).unwrap();
        let allocator = shot.allocator.clone();
        let drops = Rc::new(Cell::new(0));
        let live = (refs(&dst), refs(&allocator));
        let stall = Stall::new(&engine);
        gpu.set_wait_budget(STALL_BUDGET);
        let err = shot
            .run_with(
                &mut gpu,
                (dst.clone(), Counted(Rc::clone(&drops))),
                || {},
                |gpu, list| gpu.execute_signalled(list, |_, _, _| false),
            )
            .unwrap_err();
        assert_eq!(err.code(), DXGI_ERROR_DEVICE_REMOVED);
        unsafe { engine.device.GetDeviceRemovedReason() }.unwrap();
        assert_eq!((gpu.retired(), gpu.retired_unfenced()), (1, 1));
        assert_eq!(drops.get(), 0);
        assert_eq!((refs(&dst), refs(&allocator)), (live.0 + 1, live.1));
        assert_timeout(gpu.idle(), is_timeout);
        assert_eq!(drops.get(), 0);
        stall.clear();
        std::thread::sleep(Duration::from_millis(100));
        gpu.reclaim();
        assert_eq!((drops.get(), gpu.retired_unfenced()), (0, 1));
        gpu.set_wait_budget(WAIT_BUDGET);
        gpu.idle().unwrap();
        assert_eq!((drops.get(), gpu.retired()), (1, 0));
        assert_eq!((refs(&dst), refs(&allocator)), (live.0, live.1 - 1));
    }

    #[test]
    fn a_stalled_resolve_keeps_its_views_and_pipeline_alive_until_the_queue_drains() {
        let _one = one_device_test_at_a_time();
        let (engine, mut gpu) = shared_engine();
        let pass = ResolvePass::new(&gpu).unwrap();
        let format = DXGI_FORMAT_R32G32B32A32_FLOAT;
        let tile = FloatTexture::new(&gpu, 8, 8, format, false).unwrap();
        let scene = FloatTexture::new(&gpu, 8, 8, format, false).unwrap();
        let out = FloatTexture::new(&gpu, 8, 8, format, true).unwrap();
        let views = ResolveViews {
            ui_tile: (tile.resource(), format),
            scene: (scene.resource(), format),
            output: (out.resource(), format),
        };
        pass.bind(&gpu, &views);
        let shot = OneShot::new(&engine.device).unwrap();
        let inputs = [tile.resource(), scene.resource()];
        transition_all(
            &shot.list,
            &inputs,
            REST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        );
        transition_all(
            &shot.list,
            &[out.resource()],
            REST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        let mode = OutputMode::SdrUnorm;
        pass.record(
            &shot.list,
            &ResolveConstants {
                mode: mode.id(),
                paper_white_nits: mode.paper_white_nits(),
                origin: [0, 0],
                size: [8, 8],
                pad: [0, 0],
            },
        );
        transition_all(
            &shot.list,
            &inputs,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            REST,
        );
        transition_all(
            &shot.list,
            &[out.resource()],
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            REST,
        );
        let witnesses = [
            tile.resource().clone(),
            scene.resource().clone(),
            out.resource().clone(),
        ];
        let (root, pso, heap) = (pass.root.clone(), pass.pso.clone(), pass.heap.clone());
        let live: Vec<u32> = witnesses.iter().map(refs).collect();
        let live_pass = (refs(&root), refs(&pso), refs(&heap));
        let stall = Stall::new(&engine);
        gpu.set_wait_budget(STALL_BUDGET);
        assert_timeout(pass.submit(&mut gpu, shot, &views), is_timeout);
        drop((tile, scene, out, pass));
        gpu.reclaim();
        assert_eq!(witnesses.iter().map(refs).collect::<Vec<_>>(), live);
        assert_eq!((refs(&root), refs(&pso), refs(&heap)), live_pass);
        stall.clear();
        gpu.set_wait_budget(WAIT_BUDGET);
        gpu.idle().unwrap();
        let freed: Vec<u32> = live.iter().map(|n| n - 1).collect();
        assert_eq!(witnesses.iter().map(refs).collect::<Vec<_>>(), freed);
        assert_eq!(
            (refs(&root), refs(&pso), refs(&heap)),
            (live_pass.0 - 1, live_pass.1 - 1, live_pass.2 - 1)
        );
    }

    #[test]
    fn a_timed_out_atlas_upload_retires_the_old_generation_when_it_is_submitted() {
        let _one = one_device_test_at_a_time();
        let (engine, mut gpu) = shared_engine();
        let mut d = drawn_hud(&mut gpu);
        let mask = d.packet.slot_mask();
        let (shot, rec) = record(&gpu, &mut d, mask);
        assert_eq!(rec.stamp, Some(d.packet.stamp()));
        let fence = gpu.execute(&shot.list).unwrap();
        d.renderer.submitted(fence).unwrap();
        gpu.wait(fence).unwrap();
        assert_eq!(d.renderer.displayed(), Some(d.packet.stamp()));
        let old = d.text.atlas().generation();
        d.text.start_generation();
        assert_eq!(d.text.atlas().generation(), old + 1);
        let stall = Stall::new(&engine);
        gpu.set_wait_budget(STALL_BUDGET);
        let err = d
            .renderer
            .upload_atlas(&mut gpu, d.text.atlas())
            .unwrap_err();
        assert!(
            matches!(&err, RenderError::Device(e) if is_timeout(e)),
            "{err}"
        );
        assert_eq!(d.renderer.displayed(), None);
        assert_eq!(d.renderer.frame().atlas_generation(), old + 1);
        let mask = d.packet.slot_mask();
        let (_replay, rec) = record(&gpu, &mut d, mask);
        assert_eq!(rec, Recorded::default());
        assert_eq!(
            d.renderer.frame().last_rejection(),
            Some(crate::frame::FrameError::Packet(
                PacketError::AtlasGeneration {
                    expected: old + 1,
                    got: old
                }
            ))
        );
        let atlas = d.renderer.atlas.clone();
        let held = refs(&atlas);
        drop(d);
        assert_eq!(refs(&atlas), held - 1);
        stall.clear();
        gpu.set_wait_budget(WAIT_BUDGET);
        gpu.idle().unwrap();
        assert_eq!(refs(&atlas), held - 2);
    }

    #[test]
    fn a_timed_out_upload_keeps_its_staging_alive_until_the_queue_drains() {
        let _one = one_device_test_at_a_time();
        let engine = test_engine();
        let mut gpu =
            Gpu::from_queue(&engine.device, &engine.queue, DeviceOwnership::SharedEngine).unwrap();
        let (w, h) = (64u32, 16u32);
        let dst = committed(
            &engine.device,
            D3D12_HEAP_TYPE_DEFAULT,
            &texture_desc(w, h, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE),
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .unwrap();
        let rows: Vec<u8> = (0..w * h * 4).map(|i| (i * 7 % 251) as u8).collect();
        let blocker: ID3D12Fence =
            unsafe { engine.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        unsafe { engine.queue.Wait(&blocker, 1) }.unwrap();
        gpu.set_wait_budget(Duration::from_millis(50));
        let mut state = D3D12_RESOURCE_STATE_COPY_DEST;
        let err = upload_tracked(
            &mut gpu,
            &dst,
            &rows,
            &mut state,
            D3D12_RESOURCE_STATE_COMMON,
            || {},
        )
        .unwrap_err();
        assert!(
            matches!(&err, RenderError::Device(e) if is_timeout(e)),
            "{err}"
        );
        assert_eq!(state, D3D12_RESOURCE_STATE_COMMON);
        assert_eq!(gpu.retired(), 1);
        drop(dst);
        gpu.reclaim();
        assert_eq!(gpu.retired(), 1);
        unsafe { blocker.Signal(1) }.unwrap();
        gpu.set_wait_budget(WAIT_BUDGET);
        gpu.idle().unwrap();
        assert_eq!(gpu.retired(), 0);
        unsafe { engine.device.GetDeviceRemovedReason() }.unwrap();
    }

    #[test]
    fn an_upload_after_the_stall_clears_lands_intact() {
        let _one = one_device_test_at_a_time();
        let engine = test_engine();
        let mut gpu =
            Gpu::from_queue(&engine.device, &engine.queue, DeviceOwnership::SharedEngine).unwrap();
        let (w, h) = (32u32, 8u32);
        let dst = committed(
            &engine.device,
            D3D12_HEAP_TYPE_DEFAULT,
            &texture_desc(w, h, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE),
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .unwrap();
        let first: Vec<u8> = (0..w * h * 4).map(|i| (i % 253) as u8).collect();
        let blocker: ID3D12Fence =
            unsafe { engine.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        unsafe { engine.queue.Wait(&blocker, 1) }.unwrap();
        gpu.set_wait_budget(Duration::from_millis(50));
        let mut state = D3D12_RESOURCE_STATE_COPY_DEST;
        assert!(
            upload_tracked(
                &mut gpu,
                &dst,
                &first,
                &mut state,
                D3D12_RESOURCE_STATE_COMMON,
                || {}
            )
            .is_err()
        );
        unsafe { blocker.Signal(1) }.unwrap();
        gpu.set_wait_budget(WAIT_BUDGET);
        let mut back = vec![0u8; first.len()];
        read_texture(&mut gpu, &dst, state, &mut back).unwrap();
        assert_eq!(back, first);
        let second: Vec<u8> = first.iter().map(|b| b ^ 0xff).collect();
        upload_tracked(
            &mut gpu,
            &dst,
            &second,
            &mut state,
            D3D12_RESOURCE_STATE_COMMON,
            || {},
        )
        .unwrap();
        read_texture(&mut gpu, &dst, state, &mut back).unwrap();
        assert_eq!(back, second);
        assert_eq!(gpu.retired(), 0);
    }
}
