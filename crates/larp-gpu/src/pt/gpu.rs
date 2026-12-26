use super::Lane;
use super::camera::WORDS;
use crate::host::{Host, HostList, QueueFence, transition};
use crate::hostmem::Pool;
use crate::pc_bindless::{
    HeapError, PcDescriptorHeap, PcViewHandle, QueueFences, ViewKind,
};
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

pub(super) const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0,
);
pub(super) const PASSES: usize = 4;
const BOUNCE_PASS: usize = 3;
const HANDLES: usize = 4;
const OUTPUT: usize = 3;
pub(super) const BOUNCE_VIEWS: usize = 10;
const FIRST_VIEW: u32 = 4;
const FIRST_POSITIONS: u32 = FIRST_VIEW + HANDLES as u32;
const FIRST_BOUNCE_VIEW: u32 = FIRST_POSITIONS + 3;
pub(super) const STATS: usize = 40;
pub(super) const RING: usize = 16;
#[cfg(test)]
const TICK: usize = 15;
const STATS_BYTES: u64 = 4 * STATS as u64;
pub(super) const PACKED53_SAMPLE_WORDS: usize = 17;
const PACKED53_SAMPLE_BYTES: u64 = 4 * PACKED53_SAMPLE_WORDS as u64;
const ZEROES_AT: u64 = 256;
const UPLOAD_BYTES: u64 = 512;
const _: () = assert!(WORDS * 4 <= ZEROES_AT as usize && ZEROES_AT + STATS_BYTES + PACKED53_SAMPLE_BYTES <= UPLOAD_BYTES);

pub(super) type Counts = [u32; STATS];

pub(super) const SHADERS: [(&str, &[u8]); PASSES] = [
    ("sun shadow", include_bytes!("shaders/pt_sun_shadow.dxil")),
    (
        "indirect contact",
        include_bytes!("shaders/pt_contact_ao.dxil"),
    ),
    ("guide fill", include_bytes!("shaders/pt_guide_fill.dxil")),
    (
        "indirect bounce",
        include_bytes!("shaders/pt_gi_bounce.dxil"),
    ),
];

pub(super) const STANDALONE_SHADER: &[u8] = include_bytes!("shaders/pt_standalone_ao.dxil");
pub(super) const AO_TRACE_SHADER: (&str, &[u8]) = ("half-res ao trace", include_bytes!("shaders/pt_ao_trace.dxil"));
pub(super) const AO_APPLY_SHADER: (&str, &[u8]) = ("half-res ao apply", include_bytes!("shaders/pt_ao_apply.dxil"));
const AO_EXT_BYTE_OFFSET: u64 = 48 * 4;
pub(super) const HIT_PROBE_SHADER: (&str, &[u8]) = (
    "hit probe",
    include_bytes!("shaders/pt_hit_probe.dxil"),
);

pub(super) const REAL_BOUNCE_SHADER: (&str, &[u8]) = (
    "indirect real bounce",
    include_bytes!("shaders/pt_gi_real_bounce.dxil"),
);

pub(super) const PROBE_STEP1_SHADER: (&str, &[u8]) = (
    "screen probe step1",
    include_bytes!("shaders/pt_probe_step1.dxil"),
);

pub(super) const LIVE_SHADERS: [(&str, &[u8]); 10] = [
    ("pt_sun_shadow", SHADERS[0].1),
    ("pt_contact_ao", SHADERS[1].1),
    ("pt_guide_fill", SHADERS[2].1),
    ("pt_gi_bounce", SHADERS[3].1),
    ("pt_standalone_ao", STANDALONE_SHADER),
    ("pt_ao_trace", AO_TRACE_SHADER.1),
    ("pt_ao_apply", AO_APPLY_SHADER.1),
    ("pt_hit_probe", HIT_PROBE_SHADER.1),
    ("pt_gi_real_bounce", REAL_BOUNCE_SHADER.1),
    ("pt_probe_step1", PROBE_STEP1_SHADER.1),
];

pub(super) fn make_single_pass(
    device: &ID3D12Device,
    (name, code): (&str, &[u8]),
) -> Result<Pass, String> {
    make_pass(device, code).map_err(|e| format!("{name}: {e}"))
}

/// GPU bindings for Full-Bindless `PT_SCENE_BINDLESS_ROOT` passes (hit probe and real 1-bounce PT).
#[derive(Clone, Copy)]
pub(super) struct BindlessSceneBindings {
    pub(super) pool: u64,
    pub(super) near_positions: Option<u64>,
    pub(super) far_positions: Option<u64>,
    pub(super) meta_cbv: u64,
    pub(super) hit_records: u64,
    pub(super) slot_meta: u64,
    pub(super) pc_lights: u64,
    pub(super) exposure: u64,
    pub(super) diag_uav: u64,
}

/// Dedicated per-slot upload/UAV/readback buffers for `PtSceneMetaCbv` and `pt_diag`
/// (kept completely separate from the 16-word tick stats buffer so word 15 tick is never clobbered).
pub(super) struct DiagBuffers {
    meta_upload: ID3D12Resource,
    meta_ptr: *mut u8,
    diag_uav: ID3D12Resource,
    diag_zero: ID3D12Resource,
    diag_readback: Option<(ID3D12Resource, *const u8)>,
}

unsafe impl Send for DiagBuffers {}
unsafe impl Sync for DiagBuffers {}

impl DiagBuffers {
    const META_BYTES: u64 = 256;
    const DIAG_BYTES: u64 = (super::scene::PT_DIAG_WORDS * 4) as u64;

    pub(super) fn new(host: &Host, reads_back: bool) -> Result<Self, &'static str> {
        let (meta_upload, meta_ptr) = host
            .upload_buffer(Pool::Upload, Self::META_BYTES)
            .ok_or("no scene meta upload buffer")?;
        unsafe { meta_ptr.write_bytes(0, Self::META_BYTES as usize) };
        let (diag_zero, zptr) = host
            .upload_buffer(Pool::Upload, Self::DIAG_BYTES)
            .ok_or("no diag zero buffer")?;
        unsafe { zptr.write_bytes(0, Self::DIAG_BYTES as usize) };
        let diag_uav = host
            .uav_buffer(Pool::Sharpen, Self::DIAG_BYTES)
            .ok_or("no diag uav buffer")?;
        let diag_readback = reads_back
            .then(|| {
                host.shared_buffer(Pool::ReadBack, Self::DIAG_BYTES)
                    .ok_or("no diag readback buffer")
            })
            .transpose()?
            .map(|(b, p)| (b, p.cast_const()));
        Ok(Self {
            meta_upload,
            meta_ptr,
            diag_uav,
            diag_zero,
            diag_readback,
        })
    }

    pub(super) fn write_meta(&self, meta: &super::scene::PtSceneMetaCbv) {
        unsafe {
            std::ptr::copy_nonoverlapping(
                (meta as *const super::scene::PtSceneMetaCbv).cast::<u8>(),
                self.meta_ptr,
                std::mem::size_of::<super::scene::PtSceneMetaCbv>(),
            );
        }
    }

    pub(super) fn meta_gpu(&self) -> u64 {
        unsafe { self.meta_upload.GetGPUVirtualAddress() }
    }

    pub(super) fn diag_gpu(&self) -> u64 {
        unsafe { self.diag_uav.GetGPUVirtualAddress() }
    }

    pub(super) fn keep(&self, list: &HostList) {
        list.keep(&self.meta_upload);
        list.keep(&self.diag_uav);
        list.keep(&self.diag_zero);
        if let Some((ref rb, _)) = self.diag_readback {
            list.keep(rb);
        }
    }

    pub(super) fn clear(&self, list: &ID3D12GraphicsCommandList) {
        unsafe {
            list.ResourceBarrier(&[transition(
                &self.diag_uav,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list.CopyBufferRegion(&self.diag_uav, 0, &self.diag_zero, 0, Self::DIAG_BYTES);
            list.ResourceBarrier(&[transition(
                &self.diag_uav,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }

    pub(super) fn copy_back(&self, list: &ID3D12GraphicsCommandList) {
        let Some((ref rb, _)) = self.diag_readback else {
            return;
        };
        let (common, uav) = (
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        unsafe {
            list.ResourceBarrier(&[
                transition(&self.diag_uav, uav, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(rb, common, D3D12_RESOURCE_STATE_COPY_DEST),
            ]);
            list.CopyBufferRegion(rb, 0, &self.diag_uav, 0, Self::DIAG_BYTES);
            list.ResourceBarrier(&[
                transition(&self.diag_uav, D3D12_RESOURCE_STATE_COPY_SOURCE, common),
                transition(rb, D3D12_RESOURCE_STATE_COPY_DEST, common),
            ]);
        }
    }

    pub(super) fn read_diag(&self) -> Option<[u32; super::scene::PT_DIAG_WORDS]> {
        let (_, ptr) = self.diag_readback.as_ref()?;
        Some(std::array::from_fn(|i| unsafe {
            ptr.cast::<u32>().add(i).read_volatile()
        }))
    }
}

pub(super) struct BindlessDispatch<'a> {
    pub(super) pass: &'a Pass,
    pub(super) slot: &'a Slot,
    pub(super) views: [D3D12_GPU_DESCRIPTOR_HANDLE; HANDLES],
    pub(super) scene: Scene,
    pub(super) bindings: BindlessSceneBindings,
    pub(super) diag: Option<&'a DiagBuffers>,
    pub(super) size: [u32; 2],
    pub(super) words: [u32; WORDS],
}

impl BindlessDispatch<'_> {
    pub(super) fn keep(&self, list: &HostList) {
        list.keep(&self.pass.root);
        list.keep(&self.pass.pso);
        if let Some(diag) = self.diag {
            diag.keep(list);
        }
    }

    pub(super) fn encode(&self, list: &HostList) {
        self.begin(list);
        let cmd = list.list();
        unsafe { cmd.Dispatch(self.size[0].div_ceil(8), self.size[1].div_ceil(8), 1) };
        self.finish(cmd);
    }

    pub(super) fn begin(&self, list: &HostList) {
        self.scene.trace_after_builds(list);
        let slot = self.slot;
        let cmd = list.list();
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        slot.counted.put(&self.words);
        slot.counted.clear(cmd);
        if let Some(diag) = self.diag {
            diag.clear(cmd);
        }
        unsafe {
            cmd.ResourceBarrier(&[transition(slot.texture(), READ, uav)]);
            cmd.SetComputeRootSignature(&self.pass.root);
            cmd.SetPipelineState(&self.pass.pso);
            cmd.SetComputeRootConstantBufferView(0, slot.counted.constants());
            let [near, far] = self.scene.root_addresses();
            cmd.SetComputeRootShaderResourceView(1, near);
            cmd.SetComputeRootShaderResourceView(2, far);
            cmd.SetComputeRootUnorderedAccessView(3, slot.counted.counters());
            for (param, view) in (FIRST_VIEW..).zip(self.views) {
                cmd.SetComputeRootDescriptorTable(param, view);
            }
            let b = &self.bindings;
            cmd.SetComputeRootUnorderedAccessView(8, b.pool);
            cmd.SetComputeRootUnorderedAccessView(9, b.near_positions.unwrap_or(b.pool));
            cmd.SetComputeRootUnorderedAccessView(10, b.far_positions.unwrap_or(b.pool));
            cmd.SetComputeRootConstantBufferView(11, b.meta_cbv);
            cmd.SetComputeRootShaderResourceView(12, b.hit_records);
            cmd.SetComputeRootShaderResourceView(13, b.slot_meta);
            cmd.SetComputeRootShaderResourceView(14, b.pc_lights);
            cmd.SetComputeRootShaderResourceView(15, b.exposure);
            cmd.SetComputeRootUnorderedAccessView(16, b.diag_uav);
        }
    }

    pub(super) fn finish(&self, cmd: &ID3D12GraphicsCommandList) {
        let slot = self.slot;
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        unsafe { cmd.ResourceBarrier(&[transition(slot.texture(), uav, READ)]) };
        if let Some(diag) = self.diag {
            diag.copy_back(cmd);
        }
        slot.counted.copy(cmd);
    }
}

impl Lane {
    pub(super) fn format(self) -> DXGI_FORMAT {
        match self {
            Self::Sun => DXGI_FORMAT_R8_UNORM,
            Self::Indirect => DXGI_FORMAT_R16G16B16A16_FLOAT,
            Self::Guide => DXGI_FORMAT_R16_FLOAT,
        }
    }
}

static SUPPORTED_DEV: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static SUPPORTED_RES: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub(super) fn supported(device: &ID3D12Device) -> Result<(), &'static str> {
    let dev_key = windows::core::Interface::as_raw(device) as usize;
    if dev_key != 0 && SUPPORTED_DEV.load(std::sync::atomic::Ordering::Acquire) == dev_key {
        return match SUPPORTED_RES.load(std::sync::atomic::Ordering::Acquire) {
            1 => Ok(()),
            2 => Err("the device has no ray tracing tier 1.1"),
            3 => Err("the device has no shader model 6.6"),
            _ => Ok(()),
        };
    }
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
        HighestShaderModel: D3D_SHADER_MODEL_6_6,
    };
    let (options_known, model_known) = unsafe {
        (
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            ),
            device.CheckFeatureSupport(
                D3D12_FEATURE_SHADER_MODEL,
                (&raw mut model).cast(),
                size_of_val(&model) as u32,
            ),
        )
    };
    let (code, res) = if options_known.is_err() || options.RaytracingTier.0 < D3D12_RAYTRACING_TIER_1_1.0 {
        (2u8, Err("the device has no ray tracing tier 1.1"))
    } else if model_known.is_err() || model.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
        (3u8, Err("the device has no shader model 6.6"))
    } else {
        (1u8, Ok(()))
    };
    if dev_key != 0 {
        SUPPORTED_RES.store(code, std::sync::atomic::Ordering::Release);
        SUPPORTED_DEV.store(dev_key, std::sync::atomic::Ordering::Release);
    }
    res
}

pub(super) struct Pass {
    pub(super) root: ID3D12RootSignature,
    pub(super) pso: ID3D12PipelineState,
}

pub(super) struct Passes([Pass; PASSES]);

impl Passes {
    pub(super) fn new(device: &ID3D12Device) -> Result<Self, String> {
        Self::of_shaders(device, SHADERS)
    }

    pub(super) fn of_shaders(
        device: &ID3D12Device,
        shaders: [(&str, &[u8]); PASSES],
    ) -> Result<Self, String> {
        let made = shaders
            .into_iter()
            .map(|(name, code)| make_pass(device, code).map_err(|e| format!("{name}: {e}")))
            .collect::<Result<Vec<_>, _>>()?;
        made.try_into()
            .map(Self)
            .map_err(|_| "pass count".to_owned())
    }

    pub(super) fn of(&self, lane: Lane, bounces: bool) -> &Pass {
        &self.0[if bounces { BOUNCE_PASS } else { lane as usize }]
    }
}

pub(super) fn make_pass(device: &ID3D12Device, code: &[u8]) -> windows::core::Result<Pass> {
    let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, code)? };
    make_pass_on(device, &root, code)
}

pub(super) fn make_pass_on(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    code: &[u8],
) -> windows::core::Result<Pass> {
    let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: code.as_ptr().cast(),
            BytecodeLength: code.len(),
        },
        ..Default::default()
    };
    let pso = unsafe { device.CreateComputePipelineState(&desc) };
    unsafe { ManuallyDrop::drop(&mut desc.pRootSignature) };
    Ok(Pass { root: root.clone(), pso: pso? })
}

pub(super) fn depth_view(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match format {
        DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => {
            Some(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS)
        }
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32_FLOAT => {
            Some(DXGI_FORMAT_R32_FLOAT)
        }
        DXGI_FORMAT_R24G8_TYPELESS | DXGI_FORMAT_D24_UNORM_S8_UINT => {
            Some(DXGI_FORMAT_R24_UNORM_X8_TYPELESS)
        }
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_R16_UNORM => {
            Some(DXGI_FORMAT_R16_UNORM)
        }
        _ => None,
    }
}

pub(super) fn guide_view(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match format {
        DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R10G10B10A2_UNORM
        | DXGI_FORMAT_R11G11B10_FLOAT
        | DXGI_FORMAT_R16G16B16A16_FLOAT
        | DXGI_FORMAT_R32G32B32A32_FLOAT
        | DXGI_FORMAT_R16_FLOAT
        | DXGI_FORMAT_R32_FLOAT => Some(format),
        _ => None,
    }
}

#[derive(Clone, Copy)]
pub(super) struct Source<'a> {
    pub(super) resource: &'a ID3D12Resource,
    pub(super) format: DXGI_FORMAT,
}

impl<'a> Source<'a> {
    pub(super) fn new(
        resource: &'a ID3D12Resource,
        view: fn(DXGI_FORMAT) -> Option<DXGI_FORMAT>,
        least: [u32; 2],
    ) -> Option<Self> {
        let desc = unsafe { resource.GetDesc() };
        let fits = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
            && desc.DepthOrArraySize == 1
            && desc.SampleDesc.Count == 1
            && !desc
                .Flags
                .contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
            && desc.Width >= u64::from(least[0])
            && desc.Height >= least[1];
        fits.then(|| view(desc.Format))
            .flatten()
            .map(|format| Self { resource, format })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Scene {
    pub(super) near: u64,
    pub(super) far: Option<u64>,
}

impl Scene {
    pub(super) fn root_addresses(self) -> [u64; 2] {
        [self.near, self.far.unwrap_or(self.near)]
    }

    pub(super) fn trace_after_builds(self, list: &HostList) {
        if self.near != 0 {
            list.trace_after_builds();
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Bounce {
    pub(super) pool: u64,
    pub(super) near_positions: Option<u64>,
    pub(super) far_positions: Option<u64>,
    pub(super) views: [D3D12_GPU_DESCRIPTOR_HANDLE; BOUNCE_VIEWS],
}

#[derive(Clone, Copy)]
enum Use {
    Idle,
    Pending,
    Sent(QueueFence),
    Discarded,
    Lost,
}

pub(super) struct Counted {
    upload: ID3D12Resource,
    words: *mut u8,
    counters: ID3D12Resource,
    readback: Option<(ID3D12Resource, *const u8)>,
    state: Mutex<(Use, u64)>,
    sample: Option<Mutex<Option<super::Packed53Context>>>,
}

unsafe impl Send for Counted {}
unsafe impl Sync for Counted {}

/// One persistent view allocated from the main Full-Bindless Identity heap.
/// Holds the backing COM resource so raw pointer identity cannot alias while cached.
pub(super) struct PtIdentityView {
    pub(super) handle: PcViewHandle,
    pub(super) gpu: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(super) resource: ID3D12Resource,
    pub(super) format: DXGI_FORMAT,
    pub(super) extent: [u32; 2],
    pool: Arc<PcDescriptorHeap>,
    retired: AtomicBool,
}

unsafe impl Send for PtIdentityView {}
unsafe impl Sync for PtIdentityView {}

impl PtIdentityView {
    pub(super) fn new(
        handle: PcViewHandle,
        gpu: D3D12_GPU_DESCRIPTOR_HANDLE,
        resource: ID3D12Resource,
        format: DXGI_FORMAT,
        extent: [u32; 2],
        pool: Arc<PcDescriptorHeap>,
    ) -> Self {
        Self {
            handle,
            gpu,
            resource,
            format,
            extent,
            pool,
            retired: AtomicBool::new(false),
        }
    }

    pub(super) fn matches(&self, resource: &ID3D12Resource, format: DXGI_FORMAT, extent: [u32; 2]) -> bool {
        windows::core::Interface::as_raw(&self.resource) == windows::core::Interface::as_raw(resource)
            && self.format == format
            && self.extent == extent
    }

    pub(super) fn retire_now(&self) {
        if !self.retired.swap(true, Ordering::AcqRel) {
            let _ = self.pool.retire_direct_slot(self.handle, QueueFences::NONE);
        }
    }
}

impl Drop for PtIdentityView {
    fn drop(&mut self) {
        self.retire_now();
    }
}

/// Exact set of persistent Identity views bound for one PT dispatch, held by the
/// command list until completion together with the backing COM resources and pool.
pub(super) struct PtIdentityHandles {
    pub(super) heap_epoch: u32,
    pub(super) _pool: Arc<PcDescriptorHeap>,
    pub(super) reads: [Arc<PtIdentityView>; OUTPUT],
    pub(super) output: Arc<PtIdentityView>,
}

impl PtIdentityHandles {
    pub(super) fn gpu_handles(&self) -> [D3D12_GPU_DESCRIPTOR_HANDLE; HANDLES] {
        [
            self.reads[0].gpu,
            self.reads[1].gpu,
            self.reads[2].gpu,
            self.output.gpu,
        ]
    }
}

/// Non-blocking query of completed host GPU fences (clamping device-removed `u64::MAX` to `0`).
pub(super) fn host_completed_fences(host: &Host) -> QueueFences {
    host.completed_queue_fences()
}

pub(super) fn resource_extent(resource: &ID3D12Resource) -> [u32; 2] {
    let desc = unsafe { resource.GetDesc() };
    [desc.Width as u32, desc.Height]
}

pub(super) struct Output {
    lane: Lane,
    size: [u32; 2],
    texture: ID3D12Resource,
    device: ID3D12Device,
    write_view: ID3D12DescriptorHeap,
    /// Persistent Identity UAV warmed on creation/rotation when the Identity heap is live.
    identity_uav: Mutex<Option<(u32, Arc<PtIdentityView>)>>,
}

pub(super) struct Slot {
    output: Arc<Output>,
    /// Lazy fallback private heap used ONLY when the Full-Bindless Identity heap is unavailable.
    shown_views: Mutex<Option<ID3D12DescriptorHeap>>,
    /// Cached persistent Identity views for this slot (zero per-dispatch `Create*View`).
    identity_handles: Mutex<Option<Arc<PtIdentityHandles>>>,
    /// Lazy diagnostic & scene metadata buffers (allocated ONLY when hit-probe or real-bounce is active).
    diag: Mutex<Option<Arc<DiagBuffers>>>,
    pub(super) counted: Arc<Counted>,
}

struct Submission(Arc<Counted>);

impl Submission {
    fn sent(self, fence: QueueFence) {
        if fence.value != u64::MAX && fence.value != 0 && fence.queue == crate::queues::GRAPHICS {
            self.0.set(Use::Sent(fence));
        } else {
            self.0.set(Use::Lost);
        }
    }
}

impl Drop for Submission {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(state.0, Use::Pending) {
            state.0 = Use::Discarded;
        }
    }
}

impl Counted {
    pub(super) fn new(host: &Host, reads_back: bool) -> Result<Self, &'static str> {
        Self::new_with_sample(host, reads_back, false)
    }

    fn new_with_sample(host: &Host, reads_back: bool, telemetry: bool) -> Result<Self, &'static str> {
        let bytes = STATS_BYTES + if telemetry { PACKED53_SAMPLE_BYTES } else { 0 };
        let (upload, words) = host
            .upload_buffer(Pool::Upload, UPLOAD_BYTES)
            .ok_or("no upload buffer")?;
        unsafe { words.write_bytes(0, UPLOAD_BYTES as usize) };
        let readback = reads_back
            .then(|| {
                host.shared_buffer(Pool::ReadBack, bytes)
                    .ok_or("no read-back buffer")
            })
            .transpose()?;
        Ok(Self {
            upload,
            words,
            counters: host
                .uav_buffer(Pool::Sharpen, bytes)
                .ok_or("no counter buffer")?,
            readback: readback.map(|(buffer, data)| (buffer, data.cast_const())),
            state: Mutex::new((Use::Idle, 0)),
            sample: telemetry.then(|| Mutex::new(None)),
        })
    }

    fn stats_bytes(&self) -> u64 {
        STATS_BYTES + if self.sample.is_some() { PACKED53_SAMPLE_BYTES } else { 0 }
    }

    fn prepare_packed53_sample(&self, ctx: super::Packed53Context) -> bool {
        let Some(sample) = &self.sample else { return false };
        let active = super::PACKED53_FIRST.get().is_none();
        *sample.lock().unwrap_or_else(|e| e.into_inner()) = active.then_some(ctx);
        active
    }

    fn finish_packed53_sample(&self) {
        let Some(sample) = &self.sample else { return };
        let Some(ctx) = sample.lock().unwrap_or_else(|e| e.into_inner()).take() else { return };
        if super::PACKED53_FIRST.get().is_none()
            && let Some(words) = self.packed53_sample()
        {
            super::record_packed53_sample(ctx, words);
        }
    }

    fn packed53_sample(&self) -> Option<[u32; PACKED53_SAMPLE_WORDS]> {
        self.sample.as_ref()?;
        let (_, ptr) = self.readback.as_ref()?;
        let words = unsafe { ptr.add(STATS_BYTES as usize).cast::<u32>() };
        if unsafe { words.read_volatile() } == 0 {
            return None;
        }
        Some(std::array::from_fn(|i| unsafe { words.add(i).read_volatile() }))
    }

    pub(super) fn put(&self, words: &[u32]) {
        assert!(size_of_val(words) <= ZEROES_AT as usize);
        unsafe {
            std::ptr::copy_nonoverlapping(
                words.as_ptr().cast::<u8>(),
                self.words,
                size_of_val(words),
            )
        };
    }

    #[cfg(test)]
    pub(super) fn word0(&self) -> u32 {
        unsafe { self.words.cast::<u32>().read_volatile() }
    }

    pub(super) fn constants(&self) -> u64 {
        unsafe { self.upload.GetGPUVirtualAddress() }
    }

    pub(super) fn counters(&self) -> u64 {
        unsafe { self.counters.GetGPUVirtualAddress() }
    }

    fn set(&self, state: Use) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).0 = state;
    }

    pub(super) fn free(&self) -> bool {
        match self.state.lock().unwrap_or_else(|e| e.into_inner()).0 {
            Use::Idle | Use::Discarded => true,
            Use::Pending | Use::Lost => false,
            Use::Sent(fence) => fence.is_complete(),
        }
    }

    pub(super) fn lost(&self) -> bool {
        matches!(self.state.lock().unwrap_or_else(|e| e.into_inner()).0, Use::Lost)
    }

    #[cfg(test)]
    pub(super) fn discarded(&self) -> bool {
        matches!(
            self.state.lock().unwrap_or_else(|e| e.into_inner()).0,
            Use::Discarded
        )
    }

    pub(super) fn finished_counts(&self) -> Option<Counts> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Use::Sent(fence) = state.0 else {
            return None;
        };
        if !fence.is_complete() {
            return None;
        }
        state.0 = Use::Idle;
        self.finish_packed53_sample();
        if state.1 != crate::diag_counters::epoch() {
            return None;
        }
        self.counts()
    }

    pub(super) fn counts(&self) -> Option<Counts> {
        let (_, counted) = self.readback.as_ref()?;
        Some(std::array::from_fn(|i| unsafe {
            counted.cast::<u32>().add(i).read_volatile()
        }))
    }

    pub(super) fn lend(self: &Arc<Self>, list: &HostList) -> u64 {
        let epoch = crate::diag_counters::epoch();
        self.lend_at(list, epoch);
        epoch
    }

    pub(super) fn lend_at(self: &Arc<Self>, list: &HostList, epoch: u64) {
        *self.state.lock().unwrap_or_else(|e| e.into_inner()) = (Use::Pending, epoch);
        let submission = Submission(self.clone());
        list.after_signal(move |fence| submission.sent(fence));
    }

    pub(super) fn clear(&self, list: &ID3D12GraphicsCommandList) {
        let counters = &self.counters;
        unsafe {
            list.ResourceBarrier(&[transition(
                counters,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list.CopyBufferRegion(counters, 0, &self.upload, ZEROES_AT, self.stats_bytes());
            list.ResourceBarrier(&[transition(
                counters,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }

    pub(super) fn leave_uav(&self, list: &ID3D12GraphicsCommandList) {
        unsafe { list.ResourceBarrier(&[transition(&self.counters, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)]) };
    }

    pub(super) fn enter_uav(&self, list: &ID3D12GraphicsCommandList) {
        unsafe { list.ResourceBarrier(&[transition(&self.counters, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]) };
    }

    pub(super) fn copy(&self, list: &ID3D12GraphicsCommandList) {
        let Some((readback, _)) = &self.readback else {
            return;
        };
        let counters = &self.counters;
        let (common, uav) = (
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        unsafe {
            list.ResourceBarrier(&[
                transition(counters, uav, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(readback, common, D3D12_RESOURCE_STATE_COPY_DEST),
            ]);
            list.CopyBufferRegion(readback, 0, counters, 0, self.stats_bytes());
            list.ResourceBarrier(&[
                transition(counters, D3D12_RESOURCE_STATE_COPY_SOURCE, common),
                transition(readback, D3D12_RESOURCE_STATE_COPY_DEST, common),
            ]);
        }
    }
}

impl Output {
    fn new(device: &ID3D12Device, lane: Lane, size: [u32; 2]) -> Result<Self, &'static str> {
        let output = Self {
            lane,
            size,
            texture: texture(device, size, lane.format())?,
            device: device.clone(),
            write_view: views(device, 1, D3D12_DESCRIPTOR_HEAP_FLAG_NONE)?,
            identity_uav: Mutex::new(None),
        };
        write_uav(device, &output.texture, lane.format(), output.uav());
        // Warm persistent UAV in the main Identity heap immediately if available.
        let _ = crate::descriptor::with_identity_heap(|pc| {
            let _ = output.ensure_identity_uav(pc);
        });
        Ok(output)
    }

    pub(super) fn texture(&self) -> &ID3D12Resource {
        &self.texture
    }

    fn uav(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        handle_at(&self.device, &self.write_view, 0)
    }

    fn ensure_identity_uav(
        &self,
        pc: &crate::descriptor::host::IdentityHeap,
    ) -> Result<Arc<PtIdentityView>, HeapError> {
        let epoch = pc.raw_identity();
        {
            let guard = self.identity_uav.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((e, view)) = guard.as_ref()
                && *e == epoch
            {
                return Ok(Arc::clone(view));
            }
        }
        // Prepare replacement BEFORE retiring the old handle and NEVER hold the mutex during alloc.
        let format = self.lane.format();
        let handle = pc.alloc_pt_view(ViewKind::UavTex2D, |cpu| {
            write_uav(&self.device, &self.texture, format, cpu);
        })?;
        let fresh = Arc::new(PtIdentityView {
            handle,
            gpu: D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: pc.gpu_handle(handle.index()),
            },
            resource: self.texture.clone(),
            format,
            extent: self.size,
            pool: pc.shared_pool_arc(),
            retired: AtomicBool::new(false),
        });
        let old = {
            let mut guard = self.identity_uav.lock().unwrap_or_else(|e| e.into_inner());
            guard.replace((epoch, Arc::clone(&fresh)))
        };
        if let Some((_, old_view)) = old {
            old_view.retire_now();
        }
        Ok(fresh)
    }
}

impl Slot {
    fn new(host: &Host, output: Arc<Output>, reads_back: bool) -> Result<Self, &'static str> {
        let telemetry = output.lane == Lane::Indirect && crate::rt_telemetry_dump::enabled();
        Ok(Self {
            output,
            shown_views: Mutex::new(None),
            identity_handles: Mutex::new(None),
            diag: Mutex::new(None),
            counted: Arc::new(Counted::new_with_sample(host, reads_back, telemetry)?),
        })
    }

    pub(super) fn texture(&self) -> &ID3D12Resource {
        &self.output.texture
    }

    #[cfg(test)]
    pub(super) fn uav(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        self.output.uav()
    }

    /// Binds PT views using the main Full-Bindless Identity heap when live (zero private
    /// shader-visible heap and zero per-dispatch `Create*View` for warmed/unchanged resources),
    /// safely falling back to a lazy private heap only when Identity heap is unavailable.
    pub(super) fn bind_views(
        &self,
        host: &Host,
        list: &HostList,
        reads: [Source<'_>; OUTPUT],
    ) -> Option<[D3D12_GPU_DESCRIPTOR_HANDLE; HANDLES]> {
        self.bind_views_with_sun(host, list, reads, None)
    }

    pub(super) fn bind_views_with_sun(
        &self,
        host: &Host,
        list: &HostList,
        reads: [Source<'_>; OUTPUT],
        sun: Option<&mut SunRecords>,
    ) -> Option<[D3D12_GPU_DESCRIPTOR_HANDLE; HANDLES]> {
        if let Some(handles) = self.try_bind_identity_views(host, list, reads, sun) {
            return Some(handles);
        }
        self.bind_own_views(list.list(), reads)
    }

    fn try_bind_identity_views(
        &self,
        host: &Host,
        list: &HostList,
        reads: [Source<'_>; OUTPUT],
        sun: Option<&mut SunRecords>,
    ) -> Option<[D3D12_GPU_DESCRIPTOR_HANDLE; HANDLES]> {
        crate::descriptor::with_identity_heap(|pc| {
            // Reclaim completed retired slots at most once per frame (non-blocking).
            static LAST_PT_RECLAIM_FRAME: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(u64::MAX);
            let completed = host_completed_fences(host);
            let frame_now = crate::frame::current();
            if LAST_PT_RECLAIM_FRAME.swap(frame_now, Ordering::Relaxed) != frame_now {
                let _ = pc.pool().reclaim(&completed);
            }

            let epoch = pc.raw_identity();
            let extents = reads.map(|r| resource_extent(r.resource));

            // Fast path: reuse cached persistent handles with zero Create*View calls.
            let cached = self
                .identity_handles
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let handles = if let Some(ref existing) = cached
                && existing.heap_epoch == epoch
                && existing
                    .reads
                    .iter()
                    .enumerate()
                    .all(|(i, v)| v.matches(reads[i].resource, reads[i].format, extents[i]))
            {
                Arc::clone(existing)
            } else {
                // Slow path (first use, resize, resource rotation, or heap epoch change):
                // Prepare replacements first; roll back any partial batch on exhaustion.
                let output_view = self.output.ensure_identity_uav(pc).ok()?;
                let mut next_reads: Vec<Arc<PtIdentityView>> = Vec::with_capacity(OUTPUT);
                let mut newly_allocated: Vec<Arc<PtIdentityView>> = Vec::new();
                for (i, read) in reads.iter().enumerate() {
                    if let Some(ref existing) = cached
                        && existing.heap_epoch == epoch
                        && existing.reads[i].matches(read.resource, read.format, extents[i])
                    {
                        next_reads.push(Arc::clone(&existing.reads[i]));
                        continue;
                    }
                    match pc.alloc_pt_view(ViewKind::Tex2D, |cpu| {
                        write_srv(
                            &self.output.device,
                            read.resource,
                            read.format,
                            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            cpu,
                        );
                    }) {
                        Ok(handle) => {
                            let view = Arc::new(PtIdentityView {
                                handle,
                                gpu: D3D12_GPU_DESCRIPTOR_HANDLE {
                                    ptr: pc.gpu_handle(handle.index()),
                                },
                                resource: read.resource.clone(),
                                format: read.format,
                                extent: extents[i],
                                pool: pc.shared_pool_arc(),
                                retired: AtomicBool::new(false),
                            });
                            newly_allocated.push(Arc::clone(&view));
                            next_reads.push(view);
                        }
                        Err(_) => {
                            // Roll back every partial allocation made in this batch.
                            for v in newly_allocated {
                                v.retire_now();
                            }
                            let _ = pc.pool().reclaim(&completed);
                            return None;
                        }
                    }
                }
                let next = Arc::new(PtIdentityHandles {
                    heap_epoch: epoch,
                    _pool: pc.shared_pool_arc(),
                    reads: next_reads.try_into().ok()?,
                    output: output_view,
                });
                let old = {
                    let mut guard = self
                        .identity_handles
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    guard.replace(Arc::clone(&next))
                };
                // Retire replaced read views only after stopping new admissions.
                if let Some(old_set) = old {
                    for (i, old_v) in old_set.reads.iter().enumerate() {
                        if !Arc::ptr_eq(old_v, &next.reads[i]) {
                            old_v.retire_now();
                        }
                    }
                    if !Arc::ptr_eq(&old_set.output, &next.output) {
                        old_set.output.retire_now();
                    }
                }
                next
            };

            // Start LiveTracker recording BEFORE exposing handles on the command list.
            pc.bind_pt_heap(list);
            if let Some(sun) = sun {
                sun.slots = pc.bind_pt_slot_meta(list);
                sun.live = super::sun::bind(pc, list, reads[0].resource);
            }
            list.hold(Box::new(Arc::clone(&handles)));
            Some(handles.gpu_handles())
        })
        .flatten()
    }

    pub(super) fn bind_own_views(
        &self,
        list: &ID3D12GraphicsCommandList,
        reads: [Source<'_>; OUTPUT],
    ) -> Option<[D3D12_GPU_DESCRIPTOR_HANDLE; HANDLES]> {
        let heap = {
            let mut guard = self.shown_views.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = views(
                    &self.output.device,
                    HANDLES as u32,
                    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                )
                .ok();
            }
            guard.clone()?
        };
        let device = &self.output.device;
        for (index, read) in reads.iter().enumerate() {
            let at = handle_at(device, &heap, index);
            write_srv(
                device,
                read.resource,
                read.format,
                D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                at,
            );
        }
        write_uav(
            device,
            self.texture(),
            self.output.lane.format(),
            handle_at(device, &heap, OUTPUT),
        );
        let (start, step) = unsafe {
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            (
                heap.GetGPUDescriptorHandleForHeapStart().ptr,
                step(device) as u64,
            )
        };
        Some(std::array::from_fn(|i| D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: start + i as u64 * step,
        }))
    }

    #[cfg(test)]
    pub(super) fn reads_back(&self) -> bool {
        self.counted.readback.is_some()
    }

    #[cfg(test)]
    pub(super) fn discarded(&self) -> bool {
        self.counted.discarded()
    }

    #[cfg(test)]
    pub(super) fn counts(&self) -> Counts {
        self.counted
            .counts()
            .expect("a slot that reads its counters back")
    }

    #[cfg(test)]
    pub(super) fn packed53_sample_for_test(&self) -> Option<[u32; PACKED53_SAMPLE_WORDS]> {
        self.counted.packed53_sample()
    }

    pub(super) fn prepare_packed53_sample(&self, ctx: super::Packed53Context) -> bool {
        self.counted.prepare_packed53_sample(ctx)
    }

    pub(super) fn diag_buffers(&self, host: &Host, reads_back: bool) -> Result<Arc<DiagBuffers>, &'static str> {
        let mut guard = self.diag.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref existing) = *guard {
            return Ok(Arc::clone(existing));
        }
        let made = Arc::new(DiagBuffers::new(host, reads_back)?);
        *guard = Some(Arc::clone(&made));
        Ok(made)
    }

    pub(super) fn read_diag_if_present(&self) -> Option<[u32; super::scene::PT_DIAG_WORDS]> {
        let guard = self.diag.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().and_then(|d| d.read_diag())
    }

    pub(super) fn lend(self: &Arc<Self>, list: &HostList) {
        list.hold(Box::new(self.clone()));
        self.counted.lend(list);
    }
}

pub(super) fn views(
    device: &ID3D12Device,
    count: u32,
    flags: D3D12_DESCRIPTOR_HEAP_FLAGS,
) -> Result<ID3D12DescriptorHeap, &'static str> {
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        NumDescriptors: count,
        Flags: flags,
        NodeMask: 0,
    };
    unsafe { device.CreateDescriptorHeap(&desc) }.map_err(|_| "no descriptor heap")
}

pub(super) fn step(device: &ID3D12Device) -> usize {
    unsafe {
        device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize
    }
}

pub(super) fn handle_at(
    device: &ID3D12Device,
    heap: &ID3D12DescriptorHeap,
    index: usize,
) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    let start = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
    D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: start + index * step(device),
    }
}

pub(super) fn write_srv_plane(
    device: &ID3D12Device,
    resource: &ID3D12Resource,
    format: DXGI_FORMAT,
    plane_slice: u32,
    mapping: u32,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: mapping,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                PlaneSlice: plane_slice,
                ..Default::default()
            },
        },
    };
    unsafe { device.CreateShaderResourceView(resource, Some(&desc), at) };
}

pub(super) fn write_srv(
    device: &ID3D12Device,
    resource: &ID3D12Resource,
    format: DXGI_FORMAT,
    mapping: u32,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    write_srv_plane(device, resource, format, 0, mapping, at);
}

pub(super) fn write_uav(
    device: &ID3D12Device,
    resource: &ID3D12Resource,
    format: DXGI_FORMAT,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    unsafe { device.CreateUnorderedAccessView(resource, None, Some(&desc), at) };
}

fn allocation_bytes(device: &ID3D12Device, resource: &ID3D12Resource) -> u64 {
    unsafe { device.GetResourceAllocationInfo(0, &[resource.GetDesc()]).SizeInBytes }
}

pub(super) fn texture(
    device: &ID3D12Device,
    size: [u32; 2],
    format: DXGI_FORMAT,
) -> Result<ID3D12Resource, &'static str> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    unsafe {
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, READ, None, &mut made)
    }
    .map_err(|_| "no texture memory")?;
    let made = made.ok_or("no texture memory")?;
    crate::hostmem::committed(Pool::Sharpen, &heap, &made);
    crate::residency::set_resource(device, &made, crate::residency::Priority::Critical);
    Ok(made)
}

pub(super) fn free_or_new<T>(
    slots: &mut Vec<Arc<T>>,
    most: usize,
    free: impl Fn(&Arc<T>) -> bool,
    make: impl FnOnce(bool) -> Result<T, &'static str>,
) -> Result<Arc<T>, &'static str> {
    if let Some(slot) = slots.iter().find(|slot| free(slot)) {
        return Ok(slot.clone());
    }
    if slots.len() >= most {
        return Err("all PT slots still in flight");
    }
    let slot = Arc::new(make(true)?);
    slots.push(slot.clone());
    Ok(slot)
}

pub(super) struct CountedPool {
    most: usize,
    slots: Vec<Arc<Counted>>,
}

impl CountedPool {
    pub(super) const fn new(most: usize) -> Self {
        Self { most, slots: Vec::new() }
    }

    pub(super) fn take(&mut self, host: &Host) -> Result<Arc<Counted>, &'static str> {
        self.slots
            .extract_if(.., |slot| slot.lost())
            .for_each(crate::host::retire);
        free_or_new(
            &mut self.slots,
            self.most,
            |slot| Arc::strong_count(slot) == 1 && slot.free(),
            |reads_back| Counted::new(host, reads_back),
        )
    }

    pub(super) fn clear(&mut self) {
        self.slots.drain(..).for_each(crate::host::retire);
    }
}

pub(super) fn on_the_direct_queue(list: &HostList) -> Result<(), &'static str> {
    if list.refuse_graphics_on_compute(crate::queues::FALLBACK_PT_PASS) {
        return Err("the list is not for the direct queue");
    }
    Ok(())
}

pub(super) struct Ring {
    pub(super) lane: Lane,
    pub(super) size: [u32; 2],
    most: usize,
    slots: Vec<Arc<Slot>>,
}

impl Ring {
    pub(super) fn new(lane: Lane, size: [u32; 2], most: usize) -> Self {
        Self {
            lane,
            size,
            most,
            slots: Vec::new(),
        }
    }

    pub(super) fn take(&mut self, host: &Host) -> Result<Arc<Slot>, &'static str> {
        free_or_new(
            &mut self.slots,
            self.most,
            |slot| slot.counted.free(),
            |reads_back| {
                Slot::new(
                    host,
                    Arc::new(Output::new(&host.device, self.lane, self.size)?),
                    reads_back,
                )
            },
        )
    }

    pub(super) fn warm(&mut self, host: &Host, depth: usize) -> Result<(), &'static str> {
        while self.slots.len() < depth.min(self.most) {
            let output = Arc::new(Output::new(&host.device, self.lane, self.size)?);
            self.slots.push(Arc::new(Slot::new(host, output, true)?));
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn made(&self) -> usize {
        self.slots.len()
    }

    pub(super) fn output_memory(&self) -> [u64; 2] {
        let bytes = self.slots.iter().map(|slot| {
            allocation_bytes(&slot.output.device, &slot.output.texture)
        }).sum();
        [self.slots.len() as u64, bytes]
    }

    pub(super) fn retired_counts(&self) -> impl Iterator<Item = Counts> + '_ {
        self.slots.iter().filter_map(|slot| slot.counted.finished_counts())
    }

    #[cfg(test)]
    pub(super) fn finished_counts(&self) -> Option<Counts> {
        self.retired_counts().max_by_key(|counts| counts[TICK])
    }
}

#[derive(Clone, Copy)]
pub(super) struct SunRecords {
    pub(super) gpu: u64,
    pub(super) count: u32,
    pub(super) slots: Option<(u64, u32)>,
    pub(super) live: super::sun::Bound,
}

pub(super) struct Dispatch<'a> {
    pub(super) pass: &'a Pass,
    pub(super) slot: &'a Slot,
    pub(super) views: [D3D12_GPU_DESCRIPTOR_HANDLE; HANDLES],
    pub(super) scene: Scene,
    pub(super) sun_records: Option<SunRecords>,
    pub(super) sun_stats: bool,
    pub(super) bounce: Option<Bounce>,
    pub(super) size: [u32; 2],
    pub(super) words: [u32; WORDS],
}

impl Dispatch<'_> {
    pub(super) fn keep(&self, list: &HostList) {
        let Pass { root, pso } = self.pass;
        list.keep(root);
        list.keep(pso);
    }

    pub(super) fn encode(&self, list: &HostList) {
        self.scene.trace_after_builds(list);
        let slot = self.slot;
        let list = list.list();
        let Pass { root, pso } = self.pass;
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let mut words = self.words;
        let slots = self.sun_records.and_then(|records| records.slots);
        let live = self.sun_records.map_or_else(Default::default, |records| records.live);
        words[43] = self.sun_records.map_or(0, |records| records.count);
        if self.slot.output.lane == Lane::Sun {
            words[46] = slots.map_or(0, |(_, count)| count);
            words[47] = u32::from(live.buffers[0] != 0)
                | (u32::from(live.buffers[1] != 0) << 1)
                | (u32::from(self.sun_stats) << 2);
            words[48..51].copy_from_slice(&live.textures);
            words[51..53].copy_from_slice(&live.planar_bytes);
        }
        slot.counted.put(&words);
        slot.counted.clear(list);
        unsafe {
            list.ResourceBarrier(&[transition(slot.texture(), READ, uav)]);
            list.SetComputeRootSignature(root);
            list.SetPipelineState(pso);
            list.SetComputeRootConstantBufferView(0, slot.counted.constants());
            let [near, far] = self.scene.root_addresses();
            list.SetComputeRootShaderResourceView(1, near);
            list.SetComputeRootShaderResourceView(2, far);
            list.SetComputeRootUnorderedAccessView(3, slot.counted.counters());
            for (param, view) in (FIRST_VIEW..).zip(self.views) {
                list.SetComputeRootDescriptorTable(param, view);
            }
            if slot.output.lane == Lane::Sun {
                // Root SRVs cannot be null; the zero count prevents any read of this fallback.
                let gpu = self.sun_records.map_or(slot.counted.constants(), |records| records.gpu);
                list.SetComputeRootShaderResourceView(FIRST_VIEW + HANDLES as u32, gpu);
                let slots_gpu = slots.map_or(slot.counted.constants(), |(gpu, _)| gpu);
                list.SetComputeRootShaderResourceView(FIRST_VIEW + HANDLES as u32 + 1, slots_gpu);
                for (param, gpu) in (FIRST_VIEW + HANDLES as u32 + 2..).zip(live.buffers) {
                    let gpu = if gpu != 0 { gpu } else { slot.counted.constants() };
                    list.SetComputeRootShaderResourceView(param, gpu);
                }
            }
            if let Some(Bounce {
                pool,
                near_positions,
                far_positions,
                views,
            }) = self.bounce
            {
                let positions = [
                    pool,
                    near_positions.unwrap_or(pool),
                    far_positions.unwrap_or(pool),
                ];
                for (param, address) in (FIRST_POSITIONS..).zip(positions) {
                    list.SetComputeRootUnorderedAccessView(param, address);
                }
                for (param, view) in (FIRST_BOUNCE_VIEW..).zip(views) {
                    list.SetComputeRootDescriptorTable(param, view);
                }
            }
            list.Dispatch(self.size[0].div_ceil(8), self.size[1].div_ceil(8), 1);
            list.ResourceBarrier(&[transition(slot.texture(), uav, READ)]);
        }
        slot.counted.copy(list);
    }
}

pub(super) struct Timestamps<const COUNT: usize> {
    heap: ID3D12QueryHeap,
    readback: ID3D12Resource,
    data: *const u64,
}

unsafe impl<const COUNT: usize> Send for Timestamps<COUNT> {}
unsafe impl<const COUNT: usize> Sync for Timestamps<COUNT> {}

impl<const COUNT: usize> Timestamps<COUNT> {
    const BYTES: u64 = COUNT as u64 * 8;

    pub(super) fn new(host: &Host) -> Option<Self> {
        let desc = D3D12_QUERY_HEAP_DESC {
            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            Count: COUNT as u32,
            NodeMask: 0,
        };
        let mut heap: Option<ID3D12QueryHeap> = None;
        unsafe { host.device.CreateQueryHeap(&desc, &mut heap) }.ok()?;
        let heap = heap?;
        let (readback, ptr) = host.shared_buffer(Pool::ReadBack, Self::BYTES)?;
        unsafe { ptr.write_bytes(0, Self::BYTES as usize) };
        Some(Self {
            heap,
            readback,
            data: ptr.cast::<u64>().cast_const(),
        })
    }

    pub(super) fn mark(&self, list: &ID3D12GraphicsCommandList, slot: u32) {
        unsafe {
            list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot);
        }
    }

    pub(super) fn resolve(&self, list: &ID3D12GraphicsCommandList) {
        self.resolve_range(list, 0..COUNT);
    }

    pub(super) fn resolve_range(&self, list: &ID3D12GraphicsCommandList, range: std::ops::Range<usize>) {
        debug_assert!(range.end <= COUNT && !range.is_empty());
        unsafe {
            list.ResolveQueryData(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, range.start as u32,
                range.len() as u32, &self.readback, range.start as u64 * 8);
        }
    }

    pub(super) fn read(&self) -> [u64; COUNT] {
        std::array::from_fn(|i| unsafe { self.data.add(i).read_volatile() })
    }

    pub(super) fn keep(&self, list: &HostList) {
        list.keep(&self.heap);
        list.keep(&self.readback);
    }
}

pub(super) struct HalfAoStep {
    pub(super) curr_idx: usize,
    pub(super) prev: ID3D12Resource,
    pub(super) curr: ID3D12Resource,
    pub(super) use_history: bool,
    pub(super) prior_frames: u32,
    pub(super) reset: bool,
}

pub(super) struct HalfAoHistory {
    pub(super) trace_size: [u32; 2],
    textures: [ID3D12Resource; 2],
    write_index: usize,
    valid_frames: u32,
    last_epoch: u64,
    last_half_epoch: u64,
    last_rr_denoising: bool,
}

impl HalfAoHistory {
    pub(super) fn new(device: &ID3D12Device, trace_size: [u32; 2]) -> Result<Self, &'static str> {
        let t0 = texture(device, trace_size, DXGI_FORMAT_R16G16_FLOAT)?;
        let t1 = texture(device, trace_size, DXGI_FORMAT_R16G16_FLOAT)?;
        Ok(Self {
            trace_size,
            textures: [t0, t1],
            write_index: 0,
            valid_frames: 0,
            last_epoch: 0,
            last_half_epoch: 0,
            last_rr_denoising: false,
        })
    }

    pub(super) fn memory(&self) -> u64 {
        let Some(host) = crate::host::made_host() else { return 0 };
        self.textures.iter().map(|texture| allocation_bytes(&host.device, texture)).sum()
    }

    pub(super) fn advance(&mut self, epoch: u64, half_epoch: u64, rr_denoising: bool) -> HalfAoStep {
        let reset = self.last_epoch != epoch
            || self.last_half_epoch != half_epoch
            || self.last_rr_denoising != rr_denoising;
        if reset {
            self.valid_frames = 0;
            self.last_epoch = epoch;
            self.last_half_epoch = half_epoch;
            self.last_rr_denoising = rr_denoising;
        }
        let (use_history, prior_frames) = if rr_denoising {
            self.valid_frames = 0;
            (false, 0)
        } else {
            let prior = self.valid_frames.min(7);
            let use_hist = prior > 0;
            self.valid_frames = (self.valid_frames + 1).min(8);
            (use_hist, prior)
        };
        let curr_idx = self.write_index;
        let prev_idx = 1 - curr_idx;
        self.write_index = prev_idx;
        HalfAoStep {
            curr_idx,
            prev: self.textures[prev_idx].clone(),
            curr: self.textures[curr_idx].clone(),
            use_history,
            prior_frames,
            reset,
        }
    }

    #[cfg(test)]
    pub(super) fn valid_frames(&self) -> u32 {
        self.valid_frames
    }
}

pub(super) struct HalfApplyIdentityHandles {
    heap_epoch: u32,
    _pool: Arc<PcDescriptorHeap>,
    reads: [Arc<PtIdentityView>; 4],
    output: Arc<PtIdentityView>,
}

impl HalfApplyIdentityHandles {
    fn gpu_handles(&self) -> [D3D12_GPU_DESCRIPTOR_HANDLE; 5] {
        [
            self.reads[0].gpu,
            self.reads[1].gpu,
            self.reads[2].gpu,
            self.reads[3].gpu,
            self.output.gpu,
        ]
    }
}

pub(super) struct HalfAoSlot {
    counted: Arc<Counted>,
    timestamps: Option<Timestamps<4>>,
    fallback_output: Mutex<Option<Arc<Output>>>,
    trace_identity: Mutex<[Option<Arc<PtIdentityHandles>>; 2]>,
    apply_identity: Mutex<[Option<Arc<HalfApplyIdentityHandles>>; 2]>,
    fallback_heap: Mutex<Option<ID3D12DescriptorHeap>>,
    device: ID3D12Device,
    size: [u32; 2],
}

impl HalfAoSlot {
    const FALLBACK_VIEWS: u32 = 9;

    fn new(host: &Host, size: [u32; 2], reads_back: bool) -> Result<Self, &'static str> {
        Ok(Self {
            counted: Arc::new(Counted::new(host, reads_back)?),
            timestamps: Timestamps::new(host),
            fallback_output: Mutex::new(None),
            trace_identity: Mutex::new([None, None]),
            apply_identity: Mutex::new([None, None]),
            fallback_heap: Mutex::new(None),
            device: host.device.clone(),
            size,
        })
    }

    pub(super) fn fallback_output(&self) -> Result<Arc<Output>, &'static str> {
        let mut guard = self.fallback_output.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref existing) = *guard {
            return Ok(Arc::clone(existing));
        }
        let made = Arc::new(Output::new(&self.device, Lane::Indirect, self.size)?);
        *guard = Some(Arc::clone(&made));
        Ok(made)
    }

    pub(super) fn clear_identity_caches(&self) {
        *self.trace_identity.lock().unwrap_or_else(|e| e.into_inner()) = [None, None];
        *self.apply_identity.lock().unwrap_or_else(|e| e.into_inner()) = [None, None];
    }

    pub(super) fn bind_views(
        &self,
        host: &Host,
        list: &HostList,
        curr_idx: usize,
        reads: [Source<'_>; 3],
        prev_half: &ID3D12Resource,
        curr_half: &ID3D12Resource,
        out_tex: &ID3D12Resource,
        out_fmt: DXGI_FORMAT,
    ) -> Option<([D3D12_GPU_DESCRIPTOR_HANDLE; 4], [D3D12_GPU_DESCRIPTOR_HANDLE; 5])> {
        assert_ne!(
            windows::core::Interface::as_raw(reads[2].resource),
            windows::core::Interface::as_raw(out_tex)
        );
        if let Some(handles) = self.try_bind_identity_views(
            host, list, curr_idx, reads, prev_half, curr_half, out_tex, out_fmt,
        ) {
            return Some(handles);
        }
        self.bind_own_views(list.list(), reads, prev_half, curr_half, out_tex, out_fmt)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_bind_identity_views(
        &self,
        host: &Host,
        list: &HostList,
        curr_idx: usize,
        reads: [Source<'_>; 3],
        prev_half: &ID3D12Resource,
        curr_half: &ID3D12Resource,
        out_tex: &ID3D12Resource,
        out_fmt: DXGI_FORMAT,
    ) -> Option<([D3D12_GPU_DESCRIPTOR_HANDLE; 4], [D3D12_GPU_DESCRIPTOR_HANDLE; 5])> {
        crate::descriptor::with_identity_heap(|pc| {
            static LAST_RECLAIM_FRAME: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(u64::MAX);
            let completed = host_completed_fences(host);
            let frame_now = crate::frame::current();
            if LAST_RECLAIM_FRAME.swap(frame_now, Ordering::Relaxed) != frame_now {
                let _ = pc.pool().reclaim(&completed);
            }

            let epoch = pc.raw_identity();
            let trace_reads = [
                reads[0],
                reads[1],
                Source {
                    resource: prev_half,
                    format: DXGI_FORMAT_R16G16_FLOAT,
                },
            ];
            let trace_extents = trace_reads.map(|r| resource_extent(r.resource));
            let curr_extent = resource_extent(curr_half);
            let apply_reads = [
                reads[0],
                reads[1],
                reads[2],
                Source {
                    resource: curr_half,
                    format: DXGI_FORMAT_R16G16_FLOAT,
                },
            ];
            let apply_extents = apply_reads.map(|r| resource_extent(r.resource));
            let out_extent = resource_extent(out_tex);

            let cached_trace = self
                .trace_identity
                .lock()
                .unwrap_or_else(|e| e.into_inner())[curr_idx]
                .clone();
            let cached_apply = self
                .apply_identity
                .lock()
                .unwrap_or_else(|e| e.into_inner())[curr_idx]
                .clone();

            let mut newly_allocated: Vec<Arc<PtIdentityView>> = Vec::new();
            let alloc_srv = |res: &ID3D12Resource,
                             fmt: DXGI_FORMAT,
                             ext: [u32; 2],
                             newly: &mut Vec<Arc<PtIdentityView>>|
             -> Option<Arc<PtIdentityView>> {
                let handle = pc
                    .alloc_pt_view(ViewKind::Tex2D, |cpu| {
                        write_srv(
                            &self.device,
                            res,
                            fmt,
                            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            cpu,
                        );
                    })
                    .ok()?;
                let v = Arc::new(PtIdentityView {
                    handle,
                    gpu: D3D12_GPU_DESCRIPTOR_HANDLE {
                        ptr: pc.gpu_handle(handle.index()),
                    },
                    resource: res.clone(),
                    format: fmt,
                    extent: ext,
                    pool: pc.shared_pool_arc(),
                    retired: AtomicBool::new(false),
                });
                newly.push(Arc::clone(&v));
                Some(v)
            };
            let alloc_uav = |res: &ID3D12Resource,
                             fmt: DXGI_FORMAT,
                             ext: [u32; 2],
                             newly: &mut Vec<Arc<PtIdentityView>>|
             -> Option<Arc<PtIdentityView>> {
                let handle = pc
                    .alloc_pt_view(ViewKind::UavTex2D, |cpu| {
                        write_uav(&self.device, res, fmt, cpu);
                    })
                    .ok()?;
                let v = Arc::new(PtIdentityView {
                    handle,
                    gpu: D3D12_GPU_DESCRIPTOR_HANDLE {
                        ptr: pc.gpu_handle(handle.index()),
                    },
                    resource: res.clone(),
                    format: fmt,
                    extent: ext,
                    pool: pc.shared_pool_arc(),
                    retired: AtomicBool::new(false),
                });
                newly.push(Arc::clone(&v));
                Some(v)
            };

            let trace_handles = if let Some(ref existing) = cached_trace
                && existing.heap_epoch == epoch
                && existing
                    .reads
                    .iter()
                    .enumerate()
                    .all(|(i, v)| v.matches(trace_reads[i].resource, trace_reads[i].format, trace_extents[i]))
                && existing.output.matches(curr_half, DXGI_FORMAT_R16G16_FLOAT, curr_extent)
            {
                Arc::clone(existing)
            } else {
                let mut next_reads = Vec::with_capacity(3);
                for (i, r) in trace_reads.iter().enumerate() {
                    if let Some(ref existing) = cached_trace
                        && existing.heap_epoch == epoch
                        && existing.reads[i].matches(r.resource, r.format, trace_extents[i])
                    {
                        next_reads.push(Arc::clone(&existing.reads[i]));
                        continue;
                    }
                    let Some(v) = alloc_srv(r.resource, r.format, trace_extents[i], &mut newly_allocated) else {
                        for n in newly_allocated {
                            n.retire_now();
                        }
                        let _ = pc.pool().reclaim(&completed);
                        return None;
                    };
                    next_reads.push(v);
                }
                let out_v = if let Some(ref existing) = cached_trace
                    && existing.heap_epoch == epoch
                    && existing.output.matches(curr_half, DXGI_FORMAT_R16G16_FLOAT, curr_extent)
                {
                    Arc::clone(&existing.output)
                } else {
                    let Some(v) = alloc_uav(curr_half, DXGI_FORMAT_R16G16_FLOAT, curr_extent, &mut newly_allocated) else {
                        for n in newly_allocated {
                            n.retire_now();
                        }
                        let _ = pc.pool().reclaim(&completed);
                        return None;
                    };
                    v
                };
                Arc::new(PtIdentityHandles {
                    heap_epoch: epoch,
                    _pool: pc.shared_pool_arc(),
                    reads: next_reads.try_into().ok()?,
                    output: out_v,
                })
            };

            let apply_handles = if let Some(ref existing) = cached_apply
                && existing.heap_epoch == epoch
                && existing
                    .reads
                    .iter()
                    .enumerate()
                    .all(|(i, v)| v.matches(apply_reads[i].resource, apply_reads[i].format, apply_extents[i]))
                && existing.output.matches(out_tex, out_fmt, out_extent)
            {
                Arc::clone(existing)
            } else {
                let mut next_reads = Vec::with_capacity(4);
                for (i, r) in apply_reads.iter().enumerate() {
                    if i < 2 && trace_handles.reads[i].matches(r.resource, r.format, apply_extents[i]) {
                        next_reads.push(Arc::clone(&trace_handles.reads[i]));
                        continue;
                    }
                    if let Some(ref existing) = cached_apply
                        && existing.heap_epoch == epoch
                        && existing.reads[i].matches(r.resource, r.format, apply_extents[i])
                    {
                        next_reads.push(Arc::clone(&existing.reads[i]));
                        continue;
                    }
                    let Some(v) = alloc_srv(r.resource, r.format, apply_extents[i], &mut newly_allocated) else {
                        for n in newly_allocated {
                            n.retire_now();
                        }
                        let _ = pc.pool().reclaim(&completed);
                        return None;
                    };
                    next_reads.push(v);
                }
                let out_v = if let Some(ref existing) = cached_apply
                    && existing.heap_epoch == epoch
                    && existing.output.matches(out_tex, out_fmt, out_extent)
                {
                    Arc::clone(&existing.output)
                } else {
                    let Some(v) = alloc_uav(out_tex, out_fmt, out_extent, &mut newly_allocated) else {
                        for n in newly_allocated {
                            n.retire_now();
                        }
                        let _ = pc.pool().reclaim(&completed);
                        return None;
                    };
                    v
                };
                Arc::new(HalfApplyIdentityHandles {
                    heap_epoch: epoch,
                    _pool: pc.shared_pool_arc(),
                    reads: next_reads.try_into().ok()?,
                    output: out_v,
                })
            };

            let old_trace = {
                let mut guard = self.trace_identity.lock().unwrap_or_else(|e| e.into_inner());
                guard[curr_idx].replace(Arc::clone(&trace_handles))
            };
            let old_apply = {
                let mut guard = self.apply_identity.lock().unwrap_or_else(|e| e.into_inner());
                guard[curr_idx].replace(Arc::clone(&apply_handles))
            };
            pc.bind_pt_heap(list);
            list.hold(Box::new((Arc::clone(&trace_handles), Arc::clone(&apply_handles))));
            drop(old_trace);
            drop(old_apply);
            Some((trace_handles.gpu_handles(), apply_handles.gpu_handles()))
        })
        .flatten()
    }

    pub(super) fn bind_own_views(
        &self,
        list: &ID3D12GraphicsCommandList,
        reads: [Source<'_>; 3],
        prev_half: &ID3D12Resource,
        curr_half: &ID3D12Resource,
        out_tex: &ID3D12Resource,
        out_fmt: DXGI_FORMAT,
    ) -> Option<([D3D12_GPU_DESCRIPTOR_HANDLE; 4], [D3D12_GPU_DESCRIPTOR_HANDLE; 5])> {
        let heap = {
            let mut guard = self.fallback_heap.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = views(
                    &self.device,
                    Self::FALLBACK_VIEWS,
                    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                )
                .ok();
            }
            guard.clone()?
        };
        let device = &self.device;
        let map = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        write_srv(device, reads[0].resource, reads[0].format, map, handle_at(device, &heap, 0));
        write_srv(device, reads[1].resource, reads[1].format, map, handle_at(device, &heap, 1));
        write_srv(device, prev_half, DXGI_FORMAT_R16G16_FLOAT, map, handle_at(device, &heap, 2));
        write_uav(device, curr_half, DXGI_FORMAT_R16G16_FLOAT, handle_at(device, &heap, 3));
        write_srv(device, reads[0].resource, reads[0].format, map, handle_at(device, &heap, 4));
        write_srv(device, reads[1].resource, reads[1].format, map, handle_at(device, &heap, 5));
        write_srv(device, reads[2].resource, reads[2].format, map, handle_at(device, &heap, 6));
        write_srv(device, curr_half, DXGI_FORMAT_R16G16_FLOAT, map, handle_at(device, &heap, 7));
        write_uav(device, out_tex, out_fmt, handle_at(device, &heap, 8));
        let (start, inc) = unsafe {
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            (
                heap.GetGPUDescriptorHandleForHeapStart().ptr,
                step(device) as u64,
            )
        };
        let trace_views = std::array::from_fn(|i| D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: start + i as u64 * inc,
        });
        let apply_views = std::array::from_fn(|i| D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: start + (i + 4) as u64 * inc,
        });
        Some((trace_views, apply_views))
    }

    pub(super) fn finished_stats(&self) -> Option<(Counts, Option<[u64; 4]>)> {
        let counts = self.counted.finished_counts()?;
        let ticks = self.timestamps.as_ref().map(Timestamps::read);
        Some((counts, ticks))
    }

    pub(super) fn lend(self: &Arc<Self>, list: &HostList) {
        list.hold(Box::new(self.clone()));
        self.counted.lend(list);
    }

    #[cfg(test)]
    pub(super) fn counts(&self) -> Counts {
        self.counted
            .counts()
            .expect("a half-res slot that reads its counters back")
    }

    #[cfg(test)]
    pub(super) fn timestamp_ticks(&self) -> Option<[u64; 4]> {
        self.timestamps.as_ref().map(Timestamps::read)
    }
}

pub(super) struct HalfAoRing {
    pub(super) size: [u32; 2],
    most: usize,
    slots: Vec<Arc<HalfAoSlot>>,
}

impl HalfAoRing {
    pub(super) fn new(size: [u32; 2], most: usize) -> Self {
        Self {
            size,
            most,
            slots: Vec::new(),
        }
    }

    pub(super) fn take(&mut self, host: &Host) -> Result<Arc<HalfAoSlot>, &'static str> {
        free_or_new(
            &mut self.slots,
            self.most,
            |slot| slot.counted.free(),
            |reads_back| HalfAoSlot::new(host, self.size, reads_back),
        )
    }

    pub(super) fn fallback_memory(&self) -> [u64; 2] {
        let mut totals = [0; 2];
        for slot in &self.slots {
            let output = slot.fallback_output.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(output) = output.as_ref() {
                totals[0] += 1;
                totals[1] += allocation_bytes(&output.device, &output.texture);
            }
        }
        totals
    }

    pub(super) fn retired_stats(&self) -> impl Iterator<Item = (Counts, Option<[u64; 4]>)> + '_ {
        self.slots.iter().filter_map(|slot| slot.finished_stats())
    }

    pub(super) fn clear_identity_caches(&self) {
        for slot in &self.slots {
            slot.clear_identity_caches();
        }
    }
}

pub(super) struct HalfAoDispatch<'a> {
    pub(super) trace_pass: &'a Pass,
    pub(super) apply_pass: &'a Pass,
    pub(super) slot: &'a HalfAoSlot,
    pub(super) trace_views: [D3D12_GPU_DESCRIPTOR_HANDLE; 4],
    pub(super) apply_views: [D3D12_GPU_DESCRIPTOR_HANDLE; 5],
    pub(super) scene: Scene,
    pub(super) prev_half: &'a ID3D12Resource,
    pub(super) curr_half: &'a ID3D12Resource,
    pub(super) out_target: &'a ID3D12Resource,
    pub(super) out_needs_barrier: bool,
    pub(super) size: [u32; 2],
    pub(super) trace_size: [u32; 2],
    pub(super) words: [u32; WORDS],
}

impl HalfAoDispatch<'_> {
    pub(super) fn keep(&self, list: &HostList) {
        list.keep(&self.trace_pass.root);
        list.keep(&self.trace_pass.pso);
        list.keep(&self.apply_pass.root);
        list.keep(&self.apply_pass.pso);
        list.keep(self.prev_half);
        list.keep(self.curr_half);
        list.keep(self.out_target);
        if let Some(ref ts) = self.slot.timestamps {
            ts.keep(list);
        }
    }

    pub(super) fn encode(&self, list: &HostList) {
        self.scene.trace_after_builds(list);
        let cmd = list.list();
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let slot = self.slot;
        slot.counted.put(&self.words);
        slot.counted.clear(cmd);
        let const_gpu = slot.counted.constants();
        let ext_gpu = const_gpu + AO_EXT_BYTE_OFFSET;
        unsafe {
            cmd.ResourceBarrier(&[transition(self.curr_half, READ, uav)]);
        }
        crate::cardzones::own(list, "layer: path traced half-res AO trace");
        if let Some(ref ts) = slot.timestamps {
            ts.mark(cmd, 0);
        }
        unsafe {
            cmd.SetComputeRootSignature(&self.trace_pass.root);
            cmd.SetPipelineState(&self.trace_pass.pso);
            cmd.SetComputeRootConstantBufferView(0, const_gpu);
            cmd.SetComputeRootShaderResourceView(1, self.scene.near);
            cmd.SetComputeRootShaderResourceView(2, ext_gpu);
            cmd.SetComputeRootUnorderedAccessView(3, slot.counted.counters());
            for (i, view) in self.trace_views.into_iter().enumerate() {
                cmd.SetComputeRootDescriptorTable(4 + i as u32, view);
            }
            cmd.Dispatch(self.trace_size[0].div_ceil(8), self.trace_size[1].div_ceil(8), 1);
        }
        if let Some(ref ts) = slot.timestamps {
            ts.mark(cmd, 1);
        }
        unsafe {
            cmd.ResourceBarrier(&[transition(self.curr_half, uav, READ)]);
            if self.out_needs_barrier {
                cmd.ResourceBarrier(&[transition(self.out_target, READ, uav)]);
            }
        }
        crate::cardzones::own(list, "layer: path traced half-res AO apply");
        if let Some(ref ts) = slot.timestamps {
            ts.mark(cmd, 2);
        }
        unsafe {
            cmd.SetComputeRootSignature(&self.apply_pass.root);
            cmd.SetPipelineState(&self.apply_pass.pso);
            cmd.SetComputeRootConstantBufferView(0, const_gpu);
            cmd.SetComputeRootShaderResourceView(1, ext_gpu);
            for (i, view) in self.apply_views.into_iter().enumerate() {
                cmd.SetComputeRootDescriptorTable(2 + i as u32, view);
            }
            cmd.Dispatch(self.size[0].div_ceil(8), self.size[1].div_ceil(8), 1);
        }
        if let Some(ref ts) = slot.timestamps {
            ts.mark(cmd, 3);
            ts.resolve(cmd);
        }
        if self.out_needs_barrier {
            unsafe {
                cmd.ResourceBarrier(&[transition(self.out_target, uav, READ)]);
            }
        }
        slot.counted.copy(cmd);
    }
}

#[cfg(test)]
mod pool_tests {
    use super::*;

    const NEVER: QueueFence = QueueFence {
        queue: crate::queues::GRAPHICS,
        value: u64::MAX - 1,
    };

    #[test]
    #[ignore = "needs a D3D12 host device"]
    fn a_counter_in_flight_held_or_lost_is_never_handed_out_again() {
        let host = crate::host::host().expect("D3D12 host");
        let mut pool = CountedPool::new(3);
        let first = pool.take(host).unwrap();
        let held = pool.take(host).unwrap();
        assert!(!Arc::ptr_eq(&first, &held), "a counter still held is not free");
        for busy in [Use::Pending, Use::Sent(NEVER)] {
            first.set(busy);
            let first = Arc::as_ptr(&first);
            let other = pool.take(host).unwrap();
            assert!(Arc::as_ptr(&other) != first && !Arc::ptr_eq(&other, &held));
        }
        let lost = Arc::downgrade(&first);
        first.set(Use::Sent(NEVER));
        drop(first);
        let last = pool.take(host).unwrap();
        assert!(pool.take(host).is_err(), "three in flight fill a pool of three");
        lost.upgrade().unwrap().set(Use::Lost);
        let made = pool.take(host).unwrap();
        assert!(!std::ptr::eq(Arc::as_ptr(&made), lost.as_ptr()));
        assert!(!Arc::ptr_eq(&made, &held) && !Arc::ptr_eq(&made, &last));
        assert_eq!(pool.slots.len(), 3);
        assert!(!pool.slots.iter().any(|slot| std::ptr::eq(Arc::as_ptr(slot), lost.as_ptr())));
        pool.clear();
        assert!(pool.slots.is_empty());
    }

    #[test]
    #[ignore = "needs a D3D12 host device"]
    fn frames_that_finish_use_the_same_counter_again() {
        let host = crate::host::host().expect("D3D12 host");
        let mut pool = CountedPool::new(8);
        let mut first = None;
        for frame in 0..32 {
            let counted = pool.take(host).unwrap();
            let at = Arc::as_ptr(&counted);
            assert_eq!(*first.get_or_insert(at), at, "frame {frame}");
            let list = host.new_list().unwrap();
            counted.clear(list.list());
            counted.copy(list.list());
            list.mark_work();
            list.hold(Box::new(counted.clone()));
            counted.lend(&list);
            assert!(!counted.free(), "a recorded counter is in use");
            list.close();
            host.wait_for_t4_test(&[&list]);
            assert!(counted.free(), "a finished counter is free");
        }
        assert_eq!(pool.slots.len(), 1, "32 frames made one set of buffers");
    }
}


#[cfg(test)]
mod identity_lifecycle_tests {
    use super::*;
    use crate::pc_bindless::{HeapConfig, PcDescriptorHeap, QueueFences, ViewKind};

    #[test]
    fn identity_pool_limit_excludes_static_slices_exactly() {
        // With N = 606_782 title records and 256 * 57 static slots reserved at the top,
        // the live persistent allocator must end strictly at 784_447 exclusive.
        let mut cfg = HeapConfig::identity(606_782).expect("valid identity config");
        let static_reserved = 256u32 * larp_shader_abi::pc::PC_STATIC_VIEW_COUNT as u32;
        cfg.persistent_views = cfg.persistent_views.saturating_sub(static_reserved);
        let pool = PcDescriptorHeap::new(cfg).expect("identity pool");
        assert_eq!(pool.layout().persistent.end, 784_447);
        let mut mag = pool.magazine();
        let h = pool
            .alloc_direct_published(&mut mag, ViewKind::UavTex2D, 0, |_| {})
            .expect("alloc");
        assert!(h.index() < 784_447);
        assert!(pool.layout().persistent.contains(&h.index()));
        pool.retire_direct_slot(h, QueueFences::NONE).unwrap();
        drop(mag);
        assert_eq!(pool.reclaim(&QueueFences::NONE).slots, 1);
    }

    #[test]
    fn partial_batch_rollback_on_exhaustion_leaks_zero_slots() {
        let cfg = HeapConfig { persistent_views: 3, transient_per_frame: 1, magazine_batch: 1, ..HeapConfig::tier3() };
        let pool = PcDescriptorHeap::new(cfg).expect("pool");
        let mut mag = pool.magazine();
        // Occupy 1 slot so only 2 remain; requesting 3 must fail and roll back cleanly.
        let keep = pool
            .alloc_direct_published(&mut mag, ViewKind::UavTex2D, 0, |_| {})
            .unwrap();
        let mut batch = Vec::new();
        let mut exhausted = false;
        for _ in 0..3 {
            match pool.alloc_direct_published(&mut mag, ViewKind::Tex2D, 0, |_| {}) {
                Ok(h) => batch.push(h),
                Err(HeapError::HeapExhausted) => {
                    exhausted = true;
                    break;
                }
                Err(other) => panic!("unexpected error: {other}"),
            }
        }
        assert!(exhausted && batch.len() == 2);
        for h in batch {
            pool.retire_direct_slot(h, QueueFences::NONE).unwrap();
        }
        let reclaimed = pool.reclaim(&QueueFences::NONE);
        assert_eq!(reclaimed.slots, 2);
        // Both rolled-back slots must be immediately allocatable again.
        let a = pool.alloc_direct_published(&mut mag, ViewKind::Tex2D, 0, |_| {}).unwrap();
        let b = pool.alloc_direct_published(&mut mag, ViewKind::Tex2D, 0, |_| {}).unwrap();
        for h in [keep, a, b] {
            pool.retire_direct_slot(h, QueueFences::NONE).unwrap();
        }
        drop(mag);
        assert_eq!(pool.reclaim(&QueueFences::NONE).slots, 3);
    }
}
