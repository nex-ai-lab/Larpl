use super::camera::{FAR_BOUND, Frame, Lens, NEAR_POSITIONS, FAR_POSITIONS, BOUNCE_SUN, Shifts};
use super::gpu::{
    self, BindlessSceneBindings, Counted, Pass, PtIdentityView,
    Scene, Timestamps, host_completed_fences, resource_extent, texture,
    write_srv_plane, write_uav,
};
use super::live_shaders::{self, Selected};
use super::{Lane, LiveExposure, SceneHandle, config, frontdoor, reuse, scene, switches};
use crate::host::{Host, HostList, capture_timestamp_freq};
use crate::hostmem::Pool;
use crate::pc_bindless::{PcDescriptorHeap, ViewKind};
use crate::rrdecode::frontdoor::ProbeStep1Resources;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

pub const STEP1_FLAG_HAS_OCT_NORMALS: u32 = 1;
pub const STEP1_FLAG_HAS_HALF_RES: u32 = 2;
pub const STEP1_FLAG_HAS_TILE_REJECT: u32 = 4;
pub const STEP1_FLAG_HAS_DIFFUSE_OUT: u32 = 8;
pub const STEP1_FLAG_HAS_TRANSLUCENT_OUT: u32 = 16;
pub const STEP1_FLAG_USE_CAM_LINEAR_Z: u32 = 128;
pub const STEP1_FLAG_HAS_ALBEDO: u32 = 256;

pub const STEP1_STAT_DISPATCHES: usize = 0;
pub const STEP1_STAT_SIGNED_DEPTH_PIXELS: usize = 1;
pub const STEP1_STAT_BIT2_PIXELS: usize = 2;
pub const STEP1_STAT_BIT2_RAYS: usize = 3;
pub const STEP1_STAT_BIT2_HITS: usize = 4;
pub const STEP1_STAT_BIT2_MISSES: usize = 5;
pub const STEP1_STAT_BIT2_IC_FALLBACK: usize = 6;
pub const STEP1_STAT_TRANSLUCENT_PIXELS: usize = 7;
pub const STEP1_STAT_HALF_RES_PIXELS: usize = 8;
pub const STEP1_STAT_REJECTED_OR_SKY: usize = 9;
pub const STEP1_STAT_ROUGHNESS_BINS: usize = 10;

const ROUGHNESS_BIN_NAMES: [&str; 4] = ["below_0.20", "0.20_to_0.35", "0.35_to_0.50", "0.50_and_up"];
const ROUGHNESS_BINS: usize = ROUGHNESS_BIN_NAMES.len();
const STEP1_STATS: usize = STEP1_STAT_ROUGHNESS_BINS + ROUGHNESS_BINS;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step1Params {
    pub cam_num: f32,
    pub cam_bias: f32,
    pub clear_depth: f32,
    pub flags: u32,
    pub tile_reject_enable: u32,
    pub half_width: u32,
    pub half_height: u32,
    pub pad0: u32,
}

const _: () = assert!(std::mem::size_of::<Step1Params>() == 32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step1Error {
    NoContext,
    Surface,
    Format,
    Layout,
    Scene,
    Exposure,
    IrradianceCache,
    NoReservoirs,
    Pipeline,
    Dispatch,
}

pub struct ProbeStep1Input {
    pub viewport: u32,
    pub render_id: u64,
    pub size: [u32; 2],
    pub half_size: Option<[u32; 2]>,
    pub read_ids: [usize; 5],
    pub write_ids: [usize; 8],
    pub history_parities: [usize; 2],
    pub scene: SceneHandle,
    pub hit_scene: Option<scene::PinnedHitScene>,
    pub camera: crate::dlssfg::Camera,
    pub jitter: [f32; 2],
    pub sun: Option<[f32; 3]>,
    pub sun_radiance: Option<[f32; 3]>,
    pub exposure: LiveExposure,
    pub cam_linear: Option<[f32; 3]>,
    pub tile_reject_enable: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Step1CountersSnapshot {
    pub dispatches: u64,
    pub gpu_dispatches: u64,
    pub signed_depth_pixels: u64,
    pub bit2_rough_spec_pixels: u64,
    pub bit2_rough_spec_rays: u64,
    pub bit2_hits: u64,
    pub bit2_misses: u64,
    pub bit2_ic_fallback: u64,
    pub translucent_pixels: u64,
    pub half_res_pixels: u64,
    pub rejected_or_sky_pixels: u64,
    pub bit2_pixels_by_roughness: [u64; ROUGHNESS_BINS],
    pub history_clears: u64,
    pub history_resets: u64,
    pub gpu_samples: u64,
    pub gpu_ticks: u64,
}

static DISPATCHES: AtomicU64 = AtomicU64::new(0);
static GPU_COUNTERS: [AtomicU64; STEP1_STATS] = [const { AtomicU64::new(0) }; STEP1_STATS];
static HISTORY_RESETS: AtomicU64 = AtomicU64::new(0);
static HISTORY_CLEARS: AtomicU64 = AtomicU64::new(0);
static GPU_SAMPLES: AtomicU64 = AtomicU64::new(0);
static GPU_TICKS: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct HistoryTracker {
    epoch: Option<u64>,
    identities: [[Option<usize>; 2]; 8],
}

impl HistoryTracker {
    fn observe(&mut self, epoch: u64, [gather, spec]: [usize; 2], identities: [usize; 8]) -> bool {
        let new_epoch = self.epoch != Some(epoch);
        if new_epoch {
            self.epoch = Some(epoch);
            self.identities = [[None; 2]; 8];
        }
        // The half-res target uses the opposite gather parity, so it tracks the
        // same bank here. Spec history has its own parity and spec spatial has one target.
        let banks = [gather, gather, gather, spec, 0, gather, gather, gather];
        let mut changed = new_epoch;
        for ((known, bank), identity) in self.identities.iter_mut().zip(banks).zip(identities) {
            changed |= known[bank].replace(identity).is_some_and(|old| old != identity);
        }
        changed
    }
}

static HISTORY: Mutex<[HistoryTracker; 2]> = Mutex::new([
    const { HistoryTracker { epoch: None, identities: [[None; 2]; 8] } }; 2
]);

fn read_counters(reset: bool) -> Step1CountersSnapshot {
    let count = |counter| crate::diag_counters::count(counter, reset);
    let gpu = GPU_COUNTERS.each_ref().map(count);
    Step1CountersSnapshot {
        dispatches: count(&DISPATCHES),
        gpu_dispatches: gpu[STEP1_STAT_DISPATCHES],
        signed_depth_pixels: gpu[STEP1_STAT_SIGNED_DEPTH_PIXELS],
        bit2_rough_spec_pixels: gpu[STEP1_STAT_BIT2_PIXELS],
        bit2_rough_spec_rays: gpu[STEP1_STAT_BIT2_RAYS],
        bit2_hits: gpu[STEP1_STAT_BIT2_HITS],
        bit2_misses: gpu[STEP1_STAT_BIT2_MISSES],
        bit2_ic_fallback: gpu[STEP1_STAT_BIT2_IC_FALLBACK],
        translucent_pixels: gpu[STEP1_STAT_TRANSLUCENT_PIXELS],
        half_res_pixels: gpu[STEP1_STAT_HALF_RES_PIXELS],
        rejected_or_sky_pixels: gpu[STEP1_STAT_REJECTED_OR_SKY],
        bit2_pixels_by_roughness: std::array::from_fn(|bin| gpu[STEP1_STAT_ROUGHNESS_BINS + bin]),
        history_clears: count(&HISTORY_CLEARS),
        history_resets: count(&HISTORY_RESETS),
        gpu_samples: count(&GPU_SAMPLES),
        gpu_ticks: count(&GPU_TICKS),
    }
}

pub fn counters_snapshot() -> Step1CountersSnapshot {
    read_counters(false)
}

impl Step1CountersSnapshot {
    fn average_gpu_ms(&self) -> f64 {
        let freq = capture_timestamp_freq(crate::queues::GRAPHICS);
        if freq == 0 || self.gpu_samples == 0 {
            return 0.0;
        }
        self.gpu_ticks as f64 * 1_000.0 / freq as f64 / self.gpu_samples as f64
    }

    fn roughness_percent(&self) -> [f64; ROUGHNESS_BINS] {
        self.bit2_pixels_by_roughness.map(|pixels| super::percent(pixels, self.bit2_rough_spec_pixels))
    }

    fn json(&self) -> serde_json::Value {
        let by_bin = |values: [serde_json::Value; ROUGHNESS_BINS]| {
            serde_json::Map::from_iter(ROUGHNESS_BIN_NAMES.map(String::from).into_iter().zip(values))
        };
        serde_json::json!({
            "dispatches": self.dispatches,
            "gpu_dispatches": self.gpu_dispatches,
            "gpu_samples": self.gpu_samples,
            "gpu_ms": self.average_gpu_ms(),
            "signed_depth_pixels": self.signed_depth_pixels,
            "rejected_or_sky_pixels": self.rejected_or_sky_pixels,
            "translucent_pixels": self.translucent_pixels,
            "half_res_pixels": self.half_res_pixels,
            "rough_spec_pixels": self.bit2_rough_spec_pixels,
            "rough_spec_percent": super::percent(self.bit2_rough_spec_pixels, self.signed_depth_pixels),
            "rough_spec_rays": self.bit2_rough_spec_rays,
            "rough_spec_hits": self.bit2_hits,
            "rough_spec_misses": self.bit2_misses,
            "rough_spec_ic_fallback": self.bit2_ic_fallback,
            "rough_spec_pixels_by_roughness": by_bin(self.bit2_pixels_by_roughness.map(Into::into)),
            "rough_spec_percent_by_roughness": by_bin(self.roughness_percent().map(Into::into)),
            "history_clears": self.history_clears,
            "history_resets": self.history_resets,
        })
    }
}

pub(super) fn retire_samples() {
    STEP1_POOL.lock().unwrap_or_else(|e| e.into_inner()).retire_all();
}

pub(crate) fn counter_snapshot(reset: bool) -> serde_json::Value {
    retire_samples();
    read_counters(reset).json()
}

fn combined_epoch() -> u64 {
    frontdoor::current_epoch()
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ switches::retire_probe_resolve_epoch()
}

pub(crate) fn observe_active_targets(viewport: u32, parities: [usize; 2], identities: [usize; 8]) -> bool {
    let mut trackers = HISTORY.lock().unwrap_or_else(|e| e.into_inner());
    let changed = trackers[viewport as usize].observe(combined_epoch(), parities, identities);
    if changed {
        HISTORY_RESETS.fetch_add(1, Relaxed);
    }
    changed
}

pub fn on_reset() {
    *HISTORY.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
    let pool = STEP1_POOL.lock().unwrap_or_else(|e| e.into_inner());
    for slot in &pool.slots {
        *slot.identity.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

fn step1_pass_for(device: &ID3D12Device) -> Option<&'static Pass> {
    static PASS: OnceLock<Pass> = OnceLock::new();
    if PASS.get().is_none() {
        gpu::supported(device).ok()?;
        let _ = PASS.set(gpu::make_single_pass(device, gpu::PROBE_STEP1_SHADER).ok()?);
    }
    PASS.get()
}

pub(super) fn selected_pass(device: &ID3D12Device) -> Option<Selected<'static, Pass>> {
    live_shaders::active()
        .and_then(|live| live.pt("pt_probe_step1"))
        .or_else(|| step1_pass_for(device).map(Selected::Builtin))
}

struct Step1Dummies {
    tile_reject: ID3D12Resource,
    albedo: ID3D12Resource,
    oct_normals: ID3D12Resource,
    half_res: ID3D12Resource,
}

unsafe impl Send for Step1Dummies {}
unsafe impl Sync for Step1Dummies {}

fn step1_dummies(device: &ID3D12Device) -> Option<&'static Step1Dummies> {
    static DUMMIES: OnceLock<Step1Dummies> = OnceLock::new();
    if DUMMIES.get().is_none() {
        let tile_reject = texture(device, [1, 1], DXGI_FORMAT_R8_UINT).ok()?;
        let albedo = texture(device, [1, 1], DXGI_FORMAT_R8G8B8A8_UNORM).ok()?;
        let oct_normals = texture(device, [1, 1], DXGI_FORMAT_R8G8_UNORM).ok()?;
        let half_res = texture(device, [1, 1], DXGI_FORMAT_R16_UINT).ok()?;
        let _ = DUMMIES.set(Step1Dummies {
            tile_reject,
            albedo,
            oct_normals,
            half_res,
        });
    }
    DUMMIES.get()
}

const STEP1_VIEWS: usize = 13;

struct Step1IdentityHandles {
    heap_epoch: u32,
    step1_epoch: u64,
    _pool: Arc<PcDescriptorHeap>,
    views: [Arc<PtIdentityView>; STEP1_VIEWS],
    identities: [usize; STEP1_VIEWS],
}

impl Step1IdentityHandles {
    fn gpu_handles(&self) -> [D3D12_GPU_DESCRIPTOR_HANDLE; STEP1_VIEWS] {
        std::array::from_fn(|i| self.views[i].gpu)
    }
}

struct Step1Slot {
    device: ID3D12Device,
    counted: Arc<Counted>,
    params_upload: ID3D12Resource,
    params_ptr: *mut u8,
    timestamps: Option<Timestamps<2>>,
    identity: Mutex<Option<Arc<Step1IdentityHandles>>>,
    retired_tick: AtomicBool,
}

unsafe impl Send for Step1Slot {}
unsafe impl Sync for Step1Slot {}

impl Step1Slot {
    const PARAMS_BYTES: u64 = 256;

    fn new(host: &Host) -> Option<Arc<Self>> {
        let counted = Arc::new(Counted::new(host, true).ok()?);
        let (params_upload, params_ptr) = host.upload_buffer(Pool::Upload, Self::PARAMS_BYTES)?;
        unsafe { params_ptr.write_bytes(0, Self::PARAMS_BYTES as usize) };
        let timestamps = Timestamps::new(host);
        Some(Arc::new(Self {
            device: host.device.clone(),
            counted,
            params_upload,
            params_ptr,
            timestamps,
            identity: Mutex::new(None),
            retired_tick: AtomicBool::new(false),
        }))
    }

    fn write_params(&self, params: &Step1Params) {
        unsafe {
            std::ptr::copy_nonoverlapping(
                (params as *const Step1Params).cast::<u8>(),
                self.params_ptr,
                std::mem::size_of::<Step1Params>(),
            );
        }
    }

    fn params_gpu(&self) -> u64 {
        unsafe { self.params_upload.GetGPUVirtualAddress() }
    }

    fn retire_finished(&self) {
        if let Some(counts) = self.counted.finished_counts() {
            if !self.retired_tick.swap(true, Relaxed) {
                for i in 0..GPU_COUNTERS.len() {
                    GPU_COUNTERS[i].fetch_add(u64::from(counts[i]), Relaxed);
                }
                if let Some(ref ts) = self.timestamps {
                    let [start, end] = ts.read();
                    if start != 0
                        && let Some(delta) = end.checked_sub(start)
                    {
                        GPU_SAMPLES.fetch_add(1, Relaxed);
                        GPU_TICKS.fetch_add(delta, Relaxed);
                    }
                }
            }
        }
    }

    fn try_bind_identity(
        &self,
        host: &Host,
        list: &HostList,
        entries: &[(&ID3D12Resource, DXGI_FORMAT, u32, bool, usize); STEP1_VIEWS],
        step1_epoch: u64,
    ) -> Option<[D3D12_GPU_DESCRIPTOR_HANDLE; STEP1_VIEWS]> {
        crate::descriptor::with_identity_heap(|pc| {
            let completed = host_completed_fences(host);
            let _ = pc.pool().reclaim(&completed);
            let heap_epoch = pc.raw_identity();
            let extents: [[u32; 2]; STEP1_VIEWS] =
                std::array::from_fn(|i| resource_extent(entries[i].0));
            let identities: [usize; STEP1_VIEWS] = std::array::from_fn(|i| entries[i].4);
            let cached = self.identity.lock().unwrap_or_else(|e| e.into_inner()).clone();

            let mut newly: Vec<Arc<PtIdentityView>> = Vec::new();
            let mut next_views: Vec<Arc<PtIdentityView>> = Vec::with_capacity(STEP1_VIEWS);
            for i in 0..STEP1_VIEWS {
                let (res, fmt, plane, is_uav, ident) = entries[i];
                if let Some(ref prev) = cached
                    && prev.heap_epoch == heap_epoch
                    && prev.step1_epoch == step1_epoch
                    && prev.identities[i] == ident
                    && prev.views[i].matches(res, fmt, extents[i])
                {
                    next_views.push(Arc::clone(&prev.views[i]));
                    continue;
                }
                let kind = if is_uav {
                    ViewKind::UavTex2D
                } else {
                    ViewKind::Tex2D
                };
                let alloc = pc.alloc_pt_view(kind, |cpu| {
                    if is_uav {
                        write_uav(&self.device, res, fmt, cpu);
                    } else {
                        write_srv_plane(
                            &self.device,
                            res,
                            fmt,
                            plane,
                            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            cpu,
                        );
                    }
                });
                let Ok(handle) = alloc else {
                    for v in newly {
                        v.retire_now();
                    }
                    let _ = pc.pool().reclaim(&completed);
                    return None;
                };
                let view = Arc::new(PtIdentityView::new(
                    handle,
                    D3D12_GPU_DESCRIPTOR_HANDLE {
                        ptr: pc.gpu_handle(handle.index()),
                    },
                    res.clone(),
                    fmt,
                    extents[i],
                    pc.shared_pool_arc(),
                ));
                newly.push(Arc::clone(&view));
                next_views.push(view);
            }
            let handles = Arc::new(Step1IdentityHandles {
                heap_epoch,
                step1_epoch,
                _pool: pc.shared_pool_arc(),
                views: next_views.try_into().ok()?,
                identities,
            });
            let old = self
                .identity
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .replace(Arc::clone(&handles));
            pc.bind_pt_heap(list);
            list.hold(Box::new(Arc::clone(&handles)));
            drop(old);
            Some(handles.gpu_handles())
        })
        .flatten()
    }


}

struct Step1Pool {
    slots: Vec<Arc<Step1Slot>>,
}

static STEP1_POOL: Mutex<Step1Pool> = Mutex::new(Step1Pool { slots: Vec::new() });

impl Step1Pool {
    const MAX_SLOTS: usize = 12;

    fn retire_all(&self) {
        for slot in &self.slots {
            slot.retire_finished();
        }
    }

    fn take(&mut self, host: &Host) -> Option<Arc<Step1Slot>> {
        self.retire_all();
        if let Some(slot) = self
            .slots
            .iter()
            .find(|s| Arc::strong_count(s) == 1 && s.counted.free())
        {
            slot.retired_tick.store(false, Relaxed);
            return Some(Arc::clone(slot));
        }
        if self.slots.len() >= Self::MAX_SLOTS {
            return None;
        }
        let slot = Step1Slot::new(host)?;
        self.slots.push(Arc::clone(&slot));
        Some(slot)
    }
}

struct PreparedStep1 {
    pass: Selected<'static, Pass>,
    slot: Arc<Step1Slot>,
    views: [D3D12_GPU_DESCRIPTOR_HANDLE; STEP1_VIEWS],
    reuse: reuse::ProbeInputs,
    params: Step1Params,
    keep_resources: Vec<ID3D12Resource>,
    key: reuse::SplitKey,
    history_parities: [usize; 2],
    history_identities: [usize; 8],
}

pub(super) fn bind_reuse_inputs(
    cmd: &ID3D12GraphicsCommandList,
    reservoirs: &reuse::ProbeReservoirs,
    slot_meta: u64,
    exposure: u64,
    params: u64,
) {
    unsafe {
        cmd.SetComputeRootConstantBufferView(20, reservoirs.meta_cbv);
        cmd.SetComputeRootShaderResourceView(22, slot_meta);
        cmd.SetComputeRootShaderResourceView(24, exposure);
        cmd.SetComputeRootConstantBufferView(26, params);
        cmd.SetComputeRootUnorderedAccessView(27, reservoirs.gi_final);
        cmd.SetComputeRootUnorderedAccessView(28, reservoirs.filtered);
    }
}

fn encode_prepared(list: &HostList, p: PreparedStep1) -> Result<(), Step1Error> {
    let host = crate::host::host().ok_or(Step1Error::Pipeline)?;
    crate::cardzones::own(list, "layer: path traced screen probe step1");
    let reservoirs = reuse::start_probe_split(host, list, p.key, &p.reuse, [p.views[0], p.views[1]])
        .ok_or(Step1Error::NoReservoirs)?;
    let cmd = list.list();
    p.slot.counted.put(&p.reuse.words);
    p.slot.counted.clear(cmd);
    p.slot.write_params(&p.params);
    if let Some(ref ts) = p.slot.timestamps {
        ts.mark(cmd, 0);
    }
    unsafe {
        cmd.SetComputeRootSignature(&p.pass.root);
        cmd.SetPipelineState(&p.pass.pso);
        cmd.SetComputeRootConstantBufferView(0, p.slot.counted.constants());
        cmd.SetComputeRootUnorderedAccessView(3, p.slot.counted.counters());
        for (idx, view) in p.views.into_iter().enumerate() {
            cmd.SetComputeRootDescriptorTable(4 + idx as u32, view);
        }
        bind_reuse_inputs(cmd, &reservoirs, p.reuse.bindings.slot_meta,
            p.reuse.bindings.exposure, p.slot.params_gpu());
        cmd.Dispatch(p.key.size[0].div_ceil(8), p.key.size[1].div_ceil(8), 1);
    }
    if let Some(ref ts) = p.slot.timestamps {
        ts.mark(cmd, 1);
        ts.resolve(cmd);
    }
    p.slot.counted.copy(cmd);
    list.keep(&p.pass.root);
    list.keep(&p.pass.pso);
    list.keep(&p.slot.params_upload);
    if let Some(ref ts) = p.slot.timestamps {
        ts.keep(list);
    }
    for res in &p.keep_resources {
        list.keep(res);
    }
    p.slot.counted.lend(list);
    list.hold(Box::new(p.slot));
    observe_active_targets(p.key.viewport, p.history_parities, p.history_identities);
    DISPATCHES.fetch_add(1, Relaxed);
    Ok(())
}

pub unsafe fn dispatch_title(command: usize, input: ProbeStep1Input) -> Result<(), Step1Error> {
    let size = input.size;
    if size.contains(&0) || input.viewport >= 2 || input.history_parities.iter().any(|&p| p >= 2) {
        return Err(Step1Error::Surface);
    }
    let c = &input.camera;
    let view = crate::dlssfg::View::of_parts(c, [c.near, c.far], c.fov_degrees.to_radians(), true)
        .ok_or(Step1Error::Scene)?;
    let matrices = crate::upscaler::control::matrices_of(&view);
    let lens = Lens::of_matrices(&matrices, size, input.jitter, true).ok_or(Step1Error::Scene)?;
    let [cam_num, cam_bias, clear_depth] = input.cam_linear.unwrap_or([
        -lens.depth[0],
        -1.0 - lens.depth[2],
        c.far.clamp(1.0, 65504.0),
    ]);
    let owner = frontdoor::indirect_owner().unwrap_or(config::Owner::GiOnly);
    let index = frontdoor::frame_index(owner, input.render_id);
    let params_cfg = config::current(index, owner);
    if owner != config::Owner::GiOnly && (!params_cfg.bounces() || scene::hit_probe_enabled()) {
        return Err(Step1Error::NoReservoirs);
    }
    let to_sun = input
        .sun
        .filter(|v| {
            v.iter().all(|x| x.is_finite())
                && (0.98..1.02).contains(&v.iter().map(|x| x * x).sum::<f32>())
        })
        .unwrap_or([0.0; 3]);
    let sun_color = input
        .sun_radiance
        .filter(|v| v.iter().all(|x| x.is_finite() && *x >= 0.0))
        .unwrap_or([0.0; 3]);

    let scene_ref = &input.scene.0;
    let exposure = input.exposure;
    let half_size = input.half_size;
    let tile_reject_enable = input.tile_reject_enable;
    let render_id = input.render_id;

    crate::rrdecode::frontdoor::probe_step1_pass(
        command as crate::object::This,
        size,
        half_size,
        input.read_ids,
        input.write_ids,
        |list, res: &ProbeStep1Resources<'_>| {
            gpu::on_the_direct_queue(list).map_err(|_| Step1Error::NoContext)?;
            let host = crate::host::host().ok_or(Step1Error::Pipeline)?;
            let pass = selected_pass(&host.device).ok_or(Step1Error::Pipeline)?;
            let dummies = step1_dummies(&host.device).ok_or(Step1Error::Pipeline)?;
            let zeros_va = crate::shadow::zeros().ok_or(Step1Error::Pipeline)?;
            let upscaled =
                crate::rt::pt_upscale_scene_full(list, scene_ref).ok_or(Step1Error::Scene)?;
            if upscaled.near_positions.is_none() {
                return Err(Step1Error::Scene);
            }
            let hit_scene = scene::select_hit_scene(input.hit_scene)
                .filter(scene::PinnedHitScene::is_valid_for_probe)
                .ok_or(Step1Error::Scene)?;
            let resolved = super::resolve_bindless_scene(list, &upscaled, &hit_scene, Some(exposure))
                .ok_or(Step1Error::Exposure)?;
            let exposure_gpu = resolved.exposure_gpu.ok_or(Step1Error::Exposure)?;
            let bound_ic = scene::bind_live_ic(list, resolved.slot_meta_count)
                .ok_or(Step1Error::IrradianceCache)?;

            let mut frame_bound = FAR_BOUND | NEAR_POSITIONS;
            let mut scene_flags = scene::PT_SCENE_FLAG_EXPOSURE_BOUND
                | scene::PT_SCENE_FLAG_POSITIONS_NEAR
                | scene::PT_SCENE_FLAG_FULL_ESTIMATOR
                | scene::PT_SCENE_FLAG_IC_BOUND;
            if upscaled.far_positions.is_some() {
                frame_bound |= FAR_POSITIONS;
                scene_flags |= scene::PT_SCENE_FLAG_POSITIONS_FAR;
            }
            if params_cfg.bounce_sun && sun_color.iter().any(|&v| v > 0.0) {
                frame_bound |= BOUNCE_SUN;
            }
            let step1_epoch = combined_epoch();

            let mut step1_flags = STEP1_FLAG_USE_CAM_LINEAR_Z
                | STEP1_FLAG_HAS_DIFFUSE_OUT
                | STEP1_FLAG_HAS_TRANSLUCENT_OUT;
            if res.oct_normals.is_some() {
                step1_flags |= STEP1_FLAG_HAS_OCT_NORMALS;
            }
            if res.half_res.is_some() {
                step1_flags |= STEP1_FLAG_HAS_HALF_RES;
            }
            if res.tile_reject.is_some() {
                step1_flags |= STEP1_FLAG_HAS_TILE_REJECT;
            }
            if res.albedo.is_some() {
                step1_flags |= STEP1_FLAG_HAS_ALBEDO;
            }
            let hs = half_size.unwrap_or([0, 0]);
            let step1_params = Step1Params {
                cam_num,
                cam_bias,
                clear_depth,
                flags: step1_flags,
                tile_reject_enable: u32::from(tile_reject_enable && res.tile_reject.is_some()),
                half_width: hs[0],
                half_height: hs[1],
                pad0: 0,
            };

            let slot = STEP1_POOL
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take(host)
                .ok_or(Step1Error::Dispatch)?;

            let entries: [(&ID3D12Resource, DXGI_FORMAT, u32, bool, usize); STEP1_VIEWS] = [
                (res.depth, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, 0, false, 1),
                (res.normal, DXGI_FORMAT_R8G8B8A8_UNORM, 0, false, 2),
                (res.stencil, res.stencil_format, 1, false, 3),
                (
                    res.tile_reject.unwrap_or(&dummies.tile_reject),
                    DXGI_FORMAT_R8_UINT,
                    0,
                    false,
                    4,
                ),
                (
                    res.albedo.unwrap_or(&dummies.albedo),
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    0,
                    false,
                    5,
                ),
                (res.signed_depth, DXGI_FORMAT_R16_FLOAT, 0, true, res.write_identities[0]),
                (res.meta, DXGI_FORMAT_R8_UINT, 0, true, res.write_identities[1]),
                (
                    res.oct_normals.unwrap_or(&dummies.oct_normals),
                    DXGI_FORMAT_R8G8_UNORM,
                    0,
                    true,
                    res.write_identities[2],
                ),
                (res.spec_hist, DXGI_FORMAT_R32_UINT, 0, true, res.write_identities[3]),
                (res.spec_spatial, DXGI_FORMAT_R11G11B10_FLOAT, 0, true, res.write_identities[4]),
                (res.translucent, DXGI_FORMAT_R32_UINT, 0, true, res.write_identities[5]),
                (res.diffuse, DXGI_FORMAT_R32_UINT, 0, true, res.write_identities[6]),
                (
                    res.half_res.unwrap_or(&dummies.half_res),
                    DXGI_FORMAT_R16_UINT,
                    0,
                    true,
                    res.write_identities[7],
                ),
            ];
            let bound_views = slot
                .try_bind_identity(host, list, &entries, step1_epoch)
                .ok_or(Step1Error::Dispatch)?;

            let frame = Frame {
                lane: Lane::Indirect,
                lens,
                size,
                to_sun,
                sun_color,
                bound: frame_bound,
                index: index as u32,
                seconds: super::seconds(),
                params: &params_cfg,
                shifts: Shifts::default(),
                near_radius: scene_ref.near_radius,
                eye: Some([c.matrix[3][0], c.matrix[3][1], c.matrix[3][2]]),
                standalone: None,
            };
            let meta = scene::PtSceneMetaCbv {
                hit_record_count: u32::from(hit_scene.hit_record_count),
                slot_meta_count: resolved.slot_meta_count,
                material_buf_slot: resolved.material_buf_slot,
                near_radius: upscaled.near_radius,
                far_overlap_scale: 0.92195445,
                probe_mode: 0,
                diag_enabled: 0,
                exposure_word_offset: 0,
                scene_flags,
                ic_consts_slot: bound_ic.consts_slot,
                ic_table_slot: bound_ic.table_slot,
                ic_sh_slot: bound_ic.sh_slot,
                ic_depth_slot: bound_ic.depth_slot,
                supported_bins: scene::supported_bins_all(),
                ..scene::PtSceneMetaCbv::default()
            };
            let bindings = BindlessSceneBindings {
                pool: upscaled.pool,
                near_positions: upscaled.near_positions,
                far_positions: upscaled.far_positions,
                meta_cbv: zeros_va,
                hit_records: resolved.hit_records_gpu,
                slot_meta: resolved.slot_meta_gpu,
                pc_lights: zeros_va,
                exposure: exposure_gpu,
                diag_uav: zeros_va,
            };
            let keep_resources = entries.iter().map(|e| e.0.clone()).collect();
            let mut words = frame.words();
            if let Some(spp) = switches::gi_spp_env_override() {
                words[24] = spp;
            }
            Ok(PreparedStep1 {
                pass,
                slot,
                views: bound_views,
                reuse: reuse::ProbeInputs {
                    scene: Scene { near: upscaled.near, far: Some(upscaled.far) },
                    bindings,
                    meta,
                    size,
                    words,
                    camera: frame.eye.map(|eye| reuse::Camera { eye, lens }),
                    sun: [to_sun, sun_color],
                },
                params: step1_params,
                keep_resources,
                key: reuse::SplitKey { viewport: input.viewport, render_id, size },
                history_parities: input.history_parities,
                history_identities: res.write_identities,
            })
        },
        encode_prepared,
    )
}

pub fn cancel_reuse(viewport: Option<u32>) {
    reuse::cancel_probe_split(viewport);
}

pub unsafe fn clear_stock_histories(
    command: usize,
    size: [u32; 2],
    half_size: Option<[u32; 2]>,
    clear_depth: f32,
    ids: [usize; 6],
) -> bool {
    *HISTORY.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
    let cleared = crate::rrdecode::frontdoor::clear_probe_step1_histories(
        command as crate::object::This,
        size,
        half_size,
        clear_depth,
        ids,
    );
    if cleared {
        HISTORY_CLEARS.fetch_add(1, Relaxed);
    }
    cleared
}

pub fn report_exit() {
    retire_samples();
    let snap = counters_snapshot();
    if snap.dispatches == 0 && snap.history_clears == 0 {
        return;
    }
    tracing::info!(
        step1_dispatches = snap.dispatches,
        gpu_dispatches = snap.gpu_dispatches,
        signed_depth_pixels = snap.signed_depth_pixels,
        bit2_rough_spec_pixels = snap.bit2_rough_spec_pixels,
        bit2_rough_spec_rays = snap.bit2_rough_spec_rays,
        bit2_hits = snap.bit2_hits,
        bit2_misses = snap.bit2_misses,
        bit2_ic_fallback = snap.bit2_ic_fallback,
        translucent_pixels = snap.translucent_pixels,
        half_res_pixels = snap.half_res_pixels,
        rejected_or_sky_pixels = snap.rejected_or_sky_pixels,
        roughness_bins = ?ROUGHNESS_BIN_NAMES,
        bit2_pixels_by_roughness = ?snap.bit2_pixels_by_roughness,
        bit2_percent_by_roughness = ?snap.roughness_percent(),
        history_clears = snap.history_clears,
        history_resets = snap.history_resets,
        gpu_samples = snap.gpu_samples,
        gpu_ms = snap.average_gpu_ms(),
        "PT screen probe Step 1 summary"
    );
}


#[cfg(test)]
mod tests {
    use super::HistoryTracker;

    #[test]
    fn alternating_history_targets_are_stable_across_independent_parities() {
        let mut history = HistoryTracker::default();
        let [a, b, c, d] = [
            [1, 2, 3, 4, 5, 6, 7, 8],
            [11, 12, 13, 4, 5, 16, 17, 18],
            [1, 2, 3, 14, 5, 6, 7, 8],
            [11, 12, 13, 14, 5, 16, 17, 18],
        ];
        assert!(history.observe(7, [0, 0], a));
        for _ in 0..4 {
            assert!(!history.observe(7, [1, 0], b));
            assert!(!history.observe(7, [0, 1], c));
            assert!(!history.observe(7, [1, 1], d));
            assert!(!history.observe(7, [0, 0], a));
        }
        let recreated = [21, 12, 13, 14, 5, 16, 17, 18];
        assert!(history.observe(7, [1, 1], recreated));
        assert!(!history.observe(7, [1, 1], recreated));
        assert!(history.observe(8, [1, 1], recreated));
        let without_normals = [21, 12, 0, 14, 5, 16, 17, 18];
        assert!(history.observe(8, [1, 1], without_normals));
        assert!(!history.observe(8, [1, 1], without_normals));
        assert!(history.observe(8, [1, 1], recreated));
    }
}
