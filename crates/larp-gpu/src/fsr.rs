//! PC FidelityFX upscalers and the adapters for hosted FidelityFX calls.
//! Native callers supply D3D12 resources and camera parameters directly.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use anyhow::{Context as _, Result, bail, ensure};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_UNKNOWN};
use windows::core::Interface;

use crate::ffx::{self, Header};
pub use crate::upscaler::Exposure;

/// `ffxCreateContextDescUpscale`.
#[repr(C)]
#[derive(Clone, Copy)]
struct CreateUpscale {
    header: Header,
    flags: u32,
    max_render: [u32; 2],
    max_upscale: [u32; 2],
    message: Option<Message>,
}

/// `ffxCreateContextDescUpscaleVersion`: the version of the headers the
/// descriptions' layout is from.
#[repr(C)]
struct UpscaleVersion {
    header: Header,
    version: u32,
}

/// `ffxApiMessage`.
type Message = unsafe extern "C" fn(kind: u32, text: *const u16);

/// `ffxDispatchDescUpscale` (its booleans as bytes, as the title writes
/// them).
#[repr(C)]
#[derive(Clone, Copy)]
struct DispatchUpscale {
    header: Header,
    command_list: *mut c_void,
    /// Colour, depth, motion vectors, exposure, reactive, transparency and
    /// composition, output.
    resources: [ffx::Resource; 7],
    jitter: [f32; 2],
    vectors_scale: [f32; 2],
    render: [u32; 2],
    upscale: [u32; 2],
    sharpen: u8,
    sharpness: f32,
    frame_ms: f32,
    pre_exposure: f32,
    reset: u8,
    planes: [f32; 2],
    fov: f32,
    meters: f32,
    flags: u32,
}

const _: () = {
    assert!(std::mem::size_of::<ffx::Resource>() == 0x30);
    assert!(std::mem::size_of::<CreateUpscale>() == 0x30);
    assert!(std::mem::offset_of!(DispatchUpscale, jitter) == 0x168);
    assert!(std::mem::offset_of!(DispatchUpscale, sharpness) == 0x18C);
    assert!(std::mem::offset_of!(DispatchUpscale, reset) == 0x198);
    assert!(std::mem::size_of::<DispatchUpscale>() == 0x1B0);
};

const OUTPUT: usize = 6;
/// The inputs the dispatch cannot do without: colour, depth, motion
/// vectors.

/// `FFX_UPSCALE_ENABLE_*` create flags the frame generation is told.
const HDR: u32 = 1 << 0;
const DISPLAY_RESOLUTION_MV: u32 = 1 << 1;
const MV_JITTERED: u32 = 1 << 2;
const DEPTH_INVERTED: u32 = 1 << 3;

/// FSR's optional automatic exposure adjustment.
const AUTO_EXPOSURE: u32 = 1 << 5;

static WITHOUT_AUTO_EXPOSURE: OnceLock<bool> = OnceLock::new();
static PRE_EXPOSURE: OnceLock<Option<f32>> = OnceLock::new();

fn parse_without_auto_exposure(value: Option<&str>) -> bool {
    value.is_some_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

pub(crate) fn without_auto_exposure() -> bool {
    *WITHOUT_AUTO_EXPOSURE.get_or_init(|| {
        parse_without_auto_exposure(std::env::var("LARP_FSR_AUTO_EXPOSURE").ok().as_deref())
    })
}

fn parse_pre_exposure(value: Option<&str>) -> Option<f32> {
    value?
        .trim()
        .parse::<f32>()
        .ok()
        .filter(|value| value.is_finite() && *value > 0.0)
}

pub(crate) fn pre_exposure_override() -> Option<f32> {
    *PRE_EXPOSURE
        .get_or_init(|| parse_pre_exposure(std::env::var("LARP_FSR_PRE_EXPOSURE").ok().as_deref()))
}

/// Each runtime's answer ([`ffx::Library`]), at the first ask.
static PREPARED: [OnceLock<Result<String, String>>; 2] = [const { OnceLock::new() }; 2];

/// Makes a runtime ready ([`crate::ffx::prepare`]) and checks that it
/// offers an upscaler on the host device. Ok: the line to print; Err: why
/// it is not used.
pub fn prepare(library: ffx::Library) -> Result<String, String> {
    PREPARED[library as usize]
        .get_or_init(|| {
            let line = ffx::prepare(library)?;
            if ffx::versions(library, ffx::CREATE_UPSCALE).is_empty() {
                return Err(format!("the FidelityFX runtime offers no upscaler on this device ({line})"));
            }
            Ok(line)
        })
        .clone()
}

/// The runtime can answer: [`prepare`] found it and an upscaler.
pub fn ready(library: ffx::Library) -> bool {
    PREPARED[library as usize].get().is_some_and(Result::is_ok)
}

/// The version the last context made runs, as the runtime names it.
static RUNNING: [Mutex<Option<String>>; 2] = [const { Mutex::new(None) }; 2];

/// The version that answers: the one the last context made runs, else the
/// newest the runtime offers (the one it picks).
pub fn version(library: ffx::Library) -> Option<String> {
    let running = RUNNING[library as usize].lock().unwrap_or_else(|e| e.into_inner()).clone();
    running.or_else(|| {
        if ready(library) { ffx::versions(library, ffx::CREATE_UPSCALE).into_iter().next().map(|v| v.1) } else { None }
    })
}

/// The runtime's context. Destroyed when the last share goes: the title's
/// context's, and each host list's that recorded a dispatch of it
/// ([`crate::host::HostList::hold`]), let go once it has run: the runtime
/// releases its resources at once.
struct Runtime {
    /// The runtime that made it.
    library: ffx::Library,
    /// One caller at a time (`crate::ffx::Api`).
    context: Mutex<Upscaler>,
    drain: Option<NativePcQueueDrain>,
}

// Only a successful dispatch can consume a pending reset. Keep it per
// context and order it with dispatch under the existing runtime lock.
struct Upscaler {
    handle: ffx::Context,
    gap: bool,
}

impl Upscaler {
    fn record(&mut self, requested: bool, dispatch: impl FnOnce(&mut ffx::Context, bool) -> u32) -> (u32, bool) {
        let reset = requested || self.gap;
        let result = dispatch(&mut self.handle, reset);
        self.gap = result != ffx::OK;
        (result, reset)
    }
}

impl Runtime {
    fn missed(&self) {
        self.context.lock().unwrap_or_else(|e| e.into_inner()).gap = true;
    }
}

// SAFETY: the runtime's handle, used under its lock.
unsafe impl Send for Runtime {}
// SAFETY: as above.
unsafe impl Sync for Runtime {}

impl Drop for Runtime {
    fn drop(&mut self) {
        let Some(api) = ffx::api(self.library) else { return };
        let context = self.context.get_mut().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a context the runtime made, used by nothing still to run.
        destroy_after_drain(self.drain.as_ref(), || {
            let result = unsafe { (api.destroy)(&mut context.handle, std::ptr::null()) };
            if result != ffx::OK {
                tracing::warn!(result, upscaler = self.library.name(), "upscaler: a FidelityFX context could not be destroyed");
            }
            DESTROYED.fetch_add(1, Relaxed);
        });
    }
}

/// Since the start: contexts made and destroyed, and refused.
static CREATED: AtomicU64 = AtomicU64::new(0);
static DESTROYED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);

/// The runtime's messages, the first 50.
unsafe extern "C" fn message(kind: u32, text: *const u16) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if text.is_null() || SAID.fetch_add(1, Relaxed) >= 50 {
        return;
    }
    let mut len = 0;
    // SAFETY: the runtime passes a terminated string, valid for the call.
    while unsafe { text.add(len).read() } != 0 {
        len += 1;
    }
    // SAFETY: `len` characters, read above.
    let text = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(text, len) });
    let kind = if kind == 0 { "error" } else { "warning" };
    tracing::warn!(kind, "upscaler: the FidelityFX runtime says: {}", text.trim_end());
}

/// Quality modes use the same render scales when changing backends.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum NativePcUpscaleQuality {
    NativeAa = 0,
    Quality = 1,
    Balanced = 2,
    Performance = 3,
    UltraPerformance = 4,
}

impl NativePcUpscaleQuality {
    pub(crate) fn render_extent(self, display: [u32; 2]) -> [u32; 2] {
        let (numerator, denominator) = match self {
            Self::NativeAa => (1, 1),
            Self::Quality => (2, 3),
            Self::Balanced => (10, 17),
            Self::Performance => (1, 2),
            Self::UltraPerformance => (1, 3),
        };
        display.map(|axis| ((u64::from(axis) * numerator / denominator) as u32).max(u32::from(axis != 0)))
    }
}

/// A texture and its incoming D3D12 state. The SDK sees the selected view format.
#[derive(Clone, Copy)]
pub struct NativePcTexture<'a> {
    pub resource: &'a ID3D12Resource,
    /// The matching resource description, borrowed from the caller's texture record.
    pub desc: &'a D3D12_RESOURCE_DESC,
    /// Flush enhanced barriers on title textures with `list::uses` and
    /// `barriers::flush` before evaluation. Pass NON_PIXEL_SHADER_RESOURCE
    /// for inputs and UNORDERED_ACCESS for output so no legacy barrier is
    /// recorded. Only layer-owned legacy-state textures may use the
    /// symmetric transition bracket to reach those states.
    pub state: D3D12_RESOURCE_STATES,
    pub format: DXGI_FORMAT,
}

/// Context properties that are fixed until the backend is replaced.
#[derive(Clone, Copy, Debug)]
pub struct NativePcUpscaleConfig {
    pub max_render: [u32; 2],
    pub display: [u32; 2],
    pub depth_inverted: bool,
    pub depth_infinite: bool,
    pub hdr: bool,
    pub motion_vectors_at_display: bool,
    pub motion_vectors_jittered: bool,
    pub dynamic_resolution: bool,
    pub exposure: Exposure,
}

impl NativePcUpscaleConfig {
    pub(crate) fn validate(self) -> Result<()> {
        ensure!(extent_within(self.max_render, self.display), "invalid upscale context extent");
        Ok(())
    }

    fn flags(self) -> u32 {
        let bit = |enabled: bool, flag| if enabled { flag } else { 0 };
        bit(self.hdr, HDR)
            | bit(self.motion_vectors_at_display, DISPLAY_RESOLUTION_MV)
            | bit(self.motion_vectors_jittered, MV_JITTERED)
            | bit(self.depth_inverted, DEPTH_INVERTED)
            | bit(self.depth_infinite, 1 << 4)
            | bit(self.exposure == Exposure::Automatic, AUTO_EXPOSURE)
            | bit(self.dynamic_resolution, 1 << 6)
    }
}

/// Frame inputs in PC units. Motion vectors point from current to previous.
/// Jitter is the signed projection offset in render pixels. The signed
/// motion-vector scale converts the stored values into pixels of that texture's own grid.
pub struct NativePcUpscaleInput<'a> {
    pub color: NativePcTexture<'a>,
    pub depth: NativePcTexture<'a>,
    pub motion_vectors: NativePcTexture<'a>,
    pub exposure: Option<NativePcTexture<'a>>,
    pub output: NativePcTexture<'a>,
    pub render: [u32; 2],
    pub display: [u32; 2],
    pub jitter_px: [f32; 2],
    pub motion_vector_scale_px: [f32; 2],
    pub near: f32,
    pub far: f32,
    pub vfov_rad: f32,
    pub depth_inverted: bool,
    pub hdr: bool,
    pub pre_exposure: f32,
    pub reset: bool,
    pub frame_time_ms: f32,
    pub sharpness: f32,
    /// Scale from view-space units to meters, for FidelityFX.
    pub meters: f32,
    /// FidelityFX dispatch flags.
    pub flags: u32,
}

pub(crate) fn extent_within(extent: [u32; 2], capacity: [u32; 2]) -> bool {
    extent.into_iter().zip(capacity).all(|(n, max)| n > 0 && n <= max)
}

fn fidelityfx_planes(near: f32, far: f32, inverted: bool) -> [f32; 2] {
    // FidelityFX names these positions by hardware Z rather than view-space distance.
    if inverted { [far, near] } else { [near, far] }
}

pub(crate) fn estimated_jitter_phase_count(render_width: u32, display_width: u32) -> u32 {
    let ratio = f64::from(display_width) / f64::from(render_width.max(1));
    (8.0 * ratio * ratio).max(8.0).ceil() as u32
}

/// Holds one fence per native context. The queue must submit every list that
/// uses the context. A null event makes SetEventOnCompletion wait on the CPU.
pub(crate) struct NativePcQueueDrain {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    recorded: bool,
}

impl NativePcQueueDrain {
    pub(crate) fn new(device: &ID3D12Device, queue: &ID3D12CommandQueue) -> Result<Self> {
        let mut queue_device = None::<ID3D12Device>;
        unsafe { queue.GetDevice(&mut queue_device)? };
        ensure!(
            queue_device.as_ref() == Some(device) && unsafe { queue.GetDesc() }.Type == D3D12_COMMAND_LIST_TYPE_DIRECT,
            "upscaler retirement requires a graphics queue on the creation device"
        );
        let fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        Ok(Self { queue: queue.clone(), fence, recorded: false })
    }

    pub(crate) fn recorded(&mut self) {
        self.recorded = true;
    }

    pub(crate) fn settled(&mut self) {
        self.recorded = false;
    }

    fn wait(&self) -> windows::core::Result<()> {
        if !self.recorded {
            return Ok(());
        }
        unsafe {
            self.queue.Signal(&self.fence, 1)?;
            self.fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default())
        }
    }
}

fn retire_context(drain: impl FnOnce() -> bool, destroy: impl FnOnce()) {
    if drain() {
        destroy();
    }
}

pub(crate) fn destroy_after_drain(drain: Option<&NativePcQueueDrain>, destroy: impl FnOnce()) {
    retire_context(|| {
        let Some(drain) = drain else { return true };
        if let Err(error) = drain.wait()
            && unsafe { drain.fence.GetCompletedValue() } < 1
        {
            tracing::error!(%error, "upscaler fence could not prove retirement; retaining the vendor context");
            return false;
        }
        true
    }, destroy);
}

fn validate_native_parameters(scale: [f32; 2], pre_exposure: f32) -> Result<()> {
    ensure!(scale.into_iter().all(|axis| axis.is_finite() && axis != 0.0), "invalid upscale motion-vector scale");
    ensure!(
        pre_exposure.is_finite() && pre_exposure > 0.0 && pre_exposure.recip().is_finite(),
        "invalid upscale pre-exposure"
    );
    Ok(())
}

pub(crate) struct NativePcResources<'a> {
    pub(crate) textures: [Option<NativePcTexture<'a>>; 5],
}

impl<'a> NativePcResources<'a> {
    pub(crate) fn prepare(input: &NativePcUpscaleInput<'a>, config: NativePcUpscaleConfig) -> Result<Self> {
        ensure!(
            extent_within(input.display, config.display) && extent_within(input.render, config.max_render),
            "frame extent does not match the upscale context"
        );
        ensure!(
            input.depth_inverted == config.depth_inverted && input.hdr == config.hdr,
            "frame depth or color encoding does not match the upscale context"
        );
        ensure!(input.exposure.is_some() == (config.exposure == Exposure::Texture), "frame exposure mode does not match the context");
        ensure!(
            input.near.is_finite() && input.near > 0.0 && input.far > input.near
                && (input.far.is_finite() || config.depth_infinite)
                && input.vfov_rad > 0.0 && input.vfov_rad < std::f32::consts::PI,
            "invalid upscale camera"
        );
        validate_native_parameters(input.motion_vector_scale_px, input.pre_exposure)?;
        ensure!(
            input.jitter_px.into_iter().all(f32::is_finite)
                && input.frame_time_ms.is_finite() && input.frame_time_ms >= 0.0
                && input.sharpness.is_finite() && input.meters.is_finite() && input.meters > 0.0,
            "invalid upscale frame parameters"
        );

        let textures = [Some(input.color), Some(input.depth), Some(input.motion_vectors), Some(input.output), input.exposure];
        let motion_extent = if config.motion_vectors_at_display { input.display } else { input.render };
        let extents = [input.render, input.render, motion_extent, input.display, [1, 1]];
        for (i, (texture, required)) in textures.into_iter().zip(extents).enumerate() {
            let Some(texture) = texture else { continue };
            let desc = texture.desc;
            ensure!(
                desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                    && desc.DepthOrArraySize == 1 && desc.SampleDesc.Count == 1
                    && desc.Width >= u64::from(required[0]) && desc.Height >= required[1]
                    && texture.format != DXGI_FORMAT_UNKNOWN,
                "invalid upscale texture in slot {i}"
            );
            ensure!(
                textures[..i].iter().flatten().all(|other| other.resource.as_raw() != texture.resource.as_raw()),
                "upscale textures must name distinct resources"
            );
        }
        ensure!(
            input.output.desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
            "upscale output does not support unordered access"
        );
        if let Some(exposure) = input.exposure {
            ensure!((exposure.desc.Width, exposure.desc.Height) == (1, 1), "exposure must be a 1x1 texture");
        }
        Ok(Self { textures })
    }

    /// The SDK sees compute-readable inputs and a UAV output. Put a transition
    /// around the call only where the caller's state needs one.
    pub(crate) unsafe fn record<T>(&self, list: &ID3D12GraphicsCommandList, dispatch: impl FnOnce() -> T) -> T {
        let required = [
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ];
        let mut to_sdk: [D3D12_RESOURCE_BARRIER; 5] = Default::default();
        let mut from_sdk: [D3D12_RESOURCE_BARRIER; 5] = Default::default();
        let mut count = 0;
        for (texture, state) in self.textures.into_iter().zip(required) {
            let Some(texture) = texture else { continue };
            if texture.state == state {
                continue;
            }
            to_sdk[count] = crate::host::transition(texture.resource, texture.state, state);
            from_sdk[count] = crate::host::transition(texture.resource, state, texture.state);
            count += 1;
        }
        if count != 0 {
            unsafe { list.ResourceBarrier(&to_sdk[..count]) };
        }
        let result = dispatch();
        if count != 0 {
            unsafe { list.ResourceBarrier(&from_sdk[..count]) };
        }
        result
    }

    fn fidelityfx(&self) -> Result<[ffx::Resource; 7]> {
        let mut resources = [ffx::Resource::NONE; 7];
        for (i, dst) in [0, 1, 2, OUTPUT, 3].into_iter().enumerate() {
            let Some(texture) = self.textures[i] else { continue };
            let state = if dst == OUTPUT {
                ffx::STATE_UNORDERED_ACCESS
            } else {
                ffx::STATE_COMPUTE_READ
            };
            let mut resource = ffx::resource_from_desc(texture.resource, texture.desc, state);
            resource.description.format = ffx::surface_format(texture.format);
            ensure!(resource.description.format != 0, "unsupported FidelityFX view format in slot {i}");
            resources[dst] = resource;
        }
        Ok(resources)
    }
}

const FFX_UPSCALER_VERSION: u32 = (4 << 22) | (1 << 12) | 2;

fn preferred_fsr_provider(offered: &[(u64, String)]) -> Option<u64> {
    offered.iter().find_map(|(id, name)| {
        name.split(|c: char| !c.is_ascii_digit() && c != '.')
            .any(|version| version.starts_with("4."))
            .then_some(*id)
    })
}

/// A PC FidelityFX context. Drop waits for work submitted to its graphics queue.
pub struct FsrNativeBackend {
    runtime: Runtime,
    config: NativePcUpscaleConfig,
    device: ID3D12Device,
    version: Option<String>,
}

/// DittoSR owns its own DLL and shares the FidelityFX PC ABI and retirement path.
pub struct DittoNativeBackend(FsrNativeBackend);

impl FsrNativeBackend {
    pub fn new(device: &ID3D12Device, queue: &ID3D12CommandQueue, config: NativePcUpscaleConfig) -> Result<Self> {
        Self::create_native(device, queue, config, ffx::Library::Amd)
    }

    fn create_native(
        device: &ID3D12Device,
        queue: &ID3D12CommandQueue,
        config: NativePcUpscaleConfig,
        library: ffx::Library,
    ) -> Result<Self> {
        config.validate()?;
        let drain = NativePcQueueDrain::new(device, queue)?;
        let api = ffx::load_api(library).map_err(anyhow::Error::msg)?;
        let mut backend = ffx::backend_for_device(device);
        let amd = library == ffx::Library::Amd;
        let offered = if amd { ffx::versions_for_device(library, ffx::CREATE_UPSCALE, device) } else { Vec::new() };
        let order = ffx::attempts(&offered, preferred_fsr_provider(&offered));
        let mut last_code = ffx::ERROR;
        for pick in order {
            let mut selection = ffx::OverrideVersion {
                header: Header::new(ffx::OVERRIDE_VERSION),
                version_id: pick.unwrap_or(0),
            };
            let mut version = UpscaleVersion {
                header: Header::new(ffx::CREATE_UPSCALE_VERSION),
                version: FFX_UPSCALER_VERSION,
            };
            if pick.is_some() {
                version.header.next = &mut selection.header;
            }
            if amd {
                backend.header.next = &mut version.header;
            }
            let mut create = CreateUpscale {
                header: Header { kind: ffx::CREATE_UPSCALE, next: &mut backend.header },
                flags: config.flags(),
                max_render: config.max_render,
                max_upscale: config.display,
                message: Some(message),
            };
            let mut handle = std::ptr::null_mut();
            last_code = unsafe { (api.create)(&mut handle, &mut create.header, std::ptr::null()) };
            if last_code == ffx::OK && !handle.is_null() {
                let version = ffx::provider(library, &mut handle);
                *RUNNING[library as usize].lock().unwrap_or_else(|e| e.into_inner()) = version.clone();
                CREATED.fetch_add(1, Relaxed);
                let runtime = Runtime {
                    library,
                    context: Mutex::new(Upscaler { handle, gap: true }),
                    drain: Some(drain),
                };
                return Ok(Self { runtime, config, device: device.clone(), version });
            }
            if !handle.is_null() {
                unsafe { (api.destroy)(&mut handle, std::ptr::null()) };
            }
            tracing::warn!(upscaler = library.name(), ?pick, result = last_code, "upscaler provider refused creation");
        }
        REFUSED.fetch_add(1, Relaxed);
        bail!("{} context creation failed ({last_code}, providers: {offered:?})", library.name())
    }

    pub fn version(&self) -> Option<&str> {
        self.version.as_deref()
    }

    pub fn recommended_render_extent(display: [u32; 2], quality: NativePcUpscaleQuality) -> [u32; 2] {
        quality.render_extent(display)
    }

    pub fn estimated_jitter_phase_count(render_width: u32, display_width: u32) -> u32 {
        estimated_jitter_phase_count(render_width, display_width)
    }

    fn query_native(&self, header: &mut Header) -> Option<()> {
        let api = ffx::api(self.runtime.library)?;
        let mut context = self.runtime.context.lock().unwrap_or_else(|e| e.into_inner());
        (unsafe { (api.query)(&mut context.handle, header) } == ffx::OK).then_some(())
    }

    pub fn optimal_render_extent(&self, display: [u32; 2], quality: NativePcUpscaleQuality) -> Option<[u32; 2]> {
        let (mut width, mut height) = (0, 0);
        let mut query = ffx::UpscaleRenderResolutionQuery {
            header: Header::new(ffx::QUERY_UPSCALE_RENDER_RESOLUTION),
            display,
            quality: quality as u32,
            width: &mut width,
            height: &mut height,
        };
        self.query_native(&mut query.header)?;
        extent_within([width, height], display).then_some([width, height])
    }

    pub fn jitter_phase_count(&self, render_width: u32, display_width: u32) -> Option<u32> {
        let mut count = 0;
        let mut query = ffx::UpscaleJitterPhaseQuery {
            header: Header::new(ffx::QUERY_UPSCALE_JITTER_PHASE_COUNT),
            render_width,
            display_width,
            count: &mut count,
        };
        self.query_native(&mut query.header)?;
        (count > 0).then_some(count as u32)
    }

    pub fn jitter_offset(&self, frame: u64, phases: u32) -> Option<[f32; 2]> {
        let phases = i32::try_from(phases).ok().filter(|&n| n > 0)?;
        let (mut x, mut y) = (f32::NAN, f32::NAN);
        let mut query = ffx::UpscaleJitterOffsetQuery {
            header: Header::new(ffx::QUERY_UPSCALE_JITTER_OFFSET),
            index: (frame % phases as u64) as i32,
            phases,
            x: &mut x,
            y: &mut y,
        };
        self.query_native(&mut query.header)?;
        (x.is_finite() && y.is_finite()).then_some([x, y])
    }

    pub fn vram_bytes(&self) -> u64 {
        let mut usage = ffx::EffectMemoryUsage::default();
        let mut v2 = ffx::UpscaleMemoryQueryV2 {
            header: Header::new(ffx::QUERY_UPSCALE_GPU_MEMORY_V2),
            device: self.device.as_raw(),
            max_render: self.config.max_render,
            display: self.config.display,
            flags: self.config.flags(),
            usage: &mut usage,
        };
        if self.query_native(&mut v2.header).is_some() && usage.total != 0 {
            return usage.total;
        }
        usage = ffx::EffectMemoryUsage::default();
        let mut v1 = ffx::UpscaleMemoryQuery { header: Header::new(ffx::QUERY_UPSCALE_GPU_MEMORY), usage: &mut usage };
        self.query_native(&mut v1.header).map_or(0, |()| usage.total)
    }

    pub fn invalidate_history(&mut self) {
        self.runtime.missed();
    }

    pub(crate) fn exposure(&self) -> Exposure {
        self.config.exposure
    }

    pub(crate) fn lists_done(&mut self) {
        if let Some(drain) = &mut self.runtime.drain {
            drain.settled();
        }
    }

    /// Records upscaling into an open PC command list.
    ///
    /// # Safety
    /// The list and textures belong to the creation device. The caller provides
    /// matching resource descriptions, compatible view formats, accurate states
    /// and producer/consumer synchronization.
    /// Submit the list to the constructor's graphics queue or discard it
    /// before dropping this backend, including on evaluation errors. Drop
    /// drains submitted work. Keep the list and textures alive through GPU
    /// execution and rebind heaps, root signature and pipeline after the SDK call.
    pub unsafe fn evaluate(&mut self, list: &ID3D12GraphicsCommandList, input: &NativePcUpscaleInput<'_>) -> Result<()> {
        let context = self.runtime.context.get_mut().unwrap_or_else(|e| e.into_inner());
        let api = ffx::api(self.runtime.library).context("FidelityFX runtime unavailable")?;
        let prepared = NativePcResources::prepare(input, self.config)
            .and_then(|resources| Ok((resources.fidelityfx()?, resources)));
        let (resources, prepared) = match prepared {
            Ok(value) => value,
            Err(error) => {
                context.gap = true;
                return Err(error);
            }
        };

        let sharpness = input.sharpness.clamp(0.0, 1.0);
        let mut dispatch = DispatchUpscale {
            header: Header::new(ffx::DISPATCH_UPSCALE),
            command_list: list.as_raw(),
            resources,
            jitter: input.jitter_px,
            vectors_scale: input.motion_vector_scale_px,
            render: input.render,
            upscale: input.display,
            sharpen: u8::from(sharpness > 0.0),
            sharpness,
            frame_ms: input.frame_time_ms,
            pre_exposure: input.pre_exposure,
            reset: 0,
            planes: fidelityfx_planes(input.near, input.far.min(f32::MAX), input.depth_inverted),
            fov: input.vfov_rad,
            meters: input.meters,
            flags: input.flags,
        };
        if let Some(drain) = &mut self.runtime.drain {
            drain.recorded();
        }
        let (code, _) = context.record(input.reset, |handle, reset| {
            dispatch.reset = u8::from(reset);
            // SAFETY: resources, descriptors and synchronization are covered by evaluate's contract.
            unsafe { prepared.record(list, || (api.dispatch)(handle, &dispatch.header)) }
        });
        if code != ffx::OK {
            FAILED.fetch_add(1, Relaxed);
            bail!("{} dispatch returned {code}", self.runtime.library.name());
        }
        EVALUATED.fetch_add(1, Relaxed);
        Ok(())
    }
}

impl DittoNativeBackend {
    pub fn new(device: &ID3D12Device, queue: &ID3D12CommandQueue, config: NativePcUpscaleConfig) -> Result<Self> {
        FsrNativeBackend::create_native(device, queue, config, ffx::Library::Ditto).map(Self)
    }

    pub fn version(&self) -> Option<&str> {
        self.0.version()
    }

    pub fn recommended_render_extent(display: [u32; 2], quality: NativePcUpscaleQuality) -> [u32; 2] {
        FsrNativeBackend::recommended_render_extent(display, quality)
    }

    pub fn optimal_render_extent(&self, display: [u32; 2], quality: NativePcUpscaleQuality) -> Option<[u32; 2]> {
        self.0.optimal_render_extent(display, quality)
    }

    pub fn jitter_phase_count(&self, render_width: u32, display_width: u32) -> Option<u32> {
        self.0.jitter_phase_count(render_width, display_width)
    }

    pub fn jitter_offset(&self, frame: u64, phases: u32) -> Option<[f32; 2]> {
        self.0.jitter_offset(frame, phases)
    }

    pub fn vram_bytes(&self) -> u64 {
        self.0.vram_bytes()
    }

    pub fn invalidate_history(&mut self) {
        self.0.invalidate_history();
    }

    pub(crate) fn exposure(&self) -> Exposure {
        self.0.exposure()
    }

    pub(crate) fn lists_done(&mut self) {
        self.0.lists_done();
    }

    /// Records Ditto upscaling into an open PC command list.
    ///
    /// # Safety
    /// The device, state, synchronization and lifetime requirements are the
    /// same as for [`FsrNativeBackend::evaluate`].
    pub unsafe fn evaluate(&mut self, list: &ID3D12GraphicsCommandList, input: &NativePcUpscaleInput<'_>) -> Result<()> {
        unsafe { self.0.evaluate(list, input) }
    }
}

/// What the card's time in a dispatch of `library`'s upscaler goes under
/// (`crate::cardzones`).
pub(crate) fn card_name(library: ffx::Library) -> &'static str {
    match library {
        ffx::Library::Amd => "layer: FSR upscaling",
        ffx::Library::Ditto => "layer: DittoSR upscaling",
    }
}

/// The FSR part of the upscaler's report line (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) -> String {
    let per = |v: &AtomicU64| v.swap(0, Relaxed) as f64 / frames;
    format!(
        "FidelityFX (FSR, DittoSR) {:.2} dispatched, {:.2} failed; since the start {} contexts made, {} destroyed, {} refused",
        per(&EVALUATED),
        per(&FAILED),
        CREATED.load(Relaxed),
        DESTROYED.load(Relaxed),
        REFUSED.load(Relaxed),
    )
}


#[cfg(test)]
pub(crate) fn test_pc_device() -> Option<ID3D12Device> {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    let mut device = None;
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.ok()?;
    device
}

#[cfg(test)]
mod tests {
    use super::{
        DittoNativeBackend, Exposure, FsrNativeBackend, Mutex, NativePcUpscaleQuality, Runtime, Upscaler, ffx, fidelityfx_planes,
        parse_pre_exposure, parse_without_auto_exposure, preferred_fsr_provider, retire_context, validate_native_parameters,
    };

    #[test]
    fn native_quality_extents_and_jitter_phases() {
        use NativePcUpscaleQuality::*;
        for (mode, extent, phases) in [
            (NativeAa, [3840, 2160], 8),
            (Quality, [2560, 1440], 18),
            (Balanced, [2258, 1270], 24),
            (Performance, [1920, 1080], 32),
            (UltraPerformance, [1280, 720], 72),
        ] {
            assert_eq!(FsrNativeBackend::recommended_render_extent([3840, 2160], mode), extent);
            assert_eq!(DittoNativeBackend::recommended_render_extent([3840, 2160], mode), extent);
            assert_eq!(FsrNativeBackend::estimated_jitter_phase_count(extent[0], 3840), phases);
        }
    }

    #[test]
    fn native_fidelityfx_camera_planes_follow_hardware_z_order() {
        assert_eq!(fidelityfx_planes(0.1, 2000.0, false), [0.1, 2000.0]);
        assert_eq!(fidelityfx_planes(0.1, 2000.0, true), [2000.0, 0.1]);
    }

    #[test]
    fn native_fsr_prefers_fsr4_and_keeps_fsr3_fallbacks() {
        let offered = [(42, "FSR 4.1.2 (DX12)".into()), (31, "3.1.5".into())];
        assert_eq!(ffx::attempts(&offered, preferred_fsr_provider(&offered)), [Some(42), None, Some(31)]);
        let only_fsr3 = &offered[1..];
        assert_eq!(ffx::attempts(only_fsr3, preferred_fsr_provider(only_fsr3)), [None, Some(31)]);
    }

    #[test]
    fn retirement_drains_before_destroying_and_holds_on_failure() {
        let drained = std::cell::Cell::new(false);
        retire_context(|| { drained.set(true); true }, || assert!(drained.get()));
        retire_context(|| false, || panic!("GPU work was not retired"));
    }

    #[test]
    fn graphics_queue_retires_before_vendor_destroy() {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(device) = super::test_pc_device() else {
            eprintln!("skip: no D3D12 adapter available");
            return;
        };
        let queue: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()) }.unwrap();
        let preceding: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        unsafe { queue.Signal(&preceding, 7) }.unwrap();
        let mut drain = super::NativePcQueueDrain::new(&device, &queue).unwrap();
        drain.recorded();
        let mut destroyed = false;
        super::destroy_after_drain(Some(&drain), || {
            assert_eq!(unsafe { preceding.GetCompletedValue() }, 7);
            destroyed = true;
        });
        assert!(destroyed);
    }

    #[test]
    fn native_prepare_does_not_hold_any_texture_slot() {
        use super::{NativePcResources, NativePcTexture, NativePcUpscaleConfig, NativePcUpscaleInput};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::core::Interface;

        let device = super::test_pc_device().expect("D3D12 adapter for the native texture refcount probe");
        let texture_desc = |size, format, flags| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size),
            Height: size,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: flags,
            ..Default::default()
        };
        let descriptions = [
            texture_desc(32, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE),
            texture_desc(32, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE),
            texture_desc(32, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE),
            texture_desc(64, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
            texture_desc(1, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE),
        ];
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let states = [read, read, read, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, read];
        let textures: [ID3D12Resource; 5] = std::array::from_fn(|i| {
            let mut texture = None;
            unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &descriptions[i],
                    states[i],
                    None,
                    &mut texture,
                )
            }.unwrap();
            texture.unwrap()
        });
        let view = |i: usize| NativePcTexture {
            resource: &textures[i],
            desc: &descriptions[i],
            state: states[i],
            format: descriptions[i].Format,
        };
        let config = NativePcUpscaleConfig {
            max_render: [32, 32],
            display: [64, 64],
            depth_inverted: true,
            depth_infinite: false,
            hdr: true,
            motion_vectors_at_display: false,
            motion_vectors_jittered: false,
            dynamic_resolution: false,
            exposure: Exposure::Texture,
        };
        let input = NativePcUpscaleInput {
            color: view(0),
            depth: view(1),
            motion_vectors: view(2),
            output: view(3),
            exposure: Some(view(4)),
            render: config.max_render,
            display: config.display,
            jitter_px: [0.0; 2],
            motion_vector_scale_px: [32.0, -32.0],
            near: 0.1,
            far: 100.0,
            vfov_rad: 1.0,
            depth_inverted: config.depth_inverted,
            hdr: config.hdr,
            pre_exposure: 1.0,
            reset: true,
            frame_time_ms: 16.0,
            sharpness: 0.0,
            meters: 1.0,
            flags: 0,
        };
        let prepared = NativePcResources::prepare(&input, config).unwrap();
        for (slot, texture) in textures.iter().enumerate() {
            assert_eq!(crate::host::references(texture), 1, "native prepare retained texture slot {slot}");
            assert_eq!(prepared.textures[slot].unwrap().resource.as_raw(), texture.as_raw());
        }
        let resources = prepared.fidelityfx().unwrap();
        assert_eq!(resources[3].resource, textures[4].as_raw());
        assert_eq!(resources[super::OUTPUT].resource, textures[3].as_raw());
    }

    #[test]
    fn a_context_settled_by_its_lists_waits_for_nothing() {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(device) = super::test_pc_device() else {
            eprintln!("skip: no D3D12 adapter available");
            return;
        };
        let queue: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()) }.unwrap();
        let never: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        unsafe { queue.Wait(&never, 1) }.unwrap();
        let mut drain = super::NativePcQueueDrain::new(&device, &queue).unwrap();
        drain.recorded();
        drain.settled();
        let mut destroyed = false;
        super::destroy_after_drain(Some(&drain), || destroyed = true);
        unsafe { never.Signal(1) }.unwrap();
        assert!(destroyed);
    }

    #[test]
    fn native_motion_and_exposure_reject_invalid_scalars() {
        assert!(validate_native_parameters([1920.0, -1080.0], 0.25).is_ok());
        for bad in [0.0, f32::NAN, f32::INFINITY] {
            assert!(validate_native_parameters([bad, 1.0], 1.0).is_err());
        }
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::from_bits(1)] {
            assert!(validate_native_parameters([1.0, 1.0], bad).is_err());
        }
    }

    fn test_runtime() -> std::mem::ManuallyDrop<Runtime> {
        std::mem::ManuallyDrop::new(Runtime {
            library: ffx::Library::Amd,
            drain: None,
            context: Mutex::new(Upscaler {
                handle: std::ptr::null_mut(),
                gap: false,
            }),
        })
    }

    fn test_step(runtime: &Runtime, requested: bool, result: u32) -> bool {
        let mut observed = None;
        let (code, reset) = runtime.context.lock().unwrap().record(requested, |_, flag| {
            observed = Some(flag);
            result
        });
        assert_eq!(code, result);
        assert_eq!(observed, Some(reset));
        reset
    }

    #[test]
    fn only_a_successful_dispatch_consumes_a_gap() {
        let a = test_runtime();
        let b = test_runtime();
        assert!(!test_step(&a, false, ffx::OK));
        a.missed();
        assert!(!test_step(&b, false, ffx::OK));
        assert!(test_step(&a, false, ffx::ERROR));
        assert!(test_step(&a, false, ffx::ERROR));
        assert!(test_step(&a, false, ffx::OK));
        assert!(!test_step(&a, false, ffx::OK));
        assert!(!test_step(&a, false, ffx::ERROR));
        assert!(test_step(&a, false, ffx::OK));
        assert!(test_step(&a, true, ffx::OK));
        assert!(!test_step(&a, false, ffx::OK));
    }

    #[test]
    fn a_failed_title_reset_is_retried_on_the_next_success() {
        let ctx = test_runtime();
        assert!(test_step(&ctx, true, ffx::ERROR));
        assert!(test_step(&ctx, false, ffx::OK));
        assert!(!test_step(&ctx, false, ffx::OK));
    }

    #[test]
    fn auto_exposure_override_only_disables_explicitly() {
        assert!(!parse_without_auto_exposure(None));
        assert!(!parse_without_auto_exposure(Some("1")));
        assert!(!parse_without_auto_exposure(Some("on")));
        assert!(!parse_without_auto_exposure(Some(" true ")));
        assert!(parse_without_auto_exposure(Some("0")));
        assert!(parse_without_auto_exposure(Some(" off ")));
        assert!(parse_without_auto_exposure(Some("FALSE")));
        assert!(parse_without_auto_exposure(Some("no")));
    }

    #[test]
    fn pre_exposure_override_accepts_only_positive_finite_floats() {
        assert_eq!(parse_pre_exposure(None), None);
        assert_eq!(parse_pre_exposure(Some("0.25")), Some(0.25));
        assert_eq!(parse_pre_exposure(Some(" 1.0 ")), Some(1.0));
        assert_eq!(parse_pre_exposure(Some("0")), None);
        assert_eq!(parse_pre_exposure(Some("-0.25")), None);
        assert_eq!(parse_pre_exposure(Some("NaN")), None);
        assert_eq!(parse_pre_exposure(Some("inf")), None);
        assert_eq!(parse_pre_exposure(Some("invalid")), None);
    }

}
