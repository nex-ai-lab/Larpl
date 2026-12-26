//! PC XeSS Super Resolution and the adapter for hosted FidelityFX calls.
//! Native callers supply D3D12 resources, signed pixel motion and jitter.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use anyhow::{Context as _, Result, bail, ensure};
use windows::Win32::Graphics::Direct3D12::{ID3D12CommandQueue, ID3D12Device, ID3D12GraphicsCommandList};
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::fsr::{
    Exposure, NativePcQueueDrain, NativePcResources, NativePcUpscaleConfig, NativePcUpscaleInput, NativePcUpscaleQuality,
    destroy_after_drain, estimated_jitter_phase_count, extent_within,
};

/// `xess_context_handle_t`.
type Handle = *mut c_void;

/// `xess_version_t`.
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Version {
    major: u16,
    minor: u16,
    patch: u16,
    reserved: u16,
}

/// `xess_d3d12_init_params_t` (packed to 8, as `repr(C)` lays it out).
#[repr(C)]
struct InitParams {
    output: [u32; 2],
    quality: i32,
    flags: u32,
    creation_node_mask: u32,
    visible_node_mask: u32,
    temp_buffer_heap: *mut c_void,
    buffer_heap_offset: u64,
    temp_texture_heap: *mut c_void,
    texture_heap_offset: u64,
    pipeline_library: *mut c_void,
}

impl InitParams {
    fn new(output: [u32; 2], quality: i32, flags: u32) -> Self {
        Self {
            output,
            quality,
            flags,
            creation_node_mask: 1,
            visible_node_mask: 1,
            temp_buffer_heap: std::ptr::null_mut(),
            buffer_heap_offset: 0,
            temp_texture_heap: std::ptr::null_mut(),
            texture_heap_offset: 0,
            pipeline_library: std::ptr::null_mut(),
        }
    }
}

/// `xess_d3d12_execute_params_t`.
#[repr(C)]
struct ExecuteParams {
    color: *mut c_void,
    velocity: *mut c_void,
    depth: *mut c_void,
    exposure_scale: *mut c_void,
    responsive_mask: *mut c_void,
    output: *mut c_void,
    jitter: [f32; 2],
    exposure: f32,
    reset_history: u32,
    input: [u32; 2],
    color_base: [u32; 2],
    velocity_base: [u32; 2],
    depth_base: [u32; 2],
    responsive_mask_base: [u32; 2],
    reserved0: [u32; 2],
    output_base: [u32; 2],
    descriptor_heap: *mut c_void,
    descriptor_heap_offset: u32,
}

const _: () = {
    assert!(std::mem::size_of::<InitParams>() == 64);
    assert!(std::mem::offset_of!(InitParams, temp_buffer_heap) == 24);
    assert!(std::mem::offset_of!(ExecuteParams, jitter) == 48);
    assert!(std::mem::offset_of!(ExecuteParams, input) == 64);
    assert!(std::mem::offset_of!(ExecuteParams, descriptor_heap) == 120);
    assert!(std::mem::size_of::<ExecuteParams>() == 136);
};

/// `xess_result_t`: success, and the warnings (above 0) that are not
/// failures.
const SUCCESS: i32 = 0;

/// `xess_init_flags_t`.
const HIGH_RES_MV: u32 = 1 << 0;
const INVERTED_DEPTH: u32 = 1 << 1;
const EXPOSURE_SCALE_TEXTURE: u32 = 1 << 2;
const LDR_INPUT_COLOR: u32 = 1 << 6;
const JITTERED_MV: u32 = 1 << 7;
const ENABLE_AUTOEXPOSURE: u32 = 1 << 8;

type GetVersion = unsafe extern "C" fn(*mut Version) -> i32;
type CreateContext = unsafe extern "C" fn(device: *mut c_void, context: *mut Handle) -> i32;
type BuildPipelines = unsafe extern "C" fn(Handle, library: *mut c_void, blocking: bool, flags: u32) -> i32;
type Init = unsafe extern "C" fn(Handle, *const InitParams) -> i32;
type Execute = unsafe extern "C" fn(Handle, list: *mut c_void, *const ExecuteParams) -> i32;
type DestroyContext = unsafe extern "C" fn(Handle) -> i32;
type SetPair = unsafe extern "C" fn(Handle, f32, f32) -> i32;
type SetOne = unsafe extern "C" fn(Handle, f32) -> i32;
type LogCallback = unsafe extern "C" fn(message: *const std::ffi::c_char, level: i32);
type SetLogging = unsafe extern "C" fn(Handle, level: i32, Option<LogCallback>) -> i32;

/// The runtime's exports.
type GetOptimalResolution =
    unsafe extern "C" fn(Handle, *const [u32; 2], i32, *mut [u32; 2], *mut [u32; 2], *mut [u32; 2]) -> i32;

#[repr(C)]
#[derive(Default)]
struct Properties {
    descriptor_count: u32,
    temp_buffer_bytes: u64,
    temp_texture_bytes: u64,
}

type GetProperties = unsafe extern "C" fn(Handle, *const [u32; 2], *mut Properties) -> i32;

struct Api {
    properties: Option<GetProperties>,
    optimal_resolution: Option<GetOptimalResolution>,
    create: CreateContext,
    build: BuildPipelines,
    init: Init,
    execute: Execute,
    destroy: DestroyContext,
    velocity_scale: SetPair,
    exposure_multiplier: SetOne,
    logging: SetLogging,
}

static LOADED: OnceLock<Result<(Api, String), String>> = OnceLock::new();

fn load_runtime() -> Result<&'static (Api, String), String> {
    LOADED.get_or_init(load_exports).as_ref().map_err(Clone::clone)
}

fn runtime_api() -> Option<&'static Api> {
    LOADED.get()?.as_ref().ok().map(|(api, _)| api)
}

/// The loaded runtime's version, if known.
pub fn version() -> Option<String> {
    if !loaded() {
        return None;
    }
    Some(LOADED.get()?.as_ref().ok()?.1.clone())
}

/// Since the start: contexts made and destroyed, and refused.
static CREATED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static DESTROYED: AtomicU64 = AtomicU64::new(0);
static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);

/// The library's file name.
const LIBRARY: &str = "libxess.dll";

/// Shared executable-relative lookup for XeSS upscaling and frame generation.
pub(crate) fn runtime_dir(required: &[&str]) -> Result<std::path::PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| format!("XeSS executable path: {e}"))?;
    let exe_dir = exe.parent().ok_or("XeSS executable has no containing directory")?;
    let override_dir = std::env::var_os("LARP_XESS_PATH").map(std::path::PathBuf::from);
    larp_settings_core::pipeline::resolve_xess_dir(exe_dir, override_dir.as_deref(), required)
        .ok_or_else(|| format!("missing {} in the XeSS directory", required.join(" and ")))
}

fn library_path() -> Result<String, String> {
    Ok(runtime_dir(&[LIBRARY])?.join(LIBRARY).display().to_string())
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

fn export(module: usize, name: &std::ffi::CStr) -> Result<usize, String> {
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
    // SAFETY: a loaded module and a terminated name.
    match unsafe { GetProcAddress(module as _, name.as_ptr().cast()) } {
        Some(f) => Ok(f as usize),
        None => Err(format!("{LIBRARY} has no {}", name.to_string_lossy())),
    }
}

static HOSTED_PREPARE: OnceLock<Result<String, String>> = OnceLock::new();

/// Loads and probes XeSS once on the host D3D12 device.
pub fn prepare() -> Result<String, String> {
    // (asked before the host device is made: not answered for good, as
    // the next ask may come once it is)
    if HOSTED_PREPARE.get().is_none() && crate::host::host().is_none() {
        return Err("no host D3D12 device yet".to_owned());
    }
    HOSTED_PREPARE.get_or_init(load).clone()
}

/// XeSS can answer: [`prepare`] found the runtime and the card takes it.
/// The first call loads it (larp loads XeSS only once it is asked for, so
/// a run that never picks it never touches Intel's runtime).
pub fn ready() -> bool {
    prepare().is_ok()
}

/// Whether the runtime has accepted a device. This call never loads it.
pub fn loaded() -> bool {
    HOSTED_PREPARE.get().is_some_and(Result::is_ok) || NATIVE_READY.load(Relaxed)
}

static NATIVE_READY: AtomicBool = AtomicBool::new(false);

fn load() -> Result<String, String> {
    let host = crate::host::host().ok_or("no host D3D12 device")?;
    let (api, version) = load_runtime()?;
    // Check that this device can create a XeSS context.
    let mut probe: Handle = std::ptr::null_mut();
    let code = unsafe { (api.create)(host.device.as_raw(), &mut probe) };
    if !probe.is_null() {
        unsafe { (api.destroy)(probe) };
    }
    if code < SUCCESS || probe.is_null() {
        return Err(format!("XeSS {version} takes no context on this card ({})", result_name(code)));
    }
    Ok(format!("XeSS {version} at {}", library_path()?))
}

fn load_exports() -> Result<(Api, String), String> {
    use windows_sys::Win32::System::LibraryLoader::{LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
    let path = library_path()?;
    let w = wide(&path);
    // SAFETY: a terminated path.
    let module = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
    if module.is_null() {
        return Err(format!("{LIBRARY} at {path} did not load"));
    }
    let module = module as usize;
    let get_version = export(module, c"xessGetVersion")?;
    // SAFETY: the library's exports, of these signatures (`xess.h`,
    // `xess_d3d12.h`).
    let api = unsafe {
        Api {
            properties: export(module, c"xessGetProperties").ok()
                .map(|proc| std::mem::transmute::<usize, GetProperties>(proc)),
            optimal_resolution: export(module, c"xessGetOptimalInputResolution").ok()
                .map(|proc| std::mem::transmute::<usize, GetOptimalResolution>(proc)),
            create: std::mem::transmute::<usize, CreateContext>(export(module, c"xessD3D12CreateContext")?),
            build: std::mem::transmute::<usize, BuildPipelines>(export(module, c"xessD3D12BuildPipelines")?),
            init: std::mem::transmute::<usize, Init>(export(module, c"xessD3D12Init")?),
            execute: std::mem::transmute::<usize, Execute>(export(module, c"xessD3D12Execute")?),
            destroy: std::mem::transmute::<usize, DestroyContext>(export(module, c"xessDestroyContext")?),
            velocity_scale: std::mem::transmute::<usize, SetPair>(export(module, c"xessSetVelocityScale")?),
            exposure_multiplier: std::mem::transmute::<usize, SetOne>(export(module, c"xessSetExposureMultiplier")?),
            logging: std::mem::transmute::<usize, SetLogging>(export(module, c"xessSetLoggingCallback")?),
        }
    };
    let mut version = Version::default();
    // SAFETY: the export, of this signature; it writes the version.
    let result = unsafe { std::mem::transmute::<usize, GetVersion>(get_version)(&mut version) };
    let version = if result == SUCCESS {
        format!("{}.{}.{}", version.major, version.minor, version.patch)
    } else {
        "?".to_owned()
    };
    Ok((api, version))
}

fn result_name(result: i32) -> String {
    let name = match result {
        1 => "warning: nonexisting folder",
        2 => "warning: old driver",
        0 => "success",
        -1 => "unsupported device",
        -2 => "unsupported driver",
        -3 => "uninitialized",
        -4 => "invalid argument",
        -5 => "device out of memory",
        -6 => "device error",
        -7 => "not implemented",
        -8 => "invalid context",
        -9 => "operation in progress",
        -10 => "unsupported",
        -11 => "cannot load library",
        -12 => "wrong call order",
        _ => "unknown",
    };
    format!("{result}, {name}")
}

/// The runtime's messages, warnings and errors, into the log.
unsafe extern "C" fn log(message: *const std::ffi::c_char, level: i32) {
    if message.is_null() {
        return;
    }
    // SAFETY: a terminated string the runtime passes for the call.
    let text = unsafe { std::ffi::CStr::from_ptr(message) }.to_string_lossy();
    if level >= 3 {
        tracing::error!("XeSS: {text}");
    } else {
        tracing::warn!("XeSS: {text}");
    }
}

/// `xess_quality_settings_t` for a ratio of output to render size: the
/// preset whose range of input sizes (`xess_sr_developer_guide`, "Dynamic
/// Input Resolution", XeSS 1.3 and later) holds it, the tightest first.
fn preset(ratio: f32) -> (i32, &'static str) {
    match ratio {
        r if r <= 1.01 => (106, "native anti-aliasing"),
        r if r <= 1.51 => (104, "ultra quality"),
        r if r <= 1.71 => (103, "quality"),
        r if r <= 2.01 => (102, "balanced"),
        r if r <= 2.31 => (101, "performance"),
        _ => (100, "ultra performance"),
    }
}

/// A context of the runtime's, destroyed when the last list that recorded
/// with it has run (each holds a share).
struct Runtime {
    handle: Handle,
    state: Mutex<State>,
    drain: Option<NativePcQueueDrain>,
}

#[derive(Default)]
struct State {
    velocity_scale: [f32; 2],
    exposure_multiplier: f32,
    /// A dispatch since the context was initialised: the first resets the
    /// history.
    evaluated: bool,
}

// SAFETY: the runtime's context is used under `state`'s lock alone.
unsafe impl Send for Runtime {}
unsafe impl Sync for Runtime {}

impl Drop for Runtime {
    fn drop(&mut self) {
        if let Some(api) = runtime_api() {
            // SAFETY: a context the runtime made; no list that recorded
            // with it is still to run (each held a share).
            destroy_after_drain(self.drain.as_ref(), || {
                let result = unsafe { (api.destroy)(self.handle) };
                if result < SUCCESS {
                    tracing::warn!(result, "upscaler: a XeSS context could not be destroyed");
                }
                DESTROYED.fetch_add(1, Relaxed);
            });
        }
    }
}

/// The jitter as passed: the title's, or flipped (`LARP_XESS_JITTER=negate`).
pub(crate) fn negate_jitter() -> bool {
    static NEGATE: OnceLock<bool> = OnceLock::new();
    *NEGATE.get_or_init(|| std::env::var("LARP_XESS_JITTER").as_deref() == Ok("negate"))
}

/// PC XeSS 2 Super Resolution. Output size, quality and initialization flags
/// belong to the context and can be changed after its work has drained.
pub struct XessNativeBackend {
    runtime: Runtime,
    config: NativePcUpscaleConfig,
    optimal: [u32; 2],
}

fn xess_format(format: DXGI_FORMAT) -> DXGI_FORMAT {
    match format {
        DXGI_FORMAT_R32G32B32A32_TYPELESS => DXGI_FORMAT_R32G32B32A32_FLOAT,
        DXGI_FORMAT_R32G32B32_TYPELESS => DXGI_FORMAT_R32G32B32_FLOAT,
        DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R32G32_TYPELESS => DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R8G8B8A8_TYPELESS => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R16G16_TYPELESS => DXGI_FORMAT_R16G16_FLOAT,
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT => DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_R24G8_TYPELESS | DXGI_FORMAT_D24_UNORM_S8_UINT => DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        DXGI_FORMAT_R8G8_TYPELESS => DXGI_FORMAT_R8G8_UNORM,
        DXGI_FORMAT_R16_TYPELESS => DXGI_FORMAT_R16_FLOAT,
        DXGI_FORMAT_D16_UNORM => DXGI_FORMAT_R16_UNORM,
        DXGI_FORMAT_R8_TYPELESS => DXGI_FORMAT_R8_UNORM,
        DXGI_FORMAT_B8G8R8A8_TYPELESS => DXGI_FORMAT_B8G8R8A8_UNORM,
        DXGI_FORMAT_B8G8R8X8_TYPELESS => DXGI_FORMAT_B8G8R8X8_UNORM,
        _ => format,
    }
}

impl XessNativeBackend {
    pub fn new(
        device: &ID3D12Device,
        queue: &ID3D12CommandQueue,
        config: NativePcUpscaleConfig,
    ) -> Result<Self> {
        config.validate()?;
        let drain = NativePcQueueDrain::new(device, queue)?;
        let (api, _) = load_runtime().map_err(anyhow::Error::msg)?;
        let optimal_resolution = api.optimal_resolution.context("XeSS runtime has no optimal-resolution query")?;
        let mut handle = std::ptr::null_mut();
        let code = unsafe { (api.create)(device.as_raw(), &mut handle) };
        if handle.is_null() {
            REFUSED.fetch_add(1, Relaxed);
            bail!("XeSS context creation returned {} and no context", result_name(code));
        }
        CREATED.fetch_add(1, Relaxed);
        let runtime = Runtime { handle, state: Mutex::new(State::default()), drain: Some(drain) };
        check("context creation", code)?;

        let ratio = |axis: usize| config.display[axis] as f32 / config.max_render[axis] as f32;
        let (quality, preset_name) = preset(ratio(0).max(ratio(1)));
        let (mut optimal, mut min_render, mut max_render) = ([0; 2], [0; 2], [0; 2]);
        check("render extent query", unsafe {
            optimal_resolution(handle, &config.display, quality, &mut optimal, &mut min_render, &mut max_render)
        })?;
        ensure!(
            extent_within(min_render, optimal) && extent_within(optimal, max_render),
            "invalid XeSS render extent range {min_render:?}..={max_render:?}"
        );
        if !(extent_within(min_render, config.max_render) && extent_within(config.max_render, max_render)) {
            tracing::warn!(?config.max_render, ?min_render, ?max_render, "XeSS: the title's render size is outside the preset's range");
        }

        let mut flags = 0;
        if !config.hdr { flags |= LDR_INPUT_COLOR; }
        if config.depth_inverted { flags |= INVERTED_DEPTH; }
        if config.motion_vectors_at_display { flags |= HIGH_RES_MV; }
        if config.motion_vectors_jittered { flags |= JITTERED_MV; }
        if config.exposure == Exposure::Texture {
            flags |= EXPOSURE_SCALE_TEXTURE;
        } else if config.hdr {
            flags |= ENABLE_AUTOEXPOSURE;
        }

        unsafe { (api.logging)(handle, 2, Some(log)) };
        check("pipeline build", unsafe { (api.build)(handle, std::ptr::null_mut(), true, flags) })?;
        check("initialization", unsafe { (api.init)(handle, &InitParams::new(config.display, quality, flags)) })?;
        NATIVE_READY.store(true, Relaxed);
        tracing::info!(preset = preset_name, init_flags = format_args!("{flags:#x}"), "XeSS: context initialised");
        Ok(Self { runtime, config, optimal })
    }

    /// The SDK's preferred render extent for the initialized preset.
    pub fn optimal_render_extent(&self) -> [u32; 2] {
        self.optimal
    }

    /// Estimates the render extent before creating the context. The SDK query
    /// on the initialized backend accounts for runtime-specific alignment.
    pub fn recommended_render_extent(display: [u32; 2], quality: NativePcUpscaleQuality) -> [u32; 2] {
        quality.render_extent(display)
    }

    /// XeSS specifies the sequence length and recommends Halton sampling.
    /// The SDK exposes jitter scaling, but no jitter phase or offset query.
    pub fn jitter_phase_count(render_width: u32, display_width: u32) -> u32 {
        estimated_jitter_phase_count(render_width, display_width)
    }

    pub fn jitter_offset(frame: u64, phases: u32) -> Option<[f32; 2]> {
        if phases == 0 {
            return None;
        }
        let index = (frame % u64::from(phases)) as u32 + 1;
        let radical_inverse = |base: u32| {
            let mut n = index;
            let mut sum = 0.0;
            let mut digit = 1.0;
            while n != 0 {
                digit /= base as f32;
                sum += (n % base) as f32 * digit;
                n /= base;
            }
            sum - 0.5
        };
        Some([radical_inverse(2), radical_inverse(3)])
    }

    /// GPU heap requirements reported by XeSS. The SDK does not expose a
    /// total for driver-owned allocations.
    pub fn vram_bytes(&self) -> u64 {
        let Some(query) = runtime_api().and_then(|api| api.properties) else { return 0 };
        let _state = self.runtime.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut props = Properties::default();
        let result = unsafe { query(self.runtime.handle, &self.config.display, &mut props) };
        if result >= SUCCESS { props.temp_buffer_bytes.saturating_add(props.temp_texture_bytes) } else { 0 }
    }

    pub fn invalidate_history(&mut self) {
        self.runtime.state.get_mut().unwrap_or_else(|e| e.into_inner()).evaluated = false;
    }

    pub(crate) fn exposure(&self) -> Exposure {
        self.config.exposure
    }

    pub(crate) fn lists_done(&mut self) {
        if let Some(drain) = &mut self.runtime.drain {
            drain.settled();
        }
    }

    /// Records XeSS into an open PC command list. XeSS SR exposes no sharpness
    /// control. The caller may run the layer's sharpener on the output.
    ///
    /// # Safety
    /// The device, state, synchronization and lifetime requirements are the
    /// same as for [`crate::fsr::FsrNativeBackend::evaluate`].
    pub unsafe fn evaluate(&mut self, list: &ID3D12GraphicsCommandList, input: &NativePcUpscaleInput<'_>) -> Result<()> {
        let state = self.runtime.state.get_mut().unwrap_or_else(|e| e.into_inner());
        let reset = input.reset || !state.evaluated;
        state.evaluated = false;
        ensure!(input.display == self.config.display, "XeSS output extent does not match the context");
        let resources = NativePcResources::prepare(input, self.config)?;
        for view in resources.textures.into_iter().flatten() {
            ensure!(
                xess_format(view.format) == xess_format(view.desc.Format),
                "XeSS does not support the requested view format"
            );
        }
        static FORMATS_SAID: AtomicBool = AtomicBool::new(false);
        if xess_format(input.color.format) != xess_format(input.output.format) && !FORMATS_SAID.swap(true, Relaxed) {
            tracing::warn!(color = ?input.color.format, output = ?input.output.format, "XeSS: the color input and output formats differ (said once)");
        }
        ensure!(input.jitter_px.into_iter().all(|axis| axis.abs() <= 0.5), "XeSS jitter is outside half a pixel");

        let api = runtime_api().context("XeSS runtime unavailable")?;
        let handle = self.runtime.handle;
        let scale = input.motion_vector_scale_px;
        if scale != state.velocity_scale {
            check("velocity scale", unsafe { (api.velocity_scale)(handle, scale[0], scale[1]) })?;
            state.velocity_scale = scale;
        }
        let multiplier = input.pre_exposure.recip();
        if multiplier != state.exposure_multiplier {
            check("pre-exposure multiplier", unsafe { (api.exposure_multiplier)(handle, multiplier) })?;
            state.exposure_multiplier = multiplier;
        }

        let params = ExecuteParams {
            color: input.color.resource.as_raw(),
            velocity: input.motion_vectors.resource.as_raw(),
            depth: input.depth.resource.as_raw(),
            exposure_scale: input.exposure.map_or(std::ptr::null_mut(), |view| view.resource.as_raw()),
            responsive_mask: std::ptr::null_mut(),
            output: input.output.resource.as_raw(),
            jitter: input.jitter_px,
            exposure: 1.0,
            reset_history: u32::from(reset),
            input: input.render,
            color_base: [0, 0],
            velocity_base: [0, 0],
            depth_base: [0, 0],
            responsive_mask_base: [0, 0],
            reserved0: [0, 0],
            output_base: [0, 0],
            descriptor_heap: std::ptr::null_mut(),
            descriptor_heap_offset: 0,
        };
        if let Some(drain) = &mut self.runtime.drain {
            drain.recorded();
        }
        let code = unsafe { resources.record(list, || (api.execute)(handle, list.as_raw(), &params)) };
        if code < SUCCESS {
            FAILED.fetch_add(1, Relaxed);
        }
        check("execution", code)?;
        state.evaluated = true;
        EVALUATED.fetch_add(1, Relaxed);
        Ok(())
    }
}

fn check(operation: &str, code: i32) -> Result<()> {
    ensure!(code >= SUCCESS, "XeSS {operation} failed ({})", result_name(code));
    Ok(())
}

/// The XeSS part of the upscaler's report line (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) -> String {
    let per = |v: &AtomicU64| v.swap(0, Relaxed) as f64 / frames;
    format!(
        "XeSS {:.2} executed, {:.2} failed; since the start {} contexts made, {} \
         destroyed, {} refused",
        per(&EVALUATED),
        per(&FAILED),
        CREATED.load(Relaxed),
        DESTROYED.load(Relaxed),
        REFUSED.load(Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_xess_quality_matches_the_shared_render_scales() {
        use NativePcUpscaleQuality::*;
        for (quality, preset, render, phases) in [
            (NativeAa, 106, [3840, 2160], 8),
            (Quality, 104, [2560, 1440], 18),
            (Balanced, 103, [2258, 1270], 24),
            (Performance, 102, [1920, 1080], 32),
            (UltraPerformance, 100, [1280, 720], 72),
        ] {
            assert_eq!(super::preset(3840.0 / render[0] as f32).0, preset);
            assert_eq!(XessNativeBackend::recommended_render_extent([3840, 2160], quality), render);
            assert_eq!(XessNativeBackend::jitter_phase_count(render[0], 3840), phases);
        }
    }


    #[test]
    fn presets_hold_the_title_ratios() {
        assert_eq!(preset(1.0).0, 106);
        assert_eq!(preset(1.5).0, 104); // quality, 2/3
        assert_eq!(preset(1.0 / 0.58).0, 102); // balanced
        assert_eq!(preset(2.0).0, 102); // performance, 1/2
        assert_eq!(preset(3.0).0, 100); // ultra performance, 1/3
    }

}