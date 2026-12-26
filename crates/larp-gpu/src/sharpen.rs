//! Sharpening of the upscaled picture, one strength for whichever upscaler
//! answers the title's (the layer's settings, [`ask`]): FSR sharpens with
//! its own RCAS, given the strength in its dispatch (`crate::fsr`); DLSS
//! has no sharpening of its own, so an NVIDIA Image Scaling pass of ours in
//! its sharpen-only mode runs on DLSS's output, in the title's list where
//! the dispatch stands. With the title's own upscaler nothing is sharpened.
//!
//! The title sharpens neither: its FidelityFX dispatch asks for none (the
//! FSR object's sharpness, 0 from its constructor), and its own sharpening
//! pass runs only below upscaler mode 2, so never with TAA2 (6) or
//! FidelityFX (7). Off
//! by default, as on the console.
//!
//! # The pass ([`record`])
//!
//! NVIDIA's sources (Image Scaling SDK 1.0.3, MIT: `nis/LICENSE.txt`),
//! unchanged, `NVSharpen` with the options NVIDIA's `NISOptimizer` gives
//! sharpening alone on its own cards (DLSS runs on no other), compiled by
//! `D3DCompile` at the first pass (`crate::host::compile`, cs_5_1; NIS's
//! HLSL 5 path takes both compilers it may be, Microsoft's and Wine's
//! vkd3d-shader). NIS reads one texture and writes another; DLSS wrote the
//! title's output, so the output's first subresource is copied into a
//! texture of ours (made for its size and format, again when they change)
//! and NIS writes from that back into the output. The output stands in the
//! unordered access layout the title hands it in:
//! it is taken to the copy's layout and back around the copy, and NIS
//! writes it there. Our texture rests in the common layout, which holds
//! the shader's read, and is taken to the copy's layout and back around
//! the copy; those barriers order the copy after the previous pass's read
//! and before this one's. Root
//! signature, pipeline and the shader-visible heap of the two views are
//! ours; the title's next draw or dispatch sets its own again
//! (`crate::draw::State::after_foreign`, as after NGX).
//!
//! The mode follows the context's FFX_HDR. With it the upscaler's output
//! is linear and scene-referred (the title's tone mapping comes after it):
//! NIS's linear HDR mode, which sharpens the square root of the luminance
//! and scales the colour by the change, never below 0, and with no clamp
//! (its clamp, at 12.5, would cut the highlights the tone mapping has yet
//! to compress). Without it the input is in [0, 1], as FSR takes it: the
//! SDR mode, which adds the change to each channel, clamped to [0, 1].
//! Not known: where the title's unexposed values lie against the scale
//! NIS's linear mode is tuned for (1.0 is 80 nits, 12.5 is 1000); its edge
//! threshold and its luminance ramp are absolute, its correction relative.
//!
//! A failure (the compiler, the host's objects, a format the host cannot
//! sample or store) is said once and gives the pass up for the run: the
//! picture stays as DLSS made it.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::barriers::{ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS};
use crate::host::HostList;

/// The strength asked for, 0 (off) to 1, as an `f32`'s bits.
static ASKED: AtomicU32 = AtomicU32::new(0);

/// Asks for a strength, 0 (off) to 1; taken at the next dispatch.
pub fn ask(strength: f64) {
    let s = if strength.is_finite() { strength.clamp(0.0, 1.0) as f32 } else { 0.0 };
    ASKED.store(s.to_bits(), Relaxed);
}

/// The strength asked for, 0 (off) to 1.
pub fn strength() -> f32 {
    f32::from_bits(ASKED.load(Relaxed))
}

fn enabled_strength(strength: f32) -> Option<f32> {
    (strength.is_finite() && strength > 0.0).then(|| strength.min(1.0))
}

/// Which post-DLSS compute sharpener runs when `strength() > 0.0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    /// NVIDIA Image Scaling sharpen-only pass, selectable via `LARP_SHARPEN_MODE=nis`.
    Nis = 0,
    /// AMD FidelityFX Contrast Adaptive Sharpening (CAS; default).
    Cas = 1,
}

impl Mode {
    fn label(self) -> &'static str {
        match self {
            Mode::Nis => "NVIDIA Image Scaling",
            Mode::Cas => "FidelityFX CAS",
        }
    }
}

/// Sentinel for `MODE_STATE` before startup environment variables are resolved.
const MODE_UNSET: u8 = u8::MAX;
static MODE_STATE: AtomicU8 = AtomicU8::new(MODE_UNSET);
static DEFAULT_MODE: OnceLock<Mode> = OnceLock::new();

fn parse_mode_name(value: &str) -> Option<Mode> {
    match value.trim().to_ascii_lowercase().as_str() {
        "cas" | "fidelityfx" | "ffx" | "default" | "auto" => Some(Mode::Cas),
        "nis" | "nvidia" => Some(Mode::Nis),
        _ => None,
    }
}

fn parse_cas_flag(value: &str) -> Option<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

#[doc(hidden)]
pub fn resolve_mode(sharpen_mode: Option<&str>, cas_sharpen: Option<&str>) -> Mode {
    if let Some(mode) = sharpen_mode.and_then(parse_mode_name) {
        return mode;
    }
    if let Some(cas) = cas_sharpen.and_then(parse_cas_flag) {
        return if cas { Mode::Cas } else { Mode::Nis };
    }
    Mode::Cas
}

fn default_mode() -> Mode {
    *DEFAULT_MODE.get_or_init(|| {
        resolve_mode(
            std::env::var("LARP_SHARPEN_MODE").ok().as_deref(),
            std::env::var("LARP_CAS_SHARPEN").ok().as_deref(),
        )
    })
}

/// Current post-DLSS sharpening mode (`Mode::Cas` by default unless `LARP_SHARPEN_MODE=nis`
/// or `LARP_CAS_SHARPEN=0` is set, or switched via [`set_mode`]).
pub fn mode() -> Mode {
    let raw = MODE_STATE.load(Relaxed);
    match raw {
        0 => Mode::Nis,
        1 => Mode::Cas,
        _ => {
            let def = default_mode();
            let _ = MODE_STATE.compare_exchange(MODE_UNSET, def as u8, Relaxed, Relaxed);
            def
        }
    }
}

/// Switches the post-DLSS sharpening backend at runtime; taken at the next dispatch.
pub fn set_mode(mode: Mode) {
    let _ = default_mode();
    MODE_STATE.store(mode as u8, Relaxed);
}

/// Sets the post-DLSS sharpening backend by name (`"cas"`, `"nis"`), or resets to startup default on `None`.
pub fn ask_mode(name: Option<&str>) {
    let def = default_mode();
    let next = match name {
        Some(n) => parse_mode_name(n).unwrap_or(def),
        None => def,
    };
    MODE_STATE.store(next as u8, Relaxed);
}

const NIS_MAIN: &str = include_str!("nis/NIS_Main.hlsl");
const NIS_SCALER: &str = include_str!("nis/NIS_Scaler.h");
const CAS_MAIN: &str = include_str!("cas/CAS_Main.hlsl");

/// `NISOptimizer` (`NIS_Config.h`) for sharpening alone on NVIDIA's cards:
/// 32 by 32 pixels to a group of 128 threads.
const BLOCK: u32 = 32;
const THREADS: u32 = 128;

/// FidelityFX CAS compute thread-group size (`[numthreads(8, 8, 1)]`).
const CAS_BLOCK: u32 = 8;

/// Views in our heap, used as a ring: a pass writes two (our texture's
/// shader view, the output's unordered access view), which last until its
/// list has run.
const VIEWS: u32 = 64;

/// The first subresource, as a barrier's range.
const FIRST: [u32; 6] = [0; 6];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scope {
    Shared,
    Backend(Mode),
}

struct Failures {
    shared: OnceLock<String>,
    backends: [OnceLock<String>; 2],
}

impl Failures {
    const fn new() -> Self {
        Self { shared: OnceLock::new(), backends: [OnceLock::new(), OnceLock::new()] }
    }

    fn give_up(&self, scope: Scope, why: String) -> bool {
        match scope {
            Scope::Shared => self.shared.set(why).is_ok(),
            Scope::Backend(mode) => self.backends[mode as usize].set(why).is_ok(),
        }
    }

    fn blocking(&self, mode: Mode) -> Option<&str> {
        self.shared.get().or_else(|| self.backends[mode as usize].get()).map(String::as_str)
    }
}

static FAILURES: Failures = Failures::new();
/// The frame of the last DLSS evaluation ([`record`]; 0: none yet) and
/// whether it was HDR.
static LAST_DLSS: AtomicU64 = AtomicU64::new(0);
static COPY_ONLY: AtomicBool = AtomicBool::new(false);
static DIRECT_PASSES: AtomicU64 = AtomicU64::new(0);
static HDR: AtomicBool = AtomicBool::new(false);
/// Passes recorded since the last report; copies of the output made since
/// the start.
static PASSES: AtomicU64 = AtomicU64::new(0);
static MADE: AtomicU64 = AtomicU64::new(0);

fn give_up(scope: Scope, why: String) {
    if FAILURES.give_up(scope, why.clone()) {
        match scope {
            Scope::Shared => {
                tracing::warn!("sharpening: given up for the run; DLSS's picture is not sharpened: {why}");
            }
            Scope::Backend(mode) => tracing::warn!(
                "sharpening: {} given up for the run; DLSS's picture is not sharpened by it: {why}",
                mode.label()
            ),
        }
    }
}

/// `NISConfig` (`NIS_Config.h`), the shader's constants in their order
/// (read by the shader alone, from the bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct Config {
    detect_ratio: f32,
    detect_thres: f32,
    min_contrast_ratio: f32,
    ratio_norm: f32,
    contrast_boost: f32,
    eps: f32,
    sharp_start_y: f32,
    sharp_scale_y: f32,
    sharp_strength_min: f32,
    sharp_strength_scale: f32,
    sharp_limit_min: f32,
    sharp_limit_scale: f32,
    scale: [f32; 2],
    dst_norm: [f32; 2],
    src_norm: [f32; 2],
    input_viewport: [u32; 4],
    output_viewport: [u32; 4],
    reserved: [f32; 2],
}

/// The constants' 32-bit values.
const CONSTANTS: u32 = (size_of::<Config>() / 4) as u32;
const _: () = assert!(CONSTANTS == 28);

/// `NVSharpenUpdateConfig` (`NIS_Config.h`) for the whole of a `width` x
/// `height` texture, sharpness `sharpness`, linear HDR (`hdr`) or SDR.
fn config(sharpness: f32, width: u32, height: u32, hdr: bool) -> Config {
    let slider = sharpness.clamp(0.0, 1.0) - 0.5;
    // Different scales below and above the middle: 0 sharpens nothing, 1
    // not too much.
    let (max_scale, min_scale, limit_scale) = if slider >= 0.0 { (1.25, 1.25, 1.25) } else { (1.75, 1.0, 1.0) };
    let (detect_thres, min_contrast, max_contrast, start_y, end_y) =
        if hdr { (32.0 / 1024.0, 1.5, 5.0, 0.3, 0.5) } else { (64.0 / 1024.0, 2.0, 10.0, 0.45, 0.9) };
    let (strength_min, strength_max, limit_min, limit_max) = if hdr {
        (
            (0.4 + slider * min_scale * 1.1f32).max(0.0),
            2.2 + slider * max_scale * 1.8,
            (0.10 + slider * limit_scale * 0.28f32).max(0.06),
            0.6 + slider * limit_scale * 0.6,
        )
    } else {
        (
            (0.4 + slider * min_scale * 1.2f32).max(0.0),
            1.6 + slider * max_scale * 1.8,
            (0.14 + slider * limit_scale * 0.32f32).max(0.1),
            0.5 + slider * limit_scale * 0.6,
        )
    };
    let norm = [1.0 / width as f32, 1.0 / height as f32];
    Config {
        detect_ratio: 2.0 * 1127.0 / 1024.0,
        detect_thres,
        min_contrast_ratio: min_contrast,
        ratio_norm: 1.0 / (max_contrast - min_contrast),
        contrast_boost: 1.0,
        eps: 1.0 / 255.0,
        sharp_start_y: start_y,
        sharp_scale_y: 1.0 / (end_y - start_y),
        sharp_strength_min: strength_min,
        sharp_strength_scale: strength_max - strength_min,
        sharp_limit_min: limit_min,
        sharp_limit_scale: limit_max - limit_min,
        scale: [1.0, 1.0],
        dst_norm: norm,
        src_norm: norm,
        input_viewport: [0, 0, width, height],
        output_viewport: [0, 0, width, height],
        reserved: [0.0; 2],
    }
}

/// The shader's source: NIS's options ahead of its main file, its header
/// in the place the main file includes it.
fn source(hdr: bool) -> String {
    let options = format!(
        "#define NIS_SCALER 0\n#define NIS_HDR_MODE {}\n#define NIS_CLAMP_OUTPUT {}\n#define NIS_BLOCK_WIDTH {BLOCK}\n\
         #define NIS_BLOCK_HEIGHT {BLOCK}\n#define NIS_THREAD_GROUP_SIZE {THREADS}\n",
        u8::from(hdr),
        u8::from(!hdr)
    );
    options + &NIS_MAIN.replacen("#include \"NIS_Scaler.h\"", NIS_SCALER, 1)
}

/// `CasConfig` root constants for `cas/CAS_Main.hlsl` (`register(b0)`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct CasConfig {
    width: u32,
    height: u32,
    sharpness: f32,
    hdr_mode: u32,
}

const CAS_CONSTANTS: u32 = (size_of::<CasConfig>() / 4) as u32;
const _: () = assert!(CAS_CONSTANTS == 4);

fn cas_config(sharpness: f32, width: u32, height: u32, hdr: bool) -> CasConfig {
    CasConfig {
        width,
        height,
        sharpness: if sharpness.is_finite() { sharpness.clamp(0.0, 1.0) } else { 0.0 },
        hdr_mode: u32::from(hdr),
    }
}

fn cas_source(hdr: bool) -> String {
    format!("#define CAS_HDR_MODE {}\n{CAS_MAIN}", u8::from(hdr))
}

/// What the pass records with: the heap of its views, the root signature,
/// a pipeline for each mode (SDR, linear HDR; made at its first pass, None
/// if it could not be), and our texture.
struct Pass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    backends: [Backend; 2],
    copy: Mutex<Option<Scratch>>,
}

#[derive(Clone)]
struct Scratch {
    texture: ID3D12Resource,
    desc: D3D12_RESOURCE_DESC,
    requested: bool,
    direct: bool,
}

pub(crate) fn prewarm(hdr: bool) -> bool {
    let mode = mode();
    if strength() <= 0.0 || FAILURES.blocking(mode).is_some() {
        return false;
    }
    let Some(host) = crate::host::host_if_initialized() else { return false };
    pass(&host.device).and_then(|p| p.backends[mode as usize].ready(&host.device, mode, hdr)).is_some()
}

pub(crate) fn prewarm_in_background(hdr: bool) {
    static STARTED: [AtomicBool; 2] = [AtomicBool::new(false), AtomicBool::new(false)];
    if strength() <= 0.0 || STARTED[usize::from(hdr)].swap(true, Relaxed) {
        return;
    }
    let spawned = std::thread::Builder::new().name("larp-sharpen-prewarm".into()).spawn(move || {
        let began = std::time::Instant::now();
        let ready = prewarm(hdr);
        tracing::info!(ready, hdr, ms = began.elapsed().as_millis() as u64, "sharpening: pipeline prepared ahead of the first pass");
    });
    if spawned.is_err() {
        STARTED[usize::from(hdr)].store(false, Relaxed);
    }
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| Pass::new(device).map_err(|e| give_up(Scope::Shared, format!("its heap ({e})"))).ok())
        .as_ref()
}

struct Backend {
    root: OnceLock<Option<ID3D12RootSignature>>,
    pipelines: [OnceLock<Option<ID3D12PipelineState>>; 2],
}

impl Backend {
    const fn new() -> Self {
        Self { root: OnceLock::new(), pipelines: [OnceLock::new(), OnceLock::new()] }
    }

    fn ready(
        &self,
        device: &ID3D12Device,
        mode: Mode,
        hdr: bool,
    ) -> Option<(&ID3D12RootSignature, &ID3D12PipelineState)> {
        let root = self
            .root
            .get_or_init(|| {
                let made = root_signature(device, mode);
                made.map_err(|e| give_up(Scope::Backend(mode), format!("its root signature ({e})"))).ok()
            })
            .as_ref()?;
        let pipeline = self.pipelines[usize::from(hdr)]
            .get_or_init(|| {
                let made = make(device, root, mode, hdr);
                made.map_err(|e| give_up(Scope::Backend(mode), format!("its pipeline, HDR {hdr} ({e})"))).ok()
            })
            .as_ref()?;
        Some((root, pipeline))
    }
}

fn root_signature_blob(mode: Mode) -> windows::core::Result<windows::Win32::Graphics::Direct3D::ID3DBlob> {
    let range = |kind, at| D3D12_DESCRIPTOR_RANGE {
        RangeType: kind,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: at,
    };
    // t0, then u0.
    let ranges = [range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0), range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1)];
    let constants = match mode {
        Mode::Nis => CONSTANTS,
        Mode::Cas => CAS_CONSTANTS,
    };
    let params = [
        crate::host::root_param_constants(0, constants),
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: ranges.len() as u32,
                    pDescriptorRanges: ranges.as_ptr(),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    // s0: NIS's `samplerLinearClamp`.
    let sampler = D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        MaxLOD: f32::MAX,
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        ..Default::default()
    };
    let samplers: &[D3D12_STATIC_SAMPLER_DESC] = match mode {
        Mode::Nis => std::slice::from_ref(&sampler),
        Mode::Cas => &[],
    };
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        NumStaticSamplers: samplers.len() as u32,
        pStaticSamplers: if samplers.is_empty() { std::ptr::null() } else { samplers.as_ptr() },
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
    // SAFETY: the description points at the live parameters, ranges and
    // sampler; the blob's bytes are used before it is dropped; plain
    // heap creation and queries.
    unsafe { D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)? };
    blob.ok_or_else(windows::core::Error::empty)
}

fn root_signature(device: &ID3D12Device, mode: Mode) -> windows::core::Result<ID3D12RootSignature> {
    let blob = root_signature_blob(mode)?;
    unsafe {
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

fn make(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    mode: Mode,
    hdr: bool,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::s;
    let text = match mode {
        Mode::Nis => source(hdr),
        Mode::Cas => cas_source(hdr),
    };
    let code = crate::host::compile(&text, s!("main"), s!("cs_5_1"))?;
    // SAFETY: the description points at the live code and root
    // signature through the call.
    unsafe {
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        })
    }
}

impl Pass {
    fn new(device: &ID3D12Device) -> windows::core::Result<Pass> {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        unsafe {
            let views: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: VIEWS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            Ok(Pass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                backends: [Backend::new(), Backend::new()],
                copy: Mutex::new(None),
            })
        }
    }

    fn write_views(
        &self,
        device: &ID3D12Device,
        slot: u32,
        input: &ID3D12Resource,
        output: &ID3D12Resource,
        format: DXGI_FORMAT,
    ) {
        let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.cpu + ((slot + at) * self.step) as usize };
        let read = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
            },
        };
        let write = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
        };
        unsafe {
            device.CreateShaderResourceView(input, Some(&read), cpu(0));
            device.CreateUnorderedAccessView(output, None::<&ID3D12Resource>, Some(&write), cpu(1));
        }
        crate::shows::wrote(cpu(0), Some(input), "as sharpener's view of its input");
        crate::shows::wrote(cpu(1), Some(output), "as sharpener's view of the upscaled picture");
    }

    fn input(&self, device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC, hdr: bool, mode: Mode, direct: bool) -> Option<Scratch> {
        let mut copy = self.copy.lock().unwrap_or_else(|e| e.into_inner());
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.DepthOrArraySize != 1 || desc.SampleDesc.Count != 1 {
            give_up(Scope::Shared, format!("the output is no plain 2D texture ({desc:?})"));
            return None;
        }
        if let Some(c) = copy.as_ref() {
            let d = c.desc;
            if c.requested == direct && (d.Width, d.Height, d.Format) == (desc.Width, desc.Height, desc.Format) {
                return Some(c.clone());
            }
        }
        if !usable(device, desc.Format) {
            give_up(
                Scope::Shared,
                format!("the output's format {} cannot be sampled and stored by shaders on this host", desc.Format.0),
            );
            return None;
        }
        let made_desc = D3D12_RESOURCE_DESC {
            MipLevels: 1,
            Alignment: 0,
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..*desc
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let create = |writable: bool| -> windows::core::Result<ID3D12Resource> {
            let mut d = made_desc;
            let initial = if writable {
                d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
            } else {
                D3D12_RESOURCE_STATE_COMMON
            };
            let mut made: Option<ID3D12Resource> = None;
            unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, initial, None, &mut made) }?;
            made.ok_or_else(windows::core::Error::empty)
        };
        let (made, writable) = match direct.then(|| create(true)) {
            Some(Ok(t)) => (t, true),
            _ => match create(false) {
                Ok(t) => (t, false),
                Err(result) => {
                    give_up(
                        Scope::Shared,
                        format!("a copy of the output ({}x{}, format {}: {result:?})", desc.Width, desc.Height, desc.Format.0),
                    );
                    return None;
                }
            },
        };
        crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &made);
        crate::residency::set_resource(device, &made, crate::residency::Priority::Critical);
        MADE.fetch_add(1, Relaxed);
        tracing::info!(
            size = format_args!("{}x{}", desc.Width, desc.Height),
            format = desc.Format.0,
            mode = if hdr { "linear HDR" } else { "SDR" },
            strength = strength(),
            direct_ngx_output = writable,
            "sharpening: {} on DLSS's picture; its input made for the output's size and format",
            mode.label()
        );
        let input = Scratch { texture: made, desc: made_desc, requested: direct, direct: writable };
        *copy = Some(input.clone());
        Some(input)
    }
}

/// Whether shaders on the host can sample `format` and store to it through
/// a typed unordered access view.
fn usable(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut support).cast(), size_of_val(&support) as u32)
    };
    asked.is_ok()
        && support.Support1.0 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE.0 != 0
        && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
        && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0
}

fn full_output(desc: &D3D12_RESOURCE_DESC, upscale: [u32; 2]) -> bool {
    desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.Format == DXGI_FORMAT_R16G16B16A16_FLOAT
        && desc.MipLevels == 1
        && desc.DepthOrArraySize == 1
        && desc.SampleDesc.Count == 1
        && desc.SampleDesc.Quality == 0
        && desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
        && desc.Width == u64::from(upscale[0])
        && desc.Height == upscale[1]
}

#[derive(Clone, Copy)]
struct Route {
    allowed: bool,
    hdr: bool,
    renodx: bool,
    copy_only: bool,
    nvidia: bool,
}

fn direct_output(desc: &D3D12_RESOURCE_DESC, upscale: [u32; 2], route: Route) -> bool {
    route.allowed && !route.hdr && !route.renodx && !route.copy_only && route.nvidia && full_output(desc, upscale)
}

struct Prepared {
    device: &'static ID3D12Device,
    pass: &'static Pass,
    mode: Mode,
    root: &'static ID3D12RootSignature,
    pipeline: &'static ID3D12PipelineState,
    input: Scratch,
    desc: D3D12_RESOURCE_DESC,
    strength: f32,
}

pub(crate) struct Output {
    title: *mut c_void,
    hdr: bool,
    prepared: Option<Prepared>,
}

pub(crate) fn prepare(list: &HostList, title: *mut c_void, upscale: [u32; 2], hdr: bool, allow_direct: bool) -> Output {
    prepare_with_strength(list, title, upscale, hdr, allow_direct, strength())
}

/// Prepares post-upscale sharpening with the explicit strength from a PC frame.
pub(crate) fn prepare_with_strength(
    list: &HostList,
    title: *mut c_void,
    upscale: [u32; 2],
    hdr: bool,
    allow_direct: bool,
    strength: f32,
) -> Output {
    let prepared = (|| {
        let strength = enabled_strength(strength)?;
        let mode = mode();
        if FAILURES.blocking(mode).is_some() {
            return None;
        }
        let output = unsafe { ID3D12Resource::from_raw_borrowed(&title) }?;
        let host = crate::host::host()?;
        let device = &host.device;
        let pass = pass(device)?;
        let (root, pipeline) = pass.backends[mode as usize].ready(device, mode, hdr)?;
        // SAFETY: a live resource.
        let desc = unsafe { output.GetDesc() };
        let route = Route {
            allowed: allow_direct,
            hdr,
            renodx: crate::tonemap::wanted(),
            copy_only: COPY_ONLY.load(Relaxed),
            nvidia: host.nvidia_driver_version().is_some(),
        };
        let input = pass.input(device, &desc, hdr, mode, direct_output(&desc, upscale, route))?;
        list.keep(&input.texture);
        Some(Prepared { device, pass, mode, root, pipeline, input, desc, strength })
    })();
    Output { title, hdr, prepared }
}

impl Output {
    fn direct(&self) -> Option<&ID3D12Resource> {
        self.prepared.as_ref().map(|p| &p.input).filter(|i| i.direct).map(|i| &i.texture)
    }

    pub(crate) fn evaluate<R>(&self, list: &HostList, eval: impl FnOnce(*mut c_void) -> Option<R>) -> Option<R> {
        let Some(input) = self.direct() else {
            return eval(self.title);
        };
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        unsafe { list.list().ResourceBarrier(&[crate::host::transition(input, read, write)]) };
        let result = eval(input.as_raw());
        unsafe { list.list().ResourceBarrier(&[crate::host::transition(input, write, read)]) };
        if result.is_none() && !COPY_ONLY.swap(true, Relaxed) {
            tracing::warn!("sharpening: NGX evaluation into the pass input failed; the copy path is used from now on");
        }
        result
    }
}

pub(crate) fn record(list: &HostList, state: &mut crate::draw::State, target: Output) {
    LAST_DLSS.store(crate::frame::current().max(1), Relaxed);
    HDR.store(target.hdr, Relaxed);
    let Output { title, hdr, prepared } = target;
    let Some(Prepared { device, pass, mode, root, pipeline, input, desc, strength }) = prepared else { return };
    let Some(output) = (unsafe { ID3D12Resource::from_raw_borrowed(&title) }) else { return };
    let direct = input.direct;
    let copy = input.texture;
    let (width, height) = (desc.Width as u32, desc.Height);
    let nis_constants = config(strength, width, height, hdr);
    let cas_constants = cas_config(strength, width, height, hdr);
    let slot = pass.next.fetch_add(1, Relaxed) % (VIEWS / 2) * 2;
    let location = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    match mode {
        Mode::Nis => crate::cardzones::own(list, "layer: NIS sharpening of DLSS's picture"),
        Mode::Cas => crate::cardzones::own(list, "layer: FidelityFX CAS sharpening of DLSS's picture"),
    }
    #[cfg(feature = "diagnostics")]
    list.note_op(|| match mode {
        Mode::Nis => format!("NIS sharpening (ours): direct NGX output {direct}"),
        Mode::Cas => format!("FidelityFX CAS sharpening (ours): direct NGX output {direct}"),
    });
    let l = list.list();
    // SAFETY: an open list; slots of our heap; the output, live, and our
    // texture, which the list keeps; our heap, root signature and pipeline,
    // live as long as the process; constants of the root signature's count.
    list.foreign(|| unsafe {
        pass.write_views(device, slot, &copy, output, desc.Format);
        if !direct {
            let [output_there, output_back] =
                crate::barriers::around(output, FIRST, LAYOUT_UNORDERED_ACCESS, ACCESS_COPY_SOURCE);
            let [copy_there, copy_back] = crate::barriers::around(&copy, FIRST, LAYOUT_COMMON, ACCESS_COPY_DEST);
            crate::barriers::record_textures_q(l, &[output_there, copy_there], list.is_compute());
            l.CopyTextureRegion(&location(&copy), 0, 0, 0, &location(output), None);
            crate::barriers::record_textures_q(l, &[output_back, copy_back], list.is_compute());
        }
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        let table = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu + u64::from(slot * pass.step) };
        l.SetComputeRootSignature(root);
        l.SetPipelineState(pipeline);
        let (backend, block) = match mode {
            Mode::Nis => {
                l.SetComputeRoot32BitConstants(0, CONSTANTS, (&raw const nis_constants).cast(), 0);
                ("nis", BLOCK)
            }
            Mode::Cas => {
                l.SetComputeRoot32BitConstants(0, CAS_CONSTANTS, (&raw const cas_constants).cast(), 0);
                ("cas", CAS_BLOCK)
            }
        };
        l.SetComputeRootDescriptorTable(1, table);
        let dims = [width, height];
        crate::mini_pix::record_upscaler(list, backend, dims, dims, || {
            l.Dispatch(width.div_ceil(block), height.div_ceil(block), 1);
        });
    });
    state.after_foreign(list);
    PASSES.fetch_add(1, Relaxed);
    DIRECT_PASSES.fetch_add(u64::from(direct), Relaxed);
}

/// For the settings menu: which sharpener runs, or why none.
pub fn status() -> String {
    if strength() <= 0.0 {
        return larp_core::i18n::text("status.sharpen_off").to_owned();
    }
    let active_mode = mode();
    if let Some(why) = FAILURES.blocking(active_mode) {
        return match active_mode {
            Mode::Nis => larp_core::i18n::format("status.sharpen_nis_failed", &[&why]),
            Mode::Cas => format!("FidelityFX CAS failed ({why})"),
        };
    }
    match crate::dlss::upscaler() {
        crate::dlss::DLSS if LAST_DLSS.load(Relaxed) != 0 => {
            let range = if HDR.load(Relaxed) {
                larp_core::i18n::text("status.sharpen_mode_hdr")
            } else {
                "SDR"
            };
            match active_mode {
                Mode::Nis => larp_core::i18n::format("status.sharpen_nis_mode", &[&range]),
                Mode::Cas => format!("FidelityFX CAS ({range})"),
            }
        }
        crate::dlss::DLSS => match active_mode {
            Mode::Nis => larp_core::i18n::text("status.sharpen_nis").to_owned(),
            Mode::Cas => "FidelityFX CAS (DLSS)".to_owned(),
        },
        crate::dlss::FSR => larp_core::i18n::text("status.sharpen_fsr").to_owned(),
        _ => larp_core::i18n::text("status.sharpen_title_unsupported").to_owned(),
    }
}

/// The report's line (diagnostics builds), once DLSS has evaluated.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if LAST_DLSS.load(Relaxed) == 0 {
        return;
    }
    tracing::debug!(
        "  sharpening ({} on DLSS's picture) per frame: {:.2} passes, {:.2} on NGX's direct output; strength {:.2}; \
         since the start {} inputs made{}",
        mode().label(),
        PASSES.swap(0, Relaxed) as f64 / frames,
        DIRECT_PASSES.swap(0, Relaxed) as f64 / frames,
        strength(),
        MADE.load(Relaxed),
        FAILURES.blocking(mode()).map_or(String::new(), |why| format!("; given up: {why}")),
    );
}

#[cfg(test)]
mod tests {
    use windows::core::s;

    use super::{NIS_MAIN, NIS_SCALER, source};

    #[test]
    fn post_upscale_sharpening_skips_disabled_strength() {
        for disabled in [0.0, -0.0, -0.25, f32::NAN, f32::INFINITY] {
            assert_eq!(super::enabled_strength(disabled), None);
        }
        assert_eq!(super::enabled_strength(0.5), Some(0.5));
        assert_eq!(super::enabled_strength(2.0), Some(1.0));
    }

    const FP16_MAX: f32 = 65504.0;
    const HDR_COMPRESSION_FACTOR: f32 = 0.282_842_712;

    #[test]
    fn sharpen_views_do_not_hold_the_output() {
        use super::Pass;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC};

        let device = crate::fsr::test_pc_device().expect("D3D12 adapter for the sharpening refcount probe");
        let pass = Pass::new(&device).unwrap();
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 32,
            Height: 32,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let make_texture = || {
            let mut texture: Option<ID3D12Resource> = None;
            unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut texture,
                )
            }.unwrap();
            texture.unwrap()
        };

        let input = make_texture();
        let output = make_texture();
        assert_eq!(crate::host::references(&output), 1);
        pass.write_views(&device, 0, &input, &output, desc.Format);
        assert_eq!(crate::host::references(&output), 1, "sharpening retained the title output");
    }

    fn scaler_source(hdr: bool) -> String {
        let options = format!(
            "#define NIS_SCALER 1\n#define NIS_HDR_MODE {}\n#define NIS_CLAMP_OUTPUT {}\n",
            u8::from(hdr),
            u8::from(!hdr)
        );
        options + &NIS_MAIN.replacen("#include \"NIS_Scaler.h\"", NIS_SCALER, 1)
    }

    fn sanitize_finite_non_neg(v: f32) -> f32 {
        if v.is_finite() { v.clamp(0.0, FP16_MAX) } else { 0.0 }
    }

    fn sanitize_finite_linear(v: f32) -> f32 {
        if v.is_finite() { v.clamp(-FP16_MAX, FP16_MAX) } else { 0.0 }
    }

    fn sanitize_finite_gain(v: f32) -> f32 {
        if v.is_finite() { v.max(0.0) } else { 1.0 }
    }

    fn sanitize_linear_rgb(rgb: [f32; 3]) -> [f32; 3] {
        rgb.map(sanitize_finite_linear)
    }

    fn scale_and_clamp_linear_rgb(rgb: [f32; 3], corr: f32) -> [f32; 3] {
        let gain = sanitize_finite_gain(corr);
        sanitize_linear_rgb(rgb.map(|c| c * gain))
    }

    fn get_y_linear(rgb: [f32; 3]) -> f32 {
        0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    }

    fn get_y_linear_hdr(rgb: [f32; 3]) -> f32 {
        let safe = sanitize_linear_rgb(rgb);
        get_y_linear(safe).max(0.0).sqrt() * HDR_COMPRESSION_FACTOR
    }

    fn nvsharpen_linear_hdr(rgb: [f32; 3], old_y: f32, usm_y: f32) -> ([f32; 3], f32) {
        let safe = sanitize_linear_rgb(rgb);
        let k_eps = 1e-4 * HDR_COMPRESSION_FACTOR * HDR_COMPRESSION_FACTOR;
        let new_y = sanitize_finite_non_neg(old_y + usm_y);
        let old_y = sanitize_finite_non_neg(old_y);
        let corr = (new_y * new_y + k_eps) / (old_y * old_y + k_eps);
        (scale_and_clamp_linear_rgb(safe, corr), corr)
    }

    fn nvscaler_linear_hdr(rgb: [f32; 3], op_y: f32) -> ([f32; 3], f32) {
        let safe = sanitize_linear_rgb(rgb);
        let k_eps = 1e-4;
        let k_norm = 1.0 / HDR_COMPRESSION_FACTOR;
        let op_yn = sanitize_finite_non_neg(op_y) * k_norm;
        let corr = (op_yn * op_yn + k_eps) / (get_y_linear(safe).max(0.0) + k_eps);
        (scale_and_clamp_linear_rgb(safe, corr), corr)
    }

    fn section_between<'a>(text: &'a str, start: &str, end: &str) -> &'a str {
        let (_, tail) = text.split_once(start).unwrap_or_else(|| panic!("missing start: {start}"));
        let (body, _) = tail.split_once(end).unwrap_or_else(|| panic!("missing end: {end}"));
        body
    }

    #[test]
    fn nis_variants_compile_in_sdr_and_linear_hdr_modes() {
        for (name, src) in [
            ("NVSharpen SDR", source(false)),
            ("NVSharpen linear HDR", source(true)),
            ("NVScaler SDR", scaler_source(false)),
            ("NVScaler linear HDR", scaler_source(true)),
        ] {
            let bytecode = crate::host::compile(&src, s!("main"), s!("cs_5_1"))
                .unwrap_or_else(|e| panic!("{name} failed to compile: {e}"));
            assert!(!bytecode.is_empty(), "{name} produced empty DXBC");
        }
    }

    #[test]
    fn nis_linear_hdr_shader_source_contract() {
        assert!(source(false).starts_with(
            "#define NIS_SCALER 0\n#define NIS_HDR_MODE 0\n#define NIS_CLAMP_OUTPUT 1\n"
        ));
        assert!(source(true).starts_with(
            "#define NIS_SCALER 0\n#define NIS_HDR_MODE 1\n#define NIS_CLAMP_OUTPUT 0\n"
        ));

        let is_finite = section_between(NIS_SCALER, "NVB isFiniteNVF(NVF v)", "NVF sanitizeFiniteNonNeg");
        assert!(is_finite.contains("0x7f800000u"));
        assert!(is_finite.contains("!isnan(v) && !isinf(v)"));

        let sanitize_linear =
            section_between(NIS_SCALER, "NVF sanitizeFiniteLinear(NVF v)", "NVF sanitizeFiniteGain");
        assert!(sanitize_linear.contains("isFiniteNVF(v)"));
        assert!(sanitize_linear.contains("-65504.0f"));
        assert!(sanitize_linear.contains("65504.0f"));

        let sanitize_rgb = section_between(
            NIS_SCALER,
            "NVF3 sanitizeLinearRGB(NVF3 rgba)",
            "NVF3 scaleAndClampLinearRGB",
        );
        assert!(sanitize_rgb.contains("sanitizeFiniteLinear("));
        assert!(!sanitize_rgb.contains("sanitizeFiniteNonNeg("));

        let scale_clamp = section_between(
            NIS_SCALER,
            "NVF3 scaleAndClampLinearRGB(NVF3 rgba, NVF corr)",
            "NVF getY(NVF3 rgba)",
        );
        assert!(scale_clamp.contains("sanitizeLinearRGB(rgba * sanitizeFiniteGain(corr))"));
        assert!(!scale_clamp.contains("NVF3(0.0f, 0.0f, 0.0f)"));

        let get_y = section_between(NIS_SCALER, "NVF getY(NVF3 rgba)", "NVF getYLinear(NVF3 rgba)");
        let get_y_hdr = section_between(get_y, "#elif NIS_HDR_MODE == NIS_HDR_MODE_LINEAR", "#else");
        assert!(get_y_hdr.contains("rgba = sanitizeLinearRGB(rgba);"));
        assert!(get_y_hdr.contains("sqrt(max("));

        let nvscaler = section_between(NIS_SCALER, "void NVScaler(", "void NVSharpen(");
        let nvscaler_hdr =
            section_between(nvscaler, "#if NIS_HDR_MODE == NIS_HDR_MODE_LINEAR", "#else");
        assert!(nvscaler_hdr.contains("op.xyz = sanitizeLinearRGB(op.xyz);"));
        assert!(nvscaler_hdr.contains("scaleAndClampLinearRGB(op.xyz, corr);"));
        assert!(!nvscaler_hdr.contains("4.0f"));

        let (_, nvsharpen) = NIS_SCALER.split_once("void NVSharpen(").expect("NVSharpen present");
        let nvsharpen_hdr =
            section_between(nvsharpen, "#if NIS_HDR_MODE == NIS_HDR_MODE_LINEAR", "#else");
        assert!(nvsharpen_hdr.contains("op.xyz = sanitizeLinearRGB(op.xyz);"));
        assert!(nvsharpen_hdr.contains("scaleAndClampLinearRGB(op.xyz, corr);"));
        assert!(!nvsharpen_hdr.contains("4.0f"));
    }

    #[test]
    fn preserves_negative_linear_rgb_and_unclamped_hdr_gain_while_sanitizing_nonfinite() {
        // Negative wide-gamut / TAA ringing channels retain their sign in RGB and luma weighting.
        let negative_channel = [-0.25, 0.5, 0.1];
        assert_eq!(sanitize_linear_rgb(negative_channel), negative_channel);
        let expected_y = (0.2126 * -0.25_f32 + 0.7152 * 0.5 + 0.0722 * 0.1).sqrt()
            * HDR_COMPRESSION_FACTOR;
        assert!((get_y_linear_hdr(negative_channel) - expected_y).abs() < 1e-6);

        // Net-negative luminance clamps only inside sqrt() without zeroing the RGB channels.
        let net_negative = [-0.5, 0.05, 0.0];
        assert_eq!(sanitize_linear_rgb(net_negative), net_negative);
        assert_eq!(get_y_linear_hdr(net_negative), 0.0);
        let (scaled_neg, _) = nvsharpen_linear_hdr(net_negative, 0.0, 0.25);
        assert!(scaled_neg[0] < -0.5, "negative channel lost its sign: {scaled_neg:?}");
        assert!(scaled_neg.iter().all(|c| c.is_finite() && (-FP16_MAX..=FP16_MAX).contains(c)));

        // Dim pixel next to bright edge legitimately needs corr > 4.0.
        let dim_rgb = [0.001, 0.001, 0.001];
        let old_y = get_y_linear_hdr(dim_rgb);
        let target_y = get_y_linear_hdr([1.0, 1.0, 1.0]);
        let (sharpened, sharpen_corr) = nvsharpen_linear_hdr(dim_rgb, old_y, target_y - old_y);
        assert!(sharpen_corr > 4.0, "expected corr > 4.0, got {sharpen_corr}");
        assert!(sharpened[0] > 0.5, "expected unclipped HDR boost, got {sharpened:?}");

        let (scaled, scaler_corr) = nvscaler_linear_hdr(dim_rgb, target_y);
        assert!(scaler_corr > 4.0, "expected scaler corr > 4.0, got {scaler_corr}");
        assert!(scaled[0] > 0.5, "expected unclipped NVScaler boost, got {scaled:?}");

        // Non-finite inputs become 0.0, and huge finite values clamp within [-65504, 65504].
        assert_eq!(sanitize_linear_rgb([f32::NAN, f32::INFINITY, f32::NEG_INFINITY]), [0.0; 3]);
        assert_eq!(
            sanitize_linear_rgb([100_000.0, -100_000.0, 12.5]),
            [FP16_MAX, -FP16_MAX, 12.5]
        );
        let (clamped, _) = nvsharpen_linear_hdr([100.0, -100.0, 1.0], old_y, target_y - old_y);
        assert_eq!(clamped[0], FP16_MAX);
        assert_eq!(clamped[1], -FP16_MAX);
        assert!((clamped[2] - sharpen_corr).abs() < 1e-2);

        let (nonfinite_sharpen, _) =
            nvsharpen_linear_hdr([f32::NAN, -0.25, f32::INFINITY], f32::NAN, f32::NEG_INFINITY);
        assert_eq!(nonfinite_sharpen, [0.0, -0.25, 0.0]);
        let (nonfinite_scaler, _) =
            nvscaler_linear_hdr([f32::NEG_INFINITY, 0.5, f32::NAN], f32::NAN);
        assert!(nonfinite_scaler.iter().all(|c| c.is_finite()));
        assert_eq!(nonfinite_scaler[0], 0.0);
        assert_eq!(nonfinite_scaler[2], 0.0);
    }
    #[test]
    fn cas_shaders_compile_for_sdr_and_hdr() {
        for hdr in [false, true] {
            let src = super::cas_source(hdr);
            let bytecode = crate::host::compile(&src, s!("main"), s!("cs_5_1"))
                .unwrap_or_else(|e| panic!("CAS cs_5_1 compile failed (hdr={hdr}): {e}"));
            assert!(!bytecode.is_empty(), "empty CAS bytecode (hdr={hdr})");
        }
    }

    #[test]
    fn a_backend_failure_leaves_the_other_backend_running() {
        use super::{Failures, Mode, Scope};
        let nis_failed = Failures::new();
        assert!(nis_failed.give_up(Scope::Backend(Mode::Nis), "nis pipeline".to_owned()));
        assert_eq!(nis_failed.blocking(Mode::Nis), Some("nis pipeline"));
        assert_eq!(nis_failed.blocking(Mode::Cas), None);

        let cas_failed = Failures::new();
        assert!(cas_failed.give_up(Scope::Backend(Mode::Cas), "cas root signature".to_owned()));
        assert_eq!(cas_failed.blocking(Mode::Cas), Some("cas root signature"));
        assert_eq!(cas_failed.blocking(Mode::Nis), None);
        assert!(!cas_failed.give_up(Scope::Backend(Mode::Cas), "again".to_owned()));
        assert_eq!(cas_failed.blocking(Mode::Cas), Some("cas root signature"));
    }

    #[test]
    fn a_shared_failure_stops_both_backends_and_is_named_first() {
        use super::{Failures, Mode, Scope};
        let failures = Failures::new();
        assert_eq!((failures.blocking(Mode::Nis), failures.blocking(Mode::Cas)), (None, None));
        assert!(failures.give_up(Scope::Backend(Mode::Cas), "cas pipeline".to_owned()));
        assert!(failures.give_up(Scope::Shared, "heap".to_owned()));
        assert_eq!(failures.blocking(Mode::Nis), Some("heap"));
        assert_eq!(failures.blocking(Mode::Cas), Some("heap"));
    }

    #[test]
    fn each_backend_serializes_its_own_root_signature() {
        use super::{Mode, root_signature_blob};
        let size = |mode| {
            let blob = root_signature_blob(mode).unwrap_or_else(|e| panic!("{mode:?} root signature: {e}"));
            unsafe { blob.GetBufferSize() }
        };
        let (nis, cas) = (size(Mode::Nis), size(Mode::Cas));
        assert!(cas > 0);
        assert!(nis > cas, "NIS carries a static sampler CAS does not ({nis} vs {cas})");
    }

    #[test]
    fn ngx_writes_the_pass_input_only_for_a_whole_sdr_rgba16f_uav_on_nvidia_without_renodx() {
        use super::{Route, direct_output, full_output};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        let size = [3440, 1440];
        let d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 3440,
            Height: 1440,
            MipLevels: 1,
            DepthOrArraySize: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        assert!(full_output(&d, size));
        assert!(!full_output(&d, [3400, 1440]));
        assert!(!full_output(&d, [3440, 1439]));
        for other in [
            D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R16G16B16A16_TYPELESS, ..d },
            D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R11G11B10_FLOAT, ..d },
            D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R10G10B10A2_UNORM, ..d },
            D3D12_RESOURCE_DESC { MipLevels: 2, ..d },
            D3D12_RESOURCE_DESC { DepthOrArraySize: 2, ..d },
            D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D, ..d },
            D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..d },
            D3D12_RESOURCE_DESC { SampleDesc: DXGI_SAMPLE_DESC { Count: 2, Quality: 0 }, ..d },
            D3D12_RESOURCE_DESC { SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 1 }, ..d },
        ] {
            assert!(!full_output(&other, size), "{other:?}");
            assert!(!direct_output(&other, size, Route { allowed: true, hdr: false, renodx: false, copy_only: false, nvidia: true }));
        }
        let open = Route { allowed: true, hdr: false, renodx: false, copy_only: false, nvidia: true };
        assert!(direct_output(&d, size, open));
        for closed in [
            Route { allowed: false, ..open },
            Route { hdr: true, ..open },
            Route { renodx: true, ..open },
            Route { copy_only: true, ..open },
            Route { nvidia: false, ..open },
        ] {
            assert!(!direct_output(&d, size, closed));
        }
    }

    #[test]
    fn copy_and_diagnostic_labels_name_the_active_backend() {
        use super::Mode;
        assert_eq!(Mode::Nis.label(), "NVIDIA Image Scaling");
        assert_eq!(Mode::Cas.label(), "FidelityFX CAS");
    }

    #[test]
    fn cas_mode_env_parsing_defaults_to_cas_and_honors_nis_override() {
        use super::{Mode, resolve_mode};
        assert_eq!(resolve_mode(None, None), Mode::Cas);
        assert_eq!(resolve_mode(Some(""), None), Mode::Cas);
        assert_eq!(resolve_mode(Some("default"), None), Mode::Cas);
        assert_eq!(resolve_mode(Some(""), Some("0")), Mode::Nis);
        assert_eq!(resolve_mode(Some("nis"), None), Mode::Nis);
        assert_eq!(resolve_mode(Some("nis"), Some("1")), Mode::Nis);
        assert_eq!(resolve_mode(Some("CAS"), None), Mode::Cas);
        assert_eq!(resolve_mode(Some("fidelityfx"), None), Mode::Cas);
        assert_eq!(resolve_mode(Some("ffx"), Some("0")), Mode::Cas);
        assert_eq!(resolve_mode(None, Some("1")), Mode::Cas);
        assert_eq!(resolve_mode(None, Some("true")), Mode::Cas);
        assert_eq!(resolve_mode(None, Some("ON")), Mode::Cas);
        assert_eq!(resolve_mode(None, Some("off")), Mode::Nis);
    }

    #[test]
    fn cas_runtime_mode_switch_and_config_packing() {
        use super::{Mode, ask_mode, cas_config, mode, set_mode};
        let prev = mode();
        set_mode(Mode::Cas);
        assert_eq!(mode(), Mode::Cas);
        set_mode(Mode::Nis);
        assert_eq!(mode(), Mode::Nis);
        ask_mode(Some("cas"));
        assert_eq!(mode(), Mode::Cas);
        ask_mode(None);
        assert_eq!(mode(), super::default_mode());
        set_mode(prev);

        let cfg = cas_config(0.65, 3840, 2160, true);
        assert_eq!((cfg.width, cfg.height, cfg.hdr_mode), (3840, 2160, 1));
        assert!((cfg.sharpness - 0.65).abs() < 1e-6);
        assert_eq!(cas_config(f32::NAN, 1920, 1080, false).sharpness, 0.0);
        assert_eq!(cas_config(2.5, 1920, 1080, false).sharpness, 1.0);
    }

    #[test]
    fn cas_hdr_compress_expand_is_monotonic_finite_and_invertible() {
        const CAS_HDR_U_MAX: f32 = 0.9961081;
        let compress = |c: f32| -> f32 {
            let s = c.max(0.0).sqrt();
            s / (1.0 + s)
        };
        let expand = |u: f32| -> f32 {
            let cl = u.clamp(0.0, CAS_HDR_U_MAX);
            let s = cl / (1.0 - cl).max(1e-4);
            (s * s).min(FP16_MAX)
        };
        let mut last_u = -1.0_f32;
        for &c in &[0.0_f32, 0.01, 0.18, 1.0, 10.0, 100.0, 1000.0, 10000.0, FP16_MAX] {
            let u = compress(c);
            assert!(u.is_finite() && (0.0..=1.0).contains(&u), "c={c} u={u}");
            assert!(u > last_u, "non-monotonic at c={c}: {u} <= {last_u}");
            last_u = u;
            let back = expand(u);
            assert!(back.is_finite() && (0.0..=FP16_MAX).contains(&back));
            let rel_err = if c > 1.0 { (back - c).abs() / c } else { (back - c).abs() };
            assert!(rel_err < 1e-3, "round-trip mismatch c={c} -> u={u} -> back={back}");
        }
        assert_eq!(expand(1.5), FP16_MAX);
        assert_eq!(expand(-0.5), 0.0);
    }
}
