//! Intel XeSS frame generation (`LARP_XESS_FG=<2..4>`, the multiplier: 2x to 4x, within what the card offers) from
//! Intel's `libxess_fg.dll` and `libxell.dll` in `LARP_XESS_PATH`. Unlike [`crate::dlssfg`], whose own pacer shows
//! the frames it generates, XeSS FG is a swap chain: Intel's proxy is made in place of ours ([`swap_chain`]) and
//! generates and paces the frames itself at each present. It needs Intel's latency library (XeLL) beside it, whose
//! markers carry each frame's present id.
//!
//! Each frame's inputs are the ones the upscaler's dispatch gives frame generation ([`crate::dlssfg::dispatched`]:
//! our copies of its depth and motion vectors, its jitter and motion-vector scale, the camera), tagged on the list
//! that copies the frame into the back buffer ([`tag`]), with the picture before the title's interface planes as the
//! HUD-less picture: the interface is kept out of the generated frames. Works with any upscaler of the layer's (FSR,
//! XeSS, DLSS), not with the title's own (no dispatch of ours gives the inputs).
//!
//! Ported from MrEikka/jaxe (GPL-3.0, as larp), `crates/jaxe-gpu/src/xefg.rs`. While its swap chain presents,
//! FSR/DLSS frame generation ([`crate::dlssfg`]) and AMD's swap chain ([`crate::fsrfg`]) stay off: one generator.

use std::any::Any;
use std::collections::VecDeque;
use std::ffi::{CStr, c_char, c_void};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Foundation::{CloseHandle, HANDLE, HWND, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FENCE_FLAG_NONE, D3D12_RESOURCE_STATES, ID3D12CommandQueue, ID3D12Device, ID3D12Fence, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::{DXGI_SWAP_CHAIN_DESC1, IDXGIFactory2, IDXGISwapChain3, IDXGISwapChain4};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{GUID, Interface};

use crate::dlssfg::CameraSource;

type Handle = *mut c_void;
type LogFn = unsafe extern "C" fn(*const c_char, u32, *mut c_void);

const SUCCESS: i32 = 0;
const MISSING_PRESENT_STATUS: i32 = 5;
// xefg_swapchain.h, xefg_swapchain_d3d12.h, xell.h (XeSS SDK 3.0).
const INIT_INVERTED_DEPTH: u32 = 1 << 0;
const INIT_HIGH_RES_MV: u32 = 1 << 2;
const INIT_JITTERED_MV: u32 = 1 << 4;
const RES_HUDLESS_COLOR: u32 = 0;
const RES_DEPTH: u32 = 1;
const RES_MOTION_VECTOR: u32 = 2;
const RV_ONLY_NOW: u32 = 1;
const UI_MODE_BACKBUFFER_HUDLESS: u32 = 4;
const LOG_WARNING: u32 = 2;
const XELL_SIMULATION_START: u32 = 0;
const XELL_SIMULATION_END: u32 = 1;
const XELL_RENDERSUBMIT_START: u32 = 2;
const XELL_RENDERSUBMIT_END: u32 = 3;
const XELL_PRESENT_START: u32 = 4;
const XELL_PRESENT_END: u32 = 5;

#[repr(C)]
struct InitParams {
    application_swap_chain: *mut c_void,
    init_flags: u32,
    max_interpolated_frames: u32,
    creation_node_mask: u32,
    visible_node_mask: u32,
    temp_buffer_heap: *mut c_void,
    buffer_heap_offset: u64,
    temp_texture_heap: *mut c_void,
    texture_heap_offset: u64,
    pipeline_library: *mut c_void,
    ui_mode: u32,
}

#[repr(C)]
struct ResourceData {
    kind: u32,
    validity: u32,
    base: [u32; 2],
    size: [u32; 2],
    resource: *mut c_void,
    incoming_state: i32,
}

#[repr(C)]
struct FrameConstants {
    view: [f32; 16],
    projection: [f32; 16],
    jitter: [f32; 2],
    motion_scale: [f32; 2],
    reset_history: u32,
    frame_render_time: f32,
}

#[repr(C)]
#[derive(Default)]
struct PresentStatus {
    frames_presented: u32,
    frame_gen_result: i32,
    is_frame_gen_enabled: u32,
}

#[repr(C)]
#[derive(Default)]
struct Properties {
    required_descriptor_count: u32,
    temp_buffer_heap_size: u64,
    temp_texture_heap_size: u64,
    constant_buffer_size: u64,
    max_supported_interpolations: u32,
}

#[repr(C)]
#[derive(Default)]
struct Version {
    major: u16,
    minor: u16,
    patch: u16,
    reserved: u16,
}

#[repr(C)]
struct SleepParams {
    minimum_interval_us: u32,
    bits: u32,
}

const _: () = {
    assert!(size_of::<InitParams>() == 72);
    assert!(size_of::<ResourceData>() == 40);
    assert!(size_of::<FrameConstants>() == 152);
    assert!(size_of::<Properties>() == 40);
};

struct Api {
    create: unsafe extern "C" fn(*mut c_void, *mut Handle) -> i32,
    set_logging: unsafe extern "C" fn(Handle, u32, LogFn, *mut c_void) -> i32,
    set_latency: unsafe extern "C" fn(Handle, Handle) -> i32,
    init_from_desc: unsafe extern "C" fn(Handle, HWND, *const DXGI_SWAP_CHAIN_DESC1, *const c_void, *mut c_void, *mut c_void, *const InitParams) -> i32,
    swap_chain_ptr: unsafe extern "C" fn(Handle, *const GUID, *mut *mut c_void) -> i32,
    properties: unsafe extern "C" fn(Handle, *mut Properties) -> i32,
    set_interpolated: unsafe extern "C" fn(Handle, u32) -> i32,
    set_enabled: unsafe extern "C" fn(Handle, u32) -> i32,
    tag_resource: unsafe extern "C" fn(Handle, *mut c_void, u32, *const ResourceData) -> i32,
    tag_constants: unsafe extern "C" fn(Handle, u32, *const FrameConstants) -> i32,
    set_present_id: unsafe extern "C" fn(Handle, u32) -> i32,
    last_status: unsafe extern "C" fn(Handle, *mut PresentStatus) -> i32,
    xell_create: unsafe extern "C" fn(*mut c_void, *mut Handle) -> i32,
    xell_sleep_mode: unsafe extern "C" fn(Handle, *const SleepParams) -> i32,
    xell_sleep: unsafe extern "C" fn(Handle, u32) -> i32,
    xell_marker: unsafe extern "C" fn(Handle, u32, u32) -> i32,
    destroy: unsafe extern "C" fn(Handle) -> i32,
    xell_destroy: unsafe extern "C" fn(Handle) -> i32,
    refused: AtomicBool,
}

static API: OnceLock<Result<Api, String>> = OnceLock::new();
static VERSION: OnceLock<String> = OnceLock::new();

/// The multiplier asked for at startup (`LARP_XESS_FG`: 2 to 4; anything else: off).
fn asked() -> u32 {
    static ASKED: OnceLock<u32> = OnceLock::new();
    *ASKED.get_or_init(|| {
        let var = |name: &str| std::env::var(name).ok();
        asked_from(
            var("LARP_XESS_FG").as_deref(),
            var("LARP_FRAME_GENERATOR").as_deref(),
            var("LARP_FG_BACKEND").as_deref(),
            var("LARP_FRAME_GENERATION").as_deref(),
        )
    })
}

fn asked_from(xess_fg: Option<&str>, generator: Option<&str>, backend: Option<&str>, generation: Option<&str>) -> u32 {
    if names_another_generator(named(generator).or(named(backend))) {
        return 0;
    }
    if let Some(xess_fg) = named(xess_fg) {
        return parse_asked_multiplier(Some(xess_fg));
    }
    let xess_named = match named(generator) {
        Some(generator) => generator.eq_ignore_ascii_case("xess"),
        None => named(backend).is_some_and(|backend| backend.eq_ignore_ascii_case("xess")),
    };
    if xess_named { multiplier_of_generation(named(generation)) } else { 0 }
}

fn names_another_generator(value: Option<&str>) -> bool {
    named(value).is_some_and(|value| {
        matches!(
            value.to_ascii_lowercase().as_str(),
            "fsr" | "dlss" | "dlss_ngx" | "ngx" | "native" | "dlss_streamline" | "streamline" | "sl" | "skodar" | "on" | "off" | "0" | "false" | "no"
        )
    })
}

fn named(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|v| !v.is_empty())
}

fn multiplier_of_generation(generation: Option<&str>) -> u32 {
    let Some(generation) = generation else { return 2 };
    match generation.to_ascii_lowercase().as_str() {
        "0" | "1x" | "off" | "false" | "no" => 0,
        "3" | "3x" => 3,
        "4" | "4x" | "5" | "5x" | "6" | "6x" => 4,
        _ => 2,
    }
}

fn parse_asked_multiplier(raw: Option<&str>) -> u32 {
    raw.and_then(|v| v.trim().trim_end_matches(['x', 'X']).parse::<u32>().ok())
        .filter(|n| (2..=4).contains(n))
        .unwrap_or(0)
}

const LIVE_UNSET: u32 = u32::MAX;
static LIVE_ASKED: AtomicU32 = AtomicU32::new(LIVE_UNSET);

fn live_asked_multiplier(boot: u32, live: u32) -> u32 {
    if live == LIVE_UNSET { boot } else { live }
}

fn live_multiplier() -> u32 {
    live_asked_multiplier(asked(), LIVE_ASKED.load(Relaxed))
}

/// Updates live XeSS FG multiplier (`generated`: 0 = off, 1..=3 = 2x..=4x) when XeSS owns the swap chain.
pub(crate) fn ask_live(generated: u32) {
    let mult = if generated == 0 { 0 } else { generated.saturating_add(1).clamp(2, 4) };
    LIVE_ASKED.store(mult, Relaxed);
}

/// Requested generated frames per real frame (`1..=3`, or `0` when toggled off live).
pub(crate) fn requested_generated() -> u32 {
    live_multiplier().saturating_sub(1)
}

/// XeSS frame generation is asked for in this run (the upscaler dispatch then gathers its inputs).
pub(crate) fn on() -> bool {
    requested_generated() > 0
}

/// Intel's swap chain presents in this run (made at the swap chain's creation). Read without [`RUNNING`]'s lock: the
/// presenting thread holds it through XeLL's wait ([`sleep`]), and other threads ask this each frame.
pub(crate) fn presents() -> bool {
    PRESENTS.load(Acquire)
}

static PRESENTS: AtomicBool = AtomicBool::new(false);

/// The frames shown to each of the title's while XeSS FG generates now (0: not generating).
static SHOWN_EACH: AtomicU32 = AtomicU32::new(0);
/// If the user asked for a higher multiplier than Intel's SDK allows on this GPU
/// (e.g. 3x/4x on NVIDIA/AMD, where Intel caps `libxess_fg` to 2x), stores the
/// capped multiplier (`> 0`) so the overlay and logs can explain why.
static CAPPED_TO: AtomicU32 = AtomicU32::new(0);
static GENERATED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn shown_each() -> u32 {
    SHOWN_EACH.load(Relaxed)
}

/// For the overlay: XeSS FG's version and the multiplier while it generates.
pub(crate) fn status() -> Option<(String, u32)> {
    let each = shown_each();
    (each > 1).then(|| (VERSION.get().cloned().unwrap_or_default(), each))
}

/// If XeSS FG was clamped below the requested multiplier (Intel caps non-Intel
/// GPUs at 2x), returns `(requested, active)`.
#[allow(dead_code)]
pub(crate) fn capped() -> Option<(u32, u32)> {
    let cap = CAPPED_TO.load(Relaxed);
    (cap > 0 && asked() > cap).then(|| (asked(), cap))
}

fn load() -> Result<Api, String> {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
    use larp_settings_core::pipeline::XESS_FG_DLLS;

    let dir = crate::xess::runtime_dir(&XESS_FG_DLLS)?;
    let dir = dir.to_string_lossy();
    let open = |name: &str| -> Result<_, String> {
        let path = format!(r"{}\{name}", dir.trim_end_matches(['\\', '/']));
        let wide: Vec<u16> = path.encode_utf16().chain([0]).collect();
        // SAFETY: a terminated path.
        let module = unsafe { LoadLibraryExW(wide.as_ptr(), null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
        if module.is_null() { Err(format!("no {path}")) } else { Ok(module) }
    };
    let xell = open("libxell.dll")?;
    let fg = open("libxess_fg.dll")?;
    let find = |m, name: &CStr| -> Result<usize, String> {
        // SAFETY: a loaded module and a terminated name.
        unsafe { GetProcAddress(m, name.as_ptr().cast()) }.map(|f| f as usize).ok_or_else(|| format!("no {}", name.to_string_lossy()))
    };
    macro_rules! f {
        ($m:expr, $n:literal) => {
            // SAFETY: the SDK's export of the field's signature.
            unsafe { std::mem::transmute::<usize, _>(find($m, $n)?) }
        };
    }
    let mut v = Version::default();
    let get_version: unsafe extern "C" fn(*mut Version) -> i32 = f!(fg, c"xefgSwapChainGetVersion");
    // SAFETY: room for the answer.
    if succeeded(unsafe { get_version(&mut v) }) {
        let _ = VERSION.set(format!("{}.{}.{}", v.major, v.minor, v.patch));
    }
    Ok(Api {
        create: f!(fg, c"xefgSwapChainD3D12CreateContext"),
        set_logging: f!(fg, c"xefgSwapChainSetLoggingCallback"),
        set_latency: f!(fg, c"xefgSwapChainSetLatencyReduction"),
        init_from_desc: f!(fg, c"xefgSwapChainD3D12InitFromSwapChainDesc"),
        swap_chain_ptr: f!(fg, c"xefgSwapChainD3D12GetSwapChainPtr"),
        properties: f!(fg, c"xefgSwapChainGetProperties"),
        set_interpolated: f!(fg, c"xefgSwapChainSetNumInterpolatedFrames"),
        set_enabled: f!(fg, c"xefgSwapChainSetEnabled"),
        tag_resource: f!(fg, c"xefgSwapChainD3D12TagFrameResource"),
        tag_constants: f!(fg, c"xefgSwapChainTagFrameConstants"),
        set_present_id: f!(fg, c"xefgSwapChainSetPresentId"),
        last_status: f!(fg, c"xefgSwapChainGetLastPresentStatus"),
        xell_create: f!(xell, c"xellD3D12CreateContext"),
        xell_sleep_mode: f!(xell, c"xellSetSleepMode"),
        xell_sleep: f!(xell, c"xellSleep"),
        xell_marker: f!(xell, c"xellAddMarkerData"),
        destroy: f!(fg, c"xefgSwapChainDestroy"),
        xell_destroy: f!(xell, c"xellDestroyContext"),
        refused: AtomicBool::new(false),
    })
}

fn api() -> Option<&'static Api> {
    match API.get_or_init(load) {
        Ok(api) => Some(api),
        Err(why) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(why, "XeSS frame generation: not loaded; frames are presented as they are");
            }
            None
        }
    }
}

unsafe extern "C" fn log(message: *const c_char, level: u32, _: *mut c_void) {
    if message.is_null() {
        return;
    }
    // SAFETY: the SDK passes a terminated message for the call.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    if level >= 3 {
        tracing::warn!(%text, "XeSS frame generation");
    } else {
        tracing::info!(%text, "XeSS frame generation");
    }
}

type KeptCopy = Arc<dyn Any + Send + Sync>;

/// Number of recently tagged input copy sets retained on `Running` before
/// retiring the oldest through the host GPU fence (matches `slfg`).
const MAX_KEPT: usize = 2;

/// The running context: XeSS FG's and XeLL's, the present id both carry, the flags it was made with.
struct Running {
    contexts: Contexts,
    id: u32,
    flags: u32,
    interpolated: u32,
    max_interpolated: u32,
    enabled: bool,
    tagged: bool,
    camera: Option<CameraSource>,
    /// The frame id last given to `xellSleep`.
    slept: Option<u32>,
    /// Bounded queue of pooled `Arc<InputCopies>` kept alive across presents
    /// and retired via `crate::host::retire` so `dlssfg::input_copies` cannot
    /// see `Arc::strong_count == 1` and overwrite depth/MV while XeSS-FG reads.
    kept: VecDeque<KeptCopy>,
    meter: Meter,
}

impl Drop for Running {
    fn drop(&mut self) {
        retire_all_kept(&mut self.kept, crate::host::retire);
    }
}

fn keep_tagged_copy<T>(kept: &mut VecDeque<T>, keep: T, retire_fn: impl FnOnce(T)) {
    kept.push_back(keep);
    if kept.len() > MAX_KEPT
        && let Some(old) = kept.pop_front()
    {
        retire_fn(old);
    }
}

fn retire_all_kept<T>(kept: &mut VecDeque<T>, retire_fn: impl FnOnce(VecDeque<T>)) {
    if !kept.is_empty() {
        retire_fn(std::mem::take(kept));
    }
}

/// What a log line every 5 s says of the presents through Intel's swap chain: the times between them, the pictures
/// shown, XeLL's waits, and the frames generation paused for (no inputs, or switched off and on again).
struct Meter {
    start: std::time::Instant,
    last: Option<std::time::Instant>,
    presents: u32,
    shown: u64,
    longest_ms: f32,
    over_50: u32,
    over_100: u32,
    untagged: u32,
    no_camera: u32,
    pauses: u32,
    sleep_ms: f64,
    sleep_longest_ms: f32,
}

impl Meter {
    fn new() -> Meter {
        Meter {
            start: std::time::Instant::now(),
            last: None,
            presents: 0,
            shown: 0,
            longest_ms: 0.0,
            over_50: 0,
            over_100: 0,
            untagged: 0,
            no_camera: 0,
            pauses: 0,
            sleep_ms: 0.0,
            sleep_longest_ms: 0.0,
        }
    }

    fn presented(&mut self, shown: u32) {
        let now = std::time::Instant::now();
        if let Some(last) = self.last {
            let ms = now.duration_since(last).as_secs_f32() * 1000.0;
            self.longest_ms = self.longest_ms.max(ms);
            self.over_50 += u32::from(ms > 50.0);
            self.over_100 += u32::from(ms > 100.0);
        }
        self.last = Some(now);
        self.presents += 1;
        self.shown += u64::from(shown.max(1));
        let secs = now.duration_since(self.start).as_secs_f64();
        if secs >= 5.0 {
            tracing::info!(
                "XeSS frame generation: {:.1} presents a second, {:.1} pictures shown; between presents longest {:.1} ms, {} over 50 ms, {} over 100 ms; {} without inputs, {} without a camera, {} paused; XeLL waited {:.1} ms a present, longest {:.1}",
                f64::from(self.presents) / secs,
                self.shown as f64 / secs,
                self.longest_ms,
                self.over_50,
                self.over_100,
                self.untagged,
                self.no_camera,
                self.pauses,
                self.sleep_ms / f64::from(self.presents.max(1)),
                self.sleep_longest_ms,
            );
            let last = self.last;
            *self = Meter::new();
            self.last = last;
        }
    }
}

// SAFETY: used under the presenter's lock, one thread at a time.
unsafe impl Send for Running {}

static RUNNING: Mutex<Option<Running>> = Mutex::new(None);

fn held() -> std::sync::MutexGuard<'static, Option<Running>> {
    RUNNING.lock().unwrap_or_else(|e| e.into_inner())
}

struct Context {
    raw: Handle,
    api: &'static Api,
}

impl Drop for Context {
    fn drop(&mut self) {
        let code = unsafe { (self.api.xell_destroy)(self.raw) };
        if !succeeded(code) {
            tracing::warn!(code, "XeSS frame generation: XeLL's context was not destroyed; no swap chain is made again");
            self.api.refused.store(true, Release);
        }
    }
}

struct Contexts {
    fg: Handle,
    api: &'static Api,
    xell: Option<Context>,
    drain: Option<Box<dyn FnOnce() -> bool + Send>>,
}

impl Contexts {
    fn xell(&self) -> Handle {
        self.xell.as_ref().map_or(null_mut(), |xell| xell.raw)
    }

    fn keep(&self, xell: Context) {
        self.api.refused.store(true, Release);
        std::mem::forget(xell);
    }
}

impl Drop for Contexts {
    fn drop(&mut self) {
        let Some(xell) = self.xell.take() else { return };
        if !self.drain.take().is_none_or(|drain| drain()) {
            tracing::warn!("XeSS frame generation: its queue could not be drained; both contexts are kept and no swap chain is made again");
            self.keep(xell);
            return;
        }
        let code = unsafe { (self.api.destroy)(self.fg) };
        if succeeded(code) {
            drop(xell);
        } else {
            tracing::warn!(code, "XeSS frame generation: its context was not destroyed; XeLL's is kept for it and no swap chain is made again");
            self.keep(xell);
        }
    }
}

const DRAIN_WAIT_MS: u32 = 10_000;

fn drained(device: &ID3D12Device, queue: &ID3D12CommandQueue, wait_ms: u32) -> bool {
    let Ok(fence) = (unsafe { device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }) else { return false };
    drain_on(
        queue,
        &fence,
        |event| unsafe { WaitForSingleObject(event, wait_ms) } == WAIT_OBJECT_0,
        |fence| unsafe { fence.GetCompletedValue() },
    )
}

fn drain_on(
    queue: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    wait: impl FnOnce(HANDLE) -> bool,
    completed: impl FnOnce(&ID3D12Fence) -> u64,
) -> bool {
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else { return false };
    let armed = unsafe { queue.Signal(fence, 1).is_ok() && fence.SetEventOnCompletion(1, event).is_ok() };
    let waited = armed && wait(event);
    if waited || !armed {
        let _ = unsafe { CloseHandle(event) };
    }
    waited && landed(completed(fence))
}

fn landed(completed: u64) -> bool {
    completed == 1
}

struct Made<T> {
    swap_chain: T,
    contexts: Contexts,
    interpolated: u32,
    supported: u32,
}

const MADE_FLAGS: u32 = INIT_INVERTED_DEPTH;

fn succeeded(code: i32) -> bool {
    code >= SUCCESS
}

fn in_turn(steps: &mut [&mut dyn FnMut() -> i32]) -> i32 {
    let mut code = SUCCESS;
    for step in steps {
        code = step();
        if !succeeded(code) {
            break;
        }
    }
    code
}

fn retire(slot: &Mutex<Option<Running>>, presents: &AtomicBool) {
    let old = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
    presents.store(false, Release);
    SHOWN_EACH.store(0, Relaxed);
    CAPPED_TO.store(0, Relaxed);
    drop(old);
}

fn install(slot: &Mutex<Option<Running>>, presents: &AtomicBool, running: Running) {
    let old = slot.lock().unwrap_or_else(|e| e.into_inner()).replace(running);
    SHOWN_EACH.store(0, Relaxed);
    presents.store(true, Release);
    drop(old);
}

fn proxy(chain: *mut c_void) -> Option<IDXGISwapChain3> {
    // SAFETY: the SDK hands out an IDXGISwapChain4 with a reference for us.
    let owned = unsafe { IDXGISwapChain4::from_raw(chain) };
    match owned.cast() {
        Ok(sc) => Some(sc),
        Err(e) => {
            tracing::warn!(error = %e, "XeSS frame generation: swap chain did not cast to IDXGISwapChain3; presenting without it");
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn make<T>(
    api: &'static Api,
    asked: u32,
    device: *mut c_void,
    hwnd: HWND,
    desc: &DXGI_SWAP_CHAIN_DESC1,
    queue: *mut c_void,
    factory: *mut c_void,
    wrap: impl FnOnce(*mut c_void) -> Option<T>,
    drain: impl FnOnce() -> bool + Send + 'static,
) -> Option<Made<T>> {
    if api.refused.load(Acquire) {
        return None;
    }
    let mut raw = null_mut();
    if !succeeded(unsafe { (api.xell_create)(device, &mut raw) }) || raw.is_null() {
        tracing::warn!("XeSS frame generation: XeLL could not be made; presenting without it");
        return None;
    }
    let xell = Context { raw, api };
    // SAFETY: a made XeLL context. Latency reduction on (`bLowLatencyMode`, bit 0): Intel's swap chain generates
    // nothing while it is off ("Frame generation will be disabled if XeLL is not initialized and enabled",
    // xess_fg_developer_guide); each frame id is first given to `xellSleep` ([`sleep`]).
    let code = unsafe { (api.xell_sleep_mode)(xell.raw, &SleepParams { minimum_interval_us: 0, bits: 1 }) };
    if !succeeded(code) {
        tracing::warn!(code, "XeSS frame generation: XeLL's latency reduction could not be turned on; presenting without it");
        return None;
    }
    let mut raw = null_mut();
    if !succeeded(unsafe { (api.create)(device, &mut raw) }) || raw.is_null() {
        tracing::warn!("XeSS frame generation: not supported on this device; presenting without it");
        return None;
    }
    let contexts = Contexts { fg: raw, api, xell: Some(xell), drain: Some(Box::new(drain)) };
    let params = InitParams {
        application_swap_chain: null_mut(),
        init_flags: MADE_FLAGS,
        // The most the card offers (a fixed number past it is refused: "invalid argument" off Intel cards, which
        // offer one); the multiplier asked is set below within it.
        max_interpolated_frames: u32::MAX,
        creation_node_mask: 0,
        visible_node_mask: 0,
        temp_buffer_heap: null_mut(),
        buffer_heap_offset: 0,
        temp_texture_heap: null_mut(),
        texture_heap_offset: 0,
        pipeline_library: null_mut(),
        ui_mode: UI_MODE_BACKBUFFER_HUDLESS,
    };
    let mut chain = null_mut();
    // SAFETY: live handles; the description, factory and queue outlive the call.
    let code = unsafe {
        (api.set_logging)(contexts.fg, LOG_WARNING, log, null_mut());
        let code = (api.set_latency)(contexts.fg, contexts.xell());
        let code = if succeeded(code) { (api.init_from_desc)(contexts.fg, hwnd, desc, null(), queue, factory, &params) } else { code };
        if succeeded(code) { (api.swap_chain_ptr)(contexts.fg, &IDXGISwapChain4::IID, &mut chain) } else { code }
    };
    if !succeeded(code) || chain.is_null() {
        tracing::warn!(code, "XeSS frame generation: its swap chain could not be made; presenting without it");
        return None;
    }
    let swap_chain = wrap(chain)?;
    let mut props = Properties::default();
    // SAFETY: a made context and room for the answer.
    let code = unsafe { (api.properties)(contexts.fg, &mut props) };
    if !succeeded(code) {
        tracing::warn!(code, "XeSS frame generation: its limits could not be read; presenting without it");
        return None;
    }
    let interpolated = asked.saturating_sub(1).min(props.max_supported_interpolations.max(1));
    let code = unsafe { (api.set_interpolated)(contexts.fg, interpolated) };
    if !succeeded(code) {
        tracing::warn!(code, interpolated, "XeSS frame generation: the multiplier was refused; presenting without it");
        return None;
    }
    Some(Made { swap_chain, contexts, interpolated, supported: props.max_supported_interpolations })
}

/// Intel's proxy swap chain for `hwnd` in place of a plain one, when XeSS FG is asked for; `None` (asked for or
/// not) leaves the plain one to the caller. Depth inverted, motion vectors at render size without jitter: the
/// title's; a frame of another kind is presented without generation.
pub(crate) fn swap_chain(
    factory: &IDXGIFactory2,
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    hwnd: HWND,
    desc: &DXGI_SWAP_CHAIN_DESC1,
) -> Option<IDXGISwapChain3> {
    if asked() == 0 {
        return None;
    }
    retire(&RUNNING, &PRESENTS);
    let api = api()?;
    let drain = {
        let (device, queue) = (device.clone(), queue.clone());
        move || drained(&device, &queue, DRAIN_WAIT_MS)
    };
    let made = make(api, asked(), device.as_raw(), hwnd, desc, queue.as_raw(), factory.as_raw(), proxy, drain)?;
    let most = made.supported.saturating_add(1);
    let actual = made.interpolated.saturating_add(1);
    if asked() > most {
        CAPPED_TO.store(actual, Relaxed);
        tracing::warn!(
            asked = asked(),
            most,
            "XeSS frame generation: requested {}x, but Intel libxess_fg caps non-Intel GPUs at {}x (3x/4x require Intel Arc); running at {}x",
            asked(),
            most,
            actual,
        );
    } else {
        CAPPED_TO.store(0, Relaxed);
    }
    tracing::info!(
        version = VERSION.get().map_or("?", String::as_str),
        asked = asked(),
        most,
        multiplier = actual,
        "XeSS frame generation: its swap chain presents"
    );
    let Made { swap_chain, contexts, interpolated, supported } = made;
    install(
        &RUNNING,
        &PRESENTS,
        Running {
            contexts,
            id: 0,
            flags: MADE_FLAGS,
            interpolated,
            max_interpolated: supported.max(1),
            enabled: false,
            tagged: false,
            camera: None,
            slept: None,
            kept: VecDeque::new(),
            meter: Meter::new(),
        },
    );
    Some(swap_chain)
}

/// Before the swap chain's buffers are resized or recreated: retire any
/// retained depth/MV copy arcs through the host GPU fence rather than dropping
/// them on the CPU while XeSS-FG may still be reading them.
pub(crate) fn resizing() {
    if !presents() {
        return;
    }
    let mut running = held();
    if let Some(r) = running.as_mut() {
        retire_all_kept(&mut r.kept, crate::host::retire);
    }
}

fn flat(m: [[f32; 4]; 4]) -> [f32; 16] {
    let mut out = [0.0; 16];
    for (i, row) in m.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(row);
    }
    out
}

fn starts_history_anew(asked: bool, generating: bool, was: Option<CameraSource>, now: CameraSource) -> bool {
    asked || !generating || was.is_none_or(|was| was.recorded() != now.recorded())
}

/// Tags the frame about to be presented, on `list` (the one that copies it into the back buffer): its depth and
/// motion vectors, `hudless` (the picture before the interface planes, in `hudless_state`, `size`) and constants.
/// Without inputs (no dispatch of the layer's upscaler this frame) generation pauses.
///
/// Returns the depth and motion vector copies tagged: the caller holds them on the list until it has run. Intel's
/// swap chain records its reads of them into `list` (valid only now), and the copies' other holders (the layer's
/// slot, the title's list that wrote them) may let go of them before this list runs: a new pair is made when the
/// title's textures change size, and the title's list is reset once it has landed, while this one may still wait
/// on the card. Without this hold the card could read freed memory.
#[must_use]
pub(crate) fn tag(
    list: &ID3D12GraphicsCommandList,
    hudless: &ID3D12Resource,
    hudless_state: D3D12_RESOURCE_STATES,
    size: [u32; 2],
) -> Option<Box<dyn std::any::Any + Send>> {
    let mut running = held();
    let r = running.as_mut()?;
    let api = api()?;
    let id = r.id;
    sleep(api, r);
    // SAFETY: a live XeLL context; markers of the frame's id.
    unsafe {
        for marker in [XELL_SIMULATION_START, XELL_SIMULATION_END, XELL_RENDERSUBMIT_START] {
            (api.xell_marker)(r.contexts.xell(), id, marker);
        }
    }
    r.tagged = false;
    let earlier_camera = r.camera.take();
    let wanted_mult = live_multiplier();
    if wanted_mult < 2 {
        if let Some(input) = crate::dlssfg::take_for_xefg() {
            crate::host::retire(input.keep);
        }
        set_enabled(api, r, false);
        return None;
    }
    let want_interp = wanted_mult.saturating_sub(1).min(r.max_interpolated);
    if want_interp != r.interpolated {
        // SAFETY: live context; update multiplier before tagging this frame.
        let code = unsafe { (api.set_interpolated)(r.contexts.fg, want_interp) };
        if succeeded(code) {
            r.interpolated = want_interp;
            let actual = want_interp.saturating_add(1);
            CAPPED_TO.store(if wanted_mult > actual { actual } else { 0 }, Relaxed);
        }
    }
    let Some(input) = crate::dlssfg::take_for_xefg() else {
        r.meter.untagged += 1;
        set_enabled(api, r, false);
        return None;
    };
    let Some(camera) = input.camera else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!("XeSS frame generation: neither the title's viewport record nor the upscaler dispatch gave a valid camera; such frames are presented as they are (said once)");
        }
        r.meter.no_camera += 1;
        set_enabled(api, r, false);
        crate::host::retire(input.keep);
        return None;
    };
    let want = (if input.depth_inverted { INIT_INVERTED_DEPTH } else { 0 })
        | (if input.vectors_jittered { INIT_JITTERED_MV } else { 0 })
        | (if input.vectors_at_output { INIT_HIGH_RES_MV } else { 0 });
    if want != r.flags {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(made = r.flags, frame = want, "XeSS frame generation: the frame's motion vectors or depth are of another kind; presented as they are (said once)");
        }
        set_enabled(api, r, false);
        crate::host::retire(input.keep);
        return None;
    }
    let tag = |kind: u32, res: &ID3D12Resource, size: [u32; 2], state: D3D12_RESOURCE_STATES| ResourceData {
        kind,
        validity: RV_ONLY_NOW,
        base: [0, 0],
        size,
        resource: res.as_raw(),
        incoming_state: state.0,
    };
    let rest = crate::dlssfg::XEFG_INPUT_STATE;
    crate::dlssfg::note_generated_camera(earlier_camera, camera.source);
    let constants = FrameConstants {
        view: flat(camera.view),
        projection: flat(camera.projection),
        jitter: input.jitter,
        motion_scale: input.vectors_scale,
        reset_history: u32::from(starts_history_anew(input.reset, r.enabled, earlier_camera, camera.source)),
        frame_render_time: 0.0,
    };
    let raw = list.as_raw();
    let fg = r.contexts.fg;
    // SAFETY: a live context and an open list; the resources live until the list has run (the frame's copies are
    // kept by the next frame's dispatch only after this present).
    let code = unsafe {
        in_turn(&mut [
            &mut || (api.tag_resource)(fg, raw, id, &tag(RES_DEPTH, &input.depth, input.render, rest)),
            &mut || (api.tag_resource)(fg, raw, id, &tag(RES_MOTION_VECTOR, &input.vectors, input.vectors_size, rest)),
            &mut || (api.tag_resource)(fg, raw, id, &tag(RES_HUDLESS_COLOR, hudless, size, hudless_state)),
            &mut || (api.tag_constants)(fg, id, &constants),
        ])
    };
    let list_hold: Box<dyn Any + Send> = Box::new(Arc::clone(&input.keep));
    keep_tagged_copy(&mut r.kept, input.keep, crate::host::retire);
    if !succeeded(code) {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(code, "XeSS frame generation: a frame could not be tagged; presented as it is (said once)");
        }
        set_enabled(api, r, false);
        // Some may have been tagged (recorded into the list) before the failure.
        return Some(list_hold);
    }
    r.tagged = true;
    r.camera = Some(camera.source);
    set_enabled(api, r, true);
    Some(list_hold)
}

/// XeLL's wait before the frame of `r.id`, once per id: the first XeLL call with a new id while latency reduction is on.
fn sleep(api: &Api, r: &mut Running) {
    if r.slept != Some(r.id) {
        let started = std::time::Instant::now();
        // SAFETY: a live XeLL context.
        unsafe { (api.xell_sleep)(r.contexts.xell(), r.id) };
        let ms = started.elapsed().as_secs_f32() * 1000.0;
        r.meter.sleep_ms += f64::from(ms);
        r.meter.sleep_longest_ms = r.meter.sleep_longest_ms.max(ms);
        r.slept = Some(r.id);
    }
}

fn set_enabled(api: &Api, r: &mut Running, on: bool) {
    if r.enabled != on {
        // SAFETY: a live context.
        let code = unsafe { (api.set_enabled)(r.contexts.fg, u32::from(on)) };
        if !succeeded(code) {
            static SAID: AtomicU32 = AtomicU32::new(0);
            if SAID.fetch_add(1, Relaxed) < 20 {
                tracing::warn!(code, id = r.id, enable = on, "XeSS frame generation: enable state change refused");
            }
            return;
        }
        r.enabled = on;
        if !on {
            r.meter.pauses += 1;
            SHOWN_EACH.store(0, Relaxed);
        }
    }
}

/// Right before the present call: the frame's id handed to the swap chain.
pub(crate) fn before_present() {
    let running = held();
    // Not running: nothing to load (the loader's "not loaded" line is for a run that asked).
    let Some(r) = running.as_ref() else { return };
    let Some(api) = api() else { return };
    // SAFETY: live contexts.
    unsafe {
        (api.xell_marker)(r.contexts.xell(), r.id, XELL_RENDERSUBMIT_END);
        (api.set_present_id)(r.contexts.fg, r.id);
        (api.xell_marker)(r.contexts.xell(), r.id, XELL_PRESENT_START);
    }
}

/// Right after the present call: what the present showed.
pub(crate) fn after_present() {
    let mut running = held();
    let Some(r) = running.as_mut() else { return };
    let Some(api) = api() else { return };
    finish_present(api, r);
}

fn finish_present(api: &Api, r: &mut Running) {
    let mut status = PresentStatus::default();
    // SAFETY: live contexts and room for the answer.
    let code = unsafe {
        (api.xell_marker)(r.contexts.xell(), r.id, XELL_PRESENT_END);
        (api.last_status)(r.contexts.fg, &mut status)
    };
    let known = succeeded(code) && code != MISSING_PRESENT_STATUS;
    let failed = known && !succeeded(status.frame_gen_result);
    let shown = if known && !failed { status.frames_presented } else { 0 };
    SHOWN_EACH.store(if shown > 1 { shown } else { 0 }, Relaxed);
    if r.tagged && shown <= 1 {
        tracing::debug!(id = r.id, code, result = status.frame_gen_result, enabled = status.is_frame_gen_enabled,
            queued = status.frames_presented, "XeSS frame generation: tagged present without interpolation");
    }
    r.id = r.id.wrapping_add(1);
    r.meter.presented(shown);
    // The next frame starts here on the presenting thread: XeLL's wait for it.
    sleep(api, r);
    if r.enabled && failed {
        // Said for the first few: generation is enabled again at the next tagged frame, so a lasting failure would
        // otherwise say it every other frame.
        static SAID: AtomicU32 = AtomicU32::new(0);
        if SAID.fetch_add(1, Relaxed) < 20 {
            tracing::warn!(result = status.frame_gen_result, "XeSS frame generation: generating failed; paused for this frame");
        }
        set_enabled(api, r, false);
        return;
    }
    if shown > 1 && GENERATED.fetch_add(u64::from(shown - 1), Relaxed) == 0 {
        tracing::info!(shown, "XeSS frame generation: generating");
    }
}
#[cfg(test)]
mod context_tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use windows::Win32::Foundation::E_NOINTERFACE;
    use windows::core::HRESULT;

    const XELL: usize = 0x11;
    const FG: usize = 0x22;
    const CHAIN: usize = 0x33;
    const WARNING_OLD_DRIVER: i32 = 2;
    const POINTER_STILL_IN_USE: i32 = -19;

    static GLOBALS: Mutex<()> = Mutex::new(());

    fn globals() -> std::sync::MutexGuard<'static, ()> {
        GLOBALS.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Fails {
        Nothing,
        Warns,
        FgCreate,
        Init,
        ChainPointer,
        Multiplier,
        SleepMode,
        Latency,
        Properties,
        Enable,
    }

    thread_local! {
        static CALLS: RefCell<Vec<(&'static str, usize)>> = const { RefCell::new(Vec::new()) };
        static FAILS: Cell<Fails> = const { Cell::new(Fails::Nothing) };
        static CHAIN_OUT: Cell<usize> = const { Cell::new(CHAIN) };
        static REFUSE_DESTROY: Cell<bool> = const { Cell::new(false) };
        static UNDRAINED: Cell<bool> = const { Cell::new(false) };
        static REFUSE_XELL_DESTROY: Cell<bool> = const { Cell::new(false) };
        static PRESENT_STATUS: Cell<(i32, u32, i32)> = const { Cell::new((SUCCESS, 0, SUCCESS)) };
    }

    fn called(what: &'static str, handle: Handle) {
        CALLS.with(|calls| calls.borrow_mut().push((what, handle as usize)));
    }

    fn calls() -> Vec<(&'static str, usize)> {
        CALLS.with(|calls| calls.borrow().clone())
    }

    fn destroys() -> Vec<(&'static str, usize)> {
        calls().into_iter().filter(|(what, _)| what.contains("destroy")).collect()
    }

    fn fresh(fails: Fails) {
        CALLS.with(|calls| calls.borrow_mut().clear());
        FAILS.with(|f| f.set(fails));
        CHAIN_OUT.with(|c| c.set(CHAIN));
        REFUSE_DESTROY.with(|r| r.set(false));
        UNDRAINED.with(|u| u.set(false));
        REFUSE_XELL_DESTROY.with(|r| r.set(false));
    }

    fn drain() -> bool {
        let drained = !UNDRAINED.with(Cell::get);
        called(if drained { "queue drained" } else { "queue not drained" }, null_mut());
        drained
    }

    fn refuse_destroys() {
        REFUSE_DESTROY.with(|r| r.set(true));
    }

    fn failing(step: Fails) -> bool {
        FAILS.with(Cell::get) == step
    }

    fn answer() -> i32 {
        if failing(Fails::Warns) { WARNING_OLD_DRIVER } else { SUCCESS }
    }

    unsafe extern "C" fn xell_create(_: *mut c_void, out: *mut Handle) -> i32 {
        unsafe { *out = XELL as Handle };
        called("xell create", XELL as Handle);
        answer()
    }

    unsafe extern "C" fn create(_: *mut c_void, out: *mut Handle) -> i32 {
        if failing(Fails::FgCreate) {
            return -1;
        }
        unsafe { *out = FG as Handle };
        called("fg create", FG as Handle);
        answer()
    }

    unsafe extern "C" fn init_from_desc(_: Handle, _: HWND, _: *const DXGI_SWAP_CHAIN_DESC1, _: *const c_void, _: *mut c_void, _: *mut c_void, _: *const InitParams) -> i32 {
        if failing(Fails::Init) { -1 } else { answer() }
    }

    unsafe extern "C" fn swap_chain_ptr(_: Handle, _: *const GUID, out: *mut *mut c_void) -> i32 {
        if failing(Fails::ChainPointer) {
            return -1;
        }
        unsafe { *out = CHAIN_OUT.with(Cell::get) as *mut c_void };
        answer()
    }

    unsafe extern "C" fn properties(_: Handle, out: *mut Properties) -> i32 {
        if failing(Fails::Properties) {
            return -1;
        }
        unsafe { (*out).max_supported_interpolations = 1 };
        SUCCESS
    }

    unsafe extern "C" fn set_interpolated(_: Handle, _: u32) -> i32 {
        if failing(Fails::Multiplier) { -1 } else { answer() }
    }

    unsafe extern "C" fn destroy(handle: Handle) -> i32 {
        if REFUSE_DESTROY.with(Cell::get) {
            called("fg destroy refused", handle);
            return POINTER_STILL_IN_USE;
        }
        called("fg destroy", handle);
        SUCCESS
    }

    unsafe extern "C" fn xell_destroy(handle: Handle) -> i32 {
        if REFUSE_XELL_DESTROY.with(Cell::get) {
            called("xell destroy refused", handle);
            return -1;
        }
        called("xell destroy", handle);
        SUCCESS
    }

    unsafe extern "C" fn set_logging(_: Handle, _: u32, _: LogFn, _: *mut c_void) -> i32 {
        SUCCESS
    }

    unsafe extern "C" fn set_latency(_: Handle, _: Handle) -> i32 {
        if failing(Fails::Latency) { -1 } else { SUCCESS }
    }

    unsafe extern "C" fn one_word(_: Handle, _: u32) -> i32 {
        SUCCESS
    }

    unsafe extern "C" fn set_enabled_stub(handle: Handle, on: u32) -> i32 {
        called(if on != 0 { "enable" } else { "disable" }, handle);
        if failing(Fails::Enable) { -4 } else { answer() }
    }

    unsafe extern "C" fn two_words(_: Handle, _: u32, _: u32) -> i32 {
        SUCCESS
    }

    unsafe extern "C" fn tag_resource(_: Handle, _: *mut c_void, _: u32, _: *const ResourceData) -> i32 {
        SUCCESS
    }

    unsafe extern "C" fn tag_constants(_: Handle, _: u32, _: *const FrameConstants) -> i32 {
        SUCCESS
    }

    unsafe extern "C" fn last_status(_: Handle, status: *mut PresentStatus) -> i32 {
        let (code, frames_presented, frame_gen_result) = PRESENT_STATUS.with(Cell::get);
        unsafe { *status = PresentStatus { frames_presented, frame_gen_result, is_frame_gen_enabled: 1 } };
        code
    }

    unsafe extern "C" fn sleep_mode(_: Handle, _: *const SleepParams) -> i32 {
        if failing(Fails::SleepMode) { -1 } else { SUCCESS }
    }

    fn fake() -> Api {
        Api {
            create,
            set_logging,
            set_latency,
            init_from_desc,
            swap_chain_ptr,
            properties,
            set_interpolated,
            set_enabled: set_enabled_stub,
            tag_resource,
            tag_constants,
            set_present_id: one_word,
            last_status,
            xell_create,
            xell_sleep_mode: sleep_mode,
            xell_sleep: one_word,
            xell_marker: two_words,
            destroy,
            xell_destroy,
            refused: AtomicBool::new(false),
        }
    }

    fn leaked() -> &'static Api {
        Box::leak(Box::new(fake()))
    }

    struct Proxy(usize);

    impl Drop for Proxy {
        fn drop(&mut self) {
            called("proxy released", self.0 as Handle);
        }
    }

    #[repr(C)]
    struct UnknownTable {
        query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
        add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
        release: unsafe extern "system" fn(*mut c_void) -> u32,
    }

    #[repr(C)]
    struct RefusingSwapChain {
        table: &'static UnknownTable,
    }

    unsafe extern "system" fn refuse(_: *mut c_void, _: *const GUID, out: *mut *mut c_void) -> HRESULT {
        unsafe { *out = null_mut() };
        E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        called("proxy add ref", this);
        2
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        called("proxy released", this);
        0
    }

    static REFUSING: UnknownTable = UnknownTable { query: refuse, add_ref, release };

    fn make_on<T>(api: &'static Api, wrap: impl FnOnce(*mut c_void) -> Option<T>) -> Option<Made<T>> {
        make(api, 2, null_mut(), HWND(null_mut()), &DXGI_SWAP_CHAIN_DESC1::default(), null_mut(), null_mut(), wrap, drain)
    }

    fn make_with<T>(wrap: impl FnOnce(*mut c_void) -> Option<T>) -> Option<Made<T>> {
        make_on(leaked(), wrap)
    }

    fn proxied(chain: *mut c_void) -> Option<Proxy> {
        Some(Proxy(chain as usize))
    }

    fn contexts_on(api: &'static Api, fg: usize, xell: usize) -> Contexts {
        Contexts { fg: fg as Handle, api, xell: Some(Context { raw: xell as Handle, api }), drain: None }
    }

    fn contexts(fg: usize, xell: usize) -> Contexts {
        contexts_on(leaked(), fg, xell)
    }

    fn running(contexts: Contexts) -> Running {
        Running { contexts, id: 0, flags: MADE_FLAGS, interpolated: 1, max_interpolated: 1, enabled: false, tagged: false, camera: None, slept: None, kept: VecDeque::new(), meter: Meter::new() }
    }

    fn assert_none_leaked() {
        let all = calls();
        for (made, gone) in [("xell create", "xell destroy"), ("fg create", "fg destroy")] {
            let created = all.iter().filter(|(what, _)| *what == made).count();
            let destroyed = all.iter().filter(|(what, _)| *what == gone).count();
            assert_eq!(created, destroyed, "{made} {created} times, {gone} {destroyed} times: {all:?}");
        }
    }

    #[test]
    fn xell_is_destroyed_when_frame_generation_cannot_be_made() {
        for step in [Fails::SleepMode, Fails::FgCreate] {
            fresh(step);
            assert!(make_with(proxied).is_none());
            assert_eq!(destroys(), [("xell destroy", XELL)]);
            assert_none_leaked();
        }
    }

    #[test]
    fn a_refused_swap_chain_destroys_frame_generation_before_xell() {
        for step in [Fails::Latency, Fails::Init, Fails::ChainPointer] {
            fresh(step);
            assert!(make_with(proxied).is_none());
            assert_eq!(calls()[2..], [("queue drained", 0), ("fg destroy", FG), ("xell destroy", XELL)]);
            assert_none_leaked();
        }
    }

    fn software_queue() -> (&'static crate::host::Host, ID3D12CommandQueue) {
        use windows::Win32::Graphics::Direct3D12::{D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC};
        larp_core::logging::init();
        let host = crate::host::host().expect("software D3D12 device");
        let desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
        let queue = unsafe { host.device.CreateCommandQueue(&desc) }.expect("CreateCommandQueue");
        (host, queue)
    }

    #[test]
    fn a_queue_drains_only_once_the_work_before_it_has_run() {
        let (host, queue) = software_queue();
        let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.expect("CreateFence");
        unsafe { queue.Wait(&gate, 1) }.expect("Wait");
        let drained_while_closed = drained(&host.device, &queue, 100);
        unsafe { gate.Signal(1) }.expect("Signal");
        assert!(!drained_while_closed);
        assert!(drained(&host.device, &queue, DRAIN_WAIT_MS));
    }

    #[test]
    fn a_fence_signalled_for_a_removed_device_is_not_a_drain() {
        let (host, queue) = software_queue();
        let fence: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.expect("CreateFence");
        let wait = |event| unsafe { WaitForSingleObject(event, DRAIN_WAIT_MS) } == WAIT_OBJECT_0;
        let removed_read = std::cell::Cell::new(false);
        let removed = drain_on(&queue, &fence, wait, |_| {
            removed_read.set(true);
            u64::MAX
        });
        assert!(removed_read.get() && !removed);
        assert!(drain_on(&queue, &fence, wait, |fence| unsafe { fence.GetCompletedValue() }));
    }

    #[test]
    fn only_the_drain_fences_own_value_counts_as_landed() {
        assert!(landed(1));
        assert!(!landed(0));
        assert!(!landed(u64::MAX));
    }

    #[test]
    fn a_refused_xell_destroy_stops_any_more_swap_chains() {
        let api = leaked();
        fresh(Fails::FgCreate);
        REFUSE_XELL_DESTROY.with(|r| r.set(true));
        assert!(make_on(api, proxied).is_none());
        assert_eq!(destroys(), [("xell destroy refused", XELL)]);
        fresh(Fails::Nothing);
        assert!(make_on(api, proxied).is_none());
        assert!(calls().is_empty());
    }

    #[test]
    fn a_running_swap_chain_whose_queue_does_not_drain_keeps_both_contexts() {
        let _globals = globals();
        let api = leaked();
        let slot = Mutex::new(None);
        let presents = AtomicBool::new(false);
        fresh(Fails::Nothing);
        let Made { swap_chain, contexts, .. } = make_on(api, proxied).expect("made");
        drop(swap_chain);
        install(&slot, &presents, running(contexts));
        UNDRAINED.with(|u| u.set(true));
        retire(&slot, &presents);
        assert_eq!(calls()[2..], [("proxy released", CHAIN), ("queue not drained", 0)]);
        fresh(Fails::Nothing);
        assert!(make_on(api, proxied).is_none());
        assert!(calls().is_empty());
    }

    #[test]
    fn an_undrained_queue_keeps_both_contexts_and_no_swap_chain_is_made_again() {
        let api = leaked();
        fresh(Fails::Init);
        UNDRAINED.with(|u| u.set(true));
        assert!(make_on(api, proxied).is_none());
        assert_eq!(calls()[2..], [("queue not drained", 0)]);
        fresh(Fails::Nothing);
        assert!(make_on(api, proxied).is_none());
        assert!(calls().is_empty());
    }

    #[test]
    fn a_proxy_that_does_not_cast_is_released_before_both_contexts() {
        let object = RefusingSwapChain { table: &REFUSING };
        let at = std::ptr::from_ref(&object) as usize;
        fresh(Fails::Nothing);
        CHAIN_OUT.with(|c| c.set(at));
        assert!(make_with(proxy).is_none());
        assert_eq!(calls()[2..], [("proxy released", at), ("queue drained", 0), ("fg destroy", FG), ("xell destroy", XELL)]);
        assert_none_leaked();
    }

    #[test]
    fn an_unread_limit_or_a_refused_multiplier_releases_the_proxy_before_both_contexts() {
        for step in [Fails::Properties, Fails::Multiplier] {
            fresh(step);
            assert!(make_with(proxied).is_none());
            assert_eq!(calls()[2..], [("proxy released", CHAIN), ("queue drained", 0), ("fg destroy", FG), ("xell destroy", XELL)]);
            assert_none_leaked();
        }
    }

    #[test]
    fn sdk_warnings_are_successes_and_keep_every_handle() {
        fresh(Fails::Warns);
        let made = make_with(proxied).expect("warnings make the swap chain");
        assert_eq!(made.swap_chain.0, CHAIN);
        assert!(destroys().is_empty());
        drop(made);
        assert_eq!(calls()[2..], [("proxy released", CHAIN), ("queue drained", 0), ("fg destroy", FG), ("xell destroy", XELL)]);
        assert_none_leaked();
    }

    #[test]
    fn a_made_swap_chain_keeps_both_contexts_until_its_running_state_goes() {
        fresh(Fails::Nothing);
        let made = make_with(proxied).expect("made");
        assert_eq!(made.swap_chain.0, CHAIN);
        let Made { swap_chain, contexts, .. } = made;
        drop(swap_chain);
        let running = running(contexts);
        assert!(destroys().is_empty());
        drop(running);
        assert_eq!(destroys(), [("fg destroy", FG), ("xell destroy", XELL)]);
        assert_none_leaked();
    }

    #[test]
    fn replacing_the_running_swap_chain_destroys_the_old_contexts_in_order() {
        let _globals = globals();
        let slot = Mutex::new(None);
        let presents = AtomicBool::new(false);
        fresh(Fails::Nothing);
        install(&slot, &presents, running(contexts(0xA1, 0xA2)));
        assert!(presents.load(Acquire));
        CAPPED_TO.store(2, Relaxed);
        SHOWN_EACH.store(3, Relaxed);
        retire(&slot, &presents);
        assert!(!presents.load(Acquire));
        assert_eq!(CAPPED_TO.load(Relaxed), 0);
        assert_eq!(SHOWN_EACH.load(Relaxed), 0);
        assert_eq!(destroys(), [("fg destroy", 0xA1), ("xell destroy", 0xA2)]);
        install(&slot, &presents, running(contexts(0xB1, 0xB2)));
        assert_eq!(destroys().len(), 2);
        install(&slot, &presents, running(contexts(0xC1, 0xC2)));
        assert_eq!(destroys()[2..], [("fg destroy", 0xB1), ("xell destroy", 0xB2)]);
        retire(&slot, &presents);
        assert_eq!(destroys()[4..], [("fg destroy", 0xC1), ("xell destroy", 0xC2)]);
        assert!(slot.lock().unwrap().is_none());
        retire(&slot, &presents);
        assert_eq!(destroys().len(), 6);
    }

    #[test]
    fn a_refused_frame_generation_destroy_keeps_xell_and_no_swap_chain_is_made_again() {
        let _globals = globals();
        let api = leaked();
        let slot = Mutex::new(None);
        let presents = AtomicBool::new(false);
        fresh(Fails::Nothing);
        install(&slot, &presents, running(contexts_on(api, 0xD1, 0xD2)));
        refuse_destroys();
        retire(&slot, &presents);
        assert!(!presents.load(Acquire));
        assert_eq!(destroys(), [("fg destroy refused", 0xD1)]);
        assert!(slot.lock().unwrap().is_none());
        fresh(Fails::Nothing);
        for _ in 0..2 {
            retire(&slot, &presents);
            assert!(make_on(api, proxied).is_none());
        }
        assert!(calls().is_empty());
        assert!(make_with(proxied).is_some());
    }

    #[test]
    fn a_refused_destroy_while_undoing_a_partial_swap_chain_keeps_xell_and_no_swap_chain_is_made_again() {
        let api = leaked();
        fresh(Fails::Init);
        refuse_destroys();
        assert!(make_on(api, proxied).is_none());
        assert_eq!(calls()[2..], [("queue drained", 0), ("fg destroy refused", FG)]);
        fresh(Fails::Nothing);
        assert!(make_on(api, proxied).is_none());
        assert!(calls().is_empty());
    }

    fn step(ran: &RefCell<Vec<usize>>, at: usize, code: i32) -> impl FnMut() -> i32 + '_ {
        move || {
            ran.borrow_mut().push(at);
            code
        }
    }

    #[test]
    fn a_refused_enable_or_disable_is_retried_on_the_next_request() {
        let _globals = globals();
        fresh(Fails::Enable);
        let api = leaked();
        let mut running = running(contexts_on(api, FG, XELL));
        set_enabled(api, &mut running, true);
        assert!(!running.enabled);
        FAILS.with(|f| f.set(Fails::Warns));
        set_enabled(api, &mut running, true);
        assert!(running.enabled);
        FAILS.with(|f| f.set(Fails::Enable));
        set_enabled(api, &mut running, false);
        assert!(running.enabled);
        FAILS.with(|f| f.set(Fails::Nothing));
        set_enabled(api, &mut running, false);
        assert!(!running.enabled);
        assert_eq!(calls(), [("enable", FG), ("enable", FG), ("disable", FG), ("disable", FG)]);
        assert_eq!(running.meter.pauses, 1);
    }

    #[test]
    fn a_base_only_or_unreadable_present_clears_the_previous_multiplier() {
        let _globals = globals();
        fresh(Fails::Nothing);
        let api = leaked();
        let mut running = running(contexts_on(api, FG, XELL));
        running.enabled = true;
        for (code, frames, result) in [(SUCCESS, 1, 6), (MISSING_PRESENT_STATUS, 2, SUCCESS), (-4, 2, SUCCESS)] {
            PRESENT_STATUS.with(|s| s.set((SUCCESS, 2, SUCCESS)));
            finish_present(api, &mut running);
            assert_eq!(shown_each(), 2);
            PRESENT_STATUS.with(|s| s.set((code, frames, result)));
            finish_present(api, &mut running);
            assert_eq!(shown_each(), 0);
            assert!(running.enabled);
        }
        assert_eq!(running.meter.presents, 6);
        assert_eq!(running.meter.shown, 9);
    }

    #[test]
    fn history_starts_anew_when_the_camera_moves_between_the_title_and_the_lens() {
        use CameraSource::{Projection, Real, Synced};
        for steady in [Projection, Real, Synced] {
            assert!(!starts_history_anew(false, true, Some(steady), steady), "{steady:?}");
            assert!(starts_history_anew(true, true, Some(steady), steady), "{steady:?}: asked");
            assert!(starts_history_anew(false, false, Some(steady), steady), "{steady:?}: paused");
            assert!(starts_history_anew(false, true, None, steady), "{steady:?}: after a gap");
        }
        for (was, now) in [(Real, Projection), (Projection, Real), (Synced, Projection), (Projection, Synced)] {
            assert!(starts_history_anew(false, true, Some(was), now), "{was:?} to {now:?}");
        }
        assert!(!starts_history_anew(false, true, Some(Real), Synced));
        assert!(!starts_history_anew(false, true, Some(Synced), Real));
    }

    #[test]
    fn frame_tags_go_on_past_sdk_warnings_and_stop_at_the_first_error() {
        let ran = RefCell::new(Vec::new());
        let codes = [WARNING_OLD_DRIVER, SUCCESS, WARNING_OLD_DRIVER, WARNING_OLD_DRIVER];
        let [mut a, mut b, mut c, mut d] = [0, 1, 2, 3].map(|at| step(&ran, at, codes[at]));
        assert!(succeeded(in_turn(&mut [&mut a, &mut b, &mut c, &mut d])));
        assert_eq!(*ran.borrow(), [0, 1, 2, 3]);
        ran.borrow_mut().clear();
        let codes = [WARNING_OLD_DRIVER, POINTER_STILL_IN_USE, SUCCESS, SUCCESS];
        let [mut a, mut b, mut c, mut d] = [0, 1, 2, 3].map(|at| step(&ran, at, codes[at]));
        assert_eq!(in_turn(&mut [&mut a, &mut b, &mut c, &mut d]), POINTER_STILL_IN_USE);
        assert_eq!(*ran.borrow(), [0, 1]);
    }

    #[test]
    fn xefg_kept_input_copies_hold_arc_strong_count_until_list_and_retired_leases_release() {
        let pooled = Arc::new(0xDEAD_BEEFu64);
        let handoff: KeptCopy = pooled.clone();

        let list_hold = Arc::clone(&handoff);
        let mut kept: VecDeque<KeptCopy> = VecDeque::new();
        let mut retired: Vec<KeptCopy> = Vec::new();
        keep_tagged_copy(&mut kept, handoff, |old| retired.push(old));

        assert_eq!(Arc::strong_count(&pooled), 3);
        assert!(retired.is_empty());

        drop(list_hold);
        assert_eq!(Arc::strong_count(&pooled), 2);

        for tag_id in 1u64..=2 {
            let next: KeptCopy = Arc::new(tag_id);
            keep_tagged_copy(&mut kept, next, |old| retired.push(old));
        }
        assert_eq!(kept.len(), MAX_KEPT);
        assert_eq!(retired.len(), 1);
        assert_eq!(Arc::strong_count(&pooled), 2);

        retired.clear();
        assert_eq!(Arc::strong_count(&pooled), 1);

        let pooled2 = Arc::new(0xCAFE_BABEu64);
        let handoff2: KeptCopy = pooled2.clone();
        let mut kept2: VecDeque<KeptCopy> = VecDeque::new();
        keep_tagged_copy(&mut kept2, handoff2, |_| panic!("should stay within MAX_KEPT"));
        let mut retired_batches: Vec<VecDeque<KeptCopy>> = Vec::new();
        retire_all_kept(&mut kept2, |batch| retired_batches.push(batch));
        assert!(kept2.is_empty());
        assert_eq!(retired_batches.len(), 1);
        assert_eq!(Arc::strong_count(&pooled2), 2);
        retired_batches.clear();
        assert_eq!(Arc::strong_count(&pooled2), 1);
    }

    #[test]
    fn parse_asked_multiplier_and_live_override_cover_2x_to_4x_and_live_pause() {
        assert_eq!(parse_asked_multiplier(None), 0);
        assert_eq!(parse_asked_multiplier(Some("0")), 0);
        assert_eq!(parse_asked_multiplier(Some("1")), 0);
        assert_eq!(parse_asked_multiplier(Some("2")), 2);
        assert_eq!(parse_asked_multiplier(Some("3x")), 3);
        assert_eq!(parse_asked_multiplier(Some("4X")), 4);
        assert_eq!(parse_asked_multiplier(Some("5x")), 0);

        assert_eq!(live_asked_multiplier(3, LIVE_UNSET), 3);
        assert_eq!(live_asked_multiplier(3, 0), 0);
        assert_eq!(live_asked_multiplier(2, 4), 4);
    }

    #[test]
    fn fg_backend_xess_asks_for_xess_fg_at_the_frame_generation_multiplier_unless_xess_fg_says_otherwise() {
        assert_eq!(asked_from(None, None, Some("xess"), None), 2);
        assert_eq!(asked_from(None, None, Some(" XeSS "), Some("3x")), 3);
        assert_eq!(asked_from(None, None, Some("xess"), Some("4")), 4);
        assert_eq!(asked_from(None, None, Some("xess"), Some("6x")), 4);
        assert_eq!(asked_from(None, None, Some("xess"), Some("2")), 2);
        assert_eq!(asked_from(None, None, Some("xess"), Some("off")), 0);
        assert_eq!(asked_from(None, None, Some("xess"), Some("0")), 0);
        assert_eq!(asked_from(None, Some("xess"), None, Some("3x")), 3);
        assert_eq!(asked_from(None, Some(" XESS "), None, None), 2);
        assert_eq!(asked_from(Some("0"), None, Some("xess"), Some("3x")), 0);
        assert_eq!(asked_from(Some("4"), None, Some("xess"), Some("2x")), 4);
        assert_eq!(asked_from(Some(" "), None, Some("xess"), Some("3x")), 3);
        assert_eq!(asked_from(None, Some("dlss"), Some("xess"), Some("3x")), 0);
        for backend in [None, Some("fsr"), Some("dlss_ngx"), Some("dlss_streamline"), Some("auto")] {
            assert_eq!(asked_from(None, None, backend, Some("3x")), 0, "{backend:?}");
        }
    }

    #[test]
    fn an_explicit_other_generator_ignores_an_inherited_xess_fg() {
        for other in ["fsr", " FSR ", "dlss", "dlss_ngx", "ngx", "native", "dlss_streamline", "streamline", "off", "0", "false"] {
            assert_eq!(asked_from(Some("2"), None, Some(other), None), 0, "backend {other:?}");
            assert_eq!(asked_from(Some("2"), Some(other), None, None), 0, "generator {other:?}");
        }
        assert_eq!(asked_from(Some("2"), None, Some("xess"), None), 2);
        assert_eq!(asked_from(Some("3"), Some("xess"), None, None), 3);
        assert_eq!(asked_from(Some("2"), None, Some("auto"), None), 2);
        assert_eq!(asked_from(Some("2"), None, None, None), 2);
        assert_eq!(asked_from(Some("2"), Some("xess"), Some("streamline"), None), 2);
        assert_eq!(asked_from(Some("2"), Some("fsr"), Some("xess"), None), 0);
    }
}
