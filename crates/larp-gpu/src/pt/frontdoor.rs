use super::*;
use crate::rrdecode::frontdoor::GuideStream;
use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicUsize,
    Ordering::{Acquire, AcqRel, Release},
};

#[derive(Clone)]
pub struct SceneHandle(pub(crate) crate::rt::PtScene);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Material {
    pub viewport: u32,
    pub size: [u32; 2],
    pub ids: [usize; 3],
    pub index: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Refusal {
    NoContext = 0,
    NoView = 1,
    NoTarget = 2,
    GiGatesOff = 3,
    NoScene = 4,
    TlasUnready = 5,
    Format = 6,
    Surface = 7,
    Layout = 8,
    SunDir = 9,
    BounceUnwired = 10,
    Dispatch = 11,
}

const REFUSAL_COUNT: usize = 12;

pub(crate) struct Continuation {
    pub serial: u64,
    pub scene: Option<crate::rt::PtScene>,
    pub jitter: [f32; 2],
    pub wet: Option<GuideStream>,
    pub readable: bool,
    material: Material,
    pub(crate) render_id: u64,
    pub(crate) epoch: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum GuideExit {
    NoLens = 0,
    NoReads = 1,
    NoScene = 2,
    TlasUnready = 3,
    Dispatch = 4,
    Other = 5,
}

const GUIDE_EXIT_COUNT: usize = 6;

#[derive(Clone)]
pub(crate) struct Ticket {
    pub(crate) viewport: u32,
    pub(crate) render_id: u64,
    pub(crate) epoch: u64,
    pub(crate) size: [u32; 2],
    pub(crate) depth: usize,
    pub(crate) jitter: [f32; 2],
    pub(crate) readable: Option<Material>,
    pub(crate) fallback_scene: Option<crate::rt::PtScene>,
}

static INSTALLED: AtomicBool = AtomicBool::new(false);
// The upper byte is free in a Windows x64 user address. Publish the runtime
// mode and RR-only depth together so a depth write needs one load.
const MODE_SHIFT: u32 = 56;
const DEPTH_MASK: usize = (1 << MODE_SHIFT) - 1;
const PT_MODE_MASK: usize = 0xf << MODE_SHIFT;
const STANDALONE_SHIFT: u32 = MODE_SHIFT + 4;
const STANDALONE_MASK: usize = 0xf << STANDALONE_SHIFT;
static MODE_AND_STENCIL: AtomicUsize = AtomicUsize::new(0);
static ASKED_MODE: AtomicU8 = AtomicU8::new(0);
static PENDING_MODE: AtomicBool = AtomicBool::new(false);
static ASKED_RTAO: AtomicBool = AtomicBool::new(false);
const STANDALONE_OFF: u8 = 0;
const STANDALONE_RTAO: u8 = 1;
const STANDALONE_GI: u8 = 2;
static PENDING_RTAO: AtomicBool = AtomicBool::new(false);
static PENDING_GI: AtomicBool = AtomicBool::new(false);
static LAST_ERROR: Mutex<Option<&'static str>> = Mutex::new(None);
static CURRENT: Mutex<[Option<Continuation>; 2]> = Mutex::new([None, None]);
static LIT: Mutex<[Option<(u64, u64, crate::rt::PtScene)>; 2]> = Mutex::new([None, None]);
thread_local! {
    static READABLE: std::cell::Cell<Option<(Material, u64, u64)>> = const { std::cell::Cell::new(None) };
}
static EPOCH: AtomicU64 = AtomicU64::new(1);
static SERIAL: AtomicU64 = AtomicU64::new(1);
static VIEW: OnceLock<fn() -> Option<(u32, u64)>> = OnceLock::new();
static SCENE_RESOLVER: OnceLock<fn() -> Option<SceneHandle>> = OnceLock::new();
static RESET_HOOK: OnceLock<fn()> = OnceLock::new();
static SCENE_REFUSED: AtomicU64 = AtomicU64::new(0);
static BOUNCE_REFUSED: AtomicU64 = AtomicU64::new(0);
static LIGHT_REFUSED: AtomicU64 = AtomicU64::new(0);
static MATERIAL_REFUSED: AtomicU64 = AtomicU64::new(0);
static UNPAIRED: AtomicU64 = AtomicU64::new(0);
static UNREADABLE: AtomicU64 = AtomicU64::new(0);
static ADMITTED_GI: AtomicU64 = AtomicU64::new(0);
static ADMITTED_SUN: AtomicU64 = AtomicU64::new(0);
static ADMITTED_RTAO: AtomicU64 = AtomicU64::new(0);
static ADMITTED_BOUNCE: AtomicU64 = AtomicU64::new(0);
static SUBMITTED_BOUNCE: AtomicU64 = AtomicU64::new(0);
static COMPLETED_BOUNCE: AtomicU64 = AtomicU64::new(0);
static BOUNCE_FALLBACK: AtomicU64 = AtomicU64::new(0);
static FALLBACK_GI: AtomicU64 = AtomicU64::new(0);
static FALLBACK_SUN: AtomicU64 = AtomicU64::new(0);

pub(super) fn note_bounce_admitted() {
    ADMITTED_BOUNCE.fetch_add(1, Relaxed);
}
pub(super) fn note_bounce_submitted() {
    SUBMITTED_BOUNCE.fetch_add(1, Relaxed);
}
pub(super) fn note_bounce_completed() {
    COMPLETED_BOUNCE.fetch_add(1, Relaxed);
}
pub(super) fn note_bounce_fallback() {
    BOUNCE_FALLBACK.fetch_add(1, Relaxed);
}
static REFUSED: [AtomicU64; REFUSAL_COUNT] = [const { AtomicU64::new(0) }; REFUSAL_COUNT];
static SKIPPED_SUN: AtomicU64 = AtomicU64::new(0);
static SUN_IS_DARK: AtomicBool = AtomicBool::new(false);
static GUIDE_REFUSED: [AtomicU64; GUIDE_EXIT_COUNT] = [const { AtomicU64::new(0) }; GUIDE_EXIT_COUNT];

pub fn record_refusal(reason: Refusal) {
    REFUSED[reason as usize].fetch_add(1, Relaxed);
    if !matches!(reason, Refusal::BounceUnwired) {
        LIGHT_REFUSED.fetch_add(1, Relaxed);
    }
}

pub(crate) fn record_guide_exit(exit: GuideExit) {
    GUIDE_REFUSED[exit as usize].fetch_add(1, Relaxed);
}

const NOT_INSTALLED: &str = "path tracing hooks are not installed for this build";
const WITHOUT_RR: &str = "path tracing needs DLSS Ray Reconstruction, which is not available on this PC";
const WAITS_FOR_RR: &str = "path tracing needs DLSS Ray Reconstruction running";
const UNDER_PATH_TRACING: &str = "path tracing already traces the indirect light";
const GI_ONLY: &str = "standalone path traced GI owns the indirect light";
const WITHOUT_UPSCALER: &str = "standalone RTAO needs DLSS, DLAA, FSR or XeSS running";
const GI_WITHOUT_UPSCALER: &str = "standalone path traced GI needs DLSS, DLAA, FSR or XeSS running";

/// Registers the title view reader. Path tracing stays unavailable until
/// [`publish`] reports that every hook is in place.
pub fn install(view: fn() -> Option<(u32, u64)>) -> bool {
    VIEW.set(view).is_ok()
}

/// Makes path tracing available, in the profile this session booted with.
pub fn publish() {
    let boot = if super::gi_only_asked() { 0 } else { config::boot_profile_mode() as u8 };
    ASKED_MODE.store(boot, Release);
    set_runtime_mode(boot);
    let rtao = config::boot_rtao(std::env::var("LARP_STANDALONE_RTAO").ok().as_deref());
    ASKED_RTAO.store(rtao, Release);
    set_standalone(rtao);
    INSTALLED.store(true, Release);
}

pub fn is_installed() -> bool {
    INSTALLED.load(Acquire)
}

pub fn install_scene_resolver(resolve: fn() -> Option<SceneHandle>) {
    let _ = SCENE_RESOLVER.set(resolve);
}

pub fn install_reset_hook(hook: fn()) {
    let _ = RESET_HOOK.set(hook);
}

pub fn runtime_mode() -> u8 {
    path_tracing_mode(MODE_AND_STENCIL.load(Acquire))
}

fn path_tracing_mode(state: usize) -> u8 {
    ((state & PT_MODE_MASK) >> MODE_SHIFT) as u8
}

fn standalone_mode(state: usize) -> u8 {
    (state >> STANDALONE_SHIFT) as u8
}

fn set_runtime_mode(mode: u8) {
    let mode = usize::from(mode) << MODE_SHIFT;
    let _ = MODE_AND_STENCIL.fetch_update(Release, Relaxed, |old| Some(mode | (old & !PT_MODE_MASK)));
}

/// The path tracing mode asked for and why it is not running, once the
/// frame reset that was to start it has gone by.
pub fn suspended() -> Option<(u8, &'static str)> {
    let asked = ASKED_MODE.load(Acquire);
    (asked != 0 && !PENDING_MODE.load(Acquire) && runtime_mode() == 0)
        .then(|| (asked, last_error().unwrap_or(WAITS_FOR_RR)))
}

pub fn last_error() -> Option<&'static str> {
    *LAST_ERROR.lock().unwrap_or_else(|e| e.into_inner())
}

fn set_last_error(why: Option<&'static str>) {
    *LAST_ERROR.lock().unwrap_or_else(|e| e.into_inner()) = why;
}

pub fn check_hardware_support() -> Result<(), &'static str> {
    match crate::host::made_host() {
        Some(h) => gpu::supported(&h.device),
        None => Ok(()),
    }
}

/// Whether path tracing can run on this build and GPU at all.
pub fn available() -> Result<(), &'static str> {
    if !is_installed() {
        return Err(NOT_INSTALLED);
    }
    check_hardware_support()
}

/// Whether path tracing can be turned on now: [`available`], and DLSS Ray Reconstruction is ready.
pub fn pickable() -> Result<(), &'static str> {
    available()?;
    let ready = crate::host::made_host().is_none()
        || crate::upscaler::control::ready(crate::upscaler::control::DLSS_RR);
    if ready { Ok(()) } else { Err(WITHOUT_RR) }
}

/// Whether path tracing, in any profile or as standalone GI, is asked for.
pub fn light_tracing_asked() -> bool {
    ASKED_MODE.load(Acquire) != 0 || super::gi_only_asked()
}

/// Asks for a path tracing profile, in place of standalone path traced GI, from the next frame
/// reset on.
pub fn ask_mode(mode: u8) -> Result<(), &'static str> {
    let asked = if mode > 2 { 0 } else { mode };
    if asked != 0
        && let Err(why) = available()
    {
        set_last_error(Some(why));
        return Err(why);
    }
    if asked != 0 && super::switches::swap_gi_only(false) {
        PENDING_GI.store(true, Release);
    }
    set_last_error(None);
    if ASKED_MODE.swap(asked, AcqRel) == asked && runtime_mode() == asked {
        return Ok(());
    }
    PENDING_MODE.store(true, Release);
    crate::upscaler::control::request_pt_reset();
    Ok(())
}

/// Asks for ambient occlusion rays without path tracing, from the next frame reset on.
pub fn ask_rtao(on: bool) -> Result<(), &'static str> {
    if on {
        available()?;
    }
    let running = standalone_mode(MODE_AND_STENCIL.load(Acquire)) == STANDALONE_RTAO;
    if ASKED_RTAO.swap(on, AcqRel) == on && running == on {
        return Ok(());
    }
    PENDING_RTAO.store(true, Release);
    crate::upscaler::control::request_pt_reset();
    Ok(())
}

/// Asks for path traced diffuse light alone, in place of path tracing and standalone ambient
/// occlusion, from the next frame reset on.
pub fn ask_gi_only(on: bool) -> Result<(), &'static str> {
    if on {
        super::gi_only_available()?;
        if ASKED_MODE.swap(0, AcqRel) != 0 {
            set_last_error(None);
            PENDING_MODE.store(true, Release);
        }
    }
    if super::switches::swap_gi_only(on) == on && gi_only_runs() == on {
        return Ok(());
    }
    PENDING_GI.store(true, Release);
    crate::upscaler::control::request_pt_reset();
    Ok(())
}

pub(super) fn gi_only_runs() -> bool {
    standalone_mode(MODE_AND_STENCIL.load(Acquire)) == STANDALONE_GI
}

/// Whether standalone path traced GI traces the indirect light now.
pub fn gi_only_running() -> bool {
    indirect_owner() == Some(config::Owner::GiOnly)
}

/// Whether standalone ambient occlusion traces the indirect light now.
pub fn rtao_running() -> bool {
    indirect_owner() == Some(config::Owner::Rtao)
}

/// Whether a path tracing, occlusion or GI switch still waits for its frame reset.
pub fn switch_pending() -> bool {
    [&PENDING_MODE, &PENDING_RTAO, &PENDING_GI].into_iter().any(|pending| pending.load(Acquire))
}

/// Why the standalone path traced GI asked for is not tracing, once its frame reset has gone by.
pub fn gi_only_held() -> Option<&'static str> {
    if !super::gi_only_asked() || PENDING_GI.load(Acquire) {
        return None;
    }
    if let Err(why) = super::gi_only_available() {
        return Some(why);
    }
    (!crate::upscaler::control::answers()).then_some(GI_WITHOUT_UPSCALER)
}

pub fn rtao_asked() -> bool {
    ASKED_RTAO.load(Acquire)
}

/// Why the standalone ambient occlusion asked for is not tracing, once its frame reset has gone by.
pub fn rtao_held() -> Option<&'static str> {
    if !rtao_asked() || PENDING_RTAO.load(Acquire) {
        return None;
    }
    if let Err(why) = available() {
        return Some(why);
    }
    if active() {
        return Some(UNDER_PATH_TRACING);
    }
    if super::gi_only_asked() {
        return Some(GI_ONLY);
    }
    (!crate::upscaler::control::answers()).then_some(WITHOUT_UPSCALER)
}

fn set_standalone(rtao: bool) {
    let mode = if super::gi_only_asked() {
        STANDALONE_GI
    } else if rtao {
        STANDALONE_RTAO
    } else {
        STANDALONE_OFF
    };
    super::switches::changing(|| {
        let mode = usize::from(mode) << STANDALONE_SHIFT;
        let _ = MODE_AND_STENCIL.fetch_update(Release, Relaxed, |old| Some(mode | (old & !STANDALONE_MASK)));
    });
}

/// Whether a pass of this runtime, path traced or standalone, traces the indirect light.
pub fn owns_indirect() -> bool {
    indirect_owner().is_some()
}

pub(super) fn indirect_owner() -> Option<config::Owner> {
    let state = MODE_AND_STENCIL.load(Acquire);
    match path_tracing_mode(state) {
        0 => match standalone_mode(state) {
            STANDALONE_GI if crate::upscaler::control::answers() => Some(config::Owner::GiOnly),
            STANDALONE_RTAO if crate::upscaler::control::answers() => Some(config::Owner::Rtao),
            _ => None,
        },
        mode => Some(config::Owner::PathTracing(mode)),
    }
}

pub(crate) fn on_frame_reset(rr_active: bool) {
    reset();
    PENDING_RTAO.store(false, Release);
    PENDING_GI.store(false, Release);
    set_standalone(rtao_asked() && available().is_ok());
    PENDING_MODE.store(false, Release);
    let asked = ASKED_MODE.load(Acquire);
    let refused = if asked == 0 {
        None
    } else if let Err(why) = available() {
        Some(why)
    } else {
        (!rr_active).then_some(WAITS_FOR_RR)
    };
    set_last_error(refused);
    let next = if refused.is_some() { 0 } else { asked };
    set_runtime_mode(next);
    super::owner_changed();
    super::reuse::release_unasked();
}

/// Ends every pass, ticket and target pairing made so far: only for a frame
/// reset and for the release of the targets.
pub fn reset() {
    EPOCH.fetch_add(1, AcqRel);
    clear_work();
    super::scene::forget_hit_scene();
    super::scene::clear_live_ic();
    super::probe_step1::on_reset();
    super::reuse::cancel_probe_split(None);
    WET_COUNTERS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    if let Some(hook) = RESET_HOOK.get() {
        hook();
    }
}

/// Drops the work waiting for a ray reconstruction dispatch, and leaves the
/// epoch and the native targets' state as they are.
pub fn clear_work() {
    track_material_stencil(0);
    *CURRENT.lock().unwrap_or_else(|e| e.into_inner()) = [None, None];
    clear_lit();
}

fn clear_lit() {
    *LIT.lock().unwrap_or_else(|e| e.into_inner()) = [None, None];
}

pub fn begin(viewport: u32) {
    if let Some(slot) = CURRENT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_mut(viewport as usize)
    {
        *slot = None;
    }
    if let Some(slot) = LIT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_mut(viewport as usize)
    {
        *slot = None;
    }
}

pub(crate) fn active() -> bool {
    runtime_mode() != 0
}

pub fn is_active() -> bool {
    active()
}

/// The selected-lobe producer feeds native RR guides independently of PT.
pub fn reads_material() -> bool {
    (active() || crate::dlss::rr_denoising()) && crate::upscaler::reads_guides()
}

pub(crate) fn tracks_material() -> bool {
    MODE_AND_STENCIL.load(Acquire) & !STANDALONE_MASK != 0
}

#[inline]
pub(crate) fn tracks_stencil_write(depth: usize) -> bool {
    let mode_and_stencil = MODE_AND_STENCIL.load(Acquire) & !STANDALONE_MASK;
    mode_and_stencil != 0 && (mode_and_stencil > DEPTH_MASK || depth == mode_and_stencil)
}

pub fn track_material_stencil(depth: usize) {
    debug_assert!(depth <= DEPTH_MASK);
    let _ = MODE_AND_STENCIL.fetch_update(Release, Relaxed, |old| Some(depth | (old & !DEPTH_MASK)));
}

pub fn current_epoch() -> u64 {
    EPOCH.load(Acquire)
}

/// # Safety
/// All named title resources are live in the open producer command list.
pub unsafe fn material(command: usize, m: Material, producer: Option<GuideStream>) -> bool {
    let Some((viewport, render_id)) = VIEW.get().and_then(|view| view()) else {
        return false;
    };
    if viewport != m.viewport
        || viewport > 1
        || m.index > 1
        || m.ids[0] == 0
        || m.size.contains(&0)
        || !crate::upscaler::reads_guides()
    {
        MATERIAL_REFUSED.fetch_add(1, Relaxed);
        return false;
    }
    unsafe { store_material(viewport, render_id, command, m, producer) }
}

pub(super) unsafe fn store_material(
    viewport: u32,
    render_id: u64,
    command: usize,
    m: Material,
    producer: Option<GuideStream>,
) -> bool {
    let slot = viewport as usize;
    let serial = SERIAL.fetch_add(1, Relaxed);
    if let Some(stream) = &producer {
        unsafe { stream.after_writeback(command, viewport, render_id, m.ids) };
        CURRENT.lock().unwrap_or_else(|e| e.into_inner())[slot] = Some(Continuation {
            serial,
            scene: None,
            jitter: [0.; 2],
            wet: producer,
            readable: false,
            material: m,
            render_id,
            epoch: current_epoch(),
        });
    } else {
        let mut current = CURRENT.lock().unwrap_or_else(|e| e.into_inner());
        if current[slot]
            .as_ref()
            .is_some_and(|c| c.render_id == render_id && c.wet.is_some())
        {
            return true;
        }
        current[slot] = Some(Continuation {
            serial,
            scene: None,
            jitter: [0.; 2],
            wet: None,
            readable: false,
            material: m,
            render_id,
            epoch: current_epoch(),
        });
        drop(current);
        MATERIAL_REFUSED.fetch_add(1, Relaxed);
    }
    crate::upscaler::native_guides_ready();
    true
}

pub fn wet_views(ids: [usize; 3], handles: [u64; 2]) -> bool {
    let [coat, flags] = handles.map(|handle| crate::descriptor::view_safe(handle, false));
    let valid = matches!(coat,Some(crate::descriptor::View::Shader(id,Some(d))) if id==ids[1]
        && d[1]==4 && d[4]==0 && d[6]==0 && crate::resource::pc_format(d[0])==87)
        && matches!(flags,Some(crate::descriptor::View::Shader(id,Some(d))) if id==ids[2]
        && d[1]==4 && d[4]==0 && d[6]==1 && matches!(crate::resource::pc_format(d[0]),22|47));
    if !valid {
        MATERIAL_REFUSED.fetch_add(1, Relaxed);
    }
    valid
}

/// Pins the scene of the frame, with the radius its near part was built for when that could be read.
pub fn resolve_scene(handles: [u64; 2], roots: [u64; 2], near_radius: f32) -> Option<SceneHandle> {
    crate::rt::pt_lighting_scene(handles, roots, near_radius).map(SceneHandle)
}

pub struct Light {
    pub viewport: u32,
    pub render_id: u64,
    pub size: [u32; 2],
    pub ids: [usize; 4],
    pub handles: [u64; 2],
    pub scene: Option<SceneHandle>,
    pub camera: crate::dlssfg::Camera,
    pub jitter: [f32; 2],
    pub sun: Option<[f32; 3]>,
    pub sun_radiance: Option<[f32; 3]>,
    pub exposure: Option<super::LiveExposure>,
    pub hit_scene: Option<super::PinnedHitScene>,
    pub is_sun: bool,
}

pub struct LightFallback {
    pub size: [u32; 2],
    pub ids: [usize; 4],
    pub handles: [u64; 2],
    pub scene: Option<SceneHandle>,
    pub is_sun: bool,
}

pub fn wants_targets() -> bool {
    owns_indirect()
        && crate::host::made_host().is_some_and(|h| gpu::supported(&h.device).is_ok())
}

pub fn wants_lighting() -> bool {
    wants_targets() && (!active() || crate::upscaler::reads_guides())
}

pub fn lighting_refused() {
    LIGHT_REFUSED.fetch_add(1, Relaxed);
}

pub(super) fn frame_index(owner: config::Owner, render_id: u64) -> u64 {
    match owner {
        config::Owner::PathTracing(_) => SERIAL.load(Relaxed).saturating_sub(1),
        config::Owner::Rtao | config::Owner::GiOnly => render_id,
    }
}

pub fn lighting_enabled(render_id: u64) -> [bool; 2] {
    let Some(owner) = indirect_owner() else {
        return [false, false];
    };
    let params = config::current(frame_index(owner, render_id), owner);
    [params.enable_gi, params.enable_sun]
}

/// The directional light of the frame, its direction toward the light with z up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyLight {
    pub direction: [f32; 3],
    pub radiance: [f32; 3],
    pub is_sun: bool,
}

impl KeyLight {
    const DARKEST: f32 = 1e-4;

    pub(super) fn is_dark(&self) -> bool {
        !self.is_sun || self.direction[2] <= 0.0 || self.radiance.iter().all(|&v| v <= Self::DARKEST)
    }
}

pub(super) fn skips_sun(params: &config::Params, light: Option<KeyLight>) -> bool {
    params.enable_sun
        && params.sun_override == config::Override::None
        && light.is_some_and(|light| light.is_dark())
}

fn note_sun_skip(skipped: bool, light: Option<KeyLight>) {
    if skipped {
        SKIPPED_SUN.fetch_add(1, Relaxed);
    }
    if SUN_IS_DARK.swap(skipped, AcqRel) != skipped {
        tracing::info!(skipped, ?light, "PT: sun rays follow the key light");
    }
}

/// The passes to trace this frame: indirect light, then the sun, which needs a lit sun above the horizon.
pub fn lighting_policy(render_id: u64, light: Option<KeyLight>) -> [bool; 2] {
    let Some(owner) = indirect_owner() else {
        return [false, false];
    };
    let params = config::current(frame_index(owner, render_id), owner);
    if params.bounces() && !super::real_bounce_enabled() {
        BOUNCE_REFUSED.fetch_add(1, Relaxed);
        REFUSED[Refusal::BounceUnwired as usize].fetch_add(1, Relaxed);
    }
    let dark = skips_sun(&params, light);
    note_sun_skip(dark, light);
    [params.enable_gi, params.enable_sun && !dark]
}

fn typed(
    handle: u64,
    expected: usize,
) -> Option<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT> {
    use crate::descriptor::View;
    let view = crate::descriptor::view_safe(handle, false)?;
    let resolved = match &view {
        View::Placed(false, desc, words) => {
            let address = u64::from(words[10]) | u64::from(words[11]) << 32;
            let live = crate::resource::lock_texture_table();
            let (id, _) = crate::resource::cast_at(address, desc, words[0], Some(&live))?.ok()?;
            View::Shader(
                id as usize,
                Some(words[..10].try_into().ok()?),
            )
        }
        _ => view,
    };
    let View::Shader(id, Some(words)) = resolved else {
        return None;
    };
    (id == expected
        && words[1] == 4
        && words[2] == D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING
        && words[4] == 0
        && words[6] == 0)
        .then(|| {
            windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(
                crate::resource::pc_format(words[0]) as i32,
            )
        })
}

/// # Safety
/// The four title textures are live, tracked and requested for shader
/// reading on the calling DIRECT context. The fourth is pass-owned.
pub unsafe fn lighting(command: usize, input: Light) -> bool {
    use windows::Win32::Graphics::Dxgi::Common::*;
    let size = input.size;
    if size.contains(&0)
        || VIEW.get().and_then(|read| read()) != Some((input.viewport, input.render_id))
    {
        record_refusal(Refusal::NoView);
        return false;
    }
    let Some(scene) = input.scene else {
        record_refusal(Refusal::NoScene);
        return false;
    };
    let Some(owner) = indirect_owner() else {
        record_refusal(Refusal::GiGatesOff);
        return false;
    };
    let epoch = current_epoch();
    let index = frame_index(owner, input.render_id);
    let params = config::current(index, owner);
    let path_traced = matches!(owner, config::Owner::PathTracing(_));
    if input.is_sun && !path_traced {
        record_refusal(Refusal::GiGatesOff);
        return false;
    }
    let lane = if input.is_sun {
        Lane::Sun
    } else {
        Lane::Indirect
    };
    let Some(stock) = typed(input.handles[0], input.ids[2]) else {
        record_refusal(Refusal::Format);
        return false;
    };
    if typed(input.handles[1], input.ids[3]) != Some(lane.format()) {
        record_refusal(Refusal::Format);
        return false;
    }
    if !input.jitter.iter().all(|v| v.is_finite()) {
        record_refusal(Refusal::NoView);
        return false;
    }
    let to_sun = if input.is_sun {
        if stock != DXGI_FORMAT_R8_UNORM {
            record_refusal(Refusal::Format);
            return false;
        }
        match input.sun {
            Some(v)
                if v.iter().all(|x| x.is_finite())
                    && (0.98..1.02).contains(&v.iter().map(|x| x * x).sum::<f32>()) =>
            {
                v
            }
            None if params.sun_override != config::Override::None => [0.; 3],
            _ => {
                record_refusal(Refusal::SunDir);
                return false;
            }
        }
    } else {
        if !matches!(
            stock,
            DXGI_FORMAT_R9G9B9E5_SHAREDEXP | DXGI_FORMAT_R16G16B16A16_FLOAT
        ) {
            record_refusal(Refusal::Format);
            return false;
        }
        input
            .sun
            .filter(|v| {
                v.iter().all(|x| x.is_finite())
                    && (0.98..1.02).contains(&v.iter().map(|x| x * x).sum::<f32>())
            })
            .unwrap_or([0.; 3])
    };
    let sun_color = input
        .sun_radiance
        .filter(|v| v.iter().all(|x| x.is_finite() && *x >= 0.0))
        .unwrap_or([0.; 3]);
    let c = &input.camera;
    let Some(view) =
        crate::dlssfg::View::of_parts(c, [c.near, c.far], c.fov_degrees.to_radians(), true)
    else {
        record_refusal(Refusal::NoView);
        return false;
    };
    let matrices = crate::upscaler::control::matrices_of(&view);
    let Some(lens) = Lens::of_matrices(&matrices, size, input.jitter, true) else {
        record_refusal(Refusal::NoView);
        return false;
    };
    let outcome = crate::rrdecode::frontdoor::light_pass_detailed(
        command as crate::object::This,
        input.ids,
        size,
        stock,
        lane.format(),
        |list, [depth, normal, light]| {
            let reads = [
                Source::new(depth, gpu::depth_view, size).ok_or(Refusal::Format)?,
                Source {
                    resource: normal,
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                },
                Source {
                    resource: light,
                    format: stock,
                },
            ];
            if lane == Lane::Indirect
                && let Some(result) = super::reuse::finish_probe_split(
                    list, super::reuse::SplitKey { viewport: input.viewport, render_id: input.render_id, size },
                    reads, input.exposure,
                )
            {
                return result;
            }
            let frame = Frame {
                lane,
                lens,
                size,
                to_sun,
                sun_color,
                bound: FAR_BOUND,
                index: index as u32,
                seconds: seconds(),
                params: &params,
                shifts: Shifts::default(),
                near_radius: scene.0.near_radius,
                eye: Some([c.matrix[3][0], c.matrix[3][1], c.matrix[3][2]]),
                standalone: (owner == config::Owner::Rtao).then(|| NearSphere::of_live(Some(scene.0.near_radius))),
            };
            dispatch(list, frame, reads, &scene.0, owner, input.exposure, input.hit_scene)
        },
    );
    match outcome {
        Ok(()) => {
            if path_traced && input.viewport <= 1 {
                let mut lit = LIT.lock().unwrap_or_else(|e| e.into_inner());
                if epoch == current_epoch() {
                    lit[input.viewport as usize] = Some((input.render_id, epoch, scene.0));
                }
            }
            if input.is_sun {
                ADMITTED_SUN.fetch_add(1, Relaxed);
            } else if owner == config::Owner::Rtao {
                ADMITTED_RTAO.fetch_add(1, Relaxed);
            } else {
                ADMITTED_GI.fetch_add(1, Relaxed);
            }
            true
        }
        Err(reason) => {
            record_refusal(reason);
            false
        }
    }
}

/// # Safety
/// The four title textures are live, tracked and requested for shader
/// reading on the calling DIRECT context. The fourth is pass-owned.
pub unsafe fn lighting_fallback(command: usize, input: LightFallback) -> Result<(), Refusal> {
    use windows::Win32::Graphics::Dxgi::Common::*;
    let lane = if input.is_sun {
        Lane::Sun
    } else {
        Lane::Indirect
    };
    if input.size.contains(&0) {
        return Err(Refusal::Surface);
    }
    let Some(stock) = typed(input.handles[0], input.ids[2]) else {
        return Err(Refusal::Format);
    };
    if typed(input.handles[1], input.ids[3]) != Some(lane.format()) {
        return Err(Refusal::Format);
    }
    if input.is_sun {
        if stock != DXGI_FORMAT_R8_UNORM {
            return Err(Refusal::Format);
        }
    } else if !matches!(
        stock,
        DXGI_FORMAT_R9G9B9E5_SHAREDEXP | DXGI_FORMAT_R16G16B16A16_FLOAT
    ) {
        return Err(Refusal::Format);
    }
    let direct_copy = (input.is_sun && stock == DXGI_FORMAT_R8_UNORM)
        || (!input.is_sun && stock == DXGI_FORMAT_R16G16B16A16_FLOAT);
    let outcome = crate::rrdecode::frontdoor::light_pass_fallback(
        command as crate::object::This,
        input.ids,
        input.size,
        stock,
        lane.format(),
        direct_copy,
        |list, [depth, normal, light]| {
            let reads = [
                Source::new(depth, gpu::depth_view, input.size).ok_or(Refusal::Format)?,
                Source {
                    resource: normal,
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                },
                Source {
                    resource: light,
                    format: stock,
                },
            ];
            dispatch_gi_passthrough(list, input.size, reads, input.scene.as_ref().map(|s| &s.0))
                .ok_or(Refusal::Dispatch)
        },
    );
    if outcome.is_ok() {
        if input.is_sun {
            FALLBACK_SUN.fetch_add(1, Relaxed);
        } else {
            FALLBACK_GI.fetch_add(1, Relaxed);
        }
    }
    outcome
}

pub fn describe_title_id(id: usize) -> Option<String> {
    if id == 0 {
        return None;
    }
    let live = crate::resource::lock_texture_table();
    if !live.contains(&id) {
        return None;
    }
    let backing = crate::resource::alias_of(id as crate::object::This)
        .map_or(id, |p| p as usize);
    if !live.contains(&backing) {
        return None;
    }
    let host = crate::resource::host_copy_made(backing as crate::object::This)?;
    let d = *host.desc();
    Some(format!(
        "dim={} fmt={} w={} h={} depth={} mips={} flags={:#x} align={} layout={}",
        d.Dimension.0,
        d.Format.0,
        d.Width,
        d.Height,
        d.DepthOrArraySize,
        d.MipLevels,
        d.Flags.0,
        d.Alignment,
        d.Layout.0
    ))
}

/// Run alongside the title's other tracked 0x103 requests, before it
/// flushes its recorder. A different history index, view or render is dry.
pub fn read_wet(request: impl FnOnce() -> Option<Material>) {
    let epoch = current_epoch();
    let render = VIEW.get().and_then(|view| view());
    READABLE.set(render.and_then(|(_, id)| request().map(|m| (m, id, epoch))));
}

pub(crate) fn ticket(frame: &crate::upscaler::TitleFrame, carried: bool) -> Option<Ticket> {
    let readable = READABLE.take();
    if !active() && (!reads_material() || readable.is_none()) {
        return None;
    }
    let epoch = current_epoch();
    let (viewport, render_id) = VIEW.get()?()?;
    if viewport > 1 || carried || frame.reset || !frame.jitter.iter().all(|x| x.is_finite()) {
        return None;
    }
    let fallback_scene = if active() {
        resolve_guide_scene_lit(viewport, render_id)
            .or_else(|| SCENE_RESOLVER.get().and_then(|resolve| resolve()).map(|s| s.0))
    } else {
        None
    };
    Some(Ticket {
        viewport,
        render_id,
        epoch,
        size: frame.render,
        depth: frame.depth,
        jitter: frame.jitter,
        readable: readable
            .filter(|(_, id, ep)| *id == render_id && *ep == epoch)
            .map(|(m, _, _)| m),
        fallback_scene,
    })
}

pub(crate) fn claim(ticket: Ticket) -> Option<Continuation> {
    if ticket.epoch != current_epoch() {
        MATERIAL_REFUSED.fetch_add(1, Relaxed);
        return None;
    }
    let at = ticket.viewport as usize;
    let work = CURRENT.lock().unwrap_or_else(|e| e.into_inner())[at]
        .take_if(|w| w.render_id == ticket.render_id && w.epoch == ticket.epoch);
    let Some(mut work) = work else {
        UNPAIRED.fetch_add(1, Relaxed);
        return None;
    };
    if work.epoch != current_epoch()
        || work.material.size != ticket.size
        || work.material.ids[0] != ticket.depth
    {
        MATERIAL_REFUSED.fetch_add(1, Relaxed);
        return None;
    }
    work.readable = ticket.readable == Some(work.material);
    if !work.readable && work.wet.take().is_some() {
        UNREADABLE.fetch_add(1, Relaxed);
    }
    if active() {
        work.scene = resolve_guide_scene(ticket.viewport, ticket.render_id, ticket.fallback_scene);
    }
    work.jitter = ticket.jitter;
    Some(work)
}

fn resolve_guide_scene_lit(viewport: u32, render_id: u64) -> Option<crate::rt::PtScene> {
    let epoch = current_epoch();
    (viewport <= 1)
        .then(|| LIT.lock().unwrap_or_else(|e| e.into_inner())[viewport as usize].clone())
        .flatten()
        .filter(|(id, ep, _)| *id == render_id && *ep == epoch)
        .map(|(_, _, scene)| scene)
}

pub(crate) fn resolve_guide_scene(
    viewport: u32,
    render_id: u64,
    fallback: Option<crate::rt::PtScene>,
) -> Option<crate::rt::PtScene> {
    resolve_guide_scene_lit(viewport, render_id).or(fallback)
}

pub(crate) fn fallback_continuation(ticket: &Ticket, scene: crate::rt::PtScene) -> Option<Continuation> {
    if ticket.epoch != current_epoch() {
        MATERIAL_REFUSED.fetch_add(1, Relaxed);
        return None;
    }
    Some(Continuation {
        serial: ticket.render_id,
        scene: Some(scene),
        jitter: ticket.jitter,
        wet: None,
        readable: false,
        material: Material {
            viewport: ticket.viewport,
            size: ticket.size,
            ids: [ticket.depth, 0, 0],
            index: 0,
        },
        render_id: ticket.render_id,
        epoch: ticket.epoch,
    })
}

#[cfg(test)]
pub(super) fn pairing_counts() -> (u64, u64, u64) {
    (
        UNPAIRED.load(Relaxed),
        UNREADABLE.load(Relaxed),
        MATERIAL_REFUSED.load(Relaxed),
    )
}

pub fn report_exit() {
    if !is_installed() {
        return;
    }
    super::report_gpu_counts();
    super::plants::report();
    super::probe_step1::report_exit();
    let [sun, contact, guide] = SUBMITTED.each_ref().map(|v| v.load(Relaxed));
    let r = |kind: Refusal| REFUSED[kind as usize].load(Relaxed);
    let g = |kind: GuideExit| GUIDE_REFUSED[kind as usize].load(Relaxed);
    let [unsent_scenes, scene_order_faults] = crate::rt::pt_scene_order_counts();
    tracing::info!(
        sun,
        contact,
        guide,
        sampled_hits = FILLED.load(Relaxed),
        admitted_gi = ADMITTED_GI.load(Relaxed),
        admitted_standalone_rtao = ADMITTED_RTAO.load(Relaxed),
        admitted_sun = ADMITTED_SUN.load(Relaxed),
        admitted_bounce = ADMITTED_BOUNCE.load(Relaxed),
        submitted_bounce = SUBMITTED_BOUNCE.load(Relaxed),
        completed_bounce = COMPLETED_BOUNCE.load(Relaxed),
        bounce_fallback = BOUNCE_FALLBACK.load(Relaxed),
        fallback_gi = FALLBACK_GI.load(Relaxed),
        fallback_sun = FALLBACK_SUN.load(Relaxed),
        skipped_sun_dark_or_horizon = SKIPPED_SUN.load(Relaxed),
        unsent_scenes,
        scene_order_faults,
        scene_refused = SCENE_REFUSED.load(Relaxed),
        material_refused = MATERIAL_REFUSED.load(Relaxed),
        unpaired = UNPAIRED.load(Relaxed),
        unreadable = UNREADABLE.load(Relaxed),
        guide_refused_no_lens = g(GuideExit::NoLens),
        guide_refused_no_reads = g(GuideExit::NoReads),
        guide_refused_no_scene = g(GuideExit::NoScene),
        guide_refused_tlas_unready = g(GuideExit::TlasUnready),
        guide_refused_dispatch = g(GuideExit::Dispatch),
        guide_refused_other = g(GuideExit::Other),
        lighting_refused = LIGHT_REFUSED.load(Relaxed),
        full_bounce_refused = BOUNCE_REFUSED.load(Relaxed),
        refused_no_context = r(Refusal::NoContext),
        refused_no_view = r(Refusal::NoView),
        refused_no_target = r(Refusal::NoTarget),
        refused_gi_gates_off = r(Refusal::GiGatesOff),
        refused_no_scene = r(Refusal::NoScene),
        refused_tlas_unready = r(Refusal::TlasUnready),
        refused_format = r(Refusal::Format),
        refused_surface = r(Refusal::Surface),
        refused_layout = r(Refusal::Layout),
        refused_sun_dir = r(Refusal::SunDir),
        refused_bounce_unwired = r(Refusal::BounceUnwired),
        refused_dispatch = r(Refusal::Dispatch),
        "PT native passes"
    );
}
