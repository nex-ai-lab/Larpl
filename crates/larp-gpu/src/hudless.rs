//! The colour of a presented frame without the title's interface, for
//! frame generation's UI exclusion (DLSS-G's `DLSSG.HUDLess`, FSR's
//! `hudless`): where the interface is drawn into the texture the title
//! presents by one triangle of the interface composite, the texture as it
//! is before that draw is copied into one of our textures in front of it,
//! and the present after the list's submission tags the frame with the
//! copy. Mirrors Streamline hudless capture.
//!
//! A copy is recorded by [`before_target_draw`], called from
//! `crate::draw` before a draw into a single colour target with no
//! depth, while frame generation is on ([`wanted`]): the target is one
//! the title presents ([`SHOWN`]) and the draw is the title's interface
//! composite ([`INTERFACE_COMPOSITE`]; `triangle`: one triangle, one
//! instance). One copy a list ([`crate::host::HostList::hudless`]); a
//! list that recorded one has it taken at its submission
//! ([`submitted`], from `crate::host`), and the present of its target
//! ([`presented`], from `crate::dlssfg`) takes the first copy submitted
//! for it since the target's last present.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_RENDER_TARGET_VIEW_DESC, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATES,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET,
    D3D12_RTV_DIMENSION_TEXTURE2D,
    ID3D12DescriptorHeap, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8G8B8A8_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM,
};
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// The title's interface composite where the interface is no plane of the
/// present: one triangle that blends the interface target over the
/// frame's colour, the frame's last draw into the texture it presents.
/// The hashes are the shaders' content hashes (`pipeline.rs` `Shader::hash`,
/// blake3's first 16 hex digits).
pub(crate) const INTERFACE_COMPOSITE: [&str; 2] = ["0602c2384acbb3b2", "a78d088fa55aa495"];

/// The title's HDR10 output pass: one of these pixel shaders encodes the frame's colour, interface composited,
/// as PQ into the texture it presents.
pub(crate) const PQ_OUTPUT: [&str; 2] = ["76cf21306691cd0c", "6c948c6e56430fb7"];

static WANTED: AtomicBool = AtomicBool::new(false);

/// The draw path only reads the cached capture state.
#[inline]
pub(crate) fn wanted() -> bool {
    WANTED.load(Ordering::Relaxed)
}

/// Called at startup and when FG requests, running counts, or the proxy change.
pub(crate) fn update_wanted() {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Only these infrequent updates take a lock. Read live inputs under it so
    // an older update cannot publish a stale snapshot over a newer one.
    static UPDATE: Mutex<()> = Mutex::new(());
    let _update = lock(&UPDATE);
    let off = *OFF.get_or_init(|| {
        let off = std::env::var("LARP_FG_HUDLESS")
            .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false" | "no"));
        if off {
            tracing::info!("hudless: LARP_FG_HUDLESS=0, interface capture off");
        }
        off
    });
    let needed = hudless_needed(
        off,
        crate::dlssfg::generated_each(),
        crate::dlssfg::native_armed(),
        crate::slfg::live(),
        crate::dlssfg::asked_count(),
        crate::framewarp::wanted(),
        crate::mv_flicker::enabled(),
    );
    if WANTED.swap(needed, Ordering::Relaxed) != needed {
        settle_hud();
    }
}

fn ui_alpha_named(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
}

fn ui_alpha_opted_out(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
}

static UI_ALPHA: AtomicBool = AtomicBool::new(false);
static UI_ALPHA_NAMED: AtomicBool = AtomicBool::new(false);
static INTERFACE_HELD: AtomicBool = AtomicBool::new(false);
static INTERFACE_USED: AtomicBool = AtomicBool::new(false);

pub(crate) fn read_ui_alpha_option() {
    let raw = std::env::var("LARP_FG_UI_ALPHA").ok();
    let on = !ui_alpha_opted_out(raw.as_deref());
    UI_ALPHA.store(on, Ordering::Relaxed);
    UI_ALPHA_NAMED.store(ui_alpha_named(raw.as_deref()), Ordering::Relaxed);
    let state = if on { "requested" } else { "off" };
    tracing::info!("hudless: LARP_FG_UI_ALPHA={}, interface tagging {state}", u8::from(on));
}

#[inline]
pub(crate) fn native_ui_alpha_enabled() -> bool {
    UI_ALPHA_NAMED.load(Ordering::Relaxed)
}

#[inline]
fn interface_wanted() -> bool {
    ui_alpha_enabled() && wanted() && crate::slfg::live() && crate::dlssfg::asked_count() != 0
}

#[inline]
pub(crate) fn interface_used() -> bool {
    INTERFACE_USED.load(Ordering::Relaxed)
}

fn release_interface() {
    *lock(&PREPARED) = None;
    *lock(&UI_TEXTURES) = None;
    *lock(&UI_PRESENTED) = None;
    lock(&HUD_SUBMITTED).iter_mut().for_each(|copied| copied.hud = Hud::Unknown);
    crate::ui_coverage::release();
}

#[inline]
pub(crate) fn ui_alpha_enabled() -> bool {
    UI_ALPHA.load(Ordering::Relaxed)
}

struct PremultipliedUi {
    target: usize,
    texture: Arc<ID3D12Resource>,
    size: [u32; 2],
    format: i32,
}

static UI_TEXTURES: Mutex<Option<HudlessTextures>> = Mutex::new(None);
static UI_PRESENTED: Mutex<Option<PremultipliedUi>> = Mutex::new(None);
static UI_NEXT: AtomicUsize = AtomicUsize::new(0);
const UI_TEXTURE_COUNT: usize = 3;

fn is_premultiplied_ui(hdr: bool, planes: usize, plane: [u32; 2], picture: [u32; 2], viewed: DXGI_FORMAT) -> bool {
    !hdr && planes == 1 && plane == picture && matches!(viewed, DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM)
}

pub(crate) const COPY_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COMMON;

fn written_at_rest(texture: &ID3D12Resource) -> [crate::barriers::Texture; 2] {
    use crate::barriers::{ACCESS_COPY_DEST, LAYOUT_COMMON, WHOLE, around};
    around(texture, WHOLE, LAYOUT_COMMON, ACCESS_COPY_DEST)
}

fn ui_texture(desc: D3D12_RESOURCE_DESC, viewed: DXGI_FORMAT) -> Option<Arc<ID3D12Resource>> {
    let plain = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.MipLevels == 1
        && desc.SampleDesc.Count == 1;
    if !plain {
        return None;
    }
    let size = [desc.Width as u32, desc.Height];
    let mut slot = lock(&UI_TEXTURES);
    if slot.as_ref().is_none_or(|t| t.size != size || t.format != viewed.0) {
        let mut ours = desc;
        ours.Format = viewed;
        ours.Flags = D3D12_RESOURCE_FLAG_NONE;
        ours.Alignment = 0;
        let textures = (0..UI_TEXTURE_COUNT)
            .map(|_| crate::dlssfg::texture(&ours, COPY_REST).map(Arc::new))
            .collect::<Option<Vec<_>>>()?;
        *slot = Some(HudlessTextures { size, format: viewed.0, textures });
    }
    let textures = &slot.as_ref()?.textures;
    let from = UI_NEXT.fetch_add(1, Ordering::Relaxed);
    (0..textures.len())
        .map(|i| &textures[(from + i) % textures.len()])
        .find(|texture| Arc::strong_count(texture) == 1)
        .cloned()
}

pub(crate) fn copy_presented_ui(
    list: &HostList,
    shown: &ID3D12Resource,
    over: &[(&crate::resource::HostTexture, DXGI_FORMAT, u32, u32)],
    picture: [u32; 2],
) {
    if !interface_wanted() {
        if INTERFACE_HELD.swap(false, Ordering::Relaxed) {
            release_interface();
        }
        return;
    }
    INTERFACE_HELD.store(true, Ordering::Relaxed);
    let copied = copied_ui(list, shown, over, picture);
    *lock(&UI_PRESENTED) = copied;
}

fn copied_ui(
    list: &HostList,
    shown: &ID3D12Resource,
    over: &[(&crate::resource::HostTexture, DXGI_FORMAT, u32, u32)],
    picture: [u32; 2],
) -> Option<PremultipliedUi> {
    let (plane, viewed, ..) = over.first()?;
    let desc = *plane.desc();
    let size = [desc.Width as u32, desc.Height];
    if !is_premultiplied_ui(crate::hdr::hdr_active(), over.len(), size, picture, *viewed) {
        return None;
    }
    let texture = ui_texture(desc, *viewed)?;
    let (mut to, mut from) = crate::barriers::bracket_on_queue(plane, crate::barriers::ACCESS_COPY_SOURCE, list.is_compute());
    let [written, rested] = written_at_rest(&texture);
    to.push(written);
    from.push(rested);
    crate::barriers::record_textures_q(list.list(), &to, list.is_compute());
    unsafe { list.list().CopyResource(texture.as_ref(), &plane.texture) };
    crate::barriers::record_textures_q(list.list(), &from, list.is_compute());
    list.hold(Box::new(texture.clone()));
    Some(PremultipliedUi { target: shown.as_raw() as usize, texture, size, format: viewed.0 })
}

#[inline]
pub(crate) fn presented_ui(shown: &ID3D12Resource, size: [u32; 2]) -> Option<(Arc<ID3D12Resource>, u32, i32)> {
    if !ui_alpha_enabled() {
        return None;
    }
    let copied = lock(&UI_PRESENTED).take()?;
    if copied.target != shown.as_raw() as usize || crate::hdr::hdr_active() {
        return None;
    }
    (copied.size == size).then_some((copied.texture, COPY_REST.0 as u32, copied.format))
}

/// Estimated VRAM bytes currently committed in `HUD_TEXTURES` (for 1 Hz `fg_state` telemetry).
pub(crate) fn estimated_vram_bytes() -> u64 {
    let slot = lock(&HUD_TEXTURES);
    let Some(t) = slot.as_ref() else { return 0 };
    let bpp: u64 = match t.format {
        9..=14 => 8, // R16G16B16A16_FLOAT
        _ => 4,      // R8G8B8A8 / B8G8R8A8 / R10G10B10A2
    };
    let scratch = lock(&SCRATCH).as_ref().map_or(0, |s| {
        u64::from(s.size[0]) * u64::from(s.size[1]) * texel_bytes(s.format) * 2 * (s.sets.len() as u64)
    });
    let interface = lock(&PREPARED).as_ref().map_or(0, |p| {
        u64::from(p.size[0]) * u64::from(p.size[1]) * texel_bytes(DXGI_FORMAT_R8G8B8A8_UNORM.0) * (p.targets.len() as u64)
    });
    u64::from(t.size[0]) * u64::from(t.size[1]) * bpp * (t.textures.len() as u64)
        + scratch
        + interface
        + crate::ui_coverage::vram_bytes()
}

fn texel_bytes(format: i32) -> u64 {
    match format {
        1..=4 => 16,
        5..=8 => 12,
        9..=22 => 8,
        _ => 4,
    }
}

/// The host textures of the last presents (their addresses): the textures
/// the title presents (it has two, in turn).
static SHOWN: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static SHOWN_NEXT: AtomicU32 = AtomicU32::new(0);

#[derive(Clone)]
pub(crate) enum Hud {
    Absent,
    Unknown,
    Drawn(Arc<ID3D12Resource>),
}

/// A copy of a presented texture taken in front of the interface composite.
pub(crate) struct Copied {
    /// The host texture copied (its address).
    target: usize,
    texture: Option<Arc<ID3D12Resource>>,
    hud: Hud,
}

static HUD_SUBMITTED: Mutex<Vec<Copied>> = Mutex::new(Vec::new());
static HUD_NEXT_ID: AtomicU64 = AtomicU64::new(0);
const MOST_SUBMITTED: usize = 8;

/// The textures the copies go to in turn (a present reads one while later
/// lists may already be recorded), with their size and format.
struct HudlessTextures {
    size: [u32; 2],
    format: i32,
    textures: Vec<Arc<ID3D12Resource>>,
}

static HUD_TEXTURES: Mutex<Option<HudlessTextures>> = Mutex::new(None);
const LEAST_HUD_TARGETS: usize = 3;
const MOST_HUD_TARGETS: usize = 6;

struct TargetView {
    _heap: ID3D12DescriptorHeap,
    handle: D3D12_CPU_DESCRIPTOR_HANDLE,
}

impl TargetView {
    fn of(texture: &ID3D12Resource) -> Option<TargetView> {
        let host = crate::host::host()?;
        let heap = D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() };
        let view = D3D12_RENDER_TARGET_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        unsafe {
            let heap: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&heap).ok()?;
            let handle = heap.GetCPUDescriptorHandleForHeapStart();
            host.device.CreateRenderTargetView(texture, Some(&view), handle);
            Some(TargetView { _heap: heap, handle })
        }
    }
}

struct ShownTarget {
    texture: ID3D12Resource,
    view: TargetView,
}

struct ReplayTarget {
    texture: Arc<ID3D12Resource>,
    view: TargetView,
    leasing: AtomicBool,
}

impl ReplayTarget {
    fn make(like: &D3D12_RESOURCE_DESC) -> Option<Arc<ReplayTarget>> {
        let mut ours = *like;
        ours.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        ours.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        ours.Alignment = 0;
        let texture = crate::dlssfg::texture(&ours, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)?;
        let view = TargetView::of(&texture)?;
        Some(Arc::new(ReplayTarget { texture: Arc::new(texture), view, leasing: AtomicBool::new(false) }))
    }

    fn free(&self) -> bool {
        Arc::strong_count(&self.texture) == 1
    }

    fn lease(&self) -> Option<Arc<ID3D12Resource>> {
        self.leasing.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).ok()?;
        let leased = self.free().then(|| self.texture.clone());
        self.leasing.store(false, Ordering::Release);
        leased
    }
}

pub(crate) struct Prepared {
    size: [u32; 2],
    shown: Vec<Arc<ShownTarget>>,
    targets: Vec<Arc<ReplayTarget>>,
}

static PREPARED: Mutex<Option<Arc<Prepared>>> = Mutex::new(None);

impl Prepared {
    fn replay(&self, shown: usize) -> Option<HudReplay> {
        let shown = self.shown.iter().find(|s| s.texture.as_raw() as usize == shown)?.view.handle;
        self.targets
            .iter()
            .find_map(|target| Some(HudReplay { texture: target.lease()?, view: target.view.handle, shown }))
    }
}

fn prepare(shown: &ID3D12Resource) {
    let desc = unsafe { shown.GetDesc() };
    let plain = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.MipLevels == 1
        && desc.SampleDesc.Count == 1
        && desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)
        && matches!(desc.Format, DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_TYPELESS);
    if !plain {
        return;
    }
    INTERFACE_USED.store(true, Ordering::Relaxed);
    INTERFACE_HELD.store(true, Ordering::Relaxed);
    let size = [desc.Width as u32, desc.Height];
    let mut slot = lock(&PREPARED);
    let (mut views, mut targets) =
        slot.as_ref().filter(|p| p.size == size).map(|p| (p.shown.clone(), p.targets.clone())).unwrap_or_default();
    let known = views.iter().any(|s| s.texture == *shown);
    let short = targets.len() < LEAST_HUD_TARGETS
        || (targets.len() < MOST_HUD_TARGETS && targets.iter().filter(|t| t.free()).count() < 2);
    if known && !short {
        return;
    }
    if !known && let Some(view) = TargetView::of(shown) {
        if views.len() >= SHOWN.len() {
            views.remove(0);
        }
        views.push(Arc::new(ShownTarget { texture: shown.clone(), view }));
    }
    if short {
        let missing = LEAST_HUD_TARGETS.saturating_sub(targets.len()).max(1);
        targets.extend((0..missing).map_while(|_| ReplayTarget::make(&desc)));
    }
    *slot = Some(Arc::new(Prepared { size, shown: views, targets }));
}

const SETTLING_PRESENTS: u32 = 4;
static HUD_SETTLING: AtomicU32 = AtomicU32::new(SETTLING_PRESENTS);

fn settle_hud() {
    HUD_SETTLING.store(SETTLING_PRESENTS, Ordering::Relaxed);
}

fn hud_settled() -> bool {
    HUD_SETTLING.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |left| left.checked_sub(1)).is_err()
}

#[derive(Default)]
pub(crate) struct OnList {
    recorded: AtomicBool,
    over: AtomicUsize,
}

impl OnList {
    #[inline]
    pub(crate) fn recorded(&self) -> bool {
        self.recorded.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn captured(&self) -> usize {
        self.over.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn written(&self, target: usize) {
        if self.captured() == target {
            self.spoil();
        }
    }

    #[inline]
    pub(crate) fn spoil(&self) {
        self.over.store(0, Ordering::Relaxed);
    }

    pub(crate) fn forget(&self) {
        self.recorded.store(false, Ordering::Relaxed);
        self.spoil();
    }
}

struct Kept {
    _copy: Arc<ID3D12Resource>,
    _shown: Arc<crate::resource::HostTexture>,
    _interface: Option<Arc<ID3D12Resource>>,
}

#[derive(Default)]
pub(crate) struct Recording {
    prepared: Option<Arc<Prepared>>,
    copied: Option<Copied>,
    kept: Option<Kept>,
}

impl Recording {
    pub(crate) fn opened() -> Self {
        let prepared = if interface_wanted() { lock(&PREPARED).clone() } else { None };
        Recording { prepared, ..Default::default() }
    }
}

fn note_copied(list: &HostList, copied: Copied) {
    list.with_hudless(|recording| recording.copied = Some(copied));
    list.hudless().recorded.store(true, Ordering::Relaxed);
}

pub(crate) fn taken(list: &HostList) -> Option<Copied> {
    let on_list = list.hudless();
    if !on_list.recorded() {
        return None;
    }
    let whole = on_list.captured() != 0;
    on_list.forget();
    let mut copied = list.with_hudless(|recording| recording.copied.take())?;
    if !whole {
        copied.hud = Hud::Unknown;
    }
    Some(copied)
}

pub(crate) enum Replay {
    Pq(PqReplay),
    Hud(HudReplay),
}

pub(crate) struct HudReplay {
    texture: Arc<ID3D12Resource>,
    view: D3D12_CPU_DESCRIPTOR_HANDLE,
    shown: D3D12_CPU_DESCRIPTOR_HANDLE,
}

impl Replay {
    pub(crate) fn finish(self, list: &HostList, drawn: bool, redraw: impl FnOnce()) -> bool {
        match self {
            Replay::Pq(replay) => {
                replay.finish(list, drawn, redraw);
                false
            }
            Replay::Hud(replay) => replay.finish(list, drawn, redraw),
        }
    }
}

impl HudReplay {
    fn finish(self, list: &HostList, drawn: bool, redraw: impl FnOnce()) -> bool {
        if !drawn {
            list.hudless().spoil();
            return false;
        }
        crate::cardzones::own(list, CARD_COPY);
        crate::barriers::flush(list);
        list.mark_work();
        let turn = |from, to| unsafe {
            list.list().ResourceBarrier(&[crate::host::transition(&self.texture, from, to)]);
        };
        turn(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
        unsafe {
            list.list().ClearRenderTargetView(self.view, &[0.0; 4], None);
            list.list().OMSetRenderTargets(1, Some(&self.view), false, None);
        }
        redraw();
        turn(D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        unsafe { list.list().OMSetRenderTargets(1, Some(&self.shown), false, None) };
        true
    }
}

fn lose_hud(list: &HostList, shown: usize) {
    if !ui_alpha_enabled() {
        return;
    }
    if !list.hudless().recorded() {
        note_copied(list, Copied { target: shown, texture: None, hud: Hud::Unknown });
    } else if list.with_hudless(|recording| recording.copied.as_ref().is_some_and(|c| c.target == shown)) {
        list.hudless().spoil();
    } else {
        settle_hud();
    }
}

pub(crate) fn hud_of(shown: &ID3D12Resource) -> Hud {
    if !ui_alpha_enabled() {
        return Hud::Unknown;
    }
    let target = shown.as_raw() as usize;
    if !interface_wanted() || crate::hdr::hdr_active() || !is_shown(target) {
        settle_hud();
        return Hud::Unknown;
    }
    prepare(shown);
    let submitted = lock(&HUD_SUBMITTED);
    let mut own = submitted.iter().filter(|c| c.target == target);
    let hud = match (own.next(), own.next()) {
        (None, _) => Hud::Absent,
        (Some(copied), None) => copied.hud.clone(),
        _ => Hud::Unknown,
    };
    if matches!(hud, Hud::Unknown) || !hud_settled() { Hud::Unknown } else { hud }
}

fn is_shown(target: usize) -> bool {
    SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == target)
}

// Since the last line about it (every ten seconds): copies recorded,
// presents tagged with one, presents with frame generation on that had
// none, composite draws, those after a copy in their list, draws of other
// pipelines into a presented texture, copies with no free texture.
static HUD_COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const HUD_COPIES: usize = 0;
const HUD_TAGGED: usize = 1;
const HUD_MISSING: usize = 2;
const HUD_COMPOSITES: usize = 3;
const HUD_AGAIN: usize = 4;
const HUD_OTHERS: usize = 5;
const HUD_BUSY: usize = 6;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the card's time in the copy [`before_target_draw`] records goes
/// under (`crate::cardzones`): the draw behind it takes a mark of its own.
pub(crate) const CARD_COPY: &str =
    "layer: frame generation's copy of the colour without the interface";

/// Before a draw of `pipeline` into `target` alone (no depth), with frame
/// generation: if `target` is a texture the title presents and the draw is
/// the title's interface composite ([`INTERFACE_COMPOSITE`]; `triangle`:
/// one triangle, one instance), the target as it is now, the frame
/// without the interface, is copied into a texture of ours, recorded into
/// `list` in front of the draw; the present after the list's submission
/// takes it as the colour without the interface. One copy a list. Other
/// pipelines that draw into a presented texture are named in the log once
/// each with their shader hashes: the interface is in the copy if one of
/// them draws it before the composite, and the hashes say whether the
/// composite's are [`INTERFACE_COMPOSITE`]'s.
pub(crate) fn before_target_draw(
    list: &HostList,
    target: This,
    pipeline: &HostPipeline,
    triangle: bool,
) -> Option<Replay> {
    let texture = crate::resource::host_resource(target)?;
    let shown = texture.as_raw() as usize;
    let hashes = || pipeline.stages.iter().map(|s| s.shader.hash.as_str());
    if !is_shown(shown) {
        if triangle && crate::hdr::hdr_active() && names_all(hashes(), &INTERFACE_COMPOSITE) && !list.hudless().recorded() {
            capture_before_interface(list, target);
        }
        return None;
    }
    let composite = triangle && names_all(hashes(), &INTERFACE_COMPOSITE);
    if !composite {
        if crate::hdr::hdr_active() && !list.hudless().recorded() && names_any(hashes(), &PQ_OUTPUT) {
            let replay = replay_pq_output(list, target, shown);
            if replay.is_some() {
                return replay.map(Replay::Pq);
            }
        }
        if ui_alpha_enabled() && names_all(hashes(), &INTERFACE_COMPOSITE) {
            lose_hud(list, shown);
        }
        HUD_COUNTS[HUD_OTHERS].fetch_add(1, Ordering::Relaxed);
        static SEEN_FULL: AtomicBool = AtomicBool::new(false);
        if !SEEN_FULL.load(Ordering::Relaxed) {
            static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
            let key = std::ptr::from_ref(pipeline) as usize;
            let mut seen = lock(&SEEN);
            if seen.len() < 24 {
                if !seen.contains(&key) {
                    seen.push(key);
                    let hashes: Vec<&str> = pipeline.stages.iter().map(|s| s.shader.hash.as_str()).collect();
                    tracing::info!(
                        pipeline = %pipeline.name,
                        state = %pipeline.state,
                        triangle,
                        hashes = ?hashes,
                        after_the_copy_in_its_list = list.hudless().recorded(),
                        "frame generation: this pipeline draws into the texture the title presents (the scene's \
                         composite does; an interface drawn here before the interface composite would be in the \
                         colour without the interface)"
                    );
                }
                if seen.len() >= 24 {
                    SEEN_FULL.store(true, Ordering::Relaxed);
                }
            } else {
                SEEN_FULL.store(true, Ordering::Relaxed);
            }
        }
        return None;
    }
    HUD_COUNTS[HUD_COMPOSITES].fetch_add(1, Ordering::Relaxed);
    if list.hudless().recorded() {
        HUD_COUNTS[HUD_AGAIN].fetch_add(1, Ordering::Relaxed);
        lose_hud(list, shown);
        return None;
    }
    let id = HUD_NEXT_ID.fetch_add(1, Ordering::Relaxed) + 1;
    // The target's host copy and the layout it is in at this point of the
    // list's recording: the copy's barriers bracket from and back to it.
    let Some(host_texture) = crate::resource::host_copy(target) else {
        lose_hud(list, shown);
        return None;
    };
    let Some(layout) = flush_before_layout(|| crate::barriers::flush(list), || list.layout_now(&host_texture)) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "frame generation: the presented texture has more than one subresource; no colour without \
                 the interface is copied for it (said once)"
            );
        }
        lose_hud(list, shown);
        return None;
    };
    let Some(copy) = hudless_texture(texture, id) else {
        lose_hud(list, shown);
        return None;
    };
    let replay = if ui_alpha_enabled() && pipeline.premultiplied_over && !crate::hdr::hdr_active() {
        list.with_hudless(|recording| recording.prepared.as_ref()?.replay(shown))
    } else {
        None
    };
    crate::cardzones::own(list, CARD_COPY);
    list.mark_work();
    copy_out(list, texture, layout, &copy);
    let interface = replay.as_ref().map(|replay| replay.texture.clone());
    if interface.is_some() {
        list.hudless().over.store(target as usize, Ordering::Relaxed);
    }
    let hud = interface.clone().map_or(Hud::Unknown, Hud::Drawn);
    let kept = Kept { _copy: copy.clone(), _shown: host_texture, _interface: interface };
    list.with_hudless(|recording| recording.kept = Some(kept));
    note_copied(list, Copied { target: shown, texture: Some(copy), hud });
    HUD_COUNTS[HUD_COPIES].fetch_add(1, Ordering::Relaxed);
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        tracing::info!(
            width = desc.Width,
            height = desc.Height,
            format = desc.Format.0,
            pipeline = %pipeline.name,
            state = %pipeline.state,
            "frame generation: the colour without the interface is copied in front of the title's \
             interface composite (first time)"
        );
    }
    replay.map(Replay::Hud)
}

fn names_all<'a>(hashes: impl Iterator<Item = &'a str> + Clone, wanted: &[&str]) -> bool {
    wanted.iter().all(|w| hashes.clone().any(|h| h == *w))
}

fn names_any<'a>(mut hashes: impl Iterator<Item = &'a str>, wanted: &[&str]) -> bool {
    hashes.any(|h| wanted.contains(&h))
}

struct Scratch {
    before: ID3D12Resource,
    with: ID3D12Resource,
}

struct ScratchSets {
    size: [u32; 2],
    format: i32,
    sets: Vec<Arc<Scratch>>,
}

static SCRATCH: Mutex<Option<ScratchSets>> = Mutex::new(None);
const SCRATCH_SETS: usize = 4;

struct BeforeInterface {
    list: u64,
    target: Arc<crate::resource::HostTexture>,
    scratch: Arc<Scratch>,
}

static BEFORE_INTERFACE: Mutex<Vec<BeforeInterface>> = Mutex::new(Vec::new());

fn scratch(target: &ID3D12Resource) -> Option<Arc<Scratch>> {
    let desc = unsafe { target.GetDesc() };
    let plain = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.MipLevels == 1
        && desc.SampleDesc.Count == 1;
    if !plain {
        return None;
    }
    let size = [desc.Width as u32, desc.Height];
    let mut slot = lock(&SCRATCH);
    if slot.as_ref().is_none_or(|s| s.size != size || s.format != desc.Format.0) {
        *slot = Some(ScratchSets { size, format: desc.Format.0, sets: Vec::new() });
    }
    let sets = &mut slot.as_mut()?.sets;
    if let Some(free) = sets.iter().find(|s| Arc::strong_count(s) == 1) {
        return Some(free.clone());
    }
    if sets.len() >= SCRATCH_SETS {
        HUD_COUNTS[HUD_BUSY].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let mut ours = desc;
    ours.Flags = D3D12_RESOURCE_FLAG_NONE;
    ours.Alignment = 0;
    let make = || crate::dlssfg::texture(&ours, COPY_REST);
    let made = Arc::new(Scratch { before: make()?, with: make()? });
    sets.push(made.clone());
    Some(made)
}

fn capture_before_interface(list: &HostList, target: This) {
    let Some(host_texture) = crate::resource::host_copy(target) else { return };
    let layout = flush_before_layout(|| crate::barriers::flush(list), || list.layout_now(&host_texture));
    let Some(layout) = layout.filter(|&l| l != crate::barriers::LAYOUT_UNDEFINED) else { return };
    let Some(scratch) = scratch(&host_texture.texture) else { return };
    crate::cardzones::own(list, CARD_COPY);
    list.mark_work();
    copy_out(list, &host_texture.texture, layout, &scratch.before);
    list.hold(Box::new(scratch.clone()));
    list.hold(Box::new(host_texture.clone()));
    let id = list.id();
    let mut captured = lock(&BEFORE_INTERFACE);
    captured.retain(|c| c.list != id);
    if captured.len() >= 2 {
        captured.remove(0);
    }
    captured.push(BeforeInterface { list: id, target: host_texture.clone(), scratch });
    drop(captured);
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        let desc = unsafe { host_texture.texture.GetDesc() };
        tracing::info!(
            width = desc.Width,
            height = desc.Height,
            format = desc.Format.0,
            "frame generation: HDR10, the interface composite's target is copied before the interface for the \
             PQ output pass to draw the colour without it (first time)"
        );
    }
}

fn copy_out(list: &HostList, texture: &ID3D12Resource, layout: u32, into: &ID3D12Resource) {
    let [to, back] =
        crate::barriers::around(texture, crate::barriers::WHOLE, layout, crate::barriers::ACCESS_COPY_SOURCE);
    let [written, rested] = written_at_rest(into);
    crate::barriers::record_textures7_q(list.list7(), &[to, written], list.is_compute());
    unsafe { list.list().CopyResource(into, texture) };
    crate::barriers::record_textures7_q(list.list7(), &[back, rested], list.is_compute());
}

fn copy_in(list: &HostList, texture: &ID3D12Resource, layout: u32, from: &ID3D12Resource) {
    use crate::barriers::{ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, LAYOUT_COMMON, WHOLE, around};
    let [to, back] = around(texture, WHOLE, layout, ACCESS_COPY_DEST);
    let [from_to, from_back] = around(from, WHOLE, LAYOUT_COMMON, ACCESS_COPY_SOURCE);
    crate::barriers::record_textures7_q(list.list7(), &[to, from_to], list.is_compute());
    unsafe { list.list().CopyResource(texture, from) };
    crate::barriers::record_textures7_q(list.list7(), &[back, from_back], list.is_compute());
}

/// An HDR10 PQ output pass about to draw from its source holding the colour without the interface.
pub(crate) struct PqReplay {
    shown: usize,
    presented: Arc<crate::resource::HostTexture>,
    copy: Arc<ID3D12Resource>,
    target: Arc<crate::resource::HostTexture>,
    layout: u32,
    scratch: Arc<Scratch>,
}

fn replay_pq_output(list: &HostList, target: This, shown: usize) -> Option<PqReplay> {
    let id_of_list = list.id();
    let captured = {
        let mut captured = lock(&BEFORE_INTERFACE);
        let at = captured.iter().position(|c| c.list == id_of_list);
        at.map(|i| captured.swap_remove(i))
    };
    let Some(captured) = captured else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "frame generation: HDR10, the PQ output pass draws in a list with no copy of the interface \
                 composite's target before the interface; no colour without the interface (said once)"
            );
        }
        return None;
    };
    let presented = crate::resource::host_copy(target)?;
    let layout = flush_before_layout(|| crate::barriers::flush(list), || list.layout_now(&captured.target));
    let layout = layout.filter(|&l| l != crate::barriers::LAYOUT_UNDEFINED)?;
    let id = HUD_NEXT_ID.fetch_add(1, Ordering::Relaxed) + 1;
    let copy = hudless_texture(&presented.texture, id)?;
    crate::cardzones::own(list, CARD_COPY);
    list.mark_work();
    copy_out(list, &captured.target.texture, layout, &captured.scratch.with);
    copy_in(list, &captured.target.texture, layout, &captured.scratch.before);
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::info!(
            "frame generation: HDR10, the PQ output pass draws the colour without the interface for a copy, \
             then again with it (first time)"
        );
    }
    Some(PqReplay { shown, presented, copy, target: captured.target, layout, scratch: captured.scratch })
}

impl PqReplay {
    /// Copies the pass's output when `drawn`, gives its source the interface back, then has `redraw` draw it again.
    pub(crate) fn finish(self, list: &HostList, drawn: bool, redraw: impl FnOnce()) {
        crate::barriers::flush(list);
        list.mark_work();
        let layout = list.layout_now(&self.presented).filter(|&l| l != crate::barriers::LAYOUT_UNDEFINED);
        if drawn && let Some(layout) = layout {
            copy_out(list, &self.presented.texture, layout, &self.copy);
            list.hold(Box::new(self.copy.clone()));
            list.hold(Box::new(self.presented.clone()));
            note_copied(list, Copied { target: self.shown, texture: Some(self.copy), hud: Hud::Unknown });
            HUD_COUNTS[HUD_COPIES].fetch_add(1, Ordering::Relaxed);
        }
        copy_in(list, &self.target.texture, self.layout, &self.scratch.with);
        list.hold(Box::new(self.scratch));
        list.hold(Box::new(self.target));
        if drawn {
            redraw();
        }
    }
}

/// One of the capture textures the colour without the interface is copied to
/// (the first of them, from `id` on, that no pending or submitted copy
/// still names), made like `target` in the swap chain's format; `None` if
/// `target` is no plain 2D texture of a format that is shown, or all four
/// are in use.
fn hudless_texture(target: &ID3D12Resource, id: u64) -> Option<Arc<ID3D12Resource>> {
    // SAFETY: a live texture.
    let desc = unsafe { target.GetDesc() };
    let plain = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.MipLevels == 1
        && desc.SampleDesc.Count == 1;
    let format = crate::host::swap_format(desc.Format).filter(|_| plain);
    let Some(format) = format else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                format = desc.Format.0,
                levels = desc.MipLevels,
                samples = desc.SampleDesc.Count,
                "frame generation: the presented texture cannot be copied for the colour without the \
                 interface; none is tagged (said once)"
            );
        }
        return None;
    };
    let size = [desc.Width as u32, desc.Height];
    let mut slot = lock(&HUD_TEXTURES);
    if slot.as_ref().is_none_or(|t| t.size != size || t.format != format.0) {
        let mut ours = desc;
        ours.Format = format;
        ours.Flags = D3D12_RESOURCE_FLAG_NONE;
        ours.Alignment = 0;
        let count = if crate::framewarp::wanted() || crate::slfg::ready() { 6 } else { 4 };
        let textures = (0..count)
            .map(|_| crate::dlssfg::texture(&ours, COPY_REST).map(Arc::new))
            .collect::<Option<Vec<_>>>()?;
        *slot = Some(HudlessTextures { size, format: format.0, textures });
    }
    let textures = &slot.as_ref()?.textures;
    // Recording, GPU submission, and tagging each keep a lease on the slot.
    for i in 0..textures.len() {
        let pick = (id as usize + i) % textures.len();
        if Arc::strong_count(&textures[pick]) == 1 {
            return Some(textures[pick].clone());
        }
    }
    HUD_COUNTS[HUD_BUSY].fetch_add(1, Ordering::Relaxed);
    None
}

pub(crate) fn copy_presented(list: &HostList, shown: &ID3D12Resource) -> Option<Copied> {
    if !wanted() {
        return None;
    }
    let id = HUD_NEXT_ID.fetch_add(1, Ordering::Relaxed) + 1;
    let copy = hudless_texture(shown, id)?;
    let [written, rested] = written_at_rest(&copy);
    crate::barriers::record_textures7_q(list.list7(), std::slice::from_ref(&written), list.is_compute());
    unsafe { list.list().CopyResource(copy.as_ref(), shown) };
    crate::barriers::record_textures7_q(list.list7(), std::slice::from_ref(&rested), list.is_compute());
    list.hold(Box::new(copy.clone()));
    HUD_COUNTS[HUD_COPIES].fetch_add(1, Ordering::Relaxed);
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::info!(
            "frame generation: the colour without the interface is the presented first plane, copied at the \
             present while the interface is a plane of its own (first time)"
        );
    }
    Some(Copied { target: shown.as_raw() as usize, texture: Some(copy), hud: Hud::Absent })
}

pub(crate) fn submitted(copied: Option<Copied>) {
    let Some(copied) = copied else { return };
    let mut submitted = lock(&HUD_SUBMITTED);
    if submitted.len() >= MOST_SUBMITTED {
        submitted.remove(0);
        settle_hud();
    }
    submitted.push(copied);
}

/// At a present of host texture `shown`: it is one the title presents
/// ([`SHOWN`]), and the first copy of it submitted since its last present,
/// if any, is the frame's colour without the interface. Called for every
/// present, frame generation or not: a copy is never left for a later
/// Non-destructively peeks the first submitted hudless copy for `shown` (used by
/// `crate::mv_flicker` when Streamline or XeFG will consume the copy later on the same present).
pub(crate) fn peek_presented(shown: &ID3D12Resource) -> Option<Arc<ID3D12Resource>> {
    if !wanted() {
        return None;
    }
    let shown_addr = shown.as_raw() as usize;
    if !is_shown(shown_addr) {
        SHOWN[SHOWN_NEXT.fetch_add(1, Ordering::Relaxed) as usize % SHOWN.len()].store(shown_addr, Ordering::Relaxed);
    }
    let submitted = lock(&HUD_SUBMITTED);
    submitted.iter().find(|c| c.target == shown_addr).and_then(|c| c.texture.clone())
}

/// frame's present to take.
pub(crate) fn presented(shown: &ID3D12Resource) -> Option<Arc<ID3D12Resource>> {
    if !wanted() {
        return None;
    }
    let shown_addr = shown.as_raw() as usize;
    if !is_shown(shown_addr) {
        SHOWN[SHOWN_NEXT.fetch_add(1, Ordering::Relaxed) as usize % SHOWN.len()].store(shown_addr, Ordering::Relaxed);
    }
    let mut submitted = lock(&HUD_SUBMITTED);
    let first = submitted.iter().position(|c| c.target == shown_addr).and_then(|i| submitted.remove(i).texture);
    submitted.retain(|c| c.target != shown_addr);
    if first.is_some() {
        HUD_COUNTS[HUD_TAGGED].fetch_add(1, Ordering::Relaxed);
    } else if wanted() {
        HUD_COUNTS[HUD_MISSING].fetch_add(1, Ordering::Relaxed);
    }
    // Every ten seconds: where the copies stand.
    static REPORT: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut report = lock(&REPORT);
    let now = std::time::Instant::now();
    if report.is_none_or(|last| now.duration_since(last) >= std::time::Duration::from_secs(10)) {
        *report = Some(now);
        drop(report);
        let take = |n: usize| HUD_COUNTS[n].swap(0, Ordering::Relaxed);
        let (copies, tagged, missing) = (take(HUD_COPIES), take(HUD_TAGGED), take(HUD_MISSING));
        let (composites, again, others, busy) = (take(HUD_COMPOSITES), take(HUD_AGAIN), take(HUD_OTHERS), take(HUD_BUSY));
        crate::pacing::unpaced!(
            debug,
            copies,
            tagged,
            missing,
            composites,
            again,
            others,
            busy,
            "frame generation: hudless copies, last ten seconds"
        );
    }
    first
}

pub(crate) fn watchdog_peeks(streamline: bool) -> bool {
    streamline
}

#[inline]
fn hudless_needed(
    off: bool,
    generated_each: u32,
    native_armed: bool,
    slfg_live: bool,
    asked_count: u32,
    framewarp_wanted: bool,
    mv_flicker_enabled: bool,
) -> bool {
    !off && (generated_each != 0
        || ((native_armed || slfg_live) && asked_count != 0)
        || framewarp_wanted
        || mv_flicker_enabled)
}

#[inline]
fn flush_before_layout(flush: impl FnOnce(), layout_now: impl FnOnce() -> Option<u32>) -> Option<u32> {
    flush();
    layout_now()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::host::Host;
    use crate::test_images::{Composite, TitleTarget, assert_close, filled, over, premultiplied_interface, read};

    #[test]
    fn mv_flicker_takes_the_hudless_copy_unless_streamline_takes_it_later_in_the_present() {
        assert!(watchdog_peeks(true));
        assert!(!watchdog_peeks(false));
    }

    #[test]
    fn the_interface_composite_needs_both_its_shaders_and_the_pq_output_either() {
        assert!(names_all(["0602c2384acbb3b2", "a78d088fa55aa495"].into_iter(), &INTERFACE_COMPOSITE));
        assert!(!names_all(["0602c2384acbb3b2", "76cf21306691cd0c"].into_iter(), &INTERFACE_COMPOSITE));
        assert!(names_any(["8652aa0000000000", "76cf21306691cd0c"].into_iter(), &PQ_OUTPUT));
        assert!(names_any(["6c948c6e56430fb7"].into_iter(), &PQ_OUTPUT));
        assert!(!names_any(["0602c2384acbb3b2", "a78d088fa55aa495"].into_iter(), &PQ_OUTPUT));
    }

    #[test]
    fn scratch_texel_sizes_follow_the_format_family() {
        assert_eq!(texel_bytes(2), 16);
        assert_eq!(texel_bytes(10), 8);
        assert_eq!(texel_bytes(24), 4);
        assert_eq!(texel_bytes(26), 4);
        assert_eq!(texel_bytes(28), 4);
    }

    #[test]
    fn the_pq_output_draws_the_colour_without_the_interface_for_the_copy_and_presents_it_with() {
        use std::ptr::{from_ref, null, null_mut};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::core::{IUnknown, Interface};

        const BEFORE: u32 = 0x1020_3040;
        const WITH: u32 = 0xA0B0_C0D0;
        const STALE: u32 = 0x5555_5555;
        let Some(host) = crate::host::host() else {
            eprintln!("skip: no D3D12 device");
            return;
        };
        let make = || {
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, CreationNodeMask: 1, VisibleNodeMask: 1, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 48,
                Height: 40,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let mut raw = null();
            assert_eq!(
                crate::resource::create_committed(
                    null(),
                    from_ref(&heap).cast(),
                    0,
                    from_ref(&desc).cast(),
                    D3D12_RESOURCE_STATE_COMMON.0 as u32,
                    null(),
                    &crate::resource::PAGEABLE_IIDS[0],
                    &mut raw,
                ),
                crate::object::S_OK
            );
            assert!(!raw.is_null());
            let owner = unsafe { IUnknown::from_raw(raw.cast_mut().cast()) };
            let copy = crate::resource::host_copy(raw).expect("host texture");
            (owner, copy)
        };
        let source = make();
        let shown = make();
        let title = |t: &(IUnknown, std::sync::Arc<crate::resource::HostTexture>)| t.0.as_raw() as crate::object::This;
        let common = crate::barriers::LAYOUT_COMMON;
        let list = host.new_list().expect("direct command list");
        list.mark_work();
        let footprint = |texture: &ID3D12Resource| {
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut total = 0u64;
            unsafe {
                host.device.GetCopyableFootprints(&texture.GetDesc(), 0, 1, 0, Some(&mut footprint), None, None, Some(&mut total));
            }
            (footprint, total)
        };
        let fill = |texture: &ID3D12Resource, word: u32| {
            let (footprint, total) = footprint(texture);
            let (upload, ptr) = list.upload(host, total).expect("upload buffer");
            let pitch = footprint.Footprint.RowPitch as usize;
            unsafe {
                for y in 0..footprint.Footprint.Height as usize {
                    for x in 0..footprint.Footprint.Width as usize {
                        ptr.add(footprint.Offset as usize + y * pitch + x * 4).cast::<[u8; 4]>().write_unaligned(word.to_le_bytes());
                    }
                }
            }
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(&upload) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
            };
            let [to, back] =
                crate::barriers::around(texture, crate::barriers::WHOLE, common, crate::barriers::ACCESS_COPY_DEST);
            crate::barriers::record_textures7_q(list.list7(), &[to], list.is_compute());
            unsafe { list.list().CopyTextureRegion(&dst, 0, 0, 0, &src, None) };
            crate::barriers::record_textures7_q(list.list7(), &[back], list.is_compute());
        };
        let pq_output = || {
            let [source_to, source_back] = crate::barriers::around(
                &source.1.texture,
                crate::barriers::WHOLE,
                common,
                crate::barriers::ACCESS_COPY_SOURCE,
            );
            let [shown_to, shown_back] =
                crate::barriers::around(&shown.1.texture, crate::barriers::WHOLE, common, crate::barriers::ACCESS_COPY_DEST);
            crate::barriers::record_textures7_q(list.list7(), &[source_to, shown_to], list.is_compute());
            unsafe { list.list().CopyResource(&shown.1.texture, &source.1.texture) };
            crate::barriers::record_textures7_q(list.list7(), &[source_back, shown_back], list.is_compute());
        };
        let snapshot = |texture: &ID3D12Resource, layout: u32| {
            let [to, back] =
                crate::barriers::around(texture, crate::barriers::WHOLE, layout, crate::barriers::ACCESS_COPY_SOURCE);
            crate::barriers::record_textures7_q(list.list7(), &[to], list.is_compute());
            let snap = crate::capture::read_back(&host.device, list.list(), texture).expect("read back");
            crate::barriers::record_textures7_q(list.list7(), &[back], list.is_compute());
            snap
        };

        fill(&source.1.texture, BEFORE);
        fill(&shown.1.texture, STALE);
        capture_before_interface(&list, title(&source));
        fill(&source.1.texture, WITH);
        let replay = replay_pq_output(&list, title(&shown), shown.1.texture.as_raw() as usize).expect("a capture in the list");
        pq_output();
        replay.finish(&list, true, pq_output);
        let copied = taken(&list).expect("the list carries the copy of the colour without the interface");
        let copy = copied.texture.expect("the copy");
        let snaps = [
            snapshot(&copy, common),
            snapshot(&shown.1.texture, common),
            snapshot(&source.1.texture, common),
        ];
        list.close();
        host.execute(&[&list]);
        unsafe { host.device.GetDeviceRemovedReason() }.expect("device removed");
        let words = snaps.map(|(buffer, footprint)| {
            let mut ptr = null_mut();
            let pitch = footprint.Footprint.RowPitch as usize;
            let rows = footprint.Footprint.Height as usize;
            let range = D3D12_RANGE { Begin: 0, End: unsafe { buffer.GetDesc() }.Width as usize };
            unsafe { buffer.Map(0, Some(&range), Some(&mut ptr)) }.expect("map read back");
            let mut words = Vec::new();
            for y in 0..rows {
                for x in 0..footprint.Footprint.Width as usize {
                    let at = footprint.Offset as usize + y * pitch + x * 4;
                    words.push(u32::from_le_bytes(unsafe { ptr.cast::<u8>().add(at).cast::<[u8; 4]>().read_unaligned() }));
                }
            }
            unsafe { buffer.Unmap(0, None) };
            words
        });
        assert!(words[0].iter().all(|&w| w == BEFORE), "the copy is the output of the colour before the interface");
        assert!(words[1].iter().all(|&w| w == WITH), "the presented texture is the output of the colour with it");
        assert!(words[2].iter().all(|&w| w == WITH), "the pass's source gets its interface back");
    }

    #[test]
    fn hudless_needed_enables_capture_for_streamline_first_frame_map_pause_and_respects_off() {
        // Streamline live + FG requested enables HUDLess before generated_each becomes non-zero.
        assert!(hudless_needed(false, 0, false, true, 1, false, false));
        // Streamline live with asked_count == 0 keeps HUDLess off.
        assert!(!hudless_needed(false, 0, false, true, 0, false, false));
        // Native FG paused on Map Screen (generated_each == 0, native_armed == true, asked_count > 0) keeps HUDLess armed!
        assert!(hudless_needed(false, 0, true, false, 3, false, false));
        assert!(!hudless_needed(false, 0, true, false, 0, false, false));
        // Streamline live + asked_count > 0 enables HUDLess.
        assert!(hudless_needed(false, 0, false, true, 2, false, false));
        // Frame Warp enables HUDLess even with FG off.
        assert!(hudless_needed(false, 0, false, false, 0, true, false));
        // MV flicker watchdog enables HUDLess even with FG/FrameWarp off.
        assert!(hudless_needed(false, 0, false, false, 0, false, true));
        // Explicit LARP_FG_HUDLESS=0 override always disables capture.
        assert!(!hudless_needed(true, 2, true, true, 2, true, true));
    }

    #[test]
    fn only_one_sdr_plane_of_the_picture_s_size_is_tagged_as_premultiplied_ui() {
        use windows::Win32::Graphics::Dxgi::Common::*;
        let picture = [2560, 1440];
        let tagged = |hdr, planes, plane, viewed| super::is_premultiplied_ui(hdr, planes, plane, picture, viewed);
        assert!(tagged(false, 1, picture, DXGI_FORMAT_R8G8B8A8_UNORM));
        assert!(tagged(false, 1, picture, DXGI_FORMAT_B8G8R8A8_UNORM));
        assert!(!tagged(true, 1, picture, DXGI_FORMAT_R8G8B8A8_UNORM));
        assert!(!tagged(false, 0, picture, DXGI_FORMAT_R8G8B8A8_UNORM));
        assert!(!tagged(false, 2, picture, DXGI_FORMAT_R8G8B8A8_UNORM));
        assert!(!tagged(false, 1, [3840, 2160], DXGI_FORMAT_R8G8B8A8_UNORM));
        assert!(!tagged(false, 1, picture, DXGI_FORMAT_R10G10B10A2_UNORM));
        assert!(!tagged(false, 1, picture, DXGI_FORMAT_R16G16B16A16_FLOAT));
    }

    #[test]
    fn a_copied_interface_plane_and_its_back_buffer_gain_no_reference() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;

        let host = crate::host::host().unwrap();
        let picture = [64, 32];
        let make = || {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(picture[0]),
                Height: picture[1],
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            crate::dlssfg::texture(&desc, D3D12_RESOURCE_STATE_COMMON).unwrap()
        };
        let shown = make();
        let plane = crate::resource::HostTexture::new_for_test(make(), crate::barriers::LAYOUT_COMMON);
        let before = [&shown, &plane.texture].map(crate::host::references);
        let list = host.new_list().unwrap();
        let over = [(&plane, DXGI_FORMAT_R8G8B8A8_UNORM, picture[0], picture[1])];
        let copied = super::copied_ui(&list, &shown, &over, picture).expect("one SDR plane of the picture's size is copied");
        assert_eq!((copied.target, copied.size), (windows::core::Interface::as_raw(&shown) as usize, picture));
        list.close();
        drop(list);
        assert_eq!([&shown, &plane.texture].map(crate::host::references), before);
    }

    fn composite_pipeline(hashes: [&str; 2], premultiplied_over: bool) -> HostPipeline {
        use crate::pipeline::{Shader, host::Plan};
        let stage = |hash| {
            HostPipeline::test_indirect_split_compute(Shader::named_for_test("pixel", hash), Plan::empty_for_test(), (0, 0))
        };
        let [mut pipeline, mut other] = hashes.map(stage);
        pipeline.stages.append(&mut other.stages);
        pipeline.compute = false;
        pipeline.premultiplied_over = premultiplied_over;
        pipeline
    }

    pub(crate) fn interface_composite() -> HostPipeline {
        composite_pipeline(INTERFACE_COMPOSITE, true)
    }

    pub(crate) fn shown_target(size: [u32; 2]) -> TitleTarget {
        crate::slfg::testing::LIVE.set(true);
        crate::dlssfg::ask(1);
        WANTED.store(true, Ordering::Relaxed);
        let shown = TitleTarget::new(size);
        assert!(presented(&shown.host.texture).is_none());
        if ui_alpha_enabled() {
            prepare(&shown.host.texture);
        }
        shown
    }

    pub(crate) fn settled_target(size: [u32; 2]) -> TitleTarget {
        let shown = shown_target(size);
        HUD_SETTLING.store(0, Ordering::Relaxed);
        shown
    }

    fn lease_all() -> Vec<Arc<ID3D12Resource>> {
        let slot = lock(&PREPARED);
        slot.as_ref().unwrap().targets.iter().filter_map(|target| target.lease()).collect()
    }

    fn scene(x: u32, y: u32) -> [u8; 4] {
        [(x * 4) as u8, (y * 6) as u8, (x * 3 + y) as u8, 255]
    }

    const PICTURE: [u32; 2] = [48, 40];

    struct Frames {
        host: &'static Host,
        shown: TitleTarget,
        composite: Composite,
    }

    impl Frames {
        fn new() -> Self {
            let host = crate::host::host().unwrap();
            let shown = shown_target(PICTURE);
            let list = host.new_list().unwrap();
            let state = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
            let none = D3D12_RESOURCE_FLAG_NONE;
            let colour = filled(host, &list, DXGI_FORMAT_R8G8B8A8_UNORM, PICTURE, none, state, premultiplied_interface);
            list.close();
            host.execute(&[&list]);
            let composite = Composite::of(host, &colour, PICTURE);
            Frames { host, shown, composite }
        }

        fn compose(&self, list: &HostList, pipeline: &HostPipeline, triangle: bool, drawn: bool) -> bool {
            list.hudless().written(self.shown.this() as usize);
            let replay = before_target_draw(list, self.shown.this(), pipeline, triangle);
            let replayed = replay.is_some();
            self.shown.drawn(list, || {
                self.composite.bind(list);
                let rtv = self.host.rtv(0, Some(&self.shown.host.texture), None);
                unsafe { list.list().OMSetRenderTargets(1, Some(&rtv), false, None) };
                if drawn {
                    self.composite.draw(list);
                }
                if let Some(replay) = replay {
                    assert_eq!(replay.finish(list, drawn, || self.composite.draw(list)), drawn);
                }
            });
            replayed
        }

        fn submitted(&self, record: impl FnOnce(&HostList)) {
            let list = self.host.new_list().unwrap();
            record(&list);
            list.close();
            self.host.execute(&[&list]);
            unsafe { self.host.device.GetDeviceRemovedReason() }.expect("device removed");
        }

        fn hud(&self) -> Hud {
            let hud = hud_of(&self.shown.host.texture);
            presented(&self.shown.host.texture);
            hud
        }

        fn settle(&self) {
            for _ in 0..=SETTLING_PRESENTS {
                self.hud();
            }
        }
    }

    fn with_interface_alpha(name: &str, asked: Option<&str>, test: impl FnOnce()) {
        crate::cardmem::isolated_gpu_test_env(name, None, &[("LARP_FG_UI_ALPHA", asked)], test);
    }

    #[test]
    fn the_replayed_interface_over_the_copy_is_the_composited_picture() {
        let name = concat!(module_path!(), "::the_replayed_interface_over_the_copy_is_the_composited_picture");
        with_interface_alpha(name, Some("1"), || {
            let frames = Frames::new();
            frames.settle();
            let list = frames.host.new_list().unwrap();
            frames.shown.fill(frames.host, &list, scene);
            for used in lease_all() {
                let turn = |from, to| unsafe { list.list().ResourceBarrier(&[crate::host::transition(&used, from, to)]) };
                turn(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
                unsafe { list.list().ClearRenderTargetView(frames.host.rtv(0, Some(used.as_ref()), None), &[1.0; 4], None) };
                turn(D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            }
            assert!(frames.compose(&list, &interface_composite(), true, true));
            let shown = frames.shown.read(frames.host, &list);
            list.close();
            frames.host.execute(&[&list]);
            let Hud::Drawn(interface) = hud_of(&frames.shown.host.texture) else { panic!("no interface was captured") };
            let without = presented(&frames.shown.host.texture).expect("the colour without the interface");
            let list = frames.host.new_list().unwrap();
            let interface = read(frames.host, &list, &interface, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            let without = read(frames.host, &list, &without, COPY_REST);
            list.close();
            frames.host.execute(&[&list]);
            let (interface, without) = (interface.texels::<4>(), without.texels::<4>());
            assert_close(&interface, |x, y| premultiplied_interface(x, y).map(f32::from), 0.0);
            assert_close(&without, |x, y| scene(x, y).map(f32::from), 0.0);
            let recomposed = |x: u32, y: u32| {
                let at = |image: &[Vec<[u8; 4]>]| image[y as usize][x as usize];
                over(at(&interface), at(&without).map(f32::from))
            };
            assert_close(&shown.texels::<4>(), recomposed, 1.0);
        });
    }

    #[test]
    fn an_interface_that_was_not_captured_whole_is_unknown() {
        let name = concat!(module_path!(), "::an_interface_that_was_not_captured_whole_is_unknown");
        with_interface_alpha(name, Some("1"), || {
            let frames = Frames::new();
            let ours = interface_composite();
            let other = composite_pipeline(["1111111111111111", "2222222222222222"], true);
            let blended_otherwise = composite_pipeline(INTERFACE_COMPOSITE, false);
            frames.settle();
            let captured = || {
                frames.submitted(|list| assert!(frames.compose(list, &ours, true, true)));
                assert!(matches!(frames.hud(), Hud::Drawn(_)));
            };
            let unknown = |why: &str, record: &dyn Fn(&HostList)| {
                captured();
                frames.submitted(record);
                assert!(matches!(frames.hud(), Hud::Unknown), "{why}");
            };
            unknown("two composites in a list", &|list| {
                assert!(frames.compose(list, &ours, true, true));
                assert!(!frames.compose(list, &ours, true, true));
            });
            unknown("the composite was not drawn", &|list| assert!(frames.compose(list, &ours, true, false)));
            unknown("another blend", &|list| assert!(!frames.compose(list, &blended_otherwise, true, true)));
            unknown("another shape", &|list| assert!(!frames.compose(list, &ours, false, true)));
            unknown("something drawn after the composite", &|list| {
                assert!(frames.compose(list, &ours, true, true));
                assert!(!frames.compose(list, &other, true, true));
            });
            unknown("two submitted composites", &|list| {
                assert!(frames.compose(list, &ours, true, true));
                frames.submitted(|earlier| assert!(frames.compose(earlier, &ours, true, true)));
            });
            let held = lock(&HUD_TEXTURES).as_ref().unwrap().textures.clone();
            frames.submitted(|list| assert!(!frames.compose(list, &ours, true, true)));
            assert!(matches!(frames.hud(), Hud::Unknown), "no free texture for the copy");
            drop(held);
            captured();
            let mut held = Vec::new();
            for _ in 0..=MOST_HUD_TARGETS {
                held.extend(lease_all());
                frames.submitted(|list| assert!(!frames.compose(list, &ours, true, true)));
                assert!(matches!(frames.hud(), Hud::Unknown), "no free texture for the interface");
            }
            assert_eq!(held.len(), MOST_HUD_TARGETS);
            drop(held);
            captured();
        });
    }

    #[test]
    fn a_replay_allocates_nothing_and_waits_for_no_shared_lock() {
        let name = concat!(module_path!(), "::a_replay_allocates_nothing_and_waits_for_no_shared_lock");
        with_interface_alpha(name, Some("1"), || {
            let frames = Frames::new();
            frames.settle();
            for _ in 0..2 {
                frames.submitted(|list| {
                    let shown = &frames.shown;
                    let replay = before_target_draw(list, shown.this(), &interface_composite(), true).expect("a replay");
                    shown.drawn(list, || {
                        frames.composite.bind(list);
                        let held = (lock(&PREPARED), lock(&HUD_SUBMITTED), lock(&HUD_TEXTURES));
                        let at = shown.host.texture.as_raw() as usize;
                        let lease = || list.with_hudless(|recording| recording.prepared.as_ref()?.replay(at));
                        let (leased, allocated) = crate::pacing::counting::allocations(lease);
                        assert_eq!((leased.is_some(), allocated), (true, 0));
                        let draw = || frames.composite.draw(list);
                        let (moved, allocated) = crate::pacing::counting::allocations(|| replay.finish(list, true, draw));
                        drop(held);
                        assert!(moved);
                        assert_eq!(allocated, 0);
                    });
                });
                assert!(matches!(frames.hud(), Hud::Drawn(_)));
            }
        });
    }

    #[test]
    fn a_target_the_open_list_was_not_prepared_for_is_not_replayed() {
        let name = concat!(module_path!(), "::a_target_the_open_list_was_not_prepared_for_is_not_replayed");
        with_interface_alpha(name, Some("1"), || {
            let frames = Frames::new();
            frames.settle();
            let prepared = lock(&PREPARED).take();
            frames.submitted(|list| {
                *lock(&PREPARED) = prepared;
                assert!(!frames.compose(list, &interface_composite(), true, true));
            });
            assert!(matches!(frames.hud(), Hud::Unknown));
            frames.submitted(|list| assert!(frames.compose(list, &interface_composite(), true, true)));
            assert!(matches!(frames.hud(), Hud::Drawn(_)));
        });
    }

    #[test]
    fn a_capture_keeps_its_answer_however_many_lists_are_recorded_or_submitted_around_it() {
        let name =
            concat!(module_path!(), "::a_capture_keeps_its_answer_however_many_lists_are_recorded_or_submitted_around_it");
        with_interface_alpha(name, Some("1"), || {
            let frames = Frames::new();
            frames.settle();
            frames.submitted(|list| {
                assert!(frames.compose(list, &interface_composite(), true, true));
                HUD_NEXT_ID.fetch_add(100, Ordering::Relaxed);
            });
            assert!(matches!(frames.hud(), Hud::Drawn(_)));
            let copied = |target| Some(Copied { target, texture: None, hud: Hud::Unknown });
            submitted(copied(frames.shown.host.texture.as_raw() as usize));
            for other in 1..=MOST_SUBMITTED {
                submitted(copied(other));
            }
            assert!(lock(&HUD_SUBMITTED).iter().all(|c| c.target <= MOST_SUBMITTED), "the lost interface was pushed out");
            for present in 0..SETTLING_PRESENTS {
                assert!(matches!(frames.hud(), Hud::Unknown), "present {present}");
            }
            assert!(matches!(frames.hud(), Hud::Absent));
        });
    }

    #[test]
    fn an_interface_is_called_absent_only_once_the_capture_has_settled() {
        let name = concat!(module_path!(), "::an_interface_is_called_absent_only_once_the_capture_has_settled");
        with_interface_alpha(name, Some("1"), || {
            let frames = Frames::new();
            let settles = || {
                for present in 0..SETTLING_PRESENTS {
                    assert!(matches!(frames.hud(), Hud::Unknown), "present {present}");
                }
                assert!(matches!(frames.hud(), Hud::Absent));
            };
            settles();
            settle_hud();
            let composed = |list: &HostList| assert!(frames.compose(list, &interface_composite(), true, true));
            for present in 0..SETTLING_PRESENTS {
                frames.submitted(composed);
                assert!(matches!(frames.hud(), Hud::Unknown), "captured at present {present}");
            }
            frames.submitted(composed);
            assert!(matches!(frames.hud(), Hud::Drawn(_)));
            settle_hud();
            frames.submitted(|list| {
                composed(list);
                list.hudless().spoil();
            });
            assert!(matches!(frames.hud(), Hud::Unknown));
            settles();
            WANTED.store(false, Ordering::Relaxed);
            assert!(matches!(frames.hud(), Hud::Unknown));
            WANTED.store(true, Ordering::Relaxed);
            settles();
        });
    }

    #[test]
    fn without_the_option_the_composite_is_copied_as_before_and_nothing_is_replayed() {
        let name =
            concat!(module_path!(), "::without_the_option_the_composite_is_copied_as_before_and_nothing_is_replayed");
        with_interface_alpha(name, Some("0"), || {
            let frames = Frames::new();
            frames.submitted(|list| assert!(!frames.compose(list, &interface_composite(), true, true)));
            assert!(matches!(hud_of(&frames.shown.host.texture), Hud::Unknown));
            assert!(presented(&frames.shown.host.texture).is_some());
            assert!(lock(&PREPARED).is_none());
            assert_eq!(crate::ui_coverage::vram_bytes(), 0);
        });
    }

    #[test]
    fn ui_alpha_is_on_until_opted_out_and_the_native_backend_needs_it_named() {
        for (raw, on, named) in [
            (None, true, false),
            (Some(""), true, false),
            (Some("auto"), true, false),
            (Some("0"), false, false),
            (Some(" OFF "), false, false),
            (Some("false"), false, false),
            (Some("no"), false, false),
            (Some("1"), true, true),
            (Some(" true "), true, true),
            (Some("ON"), true, true),
            (Some("yes"), true, true),
        ] {
            assert_eq!((!ui_alpha_opted_out(raw), ui_alpha_named(raw)), (on, named), "{raw:?}");
        }
    }

    #[test]
    fn with_frame_generation_off_the_interface_is_neither_held_nor_replayed() {
        let name = concat!(module_path!(), "::with_frame_generation_off_the_interface_is_neither_held_nor_replayed");
        with_interface_alpha(name, None, || {
            let frames = Frames::new();
            let composed = |replayed| {
                frames.submitted(|list| assert_eq!(frames.compose(list, &interface_composite(), true, true), replayed));
            };
            let plane = crate::resource::HostTexture::new_for_test(
                crate::test_images::texture(
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    PICTURE,
                    D3D12_RESOURCE_FLAG_NONE,
                    windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COMMON,
                ),
                crate::barriers::LAYOUT_COMMON,
            );
            let present_plane = || {
                let over = [(&plane, DXGI_FORMAT_R8G8B8A8_UNORM, PICTURE[0], PICTURE[1])];
                frames.submitted(|list| copy_presented_ui(list, &frames.shown.host.texture, &over, PICTURE));
            };
            let held = || (lock(&PREPARED).is_some(), lock(&UI_TEXTURES).is_some(), lock(&UI_PRESENTED).is_some());
            frames.settle();
            composed(true);
            assert!(matches!(frames.hud(), Hud::Drawn(_)));
            present_plane();
            assert_eq!(held(), (true, true, true));
            crate::dlssfg::ask(0);
            WANTED.store(true, Ordering::Relaxed);
            for _ in 0..2 {
                present_plane();
                assert_eq!(held(), (false, false, false));
                assert_eq!(crate::ui_coverage::vram_bytes(), 0);
                composed(false);
                assert!(matches!(frames.hud(), Hud::Unknown));
            }
        });
    }

    #[test]
    fn hudless_flushes_buffered_barriers_before_reading_layout() {
        use std::cell::{Cell, RefCell};
        let has_pending = Cell::new(true);
        let events = RefCell::new(Vec::new());
        let layout = flush_before_layout(
            || {
                assert!(has_pending.get());
                has_pending.set(false);
                events.borrow_mut().push("flush");
            },
            || {
                assert!(!has_pending.get(), "hudless read layout_now while pending barriers were buffered");
                events.borrow_mut().push("layout_now");
                Some(4)
            },
        );
        assert_eq!(layout, Some(4));
        assert!(!has_pending.get());
        assert_eq!(*events.borrow(), vec!["flush", "layout_now"]);
    }
}
