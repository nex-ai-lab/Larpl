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
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
    ID3D12Resource,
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
    WANTED.store(needed, Ordering::Relaxed);
}

/// Opt-in gate for direct `BUFFER_UI_COLOR_AND_ALPHA (23)` / `DLSSG.UI` tagging
/// (`LARP_FG_UI_ALPHA`, default `false` / opt-in `=1`).
///
/// Verified contract audit of `INTERFACE_COMPOSITE` (`0602c2384acbb3b2` / `a78d088fa55aa495`):
/// 1. Alpha convention: as `crate::planes` documents (`SrcBlend = ONE`,
///    `DestBlend = INV_SRC_ALPHA`, `flags & 2` un-premultiply path), the title
///    renders interface elements into a cleared UI target with **premultiplied
///    alpha** (`rgb_premult = rgb_straight * a`). NVIDIA Streamline
///    `eUIColorAndAlpha` (`23`) + `enableUserInterfaceRecomposition = eTrue`
///    and native NGX `DLSSG.UI` composite straight-alpha UI (`lerp(hudless,
///    ui.rgb, ui.a)`), so tagging unconverted premultiplied RGBA darkens
///    semi-transparent HUD edges unless un-premultiplied first.
/// 2. Color-space & extent mismatch: under HDR10 PQ / scRGB output or non-4K
///    targets (`draw::State::native_frontend_viewport`), the title's UI surface
///    remains 8-bit sRGB and/or `3840x2160` while the backbuffer is 10-bit PQ /
///    16-bit float at window resolution; furthermore, `draw::State` is
///    exclusively borrowed under `RecorderGate` at `before_target_draw` time
///    before `State::prepare` binds graphics descriptor tables.
/// 3. Consequently, `LARP_FG_UI_ALPHA` defaults to `false` (opt-in `=1`), and
///    when opted in, only tags verified matching-extent SDR RGBA UI planes.
pub(crate) fn parse_ui_alpha_enabled(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
}

#[inline]
pub(crate) fn ui_alpha_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_ui_alpha_enabled(std::env::var("LARP_FG_UI_ALPHA").ok().as_deref());
        if on {
            tracing::info!("hudless: LARP_FG_UI_ALPHA=1, opt-in BUFFER_UI_COLOR_AND_ALPHA (23) / DLSSG.UI recomposition enabled for verified SDR UI planes");
        }
        on
    })
}

/// Returns a verified straight-alpha SDR UI texture matching `shown` (`[w, h]`)
/// for `BUFFER_UI_COLOR_AND_ALPHA (23)` tagging when `LARP_FG_UI_ALPHA=1`.
/// On the single-plane `INTERFACE_COMPOSITE` path, the bound SRV is premultiplied-alpha
/// sRGB under `RecorderGate`, so this returns `None` until an un-premultiplied copy is
/// submitted; multi-plane `over` UI planes are validated directly in `dlssfg`.
#[inline]
pub(crate) fn presented_ui(_shown: &ID3D12Resource, _size: [u32; 2]) -> Option<(Arc<ID3D12Resource>, u32, i32)> {
    if !ui_alpha_enabled() || crate::hdr::hdr_active() {
        return None;
    }
    None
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
    u64::from(t.size[0]) * u64::from(t.size[1]) * bpp * (t.textures.len() as u64) + scratch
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

/// A copy of a presented texture taken in front of the interface composite.
struct Copied {
    id: u64,
    /// The host texture copied (its address).
    target: usize,
    texture: Arc<ID3D12Resource>,
}

/// The copies recorded in lists not submitted yet, and those submitted and
/// not presented yet, in submission order.
static HUD_PENDING: Mutex<Vec<Copied>> = Mutex::new(Vec::new());
static HUD_SUBMITTED: Mutex<Vec<Copied>> = Mutex::new(Vec::new());
static HUD_NEXT_ID: AtomicU64 = AtomicU64::new(0);

/// The textures the copies go to in turn (a present reads one while later
/// lists may already be recorded), with their size and format.
struct HudlessTextures {
    size: [u32; 2],
    format: i32,
    textures: Vec<Arc<ID3D12Resource>>,
}

static HUD_TEXTURES: Mutex<Option<HudlessTextures>> = Mutex::new(None);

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
) -> Option<PqReplay> {
    let texture = crate::resource::host_resource(target)?;
    let shown = texture.as_raw() as usize;
    let hashes = || pipeline.stages.iter().map(|s| s.shader.hash.as_str());
    if !SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == shown) {
        if triangle && crate::hdr::hdr_active() && names_all(hashes(), &INTERFACE_COMPOSITE) && list.hudless() == 0 {
            capture_before_interface(list, target);
        }
        return None;
    }
    let composite = triangle && names_all(hashes(), &INTERFACE_COMPOSITE);
    if !composite {
        if crate::hdr::hdr_active() && list.hudless() == 0 && names_any(hashes(), &PQ_OUTPUT) {
            let replay = replay_pq_output(list, target, shown);
            if replay.is_some() {
                return replay;
            }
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
                        after_the_copy_in_its_list = list.hudless() != 0,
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
    if list.hudless() != 0 {
        HUD_COUNTS[HUD_AGAIN].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let id = HUD_NEXT_ID.fetch_add(1, Ordering::Relaxed) + 1;
    // The target's host copy and the layout it is in at this point of the
    // list's recording: the copy's barriers bracket from and back to it.
    let host_texture = crate::resource::host_copy(target)?;
    let Some(layout) = flush_before_layout(|| crate::barriers::flush(list), || list.layout_now(&host_texture)) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "frame generation: the presented texture has more than one subresource; no colour without \
                 the interface is copied for it (said once)"
            );
        }
        return None;
    };
    let copy = hudless_texture(texture, id)?;
    crate::cardzones::own(list, CARD_COPY);
    // To a layout that holds the copy's read, the copy, back to the layout
    // the draw's own preparation finds it in.
    let [to, back] = crate::barriers::around(texture, crate::barriers::WHOLE, layout, crate::barriers::ACCESS_COPY_SOURCE);
    list.mark_work();
    crate::barriers::record_textures7(&list.list7, std::slice::from_ref(&to));
    // SAFETY: an open list; the source is in a copy-source layout in it,
    // ours is a copy's destination; same size, one level, formats of one
    // family.
    unsafe { list.list.CopyResource(copy.as_ref(), texture) };
    crate::barriers::record_textures7(&list.list7, std::slice::from_ref(&back));
    list.hold(Box::new(copy.clone()));
    // The host copy outlives the title's release of its resource until the
    // list has run.
    list.hold(Box::new(host_texture));
    let mut pending = lock(&HUD_PENDING);
    pending.retain(|c| id.saturating_sub(c.id) < 16);
    pending.push(Copied { id, target: shown, texture: copy });
    drop(pending);
    list.mark_hudless(id);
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
    None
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
    let make = || crate::dlssfg::texture(&ours, D3D12_RESOURCE_STATE_COPY_DEST);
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
    crate::barriers::record_textures7(&list.list7, std::slice::from_ref(&to));
    unsafe { list.list.CopyResource(into, texture) };
    crate::barriers::record_textures7(&list.list7, std::slice::from_ref(&back));
}

fn copy_in(list: &HostList, texture: &ID3D12Resource, layout: u32, from: &ID3D12Resource) {
    use crate::barriers::{ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, LAYOUT_COPY_DEST, WHOLE, around};
    let [to, back] = around(texture, WHOLE, layout, ACCESS_COPY_DEST);
    let [from_to, from_back] = around(from, WHOLE, LAYOUT_COPY_DEST, ACCESS_COPY_SOURCE);
    crate::barriers::record_textures7(&list.list7, &[to, from_to]);
    unsafe { list.list.CopyResource(texture, from) };
    crate::barriers::record_textures7(&list.list7, &[back, from_back]);
}

/// An HDR10 PQ output pass about to draw from its source holding the colour without the interface.
pub(crate) struct PqReplay {
    id: u64,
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
    Some(PqReplay { id, shown, presented, copy, target: captured.target, layout, scratch: captured.scratch })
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
            let mut pending = lock(&HUD_PENDING);
            pending.retain(|c| self.id.saturating_sub(c.id) < 16);
            pending.push(Copied { id: self.id, target: self.shown, texture: self.copy });
            drop(pending);
            list.mark_hudless(self.id);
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
        let count = if crate::framewarp::wanted() {
            6
        } else if crate::slfg::ready() {
            5
        } else {
            4
        };
        let textures = (0..count)
            .map(|_| crate::dlssfg::texture(&ours, D3D12_RESOURCE_STATE_COPY_DEST).map(Arc::new))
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

pub(crate) fn copy_presented(list: &HostList, shown: &ID3D12Resource) -> u64 {
    if !wanted() {
        return 0;
    }
    let id = HUD_NEXT_ID.fetch_add(1, Ordering::Relaxed) + 1;
    let Some(copy) = hudless_texture(shown, id) else { return 0 };
    unsafe { list.list.CopyResource(copy.as_ref(), shown) };
    list.hold(Box::new(copy.clone()));
    let mut pending = lock(&HUD_PENDING);
    pending.retain(|c| id.saturating_sub(c.id) < 16);
    pending.push(Copied { id, target: shown.as_raw() as usize, texture: copy });
    drop(pending);
    HUD_COUNTS[HUD_COPIES].fetch_add(1, Ordering::Relaxed);
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::info!(
            "frame generation: the colour without the interface is the presented first plane, copied at the \
             present while the interface is a plane of its own (first time)"
        );
    }
    id
}

pub(crate) fn discarded(id: u64) {
    if id != 0 {
        lock(&HUD_PENDING).retain(|copy| copy.id != id);
    }
}

/// A host list that recorded copy `id` of the colour without the interface
/// is submitted (in submission order, before the present that follows it).
pub(crate) fn submitted(id: u64) {
    if id == 0 {
        return;
    }
    let copied = {
        let mut pending = lock(&HUD_PENDING);
        let at = pending.iter().position(|c| c.id == id);
        at.map(|i| pending.swap_remove(i))
    };
    if let Some(copied) = copied {
        let mut submitted = lock(&HUD_SUBMITTED);
        if submitted.len() >= 8 {
            submitted.remove(0);
        }
        submitted.push(copied);
    }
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
    if !SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == shown_addr) {
        SHOWN[SHOWN_NEXT.fetch_add(1, Ordering::Relaxed) as usize % SHOWN.len()].store(shown_addr, Ordering::Relaxed);
    }
    let submitted = lock(&HUD_SUBMITTED);
    submitted.iter().find(|c| c.target == shown_addr).map(|c| c.texture.clone())
}

/// frame's present to take.
pub(crate) fn presented(shown: &ID3D12Resource) -> Option<Arc<ID3D12Resource>> {
    if !wanted() {
        return None;
    }
    let shown_addr = shown.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == shown_addr) {
        SHOWN[SHOWN_NEXT.fetch_add(1, Ordering::Relaxed) as usize % SHOWN.len()].store(shown_addr, Ordering::Relaxed);
    }
    let mut submitted = lock(&HUD_SUBMITTED);
    let first = submitted.iter().position(|c| c.target == shown_addr).map(|i| submitted.remove(i));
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
    first.map(|c| c.texture)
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
mod tests {
    use super::{
        HUD_PENDING, INTERFACE_COMPOSITE, PQ_OUTPUT, capture_before_interface, discarded, flush_before_layout,
        hudless_needed, lock, names_all, names_any, parse_ui_alpha_enabled, replay_pq_output, texel_bytes,
        watchdog_peeks,
    };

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
            crate::barriers::record_textures7(&list.list7, &[to]);
            unsafe { list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None) };
            crate::barriers::record_textures7(&list.list7, &[back]);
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
            crate::barriers::record_textures7(&list.list7, &[source_to, shown_to]);
            unsafe { list.list.CopyResource(&shown.1.texture, &source.1.texture) };
            crate::barriers::record_textures7(&list.list7, &[source_back, shown_back]);
        };
        let snapshot = |texture: &ID3D12Resource, layout: u32| {
            let [to, back] =
                crate::barriers::around(texture, crate::barriers::WHOLE, layout, crate::barriers::ACCESS_COPY_SOURCE);
            crate::barriers::record_textures7(&list.list7, &[to]);
            let snap = crate::capture::read_back(&host.device, &list.list, texture).expect("read back");
            crate::barriers::record_textures7(&list.list7, &[back]);
            snap
        };

        fill(&source.1.texture, BEFORE);
        fill(&shown.1.texture, STALE);
        capture_before_interface(&list, title(&source));
        fill(&source.1.texture, WITH);
        let replay = replay_pq_output(&list, title(&shown), shown.1.texture.as_raw() as usize).expect("a capture in the list");
        pq_output();
        replay.finish(&list, true, pq_output);
        let id = list.hudless();
        assert_ne!(id, 0, "the list carries the copy of the colour without the interface");
        let copy = lock(&HUD_PENDING).iter().find(|c| c.id == id).map(|c| c.texture.clone()).expect("pending copy");
        let snaps = [
            snapshot(&copy, crate::barriers::LAYOUT_COPY_DEST),
            snapshot(&shown.1.texture, common),
            snapshot(&source.1.texture, common),
        ];
        list.close();
        host.execute(&[&list]);
        unsafe { host.device.GetDeviceRemovedReason() }.expect("device removed");
        discarded(list.take_hudless());
        let words = snaps.map(|(buffer, footprint)| {
            let mut ptr = null_mut();
            let pitch = footprint.Footprint.RowPitch as usize;
            let rows = footprint.Footprint.Height as usize;
            let range = D3D12_RANGE { Begin: 0, End: footprint.Offset as usize + pitch * rows };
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
    fn ui_alpha_defaults_off_until_explicitly_opted_in() {
        assert!(!parse_ui_alpha_enabled(None));
        assert!(!parse_ui_alpha_enabled(Some("")));
        assert!(!parse_ui_alpha_enabled(Some("0")));
        assert!(!parse_ui_alpha_enabled(Some("false")));
        assert!(!parse_ui_alpha_enabled(Some("auto")));
        for truthy in ["1", " true ", "ON", "yes"] {
            assert!(parse_ui_alpha_enabled(Some(truthy)), "{truthy}");
        }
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
