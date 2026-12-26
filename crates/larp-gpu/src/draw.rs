//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use larp_shader::{ResourceType, RootType, UsedResource};

use crate::askwhy::{Ask, Who};
use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::list::v2_bind;
use crate::object::This;
use crate::pipeline::host::{HostPipeline, Plan, RectMode, TablePlan};
use crate::shadow::Shadow;
use crate::tablefill::Described;

mod lighting;
mod water;

const INLINE_ROOT_CONSTS: usize = 16;

/// Root 32-bit constants stored inline up to 16 DWORDs (64 B, zero heap
/// churn across `State::clear()`), spilling to `Vec<u32>` only above 16 DWORDs.
#[derive(Clone)]
enum RootConstants {
    Inline {
        words: [u32; INLINE_ROOT_CONSTS],
        len: u8,
    },
    Heap(Vec<u32>),
}

impl RootConstants {
    const fn new() -> Self {
        Self::Inline {
            words: [0; INLINE_ROOT_CONSTS],
            len: 0,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline { words, len } => &words[..usize::from(*len)],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u32] {
        match self {
            Self::Inline { words, len } => &mut words[..usize::from(*len)],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }

    fn resize_zeroed(&mut self, new_len: usize) {
        match self {
            Self::Inline { words, len } => {
                let old = usize::from(*len);
                if new_len <= INLINE_ROOT_CONSTS {
                    if new_len > old {
                        words[old..new_len].fill(0);
                    }
                    *len = new_len as u8;
                } else {
                    let mut v = Vec::with_capacity(new_len);
                    v.extend_from_slice(&words[..old]);
                    v.resize(new_len, 0);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.resize(new_len, 0),
        }
    }
}

impl Default for RootConstants {
    fn default() -> Self {
        Self::new()
    }
}

impl std::ops::Deref for RootConstants {
    type Target = [u32];

    #[inline]
    fn deref(&self) -> &[u32] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for RootConstants {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u32] {
        self.as_mut_slice()
    }
}

impl PartialEq for RootConstants {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for RootConstants {}

impl std::fmt::Debug for RootConstants {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}

impl<'a> IntoIterator for &'a RootConstants {
    type Item = &'a u32;
    type IntoIter = std::slice::Iter<'a, u32>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

/// A root argument as the title set it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(RootConstants),
    /// A root view's GPU address, and the size the engine's setter stored
    /// for it right before the bind (`crate::rootsize`; 0: none).
    View(u64, u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// What a depth view does with its texture ([`depth_state`]): writes it
/// or only tests it, as the legacy state of each
/// (`crate::host::HostList::uses`).
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;

thread_local! {
    /// While a stage's tables are walked (`State::bind`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// The grid of pixels last read after a draw on this thread
    /// (`State::cells_after`): the host list, the target and the grid's
    /// first slot. The next draw there takes it as its "before".
    #[cfg(feature = "diagnostics")]
    static CELLS_READ: std::cell::Cell<(usize, usize, u64)> = const { std::cell::Cell::new((0, 0, 0)) };
    /// While a draw or dispatch is prepared (`State::bind`): the title
    /// textures its views move to unordered access, and those it reads
    /// through a view in another format that is a view of the texture
    /// itself (`crate::formatviews`).
    static CAST_USE: std::cell::RefCell<CastUse> = const {
        std::cell::RefCell::new(CastUse {
            written: Vec::new(),
            #[cfg(feature = "diagnostics")]
            read: Vec::new(),
            #[cfg(feature = "diagnostics")]
            both: false,
        })
    };
}

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
pub(crate) const BAKE_PIXEL_SHADERS: [&str; 12] = [
    // PS_BakeDecorations_*
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
    // PS_DecorationBlend_* (one-time character decoration passes, #335)
    "fcee612943c008e0",
    "d126bcae5d5d8d26",
    // One-time env BRDF / area light / hair phase LUT integration (e4d137db, #335):
    // dropped once, these targets stay zeroed (black skin, crushed interiors).
    "a467d848ace5810d",
    "8992ac65c3b6b5eb",
    "f9b6e2728e0628b0",
    "1b86ffadd1d70850",
    "8919e24c5ce2816a",
    "2a0d503ba0532798",
];

// A buffer range a shader names through an unordered access view is given
// to shaders as written (snapshot before the submission, compare and write
// back after) only if that shader's code can store to buffers. The title
// binds buffers its shaders only read through such views, and every range
// declared costs a snapshot and a compare of its bytes: 3.97 GB a frame in
// 31 submissions, 0.49 s of snapshots and 0.28 s of comparing.

/// What the quad sample mask does to a draw ([`State::quad_class`]).
#[derive(Clone, Copy)]
enum Quad {
    /// Every pixel of the quad as the pipeline's own sample mask has it: drawn
    /// with the pipeline.
    Whole,
    /// Bit `(x & 1) | (y & 1) << 1` set: the pixel at window position (x, y)
    /// has a sample enabled; and whether a pixel has some of its samples but
    /// not all (drawn as if all were: the variant kills whole pixels).
    Pixels(u32, bool),
}

/// Diagnostics: the quad sample mask's counts ([`quad_report`]).
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
enum QuadN {
    /// Per frame: masks set, of them not all enabled, of those put back by a
    /// pipeline set before a draw used them, and of those a draw used (of
    /// several set before one draw, the last).
    Set,
    SetOther,
    ResetUnused,
    UsedSets,
    /// Per frame: draws with a mask other than their pipeline's, by the
    /// pixels of the quad it enables (none: drawn for what their first stage
    /// stores), then 1 to 4.
    Pixels0,
    Pixels1,
    Pixels2,
    Pixels3,
    Pixels4,
    /// Per frame: of those, drawn with the variant, drawn whole, and with a
    /// pixel of only some of its samples; draws not recorded (no pixel).
    Variant,
    Whole,
    Partial,
    Skipped,
    /// Since the start: pixel programs' variants translated, of programs the
    /// console depth-tests before they run, of those storing through views;
    /// variant pipelines made, of them given a pixel stage.
    Translated,
    TranslatedFirst,
    TranslatedFirstStores,
    Made,
    MadeStage,
}

#[cfg(feature = "diagnostics")]
static QUAD: [AtomicU64; 18] = [const { AtomicU64::new(0) }; 18];

#[cfg(feature = "diagnostics")]
fn quad_count(n: impl Into<usize>, by: u64) {
    QUAD[n.into()].fetch_add(by, Ordering::Relaxed);
}

#[cfg(feature = "diagnostics")]
impl From<QuadN> for usize {
    fn from(n: QuadN) -> usize {
        n as usize
    }
}

/// Diagnostics: a pixel program's quad mask variant was translated; whether the
/// console depth-tests the program before it runs, and whether it stores.
#[cfg(feature = "diagnostics")]
pub(crate) fn quad_variant_translated(first: bool, stores: bool) {
    quad_count(QuadN::Translated, 1);
    if first {
        quad_count(QuadN::TranslatedFirst, 1);
        if stores {
            quad_count(QuadN::TranslatedFirstStores, 1);
        }
    }
}

/// Diagnostics: a quad mask variant pipeline was made; whether it was given a
/// pixel stage.
#[cfg(feature = "diagnostics")]
pub(crate) fn quad_variant_made(stage: bool) {
    quad_count(QuadN::Made, 1);
    if stage {
        quad_count(QuadN::MadeStage, 1);
    }
}

/// Diagnostics: each distinct quad sample mask value, the first time it is set
/// (at most 1,024 of them).
#[cfg(feature = "diagnostics")]
fn quad_value_seen(mask: u64) {
    static SEEN: std::sync::Mutex<Option<crate::host::FastSet<u64>>> = std::sync::Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_with(Default::default);
    if seen.len() < 1024 && seen.insert(mask) {
        let fields = [0, 1, 2, 3].map(|i| format!("{:#06x}", (mask >> (16 * i)) & 0xffff));
        tracing::debug!(
            frame = crate::frame::current(),
            "quad sample mask: first set: {mask:#018x} (by pixel of the quad, x even y even, x odd y even, x even y \
             odd, x odd y odd: {})",
            fields.join(" ")
        );
    }
}

/// The quad sample mask lines (diagnostics), per frame and since the start.
#[cfg(feature = "diagnostics")]
fn quad_report(frames: f64) {
    use QuadN::*;
    let take = |n: QuadN| QUAD[n as usize].swap(0, Ordering::Relaxed) as f64 / frames;
    let [set, other, reset, used] = [Set, SetOther, ResetUnused, UsedSets].map(take);
    let [p0, p1, p2, p3, p4] = [Pixels0, Pixels1, Pixels2, Pixels3, Pixels4].map(take);
    let [variant, whole, partial, skipped] = [Variant, Whole, Partial, Skipped].map(take);
    let total = |n: QuadN| QUAD[n as usize].load(Ordering::Relaxed);
    tracing::debug!(
        "  quad sample mask, per frame: {set:.1} set ({other:.1} not all enabled, {used:.1} of those used by a draw, \
         {reset:.1} put back by a pipeline set before any draw used them); draws with a mask other than their \
         pipeline's: {:.1} by the pixels of the quad enabled: 1 {p1:.1}, 2 {p2:.1}, 3 {p3:.1}, 4 (fewer samples) \
         {p4:.1}, none {p0:.1} (drawn for their stores); {variant:.1} drawn with the variant, {whole:.1} drawn whole \
         (its variant not made yet, or none), {partial:.1} with a pixel of only some of its samples enabled (drawn as \
         all of them); {skipped:.1} draws not recorded (no pixel enabled); since the start: {} pixel programs' \
         variants translated ({} of programs the console depth-tests before they run, {} of those storing through \
         views, which the variant runs for pixels the depth test rejects), {} variant pipelines made ({} given a pixel \
         stage)",
        p0 + p1 + p2 + p3 + p4,
        total(Translated),
        total(TranslatedFirst),
        total(TranslatedFirstStores),
        total(Made),
        total(MadeStage),
    );
}

/// The indirect lines (diagnostics): root views inside list blocks, per
/// frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_report(frames: f64) {
    split_report(frames);
    quad_report(frames);
    let views = UPLOAD_VIEWS[0].swap(0, Ordering::Relaxed);
    let bytes = UPLOAD_VIEWS[1].swap(0, Ordering::Relaxed);
    if views > 0 {
        tracing::debug!(
            "  root views inside a block their list handed out (the list's allocation method): {:.1} a frame, {:.3} MB \
             a frame of blocks shown from the list's upload memory, no copy of title memory",
            views as f64 / frames,
            bytes as f64 / 1e6 / frames,
        );
    }
}

/// Diagnostics: an unordered access view a command binds, as
/// [`State::note_views`] tells them apart: title memory `[start, end)`, or a
/// texture by the title's resource (a placed one by its memory's address).
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum ViewKey {
    Range(u64, u64),
    Texture(usize),
}

#[cfg(feature = "diagnostics")]
impl ViewKey {
    /// Whether the two name memory in common.
    fn meets(&self, other: &ViewKey) -> bool {
        match (self, other) {
            (ViewKey::Range(a, b), ViewKey::Range(c, d)) => a < d && c < b,
            (ViewKey::Texture(a), ViewKey::Texture(b)) => a == b,
            _ => false,
        }
    }
}

/// Diagnostics: a view bound in a host list: the title's barrier calls
/// ordering execute-indirect recorded into the list before its last bind,
/// and the barrier calls of any kind before its last bind by a command
/// that may store, if one did (`crate::barriers::epochs`).
#[cfg(feature = "diagnostics")]
struct Bound {
    key: ViewKey,
    ordering: u64,
    stored: Option<u64>,
}

/// Diagnostics: the unordered access views bound in one host list (its
/// number, [`HostList::id`]), whether an indirect execution of the title's
/// record was recorded into it, and the keys of the command in hand.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct Views {
    list: u64,
    bound: Vec<Bound>,
    indirect: bool,
    keys: Vec<ViewKey>,
}

#[cfg(feature = "diagnostics")]
impl crate::host::Reuse for Views {
    fn reuse(&mut self) {
        self.list = 0;
        self.bound.reuse();
        self.indirect = false;
        self.keys.reuse();
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires D3D12; two real shader-visible heaps, no title"]
fn every_rebound_stride_table_lives_until_the_list_is_released() {
    let list = crate::host::host().unwrap().new_list().unwrap();
    let heaps = [crate::descriptor::test_view_heap(), crate::descriptor::test_view_heap()];
    let mut state = Box::<State>::default();
    for heap in &heaps {
        state.set_heaps(&[std::ptr::from_ref(heap.as_ref()).cast()]);
        let host = heap.host().unwrap();
        assert_eq!(state.heap_buffers(&list), host.strides_gpu());
    }
    for heap in &heaps {
        assert!(list.keeps(heap.host().unwrap().strides_buffer().unwrap()));
    }
    list.close();
    list.release();
    for heap in &heaps {
        assert!(!list.keeps(heap.host().unwrap().strides_buffer().unwrap()));
    }
    let pick_guards: Vec<std::sync::Weak<()>> = heaps
        .iter()
        .map(|heap| {
            let token = std::sync::Arc::new(());
            let weak = std::sync::Arc::downgrade(&token);
            let mut guard = heap.host().unwrap().picks().lock().unwrap_or_else(|e| e.into_inner());
            guard.get_or_insert_with(Default::default).test_guard = Some(token);
            weak
        })
        .collect();
    drop(heaps);
    for weak in &pick_guards {
        assert!(
            weak.upgrade().is_none(),
            "a destroyed heap's picks must go"
        );
    }
}

/// `LARP_DRAW_BYTE_VIEWS_CACHE`: per-list `byte_views` SRV cache + `own_table_cache`
/// Default ON while A/B testing; set `=0` to disable.
#[inline(always)]
fn draw_byte_views_cache_on() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_draw_byte_views_cache_on(&STATE),
    }
}

#[cold]
#[inline(never)]
fn init_draw_byte_views_cache_on(state: &std::sync::atomic::AtomicU8) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_DRAW_BYTE_VIEWS_CACHE").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off" | "no")
        )
    });
    state.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct KeepCache {
    list_id: u64,
    ptrs: [usize; 8],
}

impl KeepCache {
    #[inline]
    fn contains(&self, list_id: u64, ptr: usize) -> bool {
        if list_id == 0 || ptr == 0 || self.list_id != list_id {
            return false;
        }
        self.ptrs.contains(&ptr)
    }

    #[inline]
    fn record(&mut self, list_id: u64, ptr: usize) {
        if list_id == 0 || ptr == 0 {
            return;
        }
        if self.list_id != list_id {
            self.list_id = list_id;
            self.ptrs = [0; 8];
            self.ptrs[0] = ptr;
            return;
        }
        if self.ptrs.contains(&ptr) {
            return;
        }
        if let Some(slot) = self.ptrs.iter_mut().find(|p| **p == 0) {
            *slot = ptr;
        } else {
            self.ptrs.rotate_right(1);
            self.ptrs[0] = ptr;
        }
    }
}

#[inline(always)]
pub(crate) fn promo_fast_use_at_enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_promo_fast_use_at_enabled(&STATE),
    }
}

#[cold]
#[inline(never)]
fn init_promo_fast_use_at_enabled(state: &std::sync::atomic::AtomicU8) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        let on = std::env::var("LARP_PROMO_FAST_USE_AT")
            .ok()
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"))
            .unwrap_or(true);
        tracing::info!("LARP_PROMO_FAST_USE_AT: {}", if on { "on" } else { "off" });
        on
    });
    state.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[inline(always)]
pub(crate) fn cs_canon_skip_zero_fill_enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_cs_canon_skip_zero_fill_enabled(&STATE),
    }
}

#[cold]
#[inline(never)]
fn init_cs_canon_skip_zero_fill_enabled(state: &std::sync::atomic::AtomicU8) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        std::env::var("LARP_CS_CANON_SKIP_ZERO_FILL")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
    });
    state.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PromoFastUseAt(bool);

impl Default for PromoFastUseAt {
    fn default() -> Self {
        Self(promo_fast_use_at_enabled())
    }
}

/// Cached zero-GS `TOPO(19)` indirect expansion entry (reused across draws in the
/// same `(list_id, indirect_epoch)` sharing one indirect argument buffer).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct RectIndirectKey {
    mesh: bool,
    kind: u32,
    stride: u32,
    max: u32,
    arguments: u64,
    count: Option<u64>,
}

struct RectIndirectEntry<R = ID3D12Resource> {
    key: RectIndirectKey,
    buffer: R,
    offset: u64,
    dst_stride: u32,
}

struct RectIndirectCache<R = ID3D12Resource> {
    list_id: u64,
    epoch: u64,
    entries: Vec<RectIndirectEntry<R>>,
}

impl<R> Default for RectIndirectCache<R> {
    fn default() -> Self {
        Self {
            list_id: 0,
            epoch: 0,
            entries: Vec::new(),
        }
    }
}

impl<R: Clone> RectIndirectCache<R> {
    fn clear(&mut self) {
        self.entries.clear();
        self.list_id = 0;
        self.epoch = 0;
    }

    fn sync(&mut self, list_id: u64, epoch: u64) {
        if self.list_id != list_id || self.epoch != epoch {
            self.entries.clear();
            self.list_id = list_id;
            self.epoch = epoch;
        }
    }

    fn lookup(&mut self, list_id: u64, epoch: u64, key: RectIndirectKey) -> Option<(R, u64, u32)> {
        self.sync(list_id, epoch);
        self.entries
            .iter()
            .find(|e| e.key == key)
            .map(|e| (e.buffer.clone(), e.offset, e.dst_stride))
    }

    fn insert(
        &mut self,
        list_id: u64,
        epoch: u64,
        key: RectIndirectKey,
        buffer: R,
        offset: u64,
        dst_stride: u32,
    ) {
        self.sync(list_id, epoch);
        if self.entries.len() >= 64 {
            self.entries.remove(0);
        }
        self.entries.push(RectIndirectEntry {
            key,
            buffer,
            offset,
            dst_stride,
        });
    }
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    hud_radar_group: u8,
    half_target: bool,
    null_flat_word: u32,
    null_flat_gpu: u64,
    promo_deltas: u32,
    promo_deltas_wide: [u32; 4],
    promo_kept: KeepCache,
    promo_fast_use_at: PromoFastUseAt,
    pipeline: usize,
    sun_seed: u32,
    pane: Option<std::sync::Arc<crate::rrhit::PaneNoise>>,
    // Only armed RR dispatches need the binding. Reuse its allocation until reset.
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    vertex_end: u8,
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    fixed_state_owed: bool,
    /// Identity from DSV setup, never dereferenced. A private bind lasts until the next OM change.
    depth_native: usize,
    private_depth_bound: bool,
    /// The bound targets as one number, for the zones of the card's time
    /// (`crate::cardzones::mark`): another set, another zone.
    targets_key: u64,
    /// What the bound depth view needs of its texture ([`depth_state`]):
    /// `DEPTH_WRITE` or `DEPTH_READ`.
    depth_state: u32,
    /// The host list's last uses of its textures (`HostList::uses_key`)
    /// and the depth view's use when the targets were last noted as used:
    /// while both are the same they are not noted again
    /// ([`State::targets_used`]). Dropped whenever the targets are set.
    targets_noted: Option<((u64, u64), u32, bool)>,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    /// The views those handles named when the title set the targets: what
    /// the host list is given when the targets are set on it again
    /// ([`State::set_again`]), whatever the title wrote into the
    /// descriptors since.
    target_views: Vec<crate::descriptor::RtvRecord>,
    depth_view: Option<crate::descriptor::RtvRecord>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The quad sample mask the title set since it last set a pipeline
    /// ([`State::set_quad_mask`]); none: the pipeline's own sample mask on all
    /// four pixels of the quad. A host list that continues this one after a
    /// cut needs nothing of it: every draw picks its pipeline and sets the
    /// mask's dword ([`State::quad_pipeline`]).
    quad_mask: Option<u64>,
    /// What the mask does to a draw with the host pipeline at this address
    /// ([`State::quad_class`]), until the title sets a mask or a pipeline.
    quad_classed: Option<(usize, Quad)>,
    /// The pixels of the quad the draw being bound enables, for its pixel
    /// stage's dword (`larp_shader::emit::USER_QUAD_MASK`).
    quad_bits: u32,
    /// Diagnostics: a quad sample mask not all enabled was set and no draw has
    /// used it yet.
    #[cfg(feature = "diagnostics")]
    quad_unused: bool,
    /// Diagnostics: the unordered access views bound in the host list
    /// ([`State::note_views`]).
    #[cfg(feature = "diagnostics")]
    views: Option<Box<Views>>,
    /// What the host list has: pipeline, depth bias, root signature, heaps.
    host_pipeline: usize,
    host_depth_bias: Option<[f32; 3]>,
    /// Graphics, compute.
    host_roots: [usize; 2],
    /// The root arguments the host list has under those root signatures.
    sent: Sent,
    host_heaps: [usize; 2],
    host_view_heap_id: u64,
    /// The host list ([`HostList::id`]) and the view heap's table (its GPU
    /// address) that [`State::heap_buffers`] and [`State::view_shifts`] last
    /// asked the list about: a bind of the same takes no lock of the list's.
    /// Monotonic `HostHeap::paging_id()` of the currently bound view heap (guards against
    /// title heap pointer ABA when a heap is destroyed and recreated at the same address).
    view_heap_id: u64,
    /// Cached `(list_id, heaps, gpu)` for `heap_buffers` ([0]) and `view_shifts` ([1]).
    heap_tables: [(u64, [usize; 2], u64); 2],
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list has run, is reset or released.
    dynamic: Vec<((usize, u64), u32, u32)>,
    /// The host resources of the views made at single slots of the list's
    /// own that its tables' lists name (views not staged, unsigned twins):
    /// held until the list has run.
    held: Vec<HeldResource>,
    /// The state's place in the order of lists
    /// (`crate::descriptor::stage::Live`): live from its first bind of
    /// tables through lists until the list has run or is reset, so the
    /// staged slots its lists name stay what they show meanwhile, with
    /// nothing held for them.
    live: crate::descriptor::stage::Live,
    /// The staged slots the host list's tables named and made readable
    /// ([`Seen`]).
    seen: Seen,
    stand_records: Vec<[u64; 4]>,
    const_raw_srv: Option<Box<ConstRawSrvCache>>,
    /// Root UAVs bound as one-view tables in this list: `(title heap, title
    /// address; 0 for none, HostHeap::paging_id())` → dynamic slot, and the
    /// host copy the slot shows: later draws of the list bring that one up to
    /// date, whatever copy the address would find by then (`shadow.rs` `tails`).
    root_uav_slots: crate::host::FastMap<(usize, u64, u64), RootSlot>,
    /// Graphics, compute: by root parameter, the view table the title bound
    /// there last, what describes it, and the list of a transient one
    /// ([`SlotTable`]).
    table_slots: [Vec<SlotTable>; 2],
    /// The lists of the title's persistent tables, direct-indexed by the
    /// table's index in its 124-entry array (`crate::tablefill`): a persistent
    /// table is bound again at whatever slot with no fill, and its list stands
    /// while nothing wrote into it.
    persistent: PersistentTables,
    /// Recycled [`Built`] allocations for [`State::persistent`], capped so
    /// idle lists do not retain per-table scratch buffers indefinitely.
    #[allow(clippy::vec_box)]
    built_pool: Vec<Box<Built>>,
    /// What stands in a list's place while [`State::stand`] has it: a list
    /// is taken out and put back by its pointer, at every bind of a table.
    lent: Option<Box<Built>>,
    /// Single dynamic slots the list took and has not used yet, and the
    /// title heap they are of.
    singles: ((usize, u64), Vec<u32>),
    /// The raw view of each scratch chunk that holds lists, keyed by
    /// `(title_heap_addr, HostHeap::paging_id(), chunk_buffer)` so destroying
    /// and recreating a view heap at the same address never hits a stale slot;
    /// under chunk 0, the slot that reads zeros for null constant views
    /// ([`State::null_constants`]).
    list_views: ListViews,
    /// Per-list cache of the NVAPI extension UAV slot, keyed by
    /// `(title_heap_addr, HostHeap::paging_id())` so destroying and recreating
    /// a view heap at the same title address never reuses the old heap's slot.
    nvapi_views: Option<Box<crate::host::FastMap<(usize, u64), u32>>>,
    /// Per-list 2-way set-associative cache + CPU raw-SRV staging heap for
    /// contiguous `space4` promoted static SRV/UAV descriptor tables.
    static_view_tables: Option<Box<StaticViewTableCache>>,
    /// Per-list cache of single-slot SRV/UAV/CBV views created by [`State::view_entry`]
    /// for fed-heap `bytes` entries, using an 8-byte `u64` fast key for table records.
    byte_views: ByteViewsCache,
    /// Per-list cache of single-table stage `Source::Own` scratch placements for
    /// standing tables whose stage strips shifts or must materialize byte views,
    /// keyed by `(built_chunk, built_offset, table_plan_ptr)` -> `(chunk, offset, len)`.
    own_cache_list: u64,
    own_table_cache: crate::host::FastMap<(usize, u64, usize), (usize, u64, usize)>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    transient_tables: Option<Box<TransientTables>>,
    transient_tables_v2: Option<Box<TransientTablesV2>>,
    /// The blocks the list handed out to the title (`list.rs`,
    /// `allocate_upload`) since its reset.
    upload_blocks: Vec<UploadBlock>,
    /// The host lists the recording was continued on (cuts at waits).
    part: u64,
    /// Recorder-local sub-window carved out of the active `HostList`'s scratch chunk.
    scratch_lease: ScratchLease,
    /// Vectors a bind fills and empties again ([`Scratch`]).
    scratch: Scratch,
    /// Host copies the list's draws found by address ([`Memo`]).
    memo: Memo,
    /// What the host list's vertex buffers and its index buffer were recorded
    /// from ([`InputKey`]); none: the next draw that reads them records them.
    input_vertex: Option<InputKey>,
    input_index: Option<InputKey>,
    /// The host copies those recordings named (whether the index buffer's,
    /// the copy, the address and bytes asked): a draw that records nothing
    /// again still notes its use of each ([`crate::shadow::Shadow::used_by`]).
    input_copies: Vec<(bool, std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
    /// Host-side vertex/index buffer views last emitted onto the active host
    /// command list, used to avoid redundant `IASetVertexBuffers` /
    /// `IASetIndexBuffer` calls when `input_vertex`/`input_index` invalidate
    /// while the resolved host GPU views are unchanged.
    host_input: HostInputViews,
    /// Draws and dispatches recorded on this list since the last flush into
    /// [`DRAWN`] / [`DISPATCHED`], avoiding a global atomic RMW per draw.
    local_drawn: u64,
    local_dispatched: u64,
    /// Monotonic generation bumped when `set_constants` actually changes values
    /// (graphics [0], compute [1]).
    consts_gen: [u64; 2],
    /// Fast-bind cache for consecutive draws/dispatches where pipeline, heaps,
    /// descriptor tables, and root views have not changed (graphics [0], compute [1]).
    bind_cache: [BindCache; 2],
    /// Highest heap-pass stamp this list part must settle before closing.
    pub(crate) heap_pass_owed: u64,
    /// Title view heap handle captured when `heap_pass_owed` was recorded.
    heap_pass_heap: usize,
    // Only the non-batched fallback allocates this and reads the list epoch.
    // Until its first insert there is no prior expansion to invalidate.
    rect_indirect_cache: Option<Box<RectIndirectCache>>,
    pc: Option<Box<pc_pass::PcRecorder>>,
    native: Option<Box<pc_pass::NativeState>>,
    frozen: Option<Box<pc_pass::FrozenTables>>,
}

#[cfg(not(feature = "diagnostics"))]
const _: () = assert!(std::mem::size_of::<State>() <= 3584);

// Diagnostics records quad use and bound views. Keep its layout budget separate.
#[cfg(feature = "diagnostics")]
const _: () = assert!(std::mem::size_of::<State>() <= 3592);

/// Lazily boxed 4-entry fast cache for `(heap_key, paging_id, chunk) -> view`
/// backed by a `FastMap` when a list spans >4 chunks/heaps (8B inline on `State`).
#[derive(Default)]
struct ListViews(Option<Box<ListViewsInner>>);

#[derive(Default)]
struct ListViewsInner {
    fast_keys: [(usize, u64, usize); 4],
    fast_vals: [u32; 4],
    overflow: Option<Box<crate::host::FastMap<(usize, u64, usize), u32>>>,
    fast_len: u8,
    fast_next: u8,
}

impl ListViews {
    #[inline]
    fn contains_key(&self, key: &(usize, u64, usize)) -> bool {
        self.get(key).is_some()
    }

    #[inline]
    fn get(&self, key: &(usize, u64, usize)) -> Option<&u32> {
        let inner = self.0.as_deref()?;
        let len = usize::from(inner.fast_len);
        for i in 0..len {
            if inner.fast_keys[i] == *key {
                return Some(&inner.fast_vals[i]);
            }
        }
        inner.overflow.as_deref().and_then(|m| m.get(key))
    }

    #[inline]
    fn insert(&mut self, key: (usize, u64, usize), view: u32) {
        let inner = self.0.get_or_insert_with(Default::default);
        let len = usize::from(inner.fast_len);
        for i in 0..len {
            if inner.fast_keys[i] == key {
                inner.fast_vals[i] = view;
                if let Some(map) = inner.overflow.as_deref_mut() {
                    map.insert(key, view);
                }
                return;
            }
        }
        if len < 4 {
            inner.fast_keys[len] = key;
            inner.fast_vals[len] = view;
            inner.fast_len += 1;
            if let Some(map) = inner.overflow.as_deref_mut() {
                map.insert(key, view);
            }
            return;
        }
        let map = inner.overflow.get_or_insert_with(|| {
            let mut m = crate::host::FastMap::default();
            for i in 0..4 {
                m.insert(inner.fast_keys[i], inner.fast_vals[i]);
            }
            Box::new(m)
        });
        map.insert(key, view);
        let slot = usize::from(inner.fast_next);
        inner.fast_next = ((slot + 1) & 3) as u8;
        inner.fast_keys[slot] = key;
        inner.fast_vals[slot] = view;
    }

    fn retain(&mut self, mut keep: impl FnMut(&(usize, u64, usize), &mut u32) -> bool) {
        let Some(inner) = self.0.as_deref_mut() else { return };
        let mut out = 0usize;
        let len = usize::from(inner.fast_len);
        for i in 0..len {
            let k = inner.fast_keys[i];
            let mut v = inner.fast_vals[i];
            if keep(&k, &mut v) {
                inner.fast_keys[out] = k;
                inner.fast_vals[out] = v;
                out += 1;
            }
        }
        inner.fast_len = out as u8;
        inner.fast_next = 0;
        if let Some(map) = inner.overflow.as_deref_mut() {
            map.retain(keep);
        }
    }

    #[inline]
    fn clear(&mut self) {
        if let Some(inner) = self.0.as_deref_mut() {
            inner.fast_len = 0;
            inner.fast_next = 0;
            if let Some(map) = inner.overflow.as_deref_mut() {
                map.clear();
            }
        }
    }

    fn reuse(&mut self) {
        if let Some(inner) = self.0.as_deref_mut() {
            inner.fast_len = 0;
            inner.fast_next = 0;
            if let Some(map) = inner.overflow.as_deref_mut() {
                crate::host::Reuse::reuse(map);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct HostInputViews {
    vertex: [D3D12_VERTEX_BUFFER_VIEW; 32],
    vertex_count: u8,
    index_bound: bool,
    index: D3D12_INDEX_BUFFER_VIEW,
}

impl Default for HostInputViews {
    fn default() -> Self {
        Self {
            vertex: [D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: 0,
                SizeInBytes: 0,
                StrideInBytes: 0,
            }; 32],
            vertex_count: 0,
            index_bound: false,
            index: D3D12_INDEX_BUFFER_VIEW::default(),
        }
    }
}

impl HostInputViews {
    fn clear(&mut self) {
        self.vertex_count = 0;
        self.index_bound = false;
    }

    #[inline]
    fn index(&self) -> Option<D3D12_INDEX_BUFFER_VIEW> {
        self.index_bound.then_some(self.index)
    }

    #[inline]
    fn bind_index(&mut self, view: D3D12_INDEX_BUFFER_VIEW) {
        self.index = view;
        self.index_bound = true;
    }
}

#[inline]
fn vertex_views_match(
    bound: &[D3D12_VERTEX_BUFFER_VIEW],
    bound_count: u8,
    next: &[D3D12_VERTEX_BUFFER_VIEW],
) -> bool {
    if next.len() > usize::from(bound_count) || next.len() > bound.len() {
        return false;
    }
    bound[..next.len()].iter().zip(next).all(|(a, b)| {
        a.BufferLocation == b.BufferLocation
            && a.SizeInBytes == b.SizeInBytes
            && a.StrideInBytes == b.StrideInBytes
    })
}

#[inline]
fn index_view_match(bound: Option<D3D12_INDEX_BUFFER_VIEW>, next: D3D12_INDEX_BUFFER_VIEW) -> bool {
    bound.is_some_and(|a| {
        a.BufferLocation == next.BufferLocation
            && a.SizeInBytes == next.SizeInBytes
            && a.Format == next.Format
    })
}

/// Minimal contiguous subslice `[first..end)` of `new` that differs from `old`,
/// or `0..new.len()` if lengths differ or `old` is `None`.
#[inline]
fn constant_span(old: Option<&[u32]>, new: &[u32]) -> std::ops::Range<usize> {
    let Some(old) = old.filter(|o| o.len() == new.len()) else {
        return 0..new.len();
    };
    let Some(first) = old.iter().zip(new).position(|(a, b)| a != b) else {
        return 0..0;
    };
    let tail = old[first + 1..]
        .iter()
        .rev()
        .zip(new[first + 1..].iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    first..new.len() - tail
}

#[derive(Default)]
#[cfg_attr(feature = "diagnostics", allow(dead_code, reason = "diagnostic recording bypasses the fast path"))]
struct BindCache {
    valid: bool,
    pso: usize,
    root: usize,
    heaps: [usize; 2],
    quad_bits: u32,
    list_id: u64,
    refresh_key: (u64, u64),
    texture_writes: u64,
    live_serial: u64,
    moved: u64,
    opened: u64,
    seq: u64,
    table_writes: u64,
    frame: u64,
    consts_gen: u64,
    stage_values: [Vec<u32>; 2],
}

#[cfg(not(feature = "diagnostics"))]
fn fast_bind_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_FAST_BIND").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off" | "no")
        )
    })
}

/// What a recording of the vertex buffers or the index buffer on a host list
/// rests on, beside the title's own set calls (which empty the note): the
/// list and its refreshes ([`HostList::refresh_key`]: another host list has
/// nothing set, and after the list's refreshes were emptied each copy is
/// asked again), the count of changes and the frame the host copies were
/// found at (as [`Memo`] keeps its answers), and the pipeline's vertex slots
/// (0 for the index buffer).
type InputKey = ((u64, u64), u64, u64, u32);

/// The host resource (and optional `directslab` slice lease) of a view made
/// at a single slot of a list's own ([`State::held`]).
struct HeldResource(
    #[allow(dead_code)] ID3D12Resource,
    #[allow(dead_code)] Option<std::sync::Arc<crate::directslab::DirectLease>>,
);
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for HeldResource {}

/// The repeat check found a skipped push of `what` (at `at`, under the
/// note `note`) missing: counted, the first 16 said.
#[cfg(feature = "diagnostics")]
fn repeat_differs(what: &str, at: u64, note: u64) {
    use crate::descriptor::host::drawstat;
    drawstat::add(drawstat::REPEAT_DIFFERENT, 1);
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            note,
            "bind path check: {what} was skipped as a repeat but its list does not have it (the first 16 are said)"
        );
    }
}

/// Who asks the bind path for a host copy by address, for the counts
/// (`drawstat::FINDS` + this, but for the last).
#[derive(Clone, Copy)]
enum Asker {
    Vertex,
    Index,
    RootCbv,
    ViewBias,
    Constants,
    Indirect,
    /// A buffer view of a table, resolved by `buffer_copy` (one or two
    /// finds).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    TableView,
    /// Counted apart (`drawstat::FIND_ROOT_SRV`).
    RootSrv,
}

impl Asker {
    #[cfg(feature = "diagnostics")]
    fn words(self) -> &'static str {
        match self {
            Asker::Vertex => "a vertex buffer",
            Asker::Index => "an index buffer",
            Asker::RootCbv => "a root constant view",
            Asker::RootSrv => "a root shader resource view",
            Asker::ViewBias => "a root view's bias",
            Asker::Constants => "a table's constant view",
            Asker::Indirect => "indirect arguments or count",
            Asker::TableView => "a table's buffer view",
        }
    }
}

/// Slots of a [`Memo`].
const MEMO_SLOTS: usize = 64;

/// A kept answer already owns its Arc on this thread. Borrow the permanent
/// Arc only when it is the exact allocation selected by shadow::found. An
/// address in the fed heap alone says nothing about an inner buffer's owner.
/// LARP_DRAW_BORROW_FED=0 keeps an owned Arc in every slot.
enum MemoCopy {
    Fed(&'static Arc<Shadow>),
    Shared(Arc<Shadow>),
}

/// A memo answer that outlives its slot, even if a later lookup replaces it.
enum Held {
    Fed(&'static Arc<Shadow>),
    Shared(Arc<Shadow>),
}

impl std::ops::Deref for Held {
    type Target = Arc<Shadow>;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Fed(copy) => copy,
            Self::Shared(copy) => copy,
        }
    }
}

impl MemoCopy {
    #[track_caller]
    fn resolve(address: u64, len: u64) -> Option<Self> {
        static BORROW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let found = crate::shadow::found(address, len)?;
        if let crate::shadow::Found::Kept(copy) = &found
            && crate::perf_flags::env_bool(&BORROW, "LARP_DRAW_BORROW_FED", "borrow validated fed copies in draw lists")
            && let Some(fed) = crate::heapfeed::copy_holding(address, len.max(1))
            && std::sync::Arc::ptr_eq(copy, fed)
        {
            return Some(Self::Fed(fed));
        }
        Some(Self::Shared(found.shared()))
    }

    fn as_arc(&self) -> &Arc<Shadow> {
        match self {
            Self::Fed(copy) => copy,
            Self::Shared(copy) => copy,
        }
    }
}

/// The host copies `crate::shadow::find` gave a list's draws, by (address,
/// length), one per slot by a hash of the two (a later answer takes the
/// slot). Both borrowed and shared answers stand while no change was told
/// (`crate::descriptor::stage::buffer_seq`: every change of what `find` answers
/// for an address is told, `crate::shadow`), in the frame it was given in.
/// Emptied when the count moves or the frame changes (at the next ask), and
/// when the list's tables are done or its state cleared: it holds copies no
/// longer than the list's own refreshes do, and never keeps a window of
/// memory outside buffers from being let go once its list has run
/// (`crate::shadow::let_go_idle` lets one go only when nothing else holds
/// it).
#[derive(Default)]
struct Memo {
    slots: Vec<Option<(u64, u64, MemoCopy)>>,
    /// Slots that hold an answer.
    occupied: u64,
    /// The count of changes and the frame the answers were given at.
    seq: u64,
    frame: u64,
}

struct IndirectLoan {
    slot: usize,
    seq: u64,
    frame: u64,
    entry: (u64, u64, MemoCopy),
}

impl Memo {
    #[inline]
    fn slot(address: u64, len: u64) -> usize {
        let h = (address ^ address >> 17 ^ len.rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (h >> 58) as usize % MEMO_SLOTS
    }

    #[inline]
    fn lend_indirect<'a>(&mut self, address: u64, len: u64, loan: &'a mut Option<IndirectLoan>) -> Option<&'a Arc<Shadow>> {
        if let MemoCopy::Fed(copy) = self.find_copy(address, len, Asker::Indirect)? {
            return Some(*copy);
        }
        let slot = Self::slot(address, len);
        let entry = self.slots[slot].take()?;
        self.occupied &= !(1u64 << slot);
        let held = loan.insert(IndirectLoan { slot, seq: self.seq, frame: self.frame, entry });
        Some(held.entry.2.as_arc())
    }

    #[inline]
    fn restore_indirect(&mut self, loan: Option<IndirectLoan>) {
        if let Some(held) = loan
            && (self.seq, self.frame) == (held.seq, held.frame)
            && self.slots[held.slot].is_none()
        {
            self.slots[held.slot] = Some(held.entry);
            self.occupied |= 1u64 << held.slot;
        }
    }

    fn clear(&mut self) {
        while self.occupied != 0 {
            let i = self.occupied.trailing_zeros() as usize;
            self.occupied &= self.occupied - 1;
            self.slots[i] = None;
        }
    }

    /// The copy `crate::shadow::find(address, len)` gives now: borrowed from
    /// this list's memo without cloning the `Arc`. A miss always uses
    /// `crate::shadow::found`, the same resolver as `crate::shadow::find`.
    #[track_caller]
    #[inline]
    fn find(&mut self, address: u64, len: u64, asker: Asker) -> Option<&Arc<Shadow>> {
        self.find_copy(address, len, asker).map(MemoCopy::as_arc)
    }

    #[track_caller]
    #[inline]
    fn find_held(&mut self, address: u64, len: u64, asker: Asker) -> Option<Held> {
        Some(match self.find_copy(address, len, asker)? {
            MemoCopy::Fed(copy) => Held::Fed(copy),
            MemoCopy::Shared(copy) => Held::Shared(Arc::clone(copy)),
        })
    }

    #[track_caller]
    #[inline]
    fn find_copy(&mut self, address: u64, len: u64, asker: Asker) -> Option<&MemoCopy> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        // Before the find: a change it does not see moves the count after.
        let seq = crate::descriptor::stage::buffer_seq();
        let frame = crate::frame::current();
        if seq != self.seq || frame != self.frame {
            self.clear();
            self.seq = seq;
            self.frame = frame;
        }
        let i = Self::slot(address, len);
        if matches!(self.slots.get(i), Some(Some((a, l, _))) if *a == address && *l == len) {
            let Some((_, _, copy)) = &self.slots[i] else { unreachable!() };
            let shadow = copy.as_arc();
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::RESOLVED_MEMO, 1);
                let fresh = crate::shadow::find(address, len);
                resolved_check::compare(
                    asker.words(),
                    "the draw state's memo",
                    address,
                    len,
                    self.seq,
                    None,
                    Some((shadow, address, len)),
                    fresh.as_ref().map(|f| (f, address, len)),
                );
            }
            shadow.used_again();
            return Some(copy);
        }
        self.refill(i, address, len, asker)
    }

    #[track_caller]
    #[inline(never)]
    fn refill(&mut self, i: usize, address: u64, len: u64, asker: Asker) -> Option<&MemoCopy> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        #[cfg(not(feature = "diagnostics"))]
        let _ = asker;
        if self.slots.is_empty() {
            self.slots.resize_with(MEMO_SLOTS, || None);
        }
        #[cfg(feature = "diagnostics")]
        drawstat::add(
            match asker {
                Asker::RootSrv => drawstat::FIND_ROOT_SRV,
                asker => drawstat::FINDS + asker as usize,
            },
            1,
        );
        let found = MemoCopy::resolve(address, len)?;
        self.occupied |= 1u64 << i;
        self.slots[i] = Some((address, len, found));
        self.slots[i].as_ref().map(|(_, _, copy)| copy)
    }
}

#[cfg(test)]
mod fed_memo_tests {
    use super::{Asker, Held, Memo};
    use crate::shadow;
    use std::sync::Arc;

    const CHILD: &str = "LARP_TEST_DRAW_FED_CHILD";
    const FLAG: &str = "LARP_DRAW_BORROW_FED";

    fn check(borrow: bool) {
        let Some((base, fed)) = shadow::copy_memo_precedence_tests::fed_heap() else { return };
        let inner = base + 0x100;
        let at = inner + 0x10;
        let permanent = crate::heapfeed::copy_holding(at, 1).unwrap();
        assert!(Arc::ptr_eq(permanent, &fed));

        // First materialize the table entry, then prime the thread's kept span.
        for _ in 0..2 {
            assert!(Arc::ptr_eq(&shadow::find(at, 0).unwrap(), &fed));
        }
        assert!(matches!(shadow::found(at, 0), Some(shadow::Found::Kept(_))));
        let before = Arc::strong_count(&fed);
        let mut memo = Memo::default();
        for _ in 0..2 {
            let hit = memo.find(at, 0, Asker::Vertex).unwrap();
            assert!(Arc::ptr_eq(hit, &fed));
            assert_eq!(std::ptr::eq(hit, permanent), borrow);
            assert_eq!(Arc::strong_count(&fed), before + usize::from(!borrow));
        }
        // Keep the exact memo key live while a different thread registers a
        // higher-priority owner inside the still-published fed heap.
        std::thread::spawn(move || {
            let (kind, flags, protect) = crate::regions::POOL;
            crate::regions::reserved(inner as usize, 0x100, kind, flags, protect, true);
            shadow::register(2, inner, 0x100);
        }).join().unwrap();
        for (address, len, is_fed) in [
            (at, 0, false), (at, 0, false), (inner, 0x100, false),
            (inner + 0xff, 1, false), (inner + 0xff, 2, true),
            (inner + 0xff, 1, false), (inner + 0x100, 1, true), (at, 0, false),
        ] {
            let hit = memo.find(address, len, Asker::Vertex).unwrap();
            assert_eq!(Arc::ptr_eq(hit, &fed), is_fed);
            assert!(Arc::ptr_eq(hit, &shadow::find(address, len).unwrap()));
        }
        std::thread::spawn(move || shadow::unregister(2, inner)).join().unwrap();
        assert!(Arc::ptr_eq(memo.find(at, 0, Asker::Vertex).unwrap(), &fed));
        memo.clear();
        // Re-enter the kept path after the table generation has changed.
        assert!(matches!(shadow::found(at, 0), Some(shadow::Found::Kept(_))));
        let hit = memo.find(at, 0, Asker::Vertex).unwrap();
        assert_eq!(std::ptr::eq(hit, permanent), borrow);
        assert!(Arc::ptr_eq(hit, &fed));
        assert!(memo.find(u64::MAX, 0, Asker::Vertex).is_none());
        assert!(memo.find(u64::MAX - 1, 2, Asker::Vertex).is_none());
        println!("draw fed memo passed, borrow={borrow}");
    }

    #[test]
    fn borrow_only_the_canonical_fed_answer_across_registration_changes() {
        run_modes("borrow_only_the_canonical_fed_answer_across_registration_changes", check);
    }

    #[test]
    fn memo_releases_every_occupied_slot_on_invalidation() {
        run_modes("memo_releases_every_occupied_slot_on_invalidation", |borrow| {
            let Some((base, fed)) = shadow::copy_memo_precedence_tests::fed_heap() else { return };
            let mut memo = Memo::default();
            for offset in 0..2048 {
                assert!(Arc::ptr_eq(memo.find(base + offset, 1, Asker::Vertex).unwrap(), &fed));
            }
            assert_eq!(memo.occupied, u64::MAX);
            let before = Arc::strong_count(&fed);
            memo.frame = memo.frame.wrapping_sub(1);
            assert!(memo.find(u64::MAX, 2, Asker::Vertex).is_none());
            assert_eq!(memo.occupied, 0);
            assert!(memo.slots.iter().all(Option::is_none));
            if !borrow {
                assert!(Arc::strong_count(&fed) <= before - 64);
            }

            for offset in [0, 64, 128] {
                memo.find(base + offset, 1, Asker::Vertex).unwrap();
            }
            assert_eq!(memo.occupied.count_ones(), 3);
            memo.seq = memo.seq.wrapping_sub(1);
            assert!(memo.find(u64::MAX, 2, Asker::Vertex).is_none());
            assert_eq!(memo.occupied, 0);
            assert!(memo.slots.iter().all(Option::is_none));
            println!("draw fed memo passed");
        });
    }

    #[test]
    fn indirect_loans_do_not_clone_or_replace_newer_answers() {
        run_modes("indirect_loans_do_not_clone_or_replace_newer_answers", |borrow| {
            let Some((base, fed)) = shadow::copy_memo_precedence_tests::fed_heap() else { return };
            for _ in 0..2 {
                assert!(Arc::ptr_eq(&shadow::find(base, 4).unwrap(), &fed));
            }
            let mut memo = Memo::default();
            let mut loan = None;
            memo.find(base, 4, Asker::Indirect).unwrap();
            let before = Arc::strong_count(&fed);
            let hit = memo.lend_indirect(base, 4, &mut loan).unwrap();
            assert!(Arc::ptr_eq(hit, &fed));
            assert_eq!(Arc::strong_count(&fed), before);
            assert_eq!(loan.is_none(), borrow);
            memo.restore_indirect(loan.take());
            assert_eq!(memo.occupied.count_ones(), 1);
            let i = Memo::slot(base, 4);
            let other = (base + 1..base + 2048).find(|&at| Memo::slot(at, 4) == i).unwrap();
            let hit = memo.lend_indirect(base, 4, &mut loan).unwrap();
            memo.find(other, 4, Asker::Vertex).unwrap();
            assert!(Arc::ptr_eq(hit, &fed));
            memo.restore_indirect(loan.take());
            assert_eq!(memo.slots[i].as_ref().unwrap().0, other);
            memo.lend_indirect(other, 4, &mut loan).unwrap();
            memo.seq = memo.seq.wrapping_sub(1);
            memo.clear();
            memo.restore_indirect(loan);
            assert_eq!(memo.occupied, 0);
            assert!(memo.slots[i].is_none());
            println!("draw fed memo passed");
        });
    }

    #[test]
    fn held_answers_clone_only_shared_copies() {
        run_modes("held_answers_clone_only_shared_copies", |borrow| {
            let Some((base, fed)) = shadow::copy_memo_precedence_tests::fed_heap() else { return };
            for _ in 0..2 {
                assert!(Arc::ptr_eq(&shadow::find(base, 4).unwrap(), &fed));
            }
            let mut memo = Memo::default();
            assert!(Arc::ptr_eq(memo.find(base, 4, Asker::Indirect).unwrap(), &fed));
            let before = Arc::strong_count(&fed);
            let held = memo.find_held(base, 4, Asker::Indirect).unwrap();
            assert_eq!(matches!(&held, Held::Fed(_)), borrow);
            assert!(Arc::ptr_eq(&held, &fed));
            assert_eq!(Arc::strong_count(&fed), before + usize::from(!borrow));
            drop(held);
            assert_eq!(Arc::strong_count(&fed), before);
            println!("draw fed memo passed, borrow={borrow}");
        });
    }

    fn run_modes(test: &str, check: impl FnOnce(bool)) {
        if let Ok(mode) = std::env::var(CHILD) {
            check(mode == "default");
            return;
        }
        // A private process for the global feed and each startup flag value.
        for mode in ["default", "off"] {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args(["--exact", &format!("draw::fed_memo_tests::{test}"),
                      "--test-threads=1", "--nocapture"])
                .env(CHILD, mode)
                .env_remove(FLAG);
            if mode == "off" {
                cmd.env(FLAG, "0");
            }
            let out = cmd.output().unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            eprintln!("{mode}: {stdout}{}", String::from_utf8_lossy(&out.stderr));
            assert!(out.status.success());
            assert!(stdout.contains("draw fed memo passed")
                || (std::env::var_os("LARP_TEST_REQUIRE_GPU").is_none() && stdout.contains("skip: no D3D12 device")));
        }
    }
}

/// Diagnostics builds: every kept answer
/// used is compared with the one found now; differences counted, the first
/// few said.
#[cfg(feature = "diagnostics")]
mod resolved_check {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use crate::descriptor::host::drawstat;
    use crate::shadow::Shadow;

    /// A kept answer (`kept`: copy, address, bytes) against the one found
    /// now (`fresh`), for `asker`, kept by `cache` with the count of
    /// changes at `stamp`: a memo's (`range` none: any change since empties
    /// it), or a staged view's, the count up to which no change told met
    /// its `range`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compare(
        asker: &str,
        cache: &str,
        address: u64,
        len: u64,
        stamp: u64,
        range: Option<(u64, u64)>,
        kept: Option<(&Arc<Shadow>, u64, u64)>,
        fresh: Option<(&Arc<Shadow>, u64, u64)>,
    ) {
        drawstat::add(drawstat::CHECK_COMPARED, 1);
        let same = match (kept, fresh) {
            (Some(k), Some(f)) => Arc::ptr_eq(k.0, f.0) && k.1 == f.1 && k.2 == f.2,
            (None, None) => true,
            _ => false,
        };
        if same {
            return;
        }
        // A change told since the stamp that could account for it: the
        // kept answer may be one a change on another thread replaced
        // meanwhile. None: a change of the answer was not told (the
        // premise of the kept answers).
        let (now, told) = match range {
            Some(range) => (crate::descriptor::stage::seq(), crate::descriptor::stage::met_since(stamp, range)),
            None => {
                let now = crate::descriptor::stage::buffer_seq();
                (now, now != stamp)
            }
        };
        drawstat::add(if told { drawstat::CHECK_DIFFERENT_TOLD } else { drawstat::CHECK_DIFFERENT }, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            let copy = |c: Option<(&Arc<Shadow>, u64, u64)>| match c {
                Some((s, a, l)) => {
                    let (start, bytes) = s.span();
                    format!("copy {} of {start:#x}+{bytes:#x} ({}), read {a:#x}+{l:#x}", s.id(), s.placement())
                }
                None => "none".into(),
            };
            tracing::warn!(
                address = format_args!("{address:#x}"),
                len,
                stamp,
                now,
                told,
                "bind path check: {cache} kept for {asker} another host copy than a find gives now: kept {}, found {} \
                 (the first 16 are said)",
                copy(kept),
                copy(fresh),
            );
        }
    }
}

const SCRATCH_LEASE_BYTES: u64 = 16 << 10;

/// Recorder-local sub-allocation window inside a `HostList` scratch chunk.
#[derive(Clone, Copy, Default)]
struct ScratchLease {
    list_id: u64,
    chunk_raw: usize,
    chunk_size: u64,
    cursor: u64,
    lease_end: u64,
    gpu_base: u64,
    cpu_base: usize,
}

impl ScratchLease {
    #[inline]
    fn try_alloc(&mut self, list_id: u64, raw_bytes: u64, tail: u64) -> Option<(usize, u64, u64, u64, *mut u32, u64)> {
        if self.list_id != list_id || list_id == 0 {
            return None;
        }
        let len = raw_bytes.max(1).next_multiple_of(256);
        let need = len.max(tail.next_multiple_of(256));
        let next_cursor = self.cursor.checked_add(len)?;
        let need_end = self.cursor.checked_add(need)?;
        if next_cursor > self.lease_end || need_end > self.chunk_size {
            return None;
        }
        let at = self.cursor;
        self.cursor = next_cursor;
        Some((
            self.chunk_raw,
            at,
            self.gpu_base + at,
            self.chunk_size - at,
            (self.cpu_base + at as usize) as *mut u32,
            at,
        ))
    }

    #[inline]
    fn rollback(&mut self, prev_cursor: u64) {
        self.cursor = prev_cursor;
    }
}

#[inline]
fn zero_grow_u32(v: &mut Vec<u32>, n: usize) -> &mut [u32] {
    if v.len() < n {
        v.fill(0);
        v.resize(n, 0);
    } else {
        v[..n].fill(0);
    }
    &mut v[..n]
}

/// The temporaries of a bind, kept with the list's state so that a bind
/// allocates none (a run's profile: heap allocation 6% of the recording
/// threads' samples). Each is emptied where it is filled; what one holds
/// between binds is never read.
const MAX_STATIC_SLOTS: usize =
    larp_shader::emit::MAX_STATIC_SRVS_MAX + larp_shader::emit::MAX_STATIC_UAVS;
const STATIC_VIEW_CACHE_SETS: usize = 256;
const STATIC_VIEW_CACHE_WAYS: usize = 2;
const STATIC_VIEW_FAST_SETS: usize = 256;
const STATIC_RAW_CPU_SLOTS: u32 = 2048;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct StaticViewLife {
    compute: bool,
    part: u64,
    list: u64,
    live: u64,
    heap: (usize, u64),
    counts: Counts,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ResolvedSlotKey {
    #[default]
    Null,
    Staged(u32),
    RawBuf {
        buf: usize,
        offset: u64,
        bytes: u64,
    },
    Record([u64; 4]),
}

#[derive(Clone, Copy)]
enum ResolvedSlotSource {
    Null,
    StagedCpu(D3D12_CPU_DESCRIPTOR_HANDLE),
    CardBuf {
        buf_raw: usize,
        offset: u64,
        bytes: u64,
    },
    PromoBuf {
        at: At,
        entry_idx: u16,
        buf_raw: usize,
        offset: u64,
        bytes: u64,
    },
    OwnedRawBuf {
        buf_idx: u8,
        buf_raw: usize,
        offset: u64,
        bytes: u64,
    },
    Record([u64; 4]),
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct StaticViewFastKey {
    views_ptr: usize,
    views_len: u16,
    tables_len: u8,
    tables: [(u8, u64, u64); 4],
}

#[derive(Clone, Copy, Default)]
struct CachedStaticViewFastEntry {
    generation: u64,
    hash: u64,
    life: StaticViewLife,
    key: StaticViewFastKey,
    gpu: u64,
}

#[derive(Clone, Copy, Default)]
struct StaticViewFastSet {
    ways: [CachedStaticViewFastEntry; STATIC_VIEW_CACHE_WAYS],
    victim: u8,
}

#[derive(Default)]
struct CachedStaticViewEntry {
    generation: u64,
    hash: u64,
    life: StaticViewLife,
    views: Vec<larp_shader::emit::StaticView>,
    keys: Vec<ResolvedSlotKey>,
    gpu: u64,
}

#[derive(Default)]
struct StaticViewSet {
    ways: [CachedStaticViewEntry; STATIC_VIEW_CACHE_WAYS],
    victim: u8,
}

/// CPU-only (`D3D12_DESCRIPTOR_HEAP_FLAG_NONE`) raw-buffer SRV descriptor cache
/// for promoted `space4` `View::Constant` and fed-heap `BYTES_IN_HEAP` slots so
/// repeated misses across tables copy via `CopyDescriptors` instead of calling
/// `CreateShaderResourceView` every time.
struct StaticRawCpuCache {
    heap: Option<(ID3D12DescriptorHeap, usize, usize)>,
    init_tried: bool,
    next_slot: u32,
    slots: crate::host::FastMap<(usize, u64, u64), u32>,
    held_ptrs: crate::host::FastSet<usize>,
}

// SAFETY: D3D12 descriptor heaps are free-threaded; owned exclusively by one recording State.
unsafe impl Send for StaticRawCpuCache {}

impl Default for StaticRawCpuCache {
    fn default() -> Self {
        Self {
            heap: None,
            init_tried: false,
            next_slot: 0,
            slots: crate::host::FastMap::default(),
            held_ptrs: crate::host::FastSet::default(),
        }
    }
}

impl StaticRawCpuCache {
    fn clear_epoch(&mut self) {
        self.next_slot = 0;
        self.slots.clear();
        self.held_ptrs.clear();
    }

    fn ensure_heap(&mut self) -> Option<(usize, usize)> {
        if let Some((_, start, step)) = self.heap {
            return Some((start, step));
        }
        if self.init_tried {
            return None;
        }
        self.init_tried = true;
        let host = crate::host::host()?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: small CPU-only descriptor heap owned by this recording state.
        let heap: ID3D12DescriptorHeap = unsafe {
            host.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: STATIC_RAW_CPU_SLOTS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
        }
        .ok()?;
        // SAFETY: live CPU-only descriptor heap.
        let (start, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind) as usize,
            )
        };
        self.heap = Some((heap, start, step));
        Some((start, step))
    }

    #[inline]
    fn cpu_at(&self, slot: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        let (_, start, step) = self.heap.as_ref()?;
        Some(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + slot as usize * step })
    }

    #[inline]
    fn remaining(&self) -> u32 {
        STATIC_RAW_CPU_SLOTS.saturating_sub(self.next_slot)
    }

    fn reset_ring(&mut self) {
        self.next_slot = 0;
        self.slots.clear();
    }

    fn get_or_create(
        &mut self,
        buffer: &ID3D12Resource,
        buf_raw: usize,
        offset: u64,
        bytes: u64,
        held: &mut Vec<HeldResource>,
    ) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        if self.held_ptrs.insert(buf_raw) {
            held.push(HeldResource(buffer.clone(), None));
        }
        let key = (buf_raw, offset, bytes);
        if let Some(&slot) = self.slots.get(&key) {
            return self.cpu_at(slot);
        }
        let (start, step) = self.ensure_heap()?;
        if self.next_slot >= STATIC_RAW_CPU_SLOTS {
            return None;
        }
        let slot = self.next_slot;
        self.next_slot += 1;
        let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + slot as usize * step };
        crate::descriptor::host::write_raw_srv_at(at, buffer, offset, bytes);
        self.slots.insert(key, slot);
        Some(at)
    }
}

struct StaticViewTableCache {
    generation: u64,
    live_count: u32,
    last_heap: (usize, u64),
    multi_heap: bool,
    sets: Box<[StaticViewSet; STATIC_VIEW_CACHE_SETS]>,
    fast_sets: Box<[StaticViewFastSet]>,
    raw_cpu: StaticRawCpuCache,
}

impl Default for StaticViewTableCache {
    fn default() -> Self {
        Self {
            generation: 1,
            live_count: 0,
            last_heap: (0, 0),
            multi_heap: false,
            sets: Box::new(std::array::from_fn(|_| StaticViewSet::default())),
            fast_sets: vec![StaticViewFastSet::default(); STATIC_VIEW_FAST_SETS].into_boxed_slice(),
            raw_cpu: StaticRawCpuCache::default(),
        }
    }
}

impl StaticViewTableCache {
    #[inline]
    fn note_heap(&mut self, heap: (usize, u64)) {
        if self.live_count == 0 {
            self.last_heap = heap;
            self.multi_heap = false;
        } else if !self.multi_heap && self.last_heap != heap {
            self.multi_heap = true;
        }
        self.live_count = self.live_count.saturating_add(1);
    }

    fn clear(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            for set in self.sets.iter_mut() {
                for way in &mut set.ways {
                    way.generation = 0;
                }
            }
            for set in self.fast_sets.iter_mut() {
                for way in &mut set.ways {
                    way.generation = 0;
                }
            }
            self.generation = 1;
        }
        self.live_count = 0;
        self.last_heap = (0, 0);
        self.multi_heap = false;
        self.raw_cpu.clear_epoch();
    }

    fn prune_heap(&mut self, addr: usize, live_paging_id: u64) {
        if self.live_count == 0 {
            return;
        }
        if !self.multi_heap && (self.last_heap.0 != addr || self.last_heap.1 == live_paging_id) {
            return;
        }
        let generation = self.generation;
        let mut remaining = 0u32;
        let mut first_heap = (0usize, 0u64);
        let mut multi = false;
        for set in self.sets.iter_mut() {
            for way in &mut set.ways {
                if way.generation == generation {
                    if way.life.heap.0 == addr && way.life.heap.1 != live_paging_id {
                        way.generation = 0;
                    } else {
                        if remaining == 0 {
                            first_heap = way.life.heap;
                        } else if !multi && first_heap != way.life.heap {
                            multi = true;
                        }
                        remaining = remaining.saturating_add(1);
                    }
                }
            }
        }
        for set in self.fast_sets.iter_mut() {
            for way in &mut set.ways {
                if way.generation == generation {
                    if way.life.heap.0 == addr && way.life.heap.1 != live_paging_id {
                        way.generation = 0;
                    } else {
                        if remaining == 0 {
                            first_heap = way.life.heap;
                        } else if !multi && first_heap != way.life.heap {
                            multi = true;
                        }
                        remaining = remaining.saturating_add(1);
                    }
                }
            }
        }
        self.live_count = remaining;
        self.last_heap = first_heap;
        self.multi_heap = multi;
    }

    #[inline]
    fn fast_lookup(&self, hash: u64, life: StaticViewLife, key: StaticViewFastKey) -> Option<u64> {
        let set = &self.fast_sets[(hash as usize) & (STATIC_VIEW_FAST_SETS - 1)];
        let generation = self.generation;
        for way in &set.ways {
            if way.generation == generation
                && way.hash == hash
                && way.life == life
                && way.key == key
            {
                return Some(way.gpu);
            }
        }
        None
    }

    #[inline]
    fn fast_insert(&mut self, hash: u64, life: StaticViewLife, key: StaticViewFastKey, gpu: u64) {
        let generation = self.generation;
        let set = &mut self.fast_sets[(hash as usize) & (STATIC_VIEW_FAST_SETS - 1)];
        let idx = if set.ways[0].generation != generation {
            0
        } else if set.ways[1].generation != generation {
            1
        } else {
            let v = usize::from(set.victim & 1);
            set.victim ^= 1;
            v
        };
        let entry = &mut set.ways[idx];
        entry.generation = generation;
        entry.hash = hash;
        entry.life = life;
        entry.key = key;
        entry.gpu = gpu;
        self.note_heap(life.heap);
    }

    #[inline]
    fn lookup(
        &self,
        hash: u64,
        life: StaticViewLife,
        views: &[larp_shader::emit::StaticView],
        keys: &[ResolvedSlotKey],
    ) -> Option<u64> {
        let set = &self.sets[(hash as usize) & (STATIC_VIEW_CACHE_SETS - 1)];
        let generation = self.generation;
        for way in &set.ways {
            if way.generation == generation
                && way.hash == hash
                && way.life == life
                && way.views.as_slice() == views
                && way.keys.as_slice() == keys
            {
                return Some(way.gpu);
            }
        }
        None
    }

    fn insert(
        &mut self,
        hash: u64,
        life: StaticViewLife,
        views: &[larp_shader::emit::StaticView],
        keys: &[ResolvedSlotKey],
        gpu: u64,
    ) {
        let generation = self.generation;
        let set = &mut self.sets[(hash as usize) & (STATIC_VIEW_CACHE_SETS - 1)];
        let idx = if set.ways[0].generation != generation {
            0
        } else if set.ways[1].generation != generation {
            1
        } else {
            let v = usize::from(set.victim & 1);
            set.victim ^= 1;
            v
        };
        let entry = &mut set.ways[idx];
        entry.generation = generation;
        entry.hash = hash;
        entry.life = life;
        entry.views.clear();
        entry.views.extend_from_slice(views);
        entry.keys.clear();
        entry.keys.extend_from_slice(keys);
        entry.gpu = gpu;
        self.note_heap(life.heap);
    }

    #[cfg(test)]
    fn live_len(&self) -> usize {
        let generation = self.generation;
        self.sets
            .iter()
            .flat_map(|s| s.ways.iter())
            .filter(|w| w.generation == generation)
            .count()
    }
}

/// Computes `(alloc_slots, base_backstep)` for a contiguous `space4` static-view
/// descriptor table so shaders only consume the dynamic slots they actually use
/// (CS: `1..=32` SRV-only, `1..=16` UAV-only, `33..=48` mixed; PS: `1..=64` SRV-only,
/// `1..=16` UAV-only, `65..=80` mixed) while guaranteeing that the full declared
/// root-table range `[table_base, table_base + srv_slots + 16)` stays strictly
/// within `[0, total_slots)`.
#[inline]
fn static_view_table_layout(
    static_views: &[larp_shader::emit::StaticView],
    srv_slots: u32,
    dynamic_base: u32,
    dynamic_count: u32,
    total_slots: u32,
) -> (u32, u32) {
    const UAV_SLOTS: u32 = larp_shader::emit::MAX_STATIC_UAVS as u32;
    let declared = srv_slots + UAV_SLOTS;

    let mut max_srv: Option<u32> = None;
    let mut max_uav: Option<u32> = None;
    for sv in static_views {
        let r = u32::from(sv.reg);
        if sv.uav {
            if r < UAV_SLOTS {
                max_uav = Some(max_uav.map_or(r, |m| m.max(r)));
            }
        } else if r < srv_slots {
            max_srv = Some(max_srv.map_or(r, |m| m.max(r)));
        }
    }

    let dyn_end = dynamic_base.saturating_add(dynamic_count);
    let tail_room = total_slots.saturating_sub(dyn_end);

    match (max_srv, max_uav) {
        (srv, None) => {
            let want = srv.map_or(1, |m| m + 1);
            if tail_room >= declared - want {
                (want, 0)
            } else {
                (declared, 0)
            }
        }
        (None, Some(u)) => {
            let want = u + 1;
            if dynamic_base >= srv_slots && tail_room >= UAV_SLOTS - want {
                (want, srv_slots)
            } else if tail_room >= UAV_SLOTS - want {
                (srv_slots + want, 0)
            } else {
                (declared, 0)
            }
        }
        (Some(_), Some(u)) => {
            let want = srv_slots + u + 1;
            if tail_room >= declared - want {
                (want, 0)
            } else {
                (declared, 0)
            }
        }
    }
}

#[derive(Default)]
struct Scratch {
    /// Fallback buffer for stages with `> 32` user-data dwords ([`State::bind_stages`]).
    values: Vec<u32>,
    /// The tables' user-data dwords of a stage that reads its tables
    /// through lists, by root parameter ([`State::table_lists`]).
    made: Vec<(u8, u32)>,
    flat_vas: Vec<(u8, u64)>,
    table_ats: Vec<(u8, At)>,
    promo_vas: Vec<(u32, u64)>,
    /// [`State::memory_ready`]: the root views' addresses and the root
    /// constants.
    addresses: Vec<u64>,
    constants: Vec<u32>,
    /// [`State::set_targets`]: the host's render target views.
    rtvs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    /// [`State::table_lists`]: the words of the stage's own lists, where
    /// the stage reads each table's list, and the entries one table
    /// selects.
    words: Vec<u32>,
    starts: Vec<Placed>,
    selected: Vec<u32>,
    mesh_items: Vec<crate::mesh_multidraw::MeshBatchItem>,
    mesh_deferred: bool,
}

impl Scratch {
    fn clear(&mut self) {
        use crate::host::Reuse;
        let Scratch { values, made, flat_vas, table_ats, promo_vas, addresses, constants, rtvs, words, starts, selected, mesh_items, mesh_deferred } = self;
        values.reuse();
        made.reuse();
        flat_vas.reuse();
        table_ats.reuse();
        promo_vas.reuse();
        addresses.reuse();
        constants.reuse();
        rtvs.reuse();
        words.reuse();
        starts.reuse();
        selected.reuse();
        mesh_items.reuse();
        *mesh_deferred = false;
    }
}

/// Memory the list handed out for the CPU to write and the GPU to read at
/// the same address, the list's until its reset: ours, from our heap, not
/// title memory. A root view bound inside it shows the block's bytes as
/// they are when the list is submitted, in the host list's upload memory;
/// no copy of title memory is made for it.
struct UploadBlock {
    start: u64,
    len: u64,
    /// The block's bytes in the host list's upload memory: the buffer, the
    /// offset there and the host GPU address. Made at the first bind, and
    /// again after a cut (the part before keeps its own memory).
    copy: Option<(ID3D12Resource, u64, u64)>,
}

/// Root views bound inside a list's upload block, and their bytes, since
/// the last report.
#[cfg(feature = "diagnostics")]
static UPLOAD_VIEWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl Drop for State {
    fn drop(&mut self) {
        self.flush_counts();
        for &(heap, first, n) in &self.dynamic {
            crate::descriptor::release_dynamic(heap, first, n);
        }
    }
}

const WINDOW_CULL: &str = "a1f6cdf8874960a9";

impl State {
    /// Flushes this list's local draw/dispatch tallies into the global atomic
    /// counters (`DRAWN` / `DISPATCHED`), called at list close, clear, and drop.
    pub(crate) fn flush_counts(&mut self) {
        if self.local_drawn != 0 {
            DRAWN.0.fetch_add(self.local_drawn, Ordering::Relaxed);
            self.local_drawn = 0;
        }
        if self.local_dispatched != 0 {
            DISPATCHED.0.fetch_add(self.local_dispatched, Ordering::Relaxed);
            self.local_dispatched = 0;
        }
    }
    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its lists and root views took, and what those slots
    /// show, are given back, not kept until the title resets the list.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        self.scratch_lease = ScratchLease::default();
        self.bind_cache[0].valid = false;
        self.bind_cache[1].valid = false;
        if let Some(c) = self.rect_indirect_cache.as_deref_mut() { c.clear(); }
        self.memo.clear();
        self.input_vertex = None;
        self.input_index = None;
        self.host_input.clear();
        self.input_copies.clear();
        // The staged slots its lists named may be given back.
        self.live.end();
        if let Some(cache) = self.const_raw_srv.as_deref_mut() {
            cache.forget();
        }
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("descriptor tables: a list ran again after they were given back"));
        }
        for (heap, first, n) in self.dynamic.drain(..) {
            crate::descriptor::release_dynamic(heap, first, n);
        }
        self.held.clear();
        self.root_uav_slots.clear();
        // The lists name the slots given back: built again at their next
        // bind (the tables stay described).
        self.table_slots.iter_mut().flatten().for_each(SlotTable::reuse);
        self.persistent.drain_to_pool(&mut self.built_pool, true);
        self.singles.1.clear();
        self.list_views.clear();
        if let Some(views) = self.nvapi_views.as_deref_mut() {
            views.clear();
        }
        if let Some(tables) = self.static_view_tables.as_deref_mut() {
            tables.clear();
        }
        self.byte_views.clear();
        self.own_cache_list = 0;
        self.own_table_cache.clear();
        forget_transient_tables(&mut self.transient_tables);
        forget_transient_tables_v2(&mut self.transient_tables_v2);
        self.tables_gone = true;
    }
}

const PERSISTENT_TABLE_SLOTS: usize = 124;

struct PersistentTables {
    slots: Box<[Option<Box<Built>>; PERSISTENT_TABLE_SLOTS]>,
    active_mask: [u64; 2],
    overflow: Option<Box<crate::host::FastMap<u32, Box<Built>>>>,
}

impl Default for PersistentTables {
    fn default() -> Self {
        Self {
            slots: Box::new([const { None }; PERSISTENT_TABLE_SLOTS]),
            active_mask: [0; 2],
            overflow: None,
        }
    }
}

impl PersistentTables {
    #[inline]
    fn get(&self, i: u32) -> Option<&Built> {
        let idx = i as usize;
        if idx < PERSISTENT_TABLE_SLOTS {
            return self.slots[idx].as_deref();
        }
        self.overflow.as_ref()?.get(&i).map(Box::as_ref)
    }

    #[inline]
    fn get_mut(&mut self, i: u32) -> Option<&mut Built> {
        let idx = i as usize;
        if idx < PERSISTENT_TABLE_SLOTS {
            return self.slots[idx].as_deref_mut();
        }
        self.overflow.as_mut()?.get_mut(&i).map(Box::as_mut)
    }

    #[inline]
    fn get_or_insert_with(&mut self, i: u32, make: impl FnOnce() -> Box<Built>) -> &mut Box<Built> {
        let idx = i as usize;
        if idx < PERSISTENT_TABLE_SLOTS {
            let slot = &mut self.slots[idx];
            if slot.is_none() {
                self.active_mask[idx >> 6] |= 1u64 << (idx & 63);
                *slot = Some(make());
            }
            return slot.as_mut().unwrap();
        }
        {
            static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::warn!(index = i, cap = PERSISTENT_TABLE_SLOTS, "draw: persistent table index past direct array, using overflow map");
            }
        }
        self.overflow
            .get_or_insert_with(Default::default)
            .entry(i)
            .or_insert_with(make)
    }

    #[allow(clippy::vec_box)]
    fn drain_to_pool(&mut self, pool: &mut Vec<Box<Built>>, shrink_overflow: bool) {
        for (word_idx, mask_ref) in self.active_mask.iter_mut().enumerate() {
            let mut bits = std::mem::take(mask_ref);
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if let Some(mut b) = self.slots[(word_idx << 6) + bit].take() {
                    b.reuse();
                    if pool.len() < BUILT_POOL_MOST {
                        pool.push(b);
                    }
                }
            }
        }
        if let Some(overflow) = self.overflow.as_mut() {
            for (_, mut b) in overflow.drain() {
                b.reuse();
                if pool.len() < BUILT_POOL_MOST {
                    pool.push(b);
                }
            }
            if shrink_overflow {
                crate::host::Reuse::reuse(&mut **overflow);
            }
        }
    }
}

#[derive(Clone, Copy)]
enum ByteViewKey {
    Fast { heap_key: usize, packed: u64 },
    Inline { heap_key: usize, record: u64, kind_tag: u8 },
}

impl ByteViewKey {
    #[inline]
    fn new(heap_key: usize, i: u32, generation: u32, kind_tag: u8) -> Self {
        if (i | generation) < (1 << 30) {
            let packed = (u64::from(generation) << 32) | (u64::from(i) << 2) | u64::from(kind_tag & 3);
            Self::Fast { heap_key, packed }
        } else {
            let record = (u64::from(generation) << 32) | u64::from(i);
            Self::Inline {
                heap_key,
                record,
                kind_tag,
            }
        }
    }
}

#[derive(Default)]
struct ByteViewsCache {
    heap_key: usize,
    fast: crate::host::FastMap<u64, u32>,
    inline: crate::host::FastMap<(usize, u64, u8), u32>,
}

impl ByteViewsCache {
    #[inline]
    fn get(&self, key: ByteViewKey) -> Option<u32> {
        match key {
            ByteViewKey::Fast { heap_key, packed } if self.heap_key == heap_key => {
                self.fast.get(&packed).copied()
            }
            ByteViewKey::Fast { heap_key, packed } => {
                let i = ((packed >> 2) & 0x3FFF_FFFF) as u32;
                let generation = (packed >> 32) as u32;
                let kind_tag = (packed & 3) as u8;
                let record = (u64::from(generation) << 32) | u64::from(i);
                self.inline.get(&(heap_key, record, kind_tag)).copied()
            }
            ByteViewKey::Inline {
                heap_key,
                record,
                kind_tag,
            } => self.inline.get(&(heap_key, record, kind_tag)).copied(),
        }
    }

    #[inline]
    fn insert(&mut self, key: ByteViewKey, index: u32) {
        match key {
            ByteViewKey::Fast { heap_key, packed } => {
                if self.heap_key == 0 {
                    self.heap_key = heap_key;
                }
                if self.heap_key == heap_key {
                    self.fast.insert(packed, index);
                } else {
                    let i = ((packed >> 2) & 0x3FFF_FFFF) as u32;
                    let generation = (packed >> 32) as u32;
                    let kind_tag = (packed & 3) as u8;
                    let record = (u64::from(generation) << 32) | u64::from(i);
                    self.inline.insert((heap_key, record, kind_tag), index);
                }
            }
            ByteViewKey::Inline {
                heap_key,
                record,
                kind_tag,
            } => {
                self.inline.insert((heap_key, record, kind_tag), index);
            }
        }
    }

    fn clear(&mut self) {
        self.heap_key = 0;
        self.fast.clear();
        self.inline.clear();
    }

    fn reuse(&mut self) {
        self.heap_key = 0;
        crate::host::Reuse::reuse(&mut self.fast);
        crate::host::Reuse::reuse(&mut self.inline);
    }
}

/// A table slot index. `tablefill::INDEX` is the complete index field in
/// an entry, so the byte-slot lists need no wider integer.
type TableSlot = u16;
const _: () = assert!(crate::tablefill::INDEX <= TableSlot::MAX as u32);

/// A view table's list of host view slots ([`State::table_lists`]): a word
/// per slot of the table, the slot its entry's record names
/// ([`State::list_entry`]) for an entry its layout names and the null slot
/// for one it does not (the title does not write such a slot: it holds the
/// page's earlier bytes). Built once at the first draw or dispatch
/// that reads the table, from its description (`crate::tablefill`): a
/// transient table is not written after its fill, so a later bind finds
/// the list where it lies and reads nothing of the table.
///
/// The list stands in the part of the title's list it was built in
/// ([`State::replay`]), in the host list it was built for (its words lie in
/// that list's scratch memory and name the slots it holds), while the state
/// is live as it was then ([`State::live`]: the staged slots it names stay
/// what they show), for the view heap it names slots
/// of, and for a persistent table while nothing wrote into the table
/// (`crate::tablefill::writes`); otherwise it is built again.
///
/// The list's words are the table's: every stage that reads the table reads
/// them (or its own copy of them with some entries replaced,
/// [`State::stage_lists`]). Making an entry's memory readable is the
/// reading stage's work, done for the entries that stage names or selects
/// and no others (a table holds views its stages do not all read, and a
/// view with no steady answer is made readable at every use); an entry
/// named by its bytes' place has the list's read of the fed heap noted at
/// the build, whoever reads it ([`bytes_word`]). So each entry keeps whether that work is
/// owed ([`OWED`]): not done yet, or done with no steady answer (`readable`:
/// unordered access through a copy whose writes do not stay, a view the
/// title placed, a depth texture, unordered access to a texture), and how
/// long the work done stands ([`Lasts`], at [`LASTS_SHIFT`]). A bind does
/// it for the owed entries its stage reads, through the entry's view with
/// nothing taken ([`State::read_entry`]), and reads nothing else; with no
/// entry owed (`owed`), it reads no entry at all. Which those are it finds
/// without a look at the table's other entries: the owed entries are bits
/// by slot (`owing`), and so are the entries a stage names
/// (`TablePlan::named_bits`).
///
/// What undoes that work is an event of the host list, told by the counts
/// the state keeps: the list's bits of buffer views or of texture views
/// emptied ([`Seen`]), after which the work of the entries that lasts
/// until then ([`Lasts::Counts`]) is owed again; a write lock on a buffer
/// object opened, after which the work of the entries of buffer objects'
/// copies is ([`Lasts::Opening`]); and a staged view's slot that may have
/// moved (`stage::moved`), after which the entries are taken again by the
/// function that built them. An entry whose copy's card buffer is the
/// layer's ([`Lasts::List`]) owes nothing more while the list stands: the
/// host list holds the copy, which is all it needs of it.
///
/// A transient table is filled anew for nearly every draw, and most of a
/// fill's records are those of the fill before at the same root slot (the
/// title's flush fills a table whole when one of its slots was bound). So
/// where the list of the fill before would stand but for the new fill, the
/// new list is built from it ([`State::stand`]): an entry whose record's
/// 32 bytes are the ones its word was found from keeps its word, its owed
/// work and how long that lasts, exactly as in a list that stands. The
/// others are found as a build finds them; so is a constant view whose
/// place holds bytes taken when it was made (a copy on the card, scratch
/// memory): only constants the card reads in place are carried, since a
/// fill is at another point of the list than the fill before. A single
/// slot of the list's own is taken again for the same record, as at a walk
/// again. A list no word of which changed keeps its place too.
#[derive(Default)]
struct Built {
    /// It holds a list.
    made: bool,
    /// Equality token for the static-view fast key. Zero means invalid.
    version: u64,
    /// Where it stands: the part of the title's list, the host list
    /// ([`HostList::id`]), the state's serial in the order of lists
    /// ([`State::live`]), the view heap (`heap_key`), the persistent
    /// table's writes (else 0).
    part: u64,
    list: u64,
    live: u64,
    heap: usize,
    writes: u64,
    /// The counts its entries' words and work stand under.
    counts: Counts,
    /// The table's size in slots.
    count: u32,
    /// The entries its layout names, each its index in the table, its class
    /// (`crate::tablefill::CLASS_SHIFT`), how long its work done stands
    /// ([`Lasts`], at [`LASTS_SHIFT`]), whether its work is owed again at
    /// its next use ([`OWED`]) and what its word is ([`Own`], at
    /// [`OWN_SHIFT`]).
    entries: Vec<u32>,
    /// How many of `entries` are [`OWED`], and which, a bit by the entry's
    /// slot of the table.
    owed: u32,
    owing: Vec<u64>,
    /// By slot of the table, its entry's place in `entries` plus one (0: the
    /// layout names none there).
    at: Vec<u16>,
    /// The list: a word per slot, at least one.
    words: Vec<u32>,
    /// The slots whose word names bytes of the fed heap by their place
    /// ([`bytes_word`]): a stage whose program takes one as a slot alone
    /// reads a view of them at it, in a list of its own
    /// ([`State::stage_lists`]).
    bytes: Vec<TableSlot>,
    /// Where its words lie: the scratch chunk (its buffer, as a number) and
    /// the byte offset there.
    chunk: usize,
    offset: u64,
    gpu: u64,
    room: u64,
    rows: usize,
    title_null: u32,
    /// Cached `has_packed_shift(&self.words)` maintained on every build/hit/update.
    has_packed_shifts: bool,
    promo_cache: Vec<(u16, BuiltPromo)>,
    /// A transient table's, for a build from the list of the fill before
    /// at this root slot ([`State::stand`]): whether a list stood here when
    /// the fill now bound was bound ([`State::set_table`]), the layout the
    /// list was built from, and by entry the 32 bytes of the record its
    /// word was found from (none past the heap's end).
    prior: bool,
    layout: u64,
    records: Vec<Option<[u64; 4]>>,
    /// The entries and the bytes' slots of the list before, while a build
    /// reads them (kept for their room).
    before: Vec<u32>,
    before_bytes: Vec<TableSlot>,
    /// During the bind that built the list from the list before: the
    /// entries the build found anew, a bit by the entry's slot of the table
    /// (their work was done by the build; the carried ones' is owed work).
    found: Vec<u64>,
}

#[derive(Clone)]
pub(crate) struct BuiltPromoAt {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) raw_bytes: u64,
    pub(crate) width: u64,
    pub(crate) in_scratch: bool,
    pub(crate) shadow: Option<(std::sync::Arc<crate::shadow::Shadow>, u64)>,
    pub(crate) staged: Option<(u64, u64, u64)>,
    pub(crate) direct_va: u64,
    pub(crate) kept_list_id: u64,
}

#[derive(Clone)]
enum BuiltPromo {
    Zero,
    At(Box<BuiltPromoAt>),
}

enum PromoUpdate {
    Keep,
    Clear,
    Set(BuiltPromo),
}

const _: () = {
    assert!(std::mem::size_of::<BuiltPromo>() <= 16);
    assert!(std::mem::size_of::<PromoUpdate>() <= 16);
};

/// The counts a list's entries were walked under ([`Built`]):
/// `stage::moved`, and [`Seen`]'s of the bits of buffer views, of texture
/// views and of buffer objects' views emptied.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Counts {
    moved: u64,
    buffers: u64,
    textures: u64,
    objects: u64,
}

/// The entries of a table a stage reads: those it names (`TablePlan::named`,
/// by entry, and as bits) and those a bind selects beside them (by a root
/// constant, or moved halves through), in order.
#[derive(Clone, Copy)]
struct Reads<'a> {
    named: &'a [Option<ResourceType>],
    bits: &'a [u64],
    picks: &'a [u32],
    writes: TableWrites<'a>,
}

#[derive(Clone, Copy, Default)]
struct TableWrites<'a> {
    plan: Option<&'a TablePlan>,
    low_bits: u64,
}

impl<'a> TableWrites<'a> {
    #[inline]
    fn from_plan(plan: &'a TablePlan, enabled: bool) -> Self {
        Self {
            plan: enabled.then_some(plan),
            low_bits: plan.written_uav_buf_low_bits,
        }
    }

    #[inline]
    fn at(self, entry: u32, kind: ResourceType) -> Option<bool> {
        if kind != ResourceType::Uav {
            return None;
        }
        let plan = self.plan?;
        if entry < 64 {
            return Some(self.low_bits & (1 << entry) != 0);
        }
        if plan.writes_any_unknown_buf {
            return Some(true);
        }
        let writes = match plan.written_uav_buf_bits.get((entry / 64 - 1) as usize) {
            Some(word) => word & (1 << (entry % 64)) != 0,
            None => !plan.written_uav_buf_overflow.is_empty()
                && plan.written_uav_buf_overflow.binary_search(&entry).is_ok(),
        };
        Some(writes)
    }
}

impl Reads<'_> {
    fn names(&self, k: u32) -> bool {
        self.named.get(k as usize).is_some_and(Option::is_some)
    }

    fn has(&self, k: u32) -> bool {
        self.names(k) || self.picks.binary_search(&k).is_ok()
    }
}

/// The view table a root parameter has, as the title last bound it there:
/// its address, what describes it, and its list if it is a transient table
/// (a persistent table's is the state's, [`State::persistent`]).
#[derive(Default)]
struct SlotTable {
    table: u64,
    described: Described,
    used: bool,
    built: Box<Built>,
}

/// Max capacity kept per vector inside a [`Built`] across list resets.
const BUILT_KEEP_BYTES: usize = 4 << 10;
/// Max recycled [`Built`] boxes kept per idle [`State`].
const BUILT_POOL_MOST: usize = 8;

fn reuse_built_vec<T>(v: &mut Vec<T>) {
    if v.capacity().saturating_mul(std::mem::size_of::<T>()) > BUILT_KEEP_BYTES {
        *v = Vec::new();
    } else {
        v.clear();
    }
}

// State can move between recording threads. Reserve disjoint ranges instead
// of letting each thread start at 1. No thread ID truncation or token reuse.
const BUILT_VERSION_BLOCK: u64 = 1 << 20;

#[cold]
fn reserve_built_versions() -> u64 {
    static RESERVED: AtomicU64 = AtomicU64::new(0);
    RESERVED.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(BUILT_VERSION_BLOCK))
        .expect("exhausted static-view version space")
}

#[inline]
fn next_built_version() -> u64 {
    thread_local! {
        static LAST: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }
    LAST.with(|c| {
        let last = c.get();
        let base = if last & (BUILT_VERSION_BLOCK - 1) == 0 { reserve_built_versions() } else { last };
        c.set(base + 1);
        base + 1
    })
}

impl Built {
    #[inline]
    fn strip_shifts(&self, packed_shifts: bool) -> bool {
        debug_assert_eq!(self.has_packed_shifts, has_packed_shift(&self.words));
        !packed_shifts && self.has_packed_shifts
    }

    #[inline]
    fn bump_version(&mut self) {
        self.version = next_built_version();
    }

    /// Empties the built list and drops oversized per-vector capacities so
    /// idle command lists do not retain megabytes of descriptor-table scratch.
    fn reuse(&mut self) {
        self.made = false;
        self.version = 0;
        self.prior = false;
        self.owed = 0;
        self.gpu = 0;
        self.room = 0;
        self.rows = 0;
        self.title_null = 0;
        self.has_packed_shifts = false;
        reuse_built_vec(&mut self.promo_cache);
        reuse_built_vec(&mut self.entries);
        reuse_built_vec(&mut self.owing);
        reuse_built_vec(&mut self.at);
        reuse_built_vec(&mut self.words);
        reuse_built_vec(&mut self.bytes);
        reuse_built_vec(&mut self.records);
        reuse_built_vec(&mut self.before);
        reuse_built_vec(&mut self.before_bytes);
        reuse_built_vec(&mut self.found);
    }
}

impl SlotTable {
    fn reuse(&mut self) {
        if std::mem::take(&mut self.used) {
            self.built.reuse();
        }
    }

    fn forget(&mut self) {
        self.table = 0;
        self.described = Described::None;
        self.used = false;
        self.built.reuse();
    }
}

/// What an entry's word in a list is, for a walk again of the list
/// ([`State::list_entry`]): a staged view's slot or the null slot, found
/// again at every walk; or the list's own, which stands: a single slot
/// with a view of the entry's record made in it, a single slot with the
/// null view made for a view staging refused, the place of a constant
/// view's constants or of a view's bytes ([`bytes_word`]).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum Own {
    None = 0,
    View = 1,
    Refused = 2,
    Place = 3,
}

const OWN_SHIFT: u32 = 30;
/// In an entry of [`Built::entries`]: making its memory readable is owed at
/// its next read by a stage ([`Built`]).
const OWED: u32 = 1 << 29;
/// In an entry of [`Built::entries`]: where its [`Lasts`] is (two bits).
const LASTS_SHIFT: u32 = 27;

/// How long the work of making an entry's memory readable stands in its
/// list ([`Built`], [`Seen`]): until the list's bits of the view's kind are
/// emptied (a mirrored copy, a texture); until a write
/// lock on a buffer object opens (a buffer object's copy, whose read under
/// an open lock the list must note, `crate::bufobj::opened`); while the
/// list stands (a copy whose card buffer is the layer's, held by the list;
/// a constant view's place; the null slot).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum Lasts {
    Counts = 0,
    Opening = 1,
    List = 2,
}

impl Lasts {
    fn of(entry: u32) -> Lasts {
        match entry >> LASTS_SHIFT & 3 {
            1 => Lasts::Opening,
            2 => Lasts::List,
            _ => Lasts::Counts,
        }
    }
}

impl Own {
    fn of(entry: u32) -> Own {
        match entry >> OWN_SHIFT {
            1 => Own::View,
            2 => Own::Refused,
            3 => Own::Place,
            _ => Own::None,
        }
    }
}

/// An entry of a list ([`State::list_entry`]): its word, whether its
/// memory's work is owed again at its next use, how long the work done
/// stands, and what the word is.
struct Entry {
    word: u32,
    owed: bool,
    lasts: Lasts,
    own: Own,
}

/// Where a table's list is, for [`State::built_mut`]: in the root slot,
/// or the state's for a persistent table.
#[derive(Clone, Copy)]
enum At {
    Slot(u8),
    Persistent(u32),
}

/// Where a stage's bind reads a table's list ([`State::table_lists`]): the
/// root parameter, the list's words (the table's, or the stage's own: the
/// table's with unsigned twins in place, or longer than the table), and
/// where they lie.
struct Placed {
    slot: u8,
    source: Source,
    len: usize,
    chunk: usize,
    offset: u64,
    gpu: u64,
    room: u64,
}

#[derive(Clone, Copy)]
enum Source {
    Table(At),
    /// From this word of `Scratch::words` on.
    Own(usize),
}

/// Packed 2-bit raw-view shift (`shift >> 2` for shifts `4, 8, 12`) in bits
/// `29..30` of a non-`BYTES_IN_HEAP` `t252` (`SLOT_TABLES`) word (matching Pack C3
/// `packed_shifts.txt` & OURS `W9-PR2692` ABI: `TABLE_SLOT_MASK = 0x1FFF_FFFF`,
/// `(word >> 27) & 12`). Bit 31 (`BYTES_IN_HEAP` / `CONSTANTS_IN_HEAP`) is unchanged.
const PACKED_SHIFT_MASK: u32 = 0x6000_0000;
/// Host descriptor slot mask for a non-`BYTES_IN_HEAP` `t252` word (bits `0..28`).
const PACKED_SLOT_MASK: u32 = 0x1FFF_FFFF;

#[inline]
fn pack_shift_into_word(word: u32, shift: u32) -> u32 {
    if word & larp_shader::emit::BYTES_IN_HEAP != 0 {
        return word;
    }
    let slot = word & PACKED_SLOT_MASK;
    if shift != 0 && shift <= 12 && (shift & 3) == 0 {
        slot | ((shift >> 2) << 29)
    } else {
        slot
    }
}

#[inline]
fn pack_table_word(word: u32, host: &crate::descriptor::host::HostHeap) -> u32 {
    if word & larp_shader::emit::BYTES_IN_HEAP != 0 {
        return word;
    }
    let slot = word & PACKED_SLOT_MASK;
    pack_shift_into_word(slot, host.shift_of(slot))
}

#[inline]
fn plain_word(staged_here: bool, kind: ResourceType, record: &crate::descriptor::Record) -> Option<u32> {
    if !crate::perf_flags::plain_views() || !staged_here || kind != ResourceType::Srv {
        return None;
    }
    crate::descriptor::stage::quick_plain(record)
}

#[inline]
fn table_word_slot(word: u32) -> u32 {
    debug_assert_eq!(word & larp_shader::emit::BYTES_IN_HEAP, 0);
    word & PACKED_SLOT_MASK
}

#[inline]
fn has_packed_shift(words: &[u32]) -> bool {
    words.iter().any(|&w| (w & larp_shader::emit::BYTES_IN_HEAP) == 0 && (w & PACKED_SHIFT_MASK) != 0)
}

#[inline]
fn strip_table_word_shift(word: u32) -> u32 {
    if word & larp_shader::emit::BYTES_IN_HEAP == 0 {
        word & PACKED_SLOT_MASK
    } else {
        word
    }
}

#[inline]
fn strip_table_words_shifts(words: &mut [u32]) {
    for w in words {
        *w = strip_table_word_shift(*w);
    }
}

#[cfg(test)]
fn should_strip_packed_shifts(packed_shifts: bool, words: &[u32]) -> bool {
    !packed_shifts && has_packed_shift(words)
}

/// Stripping shift bits depends only on the immutable source placement.
fn cache_derived_table(strip_shifts: bool, byte_views: bool, promotions: &[larp_shader::emit::PromoCbv]) -> bool {
    if byte_views { promotions.is_empty() } else { strip_shifts }
}

/// The staged slots (`crate::descriptor::stage::numbered`) a draw state's
/// tables named in its host list, a bit each: named (the state's lists
/// named the slot since it was made live, [`State::live`]), and made
/// readable with nothing left to do at a later use in the list
/// ([`Steady`]). A slot named is the same view, of the same copy, while the
/// state stays live, so the bits are emptied when it is made live again (a
/// new serial); the made-readable bits also at another host list (a
/// reset, a cut). Within the list: the bits of a copy whose card buffer is
/// the layer's (`owned_read`, `owned_write`) stand, as the list holds the
/// copy; those of a buffer object's copy (`object_read`) are emptied when
/// a write lock on an object has opened since (`crate::bufobj::opened`,
/// looked at before a bind's first entry); those of the other buffer
/// views when the list's refreshes are emptied (a title copy,
/// `HostList::refresh_key`); the textures' when a texture of the list goes
/// from another use to one that writes it (`HostList::texture_writes`).
#[derive(Default)]
struct Seen {
    /// The state's serial in the order of lists the bits stand under.
    live: u64,
    list: u64,
    refresh: u64,
    textures: u64,
    /// `crate::bufobj::opened` as last looked at.
    opened: u64,
    named: Bits,
    /// Buffer views ready for a read, for unordered access; texture views
    /// ready for a read.
    read: Bits,
    write: Bits,
    texture: Bits,
    /// Buffer views of a copy whose card buffer is the layer's, held by the
    /// list: ready for a read, for any use (the fed heap's, whose shader
    /// writes stay in it).
    owned_read: Bits,
    owned_write: Bits,
    /// Buffer views of a buffer object's copy ready for a read.
    object_read: Bits,
    /// How often the buffer views' bits (`read`, `write`), the texture
    /// views' (`texture`) and the buffer objects' (`object_read`) were
    /// emptied, each with `named` too: while one stands, every bit of its
    /// kind set since stays set ([`Counts`]).
    buffers_emptied: u64,
    textures_emptied: u64,
    objects_emptied: u64,
}

type ConstRawSrvKey = (usize, u64, usize, u64, u64);

#[derive(Default)]
struct HeldRawBufs {
    ids: [usize; 4],
    next: usize,
}

impl HeldRawBufs {
    fn hold(&mut self, id: usize, retain: impl FnOnce()) {
        if !self.ids.contains(&id) {
            retain();
            self.ids[self.next] = id;
            self.next = (self.next + 1) & 3;
        }
    }
}

#[derive(Default)]
struct ConstRawSrvCache {
    slots: crate::host::FastMap<ConstRawSrvKey, u32>,
    held: HeldRawBufs,
}

impl ConstRawSrvCache {
    fn forget(&mut self) {
        self.slots.clear();
        self.held = HeldRawBufs::default();
    }
}
/// What a later use of a view made readable needs in the same list
/// (`readable`'s answer): nothing until the list's refreshes are emptied, for
/// a read ([`Steady::Read`]) or any use ([`Steady::Any`]: a view of
/// nothing); nothing while the
/// list stands, for a read or (`writes`: the fed heap's) any use
/// ([`Steady::Held`]: a copy whose card buffer is the layer's, which the
/// list holds); nothing until a write lock on a buffer object opens, for a
/// read ([`Steady::Object`]); nothing until a texture of the list is
/// written, for a read ([`Steady::Texture`]).
#[derive(Clone, Copy)]
enum Steady {
    Read,
    Any,
    Held { writes: bool },
    Object,
    Texture,
}

impl Steady {
    fn lasts(self) -> Lasts {
        match self {
            Steady::Read | Steady::Any | Steady::Texture => Lasts::Counts,
            Steady::Held { .. } => Lasts::List,
            Steady::Object => Lasts::Opening,
        }
    }
}

impl Seen {
    fn clear(&mut self) {
        (self.live, self.list, self.refresh, self.textures) = (0, 0, 0, 0);
        self.named.clear();
        self.empty_list_bits();
    }

    /// Every made-readable bit, at another host list or serial.
    fn empty_list_bits(&mut self) {
        self.read.clear();
        self.write.clear();
        self.texture.clear();
        self.owned_read.clear();
        self.owned_write.clear();
        self.object_read.clear();
        self.buffers_emptied += 1;
        self.textures_emptied += 1;
        self.objects_emptied += 1;
    }

    /// Before a bind of `list`'s tables, the state live with serial `live`.
    fn begin(&mut self, list: &HostList, live: u64) {
        if self.live != live {
            self.clear();
            self.live = live;
        }
        let id = list.id();
        if self.list != id {
            self.list = id;
            self.empty_list_bits();
            self.refresh = list.refresh_key().1;
            self.textures = list.texture_writes();
        }
    }

    /// Whether slot `n`'s view was made readable for a use of `kind` in
    /// `list`, with nothing left to do now, and how long that stands;
    /// `texture`: it views a texture.
    fn ready(&mut self, list: &HostList, n: usize, kind: ResourceType, texture: bool) -> Option<Lasts> {
        if texture {
            (kind == ResourceType::Srv && {
                self.textures_now(list);
                self.texture.test(n)
            })
            .then_some(Lasts::Counts)
        } else if kind == ResourceType::Uav {
            if self.owned_write.test(n) {
                return Some(Lasts::List);
            }
            self.refreshes_now(list);
            self.write.test(n).then_some(Lasts::Counts)
        } else {
            if self.owned_read.test(n) {
                return Some(Lasts::List);
            }
            if self.object_read.test(n) {
                return Some(Lasts::Opening);
            }
            self.refreshes_now(list);
            self.read.test(n).then_some(Lasts::Counts)
        }
    }

    /// Slot `n`'s view was made readable in `list`, `steady` so.
    #[inline(never)]
    fn made_ready(&mut self, list: &HostList, n: usize, steady: Steady) {
        match steady {
            Steady::Held { writes } => {
                self.owned_read.set(n);
                if writes {
                    self.owned_write.set(n);
                }
            }
            Steady::Object => self.object_read.set(n),
            Steady::Read | Steady::Any => {
                self.refreshes_now(list);
                self.read.set(n);
                if matches!(steady, Steady::Any) {
                    // (A view of nothing is a texture view to `quick` too.)
                    self.textures_now(list);
                    self.write.set(n);
                    self.texture.set(n);
                }
            }
            Steady::Texture => {
                self.textures_now(list);
                self.texture.set(n);
            }
        }
    }

    fn refreshes_now(&mut self, list: &HostList) {
        let epoch = list.refresh_key().1;
        if epoch != self.refresh {
            self.refresh = epoch;
            self.read.clear();
            self.write.clear();
            self.buffers_emptied += 1;
        }
    }

    fn textures_now(&mut self, list: &HostList) {
        let writes = list.texture_writes();
        if writes != self.textures {
            self.textures = writes;
            self.texture.clear();
            self.textures_emptied += 1;
        }
    }

    /// Before a bind's first entry (and only then: an ask of a buffer
    /// object's copy at that bind saw every lock this count includes).
    fn objects_now(&mut self) {
        let opened = crate::bufobj::opened();
        if opened != self.opened {
            self.opened = opened;
            self.object_read.clear();
            self.objects_emptied += 1;
        }
    }
}

/// A staged entry of a list, for the report's counts (diagnostics builds):
/// its slot answered by the kept views' table, by the slot its record
/// carried, by the fallback (the binding thread's views of per-frame
/// memory, the views of placed memory kept by address), made now; the
/// list's first sight of the slot, a later one.
#[derive(Clone, Copy)]
enum Sight {
    Table,
    Carried,
    Fallback,
    Made,
    First,
    Repeat,
}

#[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
fn count_view(sight: Sight) {
    #[cfg(feature = "diagnostics")]
    crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::SIGHTS + sight as usize, 1);
}

/// Bits by number, grown as set; emptied by the words set since.
#[derive(Default)]
struct Bits {
    words: Vec<u64>,
    set: Vec<u32>,
}

impl Bits {
    fn test(&self, n: usize) -> bool {
        self.words.get(n / 64).is_some_and(|w| w & 1 << (n % 64) != 0)
    }

    fn set(&mut self, n: usize) {
        let at = n / 64;
        if at >= self.words.len() {
            self.words.resize(at + 1, 0);
        }
        if self.words[at] == 0 {
            self.set.push(at as u32);
        }
        self.words[at] |= 1 << (n % 64);
    }

    fn clear(&mut self) {
        for at in self.set.drain(..) {
            self.words[at as usize] = 0;
        }
    }
}

/// Single dynamic slots a list takes at a time (`State::single`).
const SINGLES_AT_ONCE: u32 = 16;

/// The most entries a table's list has: a selected entry past it (an index
/// from a root constant) is not written.
const LIST_MOST: u32 = 1 << 14;

/// How many of the entries of `table`, a handle that lies in `heap`
/// ([`crate::descriptor::Heap::index`]), lie in the heap: the first so
/// many. Entry k, at `table` + 32·k, is at or past the heap's start as
/// `table` is, so it lies in the heap exactly when it is below the heap's
/// end ([`crate::descriptor::Heap::end`]): when k < ceil((end − table) / 32).
/// Found once for a table, so that no entry's test divides; past these, an
/// entry has no record (`State::list_entry` names the null slot).
fn entries_in(heap: &crate::descriptor::Heap, table: u64) -> u32 {
    u32::try_from(heap.end().saturating_sub(table).div_ceil(32)).unwrap_or(u32::MAX)
}

const PROMO_ROW: u64 = 16;
const PROMO_ALIGN: u64 = D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT as u64;
const ZERO_CB_BYTES: u64 = PROMO_ROW * D3D12_REQ_CONSTANT_BUFFER_ELEMENT_COUNT as u64;
const FLAT_CBV_BYTES: u64 = 65536;

#[inline]
fn promoted_va(va: u64) -> (u64, u32) {
    (va & !(PROMO_ALIGN - 1), ((va & (PROMO_ALIGN - 1)) / PROMO_ROW) as u32)
}

#[inline]
fn pack_promo_delta(deltas: u32, reg: u8, delta: u32) -> u32 {
    let shift = 4 * u32::from(reg);
    (deltas & !(0xF << shift)) | ((delta & 0xF) << shift)
}

#[inline]
fn pack_promo_delta_wide(deltas: &mut [u32; 4], reg: u8, delta: u32) {
    let idx = usize::from(reg >> 1);
    let shift = 12 * u32::from(reg & 1);
    deltas[idx] = (deltas[idx] & !(0xFFF << shift)) | ((delta & 0xFFF) << shift);
}

#[inline]
fn promoted_window_va(card_va: u64, offset: u64, reach: u64, width: u64, current_va: Option<u64>) -> (u64, u32) {
    let fits_window = |win_off: u64| -> bool {
        win_off.is_multiple_of(PROMO_ALIGN)
            && win_off <= offset
            && (offset - win_off).checked_add(reach).is_some_and(|e| e <= ZERO_CB_BYTES)
            && win_off.checked_add(ZERO_CB_BYTES).is_some_and(|e| e <= width)
    };
    if let Some(cur_va) = current_va
        && let Some(cur_off) = cur_va.checked_sub(card_va)
        && fits_window(cur_off)
    {
        return (cur_va, ((offset - cur_off) / PROMO_ROW) as u32);
    }
    let win64 = offset & !(ZERO_CB_BYTES - 1);
    if fits_window(win64) {
        return (card_va + win64, ((offset - win64) / PROMO_ROW) as u32);
    }
    let win32 = offset & !((ZERO_CB_BYTES / 2) - 1);
    if fits_window(win32) {
        return (card_va + win32, ((offset - win32) / PROMO_ROW) as u32);
    }
    if width >= ZERO_CB_BYTES {
        let win_end = (width - ZERO_CB_BYTES) & !(PROMO_ALIGN - 1);
        if fits_window(win_end) {
            return (card_va + win_end, ((offset - win_end) / PROMO_ROW) as u32);
        }
    }
    promoted_va(card_va + offset)
}

#[inline]
fn promoted_reach(max_bytes: u32) -> u64 {
    u64::from(max_bytes).next_multiple_of(PROMO_ROW)
}

#[inline]
fn raw_constant_bytes(size: u32) -> u64 {
    u64::from(size).next_multiple_of(PROMO_ALIGN)
}

#[inline]
fn promoted_fits(offset: u64, max_bytes: u32, width: u64) -> bool {
    offset.checked_add(promoted_reach(max_bytes)).is_some_and(|end| end <= width)
}

#[inline]
fn at_promotion_fits(offset: u64, max_bytes: u32, raw_bytes: u64, width: u64) -> bool {
    promoted_reach(max_bytes) <= raw_bytes
        && offset.is_multiple_of(PROMO_ALIGN)
        && promoted_fits(offset, max_bytes, width)
}

#[inline]
fn cbv_copy_bytes(offset: u64, reach: u64, raw_bytes: u64, width: u64) -> Option<u64> {
    let bytes = reach.min(raw_bytes);
    (bytes.is_multiple_of(PROMO_ROW) && offset.checked_add(bytes)? <= width).then_some(bytes)
}

#[inline]
fn heap_promotion_fits(offset: u64, max_bytes: u32, len: u64, width: u64) -> bool {
    let view = len.min(larp_shader::emit::CONSTANTS_REACH);
    let has_zero_tail = len == view && len.is_multiple_of(PROMO_ROW);
    let limit = if has_zero_tail { width } else { view };
    promoted_fits(offset, max_bytes, limit)
}

fn buffer_width(buffer: &ID3D12Resource) -> u64 {
    // SAFETY: a live buffer.
    unsafe { buffer.GetDesc() }.Width
}

static ZERO_CB: std::sync::OnceLock<(ID3D12Resource, u64)> = std::sync::OnceLock::new();

fn zero_cb() -> Option<&'static (ID3D12Resource, u64)> {
    static MAKING: std::sync::Mutex<()> = std::sync::Mutex::new(());
    if let Some(buf) = ZERO_CB.get() {
        return Some(buf);
    }
    let _guard = MAKING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(buf) = ZERO_CB.get() {
        return Some(buf);
    }
    let (buffer, data) = crate::host::host()?.upload_buffer(crate::hostmem::Pool::Bind, ZERO_CB_BYTES)?;
    crate::host::name(&buffer, || "promoted space2 CBV zeros".into());
    // SAFETY: live mapped upload buffer of ZERO_CB_BYTES.
    let va = unsafe {
        std::ptr::write_bytes(data, 0, ZERO_CB_BYTES as usize);
        buffer.GetGPUVirtualAddress()
    };
    Some(ZERO_CB.get_or_init(|| (buffer, va)))
}

fn null_flat_cb(null_word: u32) -> Option<u64> {
    static MADE: std::sync::Mutex<Vec<(u32, ID3D12Resource, u64)>> = std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, _, va)) = made.iter().find(|m| m.0 == null_word) {
        return Some(va);
    }
    let (buffer, data) = crate::host::host()?.upload_buffer(crate::hostmem::Pool::Bind, FLAT_CBV_BYTES)?;
    crate::host::name(&buffer, || "space3 flat-table nulls".into());
    let va = unsafe {
        std::slice::from_raw_parts_mut(data.cast::<u32>(), (FLAT_CBV_BYTES / 4) as usize).fill(null_word);
        buffer.GetGPUVirtualAddress()
    };
    made.push((null_word, buffer, va));
    crate::host::FLAT_TABLE_STATS[2].fetch_add(1, Ordering::Relaxed);
    Some(va)
}

#[inline]
fn card_geometry() -> Option<(u64, u64, u64)> {
    static CARD: std::sync::OnceLock<(u64, u64, u64)> = std::sync::OnceLock::new();
    if let Some(&at) = CARD.get() {
        return Some(at);
    }
    card_geometry_init(&CARD)
}

#[cold]
#[inline(never)]
fn card_geometry_init(card: &std::sync::OnceLock<(u64, u64, u64)>) -> Option<(u64, u64, u64)> {
    let (buffer, _, len) = crate::heapfeed::card_buffer()?;
    // SAFETY: live card buffer.
    let va = unsafe { buffer.GetGPUVirtualAddress() };
    Some(*card.get_or_init(|| (va, buffer_width(&buffer), len)))
}

fn stage_card_cbv(
    list: &HostList,
    buffer: &ID3D12Resource,
    offset: u64,
    bytes: u64,
    reach: u64,
) -> Option<u64> {
    let zero = if bytes < reach { Some(&zero_cb()?.0) } else { None };
    list.stage_promoted_cbv(buffer, offset, bytes, reach, zero)
}

#[inline]
fn held_rows(words_len: usize, tail: u64) -> usize {
    if tail != 0 { words_len.max(1).next_multiple_of(4) } else { words_len }
}

#[inline]
fn flat_rows_short(built: &Built, tail: u64) -> bool {
    built.room < tail || built.gpu == 0 || !built.gpu.is_multiple_of(PROMO_ALIGN) || built.rows < built.words.len().next_multiple_of(4)
}

#[allow(clippy::too_many_arguments)]
fn resolve_direct_at<K, V>(
    fast_use_at: bool,
    list_id: u64,
    buffer_ptr: usize,
    offset: u64,
    kept_list_id: &mut u64,
    direct_va: &mut u64,
    promo_kept: &mut KeepCache,
    keep: K,
    query_va: V,
) -> u64
where
    K: FnOnce(),
    V: FnOnce() -> u64,
{
    if !fast_use_at {
        keep();
        return query_va().wrapping_add(offset);
    }
    if list_id == 0 || *kept_list_id != list_id {
        if promo_kept.contains(list_id, buffer_ptr) {
            *kept_list_id = list_id;
        } else {
            keep();
            promo_kept.record(list_id, buffer_ptr);
            *kept_list_id = list_id;
        }
    }
    let base_va = if *direct_va != 0 {
        *direct_va
    } else {
        let va = query_va();
        if va != 0 {
            *direct_va = va;
        }
        va
    };
    base_va.wrapping_add(offset)
}

fn resolve_non_heap_miss<Z>(
    word: u32,
    title_null: u32,
    cbv: larp_shader::emit::PromoCbv,
    zero: Z,
) -> Option<(u64, u32)>
where
    Z: FnOnce() -> Option<(u64, u32)>,
{
    if word == title_null {
        zero()
    } else {
        crate::host::PROMO_CBV_STATS[0].fetch_add(1, Ordering::Relaxed);
        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                table_slot = cbv.table_slot,
                entry_idx = cbv.entry_idx,
                reg = cbv.reg,
                word,
                "space2 promo CBV slot holds a non-constant record (not title_null); draw dropped"
            );
        }
        None
    }
}

fn resolve_staged_at<F>(
    list_id: u64,
    in_scratch: bool,
    staged: &mut Option<(u64, u64, u64)>,
    reach: u64,
    stage_now: F,
) -> Option<(u64, u32)>
where
    F: FnOnce() -> Option<u64>,
{
    if in_scratch
        && let Some((lid, va, r)) = *staged
        && lid == list_id
        && r >= reach
    {
        return Some((va, 0));
    }
    let va = stage_now()?;
    if in_scratch {
        *staged = Some((list_id, va, reach));
    }
    Some((va, 0))
}

enum ConstantSource {
    Scratch,
    CardScratch,
    Shadow(Option<(std::sync::Arc<crate::shadow::Shadow>, u64)>),
}

fn piece_constants_promo(list: &HostList, address: u64, size: u32, min_reach: u64) -> Option<Constants> {
    let Some(from) = crate::pieces::readable_unwritten(address, u64::from(size), crate::pieces::Reader::Constants) else {
        crate::host::CARD_CONSTANTS[10].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let alloc = u64::from(size).max(min_reach).next_multiple_of(PROMO_ALIGN);
    let tail = if min_reach > 0 { ZERO_CB_BYTES } else { 0 };
    let Some((buffer, offset, _, room, to)) = list.scratch_view_with_tail(alloc, tail) else {
        crate::host::CARD_CONSTANTS[11].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    // SAFETY: `alloc >= size` bytes of the list's scratch memory, which it holds until reset.
    let into = unsafe { std::slice::from_raw_parts_mut(to, size as usize) };
    if !crate::host::read_title(from as *const u8, into) {
        return None;
    }
    if min_reach > 0 && alloc > u64::from(size) {
        unsafe { std::ptr::write_bytes(to.add(size as usize), 0, (alloc - u64::from(size)) as usize) };
    }
    Some(Constants::At((buffer.to_owned(), offset + room), offset, alloc, ConstantSource::Scratch))
}

/// Where a draw reads the constants of a table's constant view
/// ([`table_constants`]).
enum Constants {
    /// In the heap view (`HostHeap::heap_view`), at this offset in units of
    /// 16 bytes: the card reads the fed heap's bytes where they are.
    InHeap(u32),
    /// Buffer and resource width, 256B-aligned offset, available bytes, and source.
    At((ID3D12Resource, u64), u64, u64, ConstantSource),
}

/// Where a table's constant view of `size` bytes at `address` reads its
/// constants for a draw of `list`: in the heap view of `host`, the title's
/// graphics heap fed in the card's memory; the copy on the card where
/// flights write them; the host copy of memory the GPU owns (inside a
/// piece, off 256 bytes: the list's scratch memory, filled now from the
/// piece's system copy); else the list's scratch memory, filled
/// when it is submitted (none without scratch memory).
#[inline(never)]
fn table_constants(
    list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    memo: &mut Memo,
    address: u64,
    size: u32,
    min_reach: u64,
) -> Option<Constants> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat;
    // Fed in the card's memory (`crate::heapfeed`): read where it is, at its
    // offset in the heap view. Its bytes are complete before the list is
    // closed (announced before, and the list's submission goes behind their
    // copies). The ask for its refresh moves no bytes: the submission reads
    // it as the list's read of that memory.
    if crate::heapfeed::holds(address, u64::from(size))
        && let Some(shadow) = memo.find(address, u64::from(size), Asker::Constants)
        && shadow.fed()
    {
        if let Some(units) = host.heap_view(address, size) {
            shadow.refresh(list, address, u64::from(size), Ask::sized(Who::TableCbv, u64::from(size)));
            crate::host::CONSTANTS_IN_PLACE.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::CONSTANTS_OFF_256, u64::from(!address.is_multiple_of(256)));
            return Some(Constants::InHeap(units));
        }
        // No heap view: on 256 bytes with the view's room, bound in the card
        // buffer where it is, as a root view is; else filled from title
        // memory below.
        if shadow.room(address) >= u64::from(size).next_multiple_of(256)
            && let Some(offset) = shadow.offset_in(address).filter(|at| at.is_multiple_of(256))
        {
            shadow.refresh(list, address, u64::from(size), Ask::sized(Who::TableCbv, u64::from(size)));
            return Some(Constants::At(
                (shadow.buffer.clone(), shadow.resource_width()),
                offset,
                raw_constant_bytes(size),
                ConstantSource::Shadow(Some((std::sync::Arc::clone(shadow), address))),
            ));
        }
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::CONSTANTS_NOT_VIEWED, 1);
    }
    // Memory whose bytes are in a buffer on the card (what flights' shaders
    // write, or memory the GPU owns): read there. On 256 bytes with the
    // view's room they are read where they are, as the console reads them
    // and as a root view is (`root_view`): the title's barriers order the
    // read behind the write. Elsewhere the bytes are copied on the card
    // into the list's constants buffer, a copy between two transitions
    // behind a wait for every earlier store; or, inside a piece no program
    // writes, read on the CPU from its system copy.
    let on_card = |shadow: &std::sync::Arc<crate::shadow::Shadow>, which: usize| -> Result<(Option<ID3D12Resource>, u64), bool> {
        shadow.refresh(list, address, u64::from(size), Ask::sized(Who::TableCbv, u64::from(size)));
        let gpu = shadow.gpu(address);
        let reason = if !gpu.is_multiple_of(256) {
            if address.is_multiple_of(256) {
                crate::host::CARD_CONSTANTS[7].fetch_add(1, Ordering::Relaxed);
            }
            // Inside a piece: its system copy's bytes, read on the CPU with
            // no copy on the card where no program writes the piece
            // ([`piece_constants_promo`]).
            if shadow.pieces_buffer() {
                crate::host::CARD_CONSTANTS[8].fetch_add(1, Ordering::Relaxed);
                return Err(true);
            }
            crate::host::CARD_CONSTANTS[which + 1].fetch_add(1, Ordering::Relaxed);
            "not on 256 bytes of the host buffer"
        } else if shadow.room(address) < u64::from(size).next_multiple_of(256) {
            crate::host::CARD_CONSTANTS[which + 2].fetch_add(1, Ordering::Relaxed);
            "no room for the view in the host buffer"
        } else if let Some(offset) = shadow.offset_in(address).filter(|at| at.is_multiple_of(256)) {
            crate::host::CARD_CONSTANTS[which].fetch_add(1, Ordering::Relaxed);
            return Ok((None, offset));
        } else {
            "not on 256 bytes of the host buffer's own bytes"
        };
        // The first copies in each 64 KiB of title memory, named: what the
        // title keeps there says what would let the view be bound.
        static NAMED_FULL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !NAMED_FULL.load(Ordering::Relaxed) {
            static NAMED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
            let (start, len) = shadow.span();
            let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
            if named.len() < 32 {
                if !named.contains(&(address >> 16)) {
                    named.push(address >> 16);
                    tracing::debug!(
                        "constant view: copied on the card ({reason}): title {address:#x}, {size} bytes, {:#x} bytes into \
                         the copy of {start:#x}+{len:#x}",
                        address - start,
                    );
                }
                if named.len() >= 32 {
                    NAMED_FULL.store(true, Ordering::Relaxed);
                }
            } else {
                NAMED_FULL.store(true, Ordering::Relaxed);
            }
        }
        match list.card_constants_at(shadow, address, u64::from(size)) {
            Some((buffer, at)) => {
                if crate::perf_flags::pc_native_telemetry() {
                    use pc_pass::telemetry::{CbvSource, CopySite, gpu_copy};
                    gpu_copy(CopySite::TableConstantsAt, CbvSource::for_copy(shadow), 1);
                }
                Ok((Some(buffer), at))
            }
            None => Err(false),
        }
    };
    let card_scratch = |buffer: ID3D12Resource, at| {
        let width = buffer_width(&buffer);
        Some(Constants::At((buffer, width), at, raw_constant_bytes(size), ConstantSource::CardScratch))
    };
    let run_on_card = |shadow: &std::sync::Arc<crate::shadow::Shadow>, which: usize| -> Option<Constants> {
        match on_card(shadow, which) {
            Ok((Some(owned), at)) => card_scratch(owned, at),
            Ok((None, at)) => Some(Constants::At(
                (shadow.buffer.clone(), shadow.resource_width()),
                at,
                raw_constant_bytes(size),
                ConstantSource::Shadow(Some((std::sync::Arc::clone(shadow), address))),
            )),
            Err(true) => {
                let res = piece_constants_promo(list, address, size, min_reach);
                if res.is_some() {
                    crate::host::CARD_CONSTANTS[9].fetch_add(1, Ordering::Relaxed);
                    return res;
                }
                crate::host::CARD_CONSTANTS[which + 1].fetch_add(1, Ordering::Relaxed);
                let (buffer, at) = list.card_constants_at(shadow, address, u64::from(size))?;
                if crate::perf_flags::pc_native_telemetry() {
                    use pc_pass::telemetry::{CbvSource, CopySite, gpu_copy};
                    gpu_copy(CopySite::TableConstantsPieceRetry, CbvSource::for_copy(shadow), 1);
                }
                card_scratch(buffer, at)
            }
            Err(false) => None,
        }
    };
    if crate::host::late()
        && crate::host::flights_write(address as usize, address as usize + size as usize)
        && let Some(shadow) = memo.find(address, u64::from(size), Asker::Constants)
        && !shadow.writes_stay()
        && crate::host::flights_write_only(shadow, address as usize, address as usize + size as usize)
        && let Some(at) = run_on_card(shadow, 0)
    {
        return Some(at);
    }
    if (crate::regions::owned(address as usize, size as usize) || crate::pieces::holds(address, u64::from(size)))
        && let Some(shadow) = memo.find(address, u64::from(size), Asker::Constants)
        && shadow.owned()
        && let Some(at) = run_on_card(shadow, 3)
    {
        return Some(at);
    }
    if crate::regions::touches_owned(address as usize, size as usize) {
        crate::regions::refused(crate::regions::Refused::Constants, address as usize, size as usize);
    }
    if min_reach > u64::from(size).next_multiple_of(PROMO_ALIGN) {
        let alloc = u64::from(size).max(min_reach).next_multiple_of(PROMO_ALIGN);
        let (buffer, offset, _, room, to) = list.scratch_view_with_tail(alloc, ZERO_CB_BYTES)?;
        unsafe { std::ptr::write_bytes(to, 0, alloc as usize) };
        list.defer_fill(to, address as *const u8, size as usize, crate::host::StepFrom::FillTable);
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::CONSTANTS_FILLED, 1);
        return Some(Constants::At((buffer.to_owned(), offset + room), offset, alloc, ConstantSource::Scratch));
    }
    let (buffer, offset, reused) = list.table_constants_once(address as *const u8, size as usize)?;
    #[cfg(feature = "diagnostics")]
    if !reused {
        drawstat::add(drawstat::CONSTANTS_FILLED, 1);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = reused;
    let width = list.scratch_chunk_resource(buffer.as_raw() as usize)
        .map_or_else(|| buffer_width(&buffer), |(_, width)| width);
    Some(Constants::At((buffer.to_owned(), width), offset, raw_constant_bytes(size), ConstantSource::Scratch))
}

/// Diagnostics: the hash of the program of `pipeline` translated as `t`.
#[cfg(feature = "diagnostics")]
fn program_of(pipeline: usize, t: &crate::pipeline::Translated) -> String {
    crate::pipeline::host_pipeline(pipeline as This)
        .and_then(|p| p.stages.iter().find(|s| std::ptr::eq(s.translated(), t)))
        .map_or_else(|| "?".to_owned(), |s| s.shader.hash.to_string())
}

#[repr(align(64))]
struct PaddedU64(AtomicU64);

impl std::ops::Deref for PaddedU64 {
    type Target = AtomicU64;

    #[inline]
    fn deref(&self) -> &AtomicU64 {
        &self.0
    }
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: PaddedU64 = PaddedU64(AtomicU64::new(0));

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.0.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.0.swap(0, Ordering::Relaxed)
}

/// Draws and dispatches dropped since the last [`take_dropped`].
pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

/// Cumulative draws and dispatches dropped since process start (never resets,
/// never consumes [`take_dropped`]).
pub(crate) fn dropped_total() -> u64 {
    DROPPED_TOTAL.0.load(Ordering::Relaxed)
}

#[inline]
fn note_dropped() {
    DROPPED.0.fetch_add(1, Ordering::Relaxed);
    DROPPED_TOTAL.0.fetch_add(1, Ordering::Relaxed);
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Draws that recorded their vertex buffers or index buffer on the host
/// list, and draws that found both as recorded ([`State::input_buffers`]).
#[cfg(feature = "diagnostics")]
static INPUT_SETS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The diagnostics report's line of [`INPUT_SETS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn input_report(frames: f64) {
    let n = |k: usize| INPUT_SETS[k].swap(0, Ordering::Relaxed) as f64 / frames;
    tracing::debug!(
        "vertex and index buffers per frame: draws that recorded them on their host list {:.0}, draws that found them as \
         recorded {:.0}",
        n(0),
        n(1)
    );
}
/// Default-on runtime optimization flag (`off`/`0`/`false`/`no` disables).
pub(crate) fn opt_flag(name: &str) -> bool {
    std::env::var(name).map_or(true, |v| {
        !matches!(v.trim().to_ascii_lowercase().as_str(), "off" | "0" | "false" | "no")
    })
}

/// A list may keep recording behind a running heap pass, but cannot close until
/// a pass at least as recent has published all its descriptor and refresh work.
pub(crate) struct HeapPassGate {
    completed: AtomicU64,
    running: std::sync::Mutex<()>,
}

pub(crate) enum PassTurn<'a> {
    Done,
    Owed,
    Run(PassRun<'a>),
}

pub(crate) struct PassRun<'a> {
    gate: &'a HeapPassGate,
    stamp: u64,
    _lock: std::sync::MutexGuard<'a, ()>,
}

impl HeapPassGate {
    const fn new() -> Self {
        Self { completed: AtomicU64::new(0), running: std::sync::Mutex::new(()) }
    }

    fn turn(&self, stamp: u64, wait: bool) -> PassTurn<'_> {
        if self.completed.load(Ordering::Acquire) >= stamp {
            return PassTurn::Done;
        }
        let guard = if wait {
            self.running.lock().unwrap_or_else(|e| e.into_inner())
        } else {
            match self.running.try_lock() {
                Ok(g) => g,
                Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => return PassTurn::Owed,
            }
        };
        if self.completed.load(Ordering::Relaxed) >= stamp {
            return PassTurn::Done;
        }
        PassTurn::Run(PassRun { gate: self, stamp, _lock: guard })
    }
}

impl PassRun<'_> {
    fn finish(self) {
        self.gate.completed.store(self.stamp, Ordering::Release);
    }
}

static HEAP_PASS: HeapPassGate = HeapPassGate::new();
pub(crate) static HEAP_PASS_OWED: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_PASS_SETTLE_WAITS: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_PASS_SETTLE_MICROS: AtomicU64 = AtomicU64::new(0);

fn heap_pass_defer_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| opt_flag("LARP_HEAP_PASS_DEFER_WAIT"))
}

#[cfg(test)]
mod heap_pass_defer_tests {
    use super::{HeapPassGate, Ordering, PassRun, PassTurn};
    use std::sync::Barrier;

    fn start(gate: &HeapPassGate, stamp: u64) -> PassRun<'_> {
        let PassTurn::Run(pass) = gate.turn(stamp, true) else { panic!("pass already complete") };
        pass
    }

    #[test]
    fn a_running_pass_is_owed_not_waited_for() {
        let gate = HeapPassGate::new();
        let owner = start(&gate, 1);
        assert!(matches!(gate.turn(1, false), PassTurn::Owed));
        assert_eq!(gate.completed.load(Ordering::Acquire), 0);
        owner.finish();
    }

    #[test]
    fn settle_waits_until_the_running_pass_finishes() {
        let gate = HeapPassGate::new();
        let ready = Barrier::new(2);
        std::thread::scope(|scope| {
            let owner = start(&gate, 7);
            let waiter = scope.spawn(|| {
                assert!(matches!(gate.turn(7, false), PassTurn::Owed));
                ready.wait();
                assert!(matches!(gate.turn(7, true), PassTurn::Done));
                assert_eq!(gate.completed.load(Ordering::Acquire), 7);
            });
            ready.wait();
            assert!(!waiter.is_finished());
            owner.finish();
        });
    }

    #[test]
    fn settle_runs_the_pass_an_unwound_owner_left() {
        let gate = HeapPassGate::new();
        let result = std::panic::catch_unwind(|| {
            let _owner = start(&gate, 5);
            assert!(matches!(gate.turn(5, false), PassTurn::Owed));
            panic!("owner unwound");
        });
        assert!(result.is_err());
        assert!(gate.running.is_poisoned());
        start(&gate, 5).finish();
        assert!(matches!(gate.turn(5, true), PassTurn::Done));
    }

    #[test]
    fn a_finished_stamp_is_never_run_again() {
        let gate = HeapPassGate::new();
        start(&gate, 7).finish();
        let _owner = start(&gate, 8);
        for stamp in 0..=7 {
            for wait in [false, true] {
                assert!(matches!(gate.turn(stamp, wait), PassTurn::Done));
            }
        }
    }

    #[test]
    fn an_older_running_pass_leaves_the_newer_stamp_to_the_settler() {
        let gate = HeapPassGate::new();
        let owner = start(&gate, 3);
        assert!(matches!(gate.turn(4, false), PassTurn::Owed));
        owner.finish();
        start(&gate, 4).finish();
        assert_eq!(gate.completed.load(Ordering::Acquire), 4);
    }

    #[test]
    fn an_unfinished_pass_is_not_published_on_drop() {
        let gate = HeapPassGate::new();
        drop(start(&gate, 1));
        let PassTurn::Run(pass) = gate.turn(1, false) else { panic!("unfinished stamp lost") };
        pass.finish();
        assert_eq!(gate.completed.load(Ordering::Acquire), 1);
    }

    #[test]
    fn eight_recorders_run_each_stamp_once() {
        use std::sync::atomic::AtomicUsize;
        let gate = HeapPassGate::new();
        let runs: Vec<_> = (0..2_000).map(|_| AtomicUsize::new(0)).collect();
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for (i, count) in runs.iter().enumerate() {
                        let stamp = i as u64 + 1;
                        let turn = match gate.turn(stamp, false) {
                            PassTurn::Owed => gate.turn(stamp, true),
                            other => other,
                        };
                        match turn {
                            PassTurn::Run(pass) => {
                                count.fetch_add(1, Ordering::Relaxed);
                                pass.finish();
                            }
                            PassTurn::Done => {}
                            PassTurn::Owed => panic!("unsettled debt"),
                        }
                        assert!(gate.completed.load(Ordering::Acquire) >= stamp);
                    }
                });
            }
        });
        assert!(runs.iter().all(|n| n.load(Ordering::Relaxed) == 1));
    }
}

/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Buffer views the pass looked at, and the host copies it refreshed.
pub(crate) static HEAP_PASS_VIEWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Of the views looked at, by what named them: the slot was written; a
/// release ended its view; the host copies of its memory changed; a pass
/// over every slot (a heap's first, or after more releases or changes than
/// their logs keep); in a diagnostics build, the sweep's share
/// (`SWEEP_PASSES`).
pub(crate) static HEAP_PASS_WHY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// What the sweep's looks found that none of the events had named
/// ([`Picks::unheard`]): a view that had ended; a view whose memory has no
/// copy any more; a copy where there was none; another copy; another range
/// of the same copy. While these stay 0 the events name every slot whose
/// answer changes, and the sweep finds nothing.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SWEEP_FOUND: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Passes in which the sweep comes round to every buffer view of the heap
/// once.
#[cfg(feature = "diagnostics")]
const SWEEP_PASSES: usize = 16;

/// What the pass over the buffer views shaders pick by index
/// ([`State::heap_buffers`]) keeps of a title slot from pass to pass.
struct Picked {
    /// The host copy the slot's view reads and the range `[from, to)` it
    /// reads there; none while its memory has no copy.
    copy: Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
    /// The title memory whose host copies decide `copy`
    /// (`descriptor::host::buffer_copy_watched`).
    watch: (u64, u64),
    /// The view table's entry the slot's record names, if it names one.
    entry: Option<u32>,
}

/// Three-tier interval index for `Picks::by_watch`.
///
/// Tier 0 (`small`, `len <= 64 KiB`) and Tier 1 (`med`, `len <= 4 MiB`) store
/// watches in `BTreeMap<(u64, u64), BTreeSet<u32>>` keyed by `(start, end)`
/// with a monotonic conservative upper bound on max watch length per tier.
/// Tier 2 (`large`, `len > 4 MiB`) stores oversized watches in a `FastMap`.
///
/// For any sorted disjoint `changes`, a watch `(w_start, w_end)` meets
/// `(c_start, c_end)` iff `w_start < c_end && w_end > c_start`. Since
/// `w_end - w_start <= max_len`, this implies `w_start >= c_start - max_len`,
/// turning an O(60,000) linear scan per frame into O(log N + K).
/// Compact inline slot set avoiding a heap allocation for the ~99% of
/// watched ranges / view-table entries referenced by a single heap slot.
enum WatchSlots {
    One(u32),
    Many(Vec<u32>),
}

impl WatchSlots {
    #[inline]
    fn insert(&mut self, slot: u32) {
        match self {
            WatchSlots::One(s) if *s == slot => {}
            WatchSlots::One(s) => *self = WatchSlots::Many(vec![*s, slot]),
            WatchSlots::Many(v) => {
                if !v.contains(&slot) {
                    v.push(slot);
                }
            }
        }
    }

    /// Removes `slot`; returns `true` when the set is now empty.
    #[inline]
    fn remove(&mut self, slot: u32) -> bool {
        match self {
            WatchSlots::One(s) => *s == slot,
            WatchSlots::Many(v) => {
                if let Some(pos) = v.iter().position(|&x| x == slot) {
                    v.swap_remove(pos);
                }
                if v.len() == 1 {
                    *self = WatchSlots::One(v[0]);
                    false
                } else {
                    v.is_empty()
                }
            }
        }
    }

    #[inline]
    fn extend_to(&self, out: &mut Vec<u32>) {
        match self {
            WatchSlots::One(s) => out.push(*s),
            WatchSlots::Many(v) => out.extend_from_slice(v),
        }
    }
}

#[derive(Default)]
struct WatchIndex {
    small: std::collections::BTreeMap<(u64, u64), WatchSlots>,
    max_small: u64,
    med: std::collections::BTreeMap<(u64, u64), WatchSlots>,
    max_med: u64,
    large: crate::host::FastMap<(u64, u64), WatchSlots>,
}

const WATCH_SMALL_MAX: u64 = 64 * 1024;
const WATCH_MED_MAX: u64 = 4 * 1024 * 1024;

impl WatchIndex {
    fn insert(&mut self, watch: (u64, u64), slot: u32) {
        let len = watch.1.saturating_sub(watch.0);
        if len <= WATCH_SMALL_MAX {
            if len > self.max_small {
                self.max_small = len;
            }
            match self.small.entry(watch) {
                std::collections::btree_map::Entry::Occupied(mut o) => o.get_mut().insert(slot),
                std::collections::btree_map::Entry::Vacant(v) => {
                    v.insert(WatchSlots::One(slot));
                }
            }
        } else if len <= WATCH_MED_MAX {
            if len > self.max_med {
                self.max_med = len;
            }
            match self.med.entry(watch) {
                std::collections::btree_map::Entry::Occupied(mut o) => o.get_mut().insert(slot),
                std::collections::btree_map::Entry::Vacant(v) => {
                    v.insert(WatchSlots::One(slot));
                }
            }
        } else {
            match self.large.entry(watch) {
                std::collections::hash_map::Entry::Occupied(mut o) => o.get_mut().insert(slot),
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert(WatchSlots::One(slot));
                }
            }
        }
    }

    fn remove(&mut self, watch: (u64, u64), slot: u32) {
        let len = watch.1.saturating_sub(watch.0);
        if len <= WATCH_SMALL_MAX {
            if let Some(at) = self.small.get_mut(&watch)
                && at.remove(slot)
            {
                self.small.remove(&watch);
            }
        } else if len <= WATCH_MED_MAX {
            if let Some(at) = self.med.get_mut(&watch)
                && at.remove(slot)
            {
                self.med.remove(&watch);
            }
        } else if let Some(at) = self.large.get_mut(&watch)
            && at.remove(slot)
        {
            self.large.remove(&watch);
        }
    }

    fn collect_meeting(&self, joined_changes: &[(u64, u64)], out: &mut Vec<u32>) {
        if !self.small.is_empty() {
            let max_len = self.max_small;
            for &(c_start, c_end) in joined_changes {
                if c_end == 0 {
                    continue;
                }
                let lo = c_start.saturating_sub(max_len);
                for (&(_w_start, w_end), at) in self.small.range((lo, 0)..(c_end, 0)) {
                    if w_end > c_start {
                        at.extend_to(out);
                    }
                }
            }
        }
        if !self.med.is_empty() {
            let max_len = self.max_med;
            for &(c_start, c_end) in joined_changes {
                if c_end == 0 {
                    continue;
                }
                let lo = c_start.saturating_sub(max_len);
                for (&(_w_start, w_end), at) in self.med.range((lo, 0)..(c_end, 0)) {
                    if w_end > c_start {
                        at.extend_to(out);
                    }
                }
            }
        }
        for (&watch, at) in &self.large {
            if meets(joined_changes, watch) {
                at.extend_to(out);
            }
        }
    }

    fn collect_meeting_linear(&self, joined_changes: &[(u64, u64)], out: &mut Vec<u32>) {
        for (&watch, at) in self.small.iter().chain(self.med.iter()).chain(self.large.iter()) {
            if meets(joined_changes, watch) {
                at.extend_to(out);
            }
        }
    }
}

/// Env var gate for optimized once-per-frame `heap_buffers` pass (default: on).
fn fast_heap_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_FAST_HEAP_PASS")
            .ok()
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
            .unwrap_or(true)
    })
}

/// Env var gate for shared copy-on-write `HeapHeldSet` snapshot in `heap_buffers`
/// + `HostList::refresh_heap_held` + `Touch::of` (default: on).
#[cfg(not(feature = "diagnostics"))]
fn heap_held_snap_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_HEAP_HELD_SNAP")
            .ok()
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
            .unwrap_or(true)
    })
}

/// The pass's slots of one host heap, with what names the ones to look at
/// again: a release by the entry of the view it ends, a change of host
/// copies by the memory it is told for.
pub(crate) struct Picks {
    #[cfg(test)]
    test_guard: Option<std::sync::Arc<()>>,
    passes: u64,
    /// The counts of copy changes (`descriptor::stage::seq`) and of ended
    /// views (`descriptor::ended_count`) the last pass began at.
    seq: u64,
    ended: u64,
    /// Where the sweep's next share begins.
    #[cfg(feature = "diagnostics")]
    cursor: u32,
    slots: crate::host::FastMap<u32, Picked>,
    /// Slots whose record names a view-table entry, keyed by `entry` for O(1) lookup.
    by_entry: crate::host::FastMap<u32, WatchSlots>,
    /// The slots of each watched range, indexed for O(log N + K) range queries.
    by_watch: WatchIndex,
    /// Per host copy that slots' views read (by the copy's address): what
    /// they read of it ([`Span`]). Kept as slots are taken and put, with
    /// `spans_vec` maintained incrementally in O(1) via `Span::vec_idx`.
    spans: crate::host::FastMap<usize, Span>,
    spans_vec: Vec<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
    /// Cached flat snapshot of all spans; cleared to `None` immediately on any
    /// invalidation so removed `Arc<Shadow>`s are dropped at once (#4726).
    spans_cache: Option<std::sync::Arc<Vec<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>>>,
    /// Sharded copy-on-write tracking for `owned` copies so `held_snapshot()`
    /// rebuilds only modified buckets (~1/64 of spans) on add/remove and does
    /// 1 `Arc::clone` when membership is unchanged.
    #[cfg(not(feature = "diagnostics"))]
    owned_buckets: [crate::host::FastMap<usize, std::sync::Arc<crate::shadow::Shadow>>; crate::host::HEAP_HELD_BUCKETS],
    #[cfg(not(feature = "diagnostics"))]
    dirty_buckets: u64,
    #[cfg(not(feature = "diagnostics"))]
    non_owned_dirty: bool,
    #[cfg(not(feature = "diagnostics"))]
    held_snap: Option<std::sync::Arc<crate::host::HeapHeldSet>>,
    /// The slots whose view reads a copy.
    views: u32,
}

#[allow(clippy::derivable_impls)]
impl Default for Picks {
    fn default() -> Self {
        Self {
            #[cfg(test)]
            test_guard: None,
            passes: 0,
            seq: 0,
            ended: 0,
            #[cfg(feature = "diagnostics")]
            cursor: 0,
            slots: Default::default(),
            by_entry: Default::default(),
            by_watch: Default::default(),
            spans: Default::default(),
            spans_vec: Vec::new(),
            spans_cache: None,
            #[cfg(not(feature = "diagnostics"))]
            owned_buckets: std::array::from_fn(|_| Default::default()),
            #[cfg(not(feature = "diagnostics"))]
            dirty_buckets: 0,
            #[cfg(not(feature = "diagnostics"))]
            non_owned_dirty: false,
            #[cfg(not(feature = "diagnostics"))]
            held_snap: None,
            views: 0,
        }
    }
}

thread_local! {
    static DEFER_HEAP_PASS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub fn set_defer_heap_pass(defer: bool) {
    DEFER_HEAP_PASS.with(|d| d.set(defer));
}

/// The views of [`Picks`]' slots that read one host copy: where they begin
/// and end in title memory, each with the number of views there. The span
/// they cover is from the lowest beginning to the highest end.
struct Span {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    from: std::collections::BTreeMap<u64, u32>,
    to: std::collections::BTreeMap<u64, u32>,
    /// Index of this span's entry in [`Picks::spans_vec`].
    vec_idx: usize,
}

/// Drops the per-heap buffer-view cache when a title descriptor heap's
/// `HostHeap` is destroyed (`crate::descriptor::Heap::drop`), before `host`
/// enters deferred fence retirement.
pub(crate) fn forget_heap(host: &crate::descriptor::host::HostHeap) {
    forget_picks_slot(host.picks());
}

fn forget_picks_slot(slot: &std::sync::Mutex<Option<Box<Picks>>>) {
    // Take `Box<Picks>` out under the lock and drop it outside so tens of
    // thousands of `Arc<Shadow>` releases do not hold the per-heap mutex.
    let gone = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
    drop(gone);
}

impl Picks {
    #[inline]
    fn insert_entry(&mut self, entry: u32, slot: u32) {
        match self.by_entry.entry(entry) {
            std::collections::hash_map::Entry::Occupied(mut o) => o.get_mut().insert(slot),
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(WatchSlots::One(slot));
            }
        }
    }

    #[inline]
    fn remove_entry(&mut self, entry: u32, slot: u32) {
        if let Some(at) = self.by_entry.get_mut(&entry)
            && at.remove(slot)
        {
            self.by_entry.remove(&entry);
        }
    }

    fn add_span_ref(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, from: u64, to: u64) {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if let Some(span) = self.spans.get_mut(&key) {
            *span.from.entry(from).or_default() += 1;
            *span.to.entry(to).or_default() += 1;
            let entry = &mut self.spans_vec[span.vec_idx];
            if from < entry.1 {
                entry.1 = from;
                #[cfg(not(feature = "diagnostics"))]
                if !shadow.only_held() {
                    self.non_owned_dirty = true;
                }
            }
            if to > entry.2 {
                entry.2 = to;
                #[cfg(not(feature = "diagnostics"))]
                if !shadow.only_held() {
                    self.non_owned_dirty = true;
                }
            }
        } else {
            let vec_idx = self.spans_vec.len();
            self.spans_vec.push((shadow.clone(), from, to));
            let mut span = Span {
                shadow: shadow.clone(),
                from: Default::default(),
                to: Default::default(),
                vec_idx,
            };
            span.from.insert(from, 1);
            span.to.insert(to, 1);
            self.spans.insert(key, span);
            #[cfg(not(feature = "diagnostics"))]
            if shadow.only_held() {
                let b = crate::host::heap_held_bucket(key);
                self.owned_buckets[b].insert(key, shadow.clone());
                self.dirty_buckets |= 1u64 << b;
            } else {
                self.non_owned_dirty = true;
            }
        }
        self.views += 1;
        self.spans_cache = None;
    }

    fn remove_span_ref(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, from: u64, to: u64) {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let mut removed_idx = None;
        if let Some(span) = self.spans.get_mut(&key) {
            for (ends, at) in [(&mut span.from, from), (&mut span.to, to)] {
                if let Some(n) = ends.get_mut(&at) {
                    *n -= 1;
                    if *n == 0 {
                        ends.remove(&at);
                    }
                }
            }
            if span.from.is_empty() {
                removed_idx = Some(span.vec_idx);
                self.spans.remove(&key);
                #[cfg(not(feature = "diagnostics"))]
                if shadow.only_held() {
                    let b = crate::host::heap_held_bucket(key);
                    self.owned_buckets[b].remove(&key);
                    self.dirty_buckets |= 1u64 << b;
                } else {
                    self.non_owned_dirty = true;
                }
            } else {
                let new_from = *span.from.keys().next().unwrap();
                let new_to = *span.to.keys().next_back().unwrap();
                let entry = &mut self.spans_vec[span.vec_idx];
                if entry.1 != new_from || entry.2 != new_to {
                    entry.1 = new_from;
                    entry.2 = new_to;
                    #[cfg(not(feature = "diagnostics"))]
                    if !shadow.only_held() {
                        self.non_owned_dirty = true;
                    }
                }
            }
            self.views -= 1;
            self.spans_cache = None;
        }
        if let Some(idx) = removed_idx {
            self.spans_vec.swap_remove(idx);
            if idx < self.spans_vec.len() {
                let moved_key = std::sync::Arc::as_ptr(&self.spans_vec[idx].0) as usize;
                if let Some(moved) = self.spans.get_mut(&moved_key) {
                    moved.vec_idx = idx;
                }
            }
        }
    }

    #[cfg(not(feature = "diagnostics"))]
    fn replace(&mut self, slot: u32, picked: Option<Picked>) {
        let Some(new) = picked else {
            self.take(slot);
            return;
        };
        if !self.slots.contains_key(&slot) {
            self.put(slot, new);
            return;
        }
        // In-place field-by-field diff: avoid touching unchanged indices or
        // tearing down/rebuilding `spans` when the same `Shadow` only shifts range.
        let old = self.slots.get_mut(&slot).unwrap();
        let old_entry = old.entry;
        let old_watch = old.watch;
        let same_copy = match (&old.copy, &new.copy) {
            (None, None) => true,
            (Some((sa, fa, ta)), Some((sb, fb, tb))) => {
                std::sync::Arc::ptr_eq(sa, sb) && fa == fb && ta == tb
            }
            _ => false,
        };
        if old_entry == new.entry && old_watch == new.watch && same_copy {
            return;
        }
        let old_copy = if same_copy { None } else { old.copy.take() };
        let new_copy_action = if same_copy {
            None
        } else {
            new.copy.as_ref().map(|(s, f, t)| (s.clone(), *f, *t))
        };
        old.entry = new.entry;
        old.watch = new.watch;
        if !same_copy {
            old.copy = new.copy;
        }
        if old_entry != new.entry {
            if let Some(e) = old_entry {
                self.remove_entry(e, slot);
            }
            if let Some(e) = new.entry {
                self.insert_entry(e, slot);
            }
        }
        if old_watch != new.watch {
            self.by_watch.remove(old_watch, slot);
            self.by_watch.insert(new.watch, slot);
        }
        if !same_copy {
            match (old_copy, new_copy_action) {
                (Some((sa, fa, ta)), Some((sb, fb, tb))) if std::sync::Arc::ptr_eq(&sa, &sb) => {
                    let key = std::sync::Arc::as_ptr(&sa) as usize;
                    if let Some(span) = self.spans.get_mut(&key) {
                        if fa != fb {
                            if let Some(n) = span.from.get_mut(&fa) {
                                *n -= 1;
                                if *n == 0 {
                                    span.from.remove(&fa);
                                }
                            }
                            *span.from.entry(fb).or_default() += 1;
                        }
                        if ta != tb {
                            if let Some(n) = span.to.get_mut(&ta) {
                                *n -= 1;
                                if *n == 0 {
                                    span.to.remove(&ta);
                                }
                            }
                            *span.to.entry(tb).or_default() += 1;
                        }
                        let new_from = *span.from.keys().next().unwrap();
                        let new_to = *span.to.keys().next_back().unwrap();
                        let entry = &mut self.spans_vec[span.vec_idx];
                        if entry.1 != new_from || entry.2 != new_to {
                            entry.1 = new_from;
                            entry.2 = new_to;
                            if !sa.only_held() {
                                self.non_owned_dirty = true;
                            }
                        }
                        self.spans_cache = None;
                    }
                }
                (old_c, new_c) => {
                    if let Some((sa, fa, ta)) = old_c {
                        self.remove_span_ref(&sa, fa, ta);
                    }
                    if let Some((sb, fb, tb)) = new_c {
                        self.add_span_ref(&sb, fb, tb);
                    }
                }
            }
        }
    }

    #[cfg(not(feature = "diagnostics"))]
    fn held_snapshot(&mut self) -> std::sync::Arc<crate::host::HeapHeldSet> {
        use crate::host::{HEAP_HELD_BUCKETS, HeapHeldBucket, HeapHeldSet};
        use std::sync::Arc;
        if let Some(snap) = &self.held_snap
            && self.dirty_buckets == 0
            && !self.non_owned_dirty
        {
            return Arc::clone(snap);
        }
        let mut buckets: [Arc<HeapHeldBucket>; HEAP_HELD_BUCKETS] = match &self.held_snap {
            Some(prev) => prev.buckets.clone(),
            None => {
                self.dirty_buckets = u64::MAX;
                self.non_owned_dirty = true;
                std::array::from_fn(|_| Arc::new(HeapHeldBucket::default()))
            }
        };
        let mut dirty = self.dirty_buckets;
        while dirty != 0 {
            let b = dirty.trailing_zeros() as usize;
            dirty &= dirty - 1;
            let src = &self.owned_buckets[b];
            let mut bucket = HeapHeldBucket {
                shadows: Vec::with_capacity(src.len()),
                keys: crate::host::FastSet::with_capacity_and_hasher(src.len(), Default::default()),
                uploaded: Vec::new(),
            };
            for (&k, shadow) in src {
                bucket.keys.insert(k);
                bucket.shadows.push(shadow.clone());
                if let Some(obj) = shadow.uploaded_object() {
                    bucket.uploaded.push(obj.clone());
                }
            }
            buckets[b] = Arc::new(bucket);
        }
        let non_owned = if self.non_owned_dirty {
            self.spans_vec
                .iter()
                .filter(|(s, ..)| !s.only_held())
                .map(|(s, f, t)| (s.clone(), *f, *t))
                .collect()
        } else {
            self.held_snap.as_ref().map_or_else(Vec::new, |s| s.non_owned.clone())
        };
        let has_uploaded = buckets.iter().any(|b| !b.uploaded.is_empty());
        let total_owned = buckets.iter().map(|b| b.keys.len()).sum();
        let snap = Arc::new(HeapHeldSet {
            buckets,
            non_owned,
            has_uploaded,
            total_owned,
        });
        self.dirty_buckets = 0;
        self.non_owned_dirty = false;
        self.held_snap = Some(Arc::clone(&snap));
        snap
    }

    fn take(&mut self, slot: u32) -> Option<Picked> {
        let was = self.slots.remove(&slot)?;
        if let Some(entry) = was.entry {
            self.remove_entry(entry, slot);
        }
        if let Some((shadow, from, to)) = &was.copy {
            self.remove_span_ref(shadow, *from, *to);
        }
        self.by_watch.remove(was.watch, slot);
        Some(was)
    }

    fn put(&mut self, slot: u32, picked: Picked) {
        if let Some(entry) = picked.entry {
            self.insert_entry(entry, slot);
        }
        if let Some((shadow, from, to)) = &picked.copy {
            self.add_span_ref(shadow, *from, *to);
        }
        self.by_watch.insert(picked.watch, slot);
        self.slots.insert(slot, picked);
    }

    /// What a look at a slot no event named found changed, as an index of
    /// [`HEAP_SWEEP_FOUND`]: `before` and `now` what was kept of the slot
    /// and what is, `alive` whether its record names a view now.
    #[cfg(feature = "diagnostics")]
    fn unheard(before: Option<&Picked>, alive: bool, now: Option<&Picked>) -> Option<usize> {
        let had = before.and_then(|p| p.copy.as_ref());
        let has = now.and_then(|p| p.copy.as_ref());
        match (had, has) {
            (_, None) if before.is_some() && !alive => Some(0),
            (Some(_), None) => Some(1),
            (None, Some(_)) => Some(2),
            (Some(a), Some(b)) if !std::sync::Arc::ptr_eq(&a.0, &b.0) => Some(3),
            (Some(a), Some(b)) if (a.1, a.2) != (b.1, b.2) => Some(4),
            _ => None,
        }
    }
}

/// `ranges` in order, those that meet joined.
fn joined(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        match out.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => out.push((start, end)),
        }
    }
    out
}

/// Whether one of the ranges of [`joined`] meets `[start, end)`.
fn meets(joined: &[(u64, u64)], (start, end): (u64, u64)) -> bool {
    // The first that ends past `start`: they are apart, so in order by
    // their ends too.
    let k = joined.partition_point(|r| r.1 <= start);
    joined.get(k).is_some_and(|r| r.0 < end)
}
static DROPPED: PaddedU64 = PaddedU64(AtomicU64::new(0));
static DROPPED_TOTAL: PaddedU64 = PaddedU64(AtomicU64::new(0));

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: PaddedU64 = PaddedU64(AtomicU64::new(0));

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.0.load(Ordering::Relaxed)
}

/// The host address of a root constant buffer view: its buffer's host
/// copy, or for a constant buffer not 256-byte aligned there (the console
/// needs 16) a copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end).
///
/// `size`: what the engine's setter stored for the view (0: nothing).
fn root_view(list: &HostList, memo: &mut Memo, address: u64, size: u64) -> Option<u64> {
    // A root view at a null address: a buffer of zeros, what a null view
    // reads, and no copy of the memory from 0 on.
    if crate::shadow::in_null_page(address) {
        return null_zero_gpu_va();
    }
    let shadow = memo.find(address, 1, Asker::RootCbv)?;
    let len = shadow.left(address).min(1 << 16);
    let gpu = shadow.gpu(address);
    // Who asks: with the engine's size, it is what the reader may read.
    let ask = if size != 0 { Ask::sized(Who::RootCbv, size) } else { Ask::sizeless(Who::RootCbv) };
    if gpu % 256 == 0 {
        shadow.refresh(list, address, len, ask);
        return Some(gpu);
    }
    // Memory the GPU owns: from its host copy, on the card where the list
    // stands.
    if shadow.owned() {
        shadow.refresh(list, address, len, ask);
        if let Some(gpu) = list.card_constants(shadow, address, len) {
            crate::host::CARD_CONSTANTS[6].fetch_add(1, Ordering::Relaxed);
            return Some(gpu);
        }
        crate::regions::refused(crate::regions::Refused::Constants, address as usize, len as usize);
    }
    let (gpu, to) = list.scratch(len)?;
    list.defer_fill(to, address as *const u8, len as usize, crate::host::StepFrom::FillRoot);
    Some(gpu)
}

/// Allocates a single dynamic descriptor slot from a list's batched reserve.
fn take_single(
    singles: &mut ((usize, u64), Vec<u32>),
    dynamic: &mut Vec<((usize, u64), u32, u32)>,
    heap_key: usize,
    host: &crate::descriptor::host::HostHeap,
) -> Option<u32> {
    let heap = (heap_key, host.paging_id());
    if singles.0 != heap {
        *singles = (heap, Vec::new());
    }
    if let Some(index) = singles.1.pop() {
        return Some(index);
    }
    let (first, n) = match host.dynamic(SINGLES_AT_ONCE) {
        Some(first) => (first, SINGLES_AT_ONCE),
        None => (host.dynamic(1)?, 1),
    };
    dynamic.push((heap, first, n));
    #[cfg(feature = "diagnostics")]
    crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::LIST_SINGLES, u64::from(n));
    singles.1.extend((first + 1..first + n).rev());
    Some(first)
}

fn shadow_bias(s: &crate::shadow::Shadow, address: u64) -> u32 {
    (s.buffer_offset(address) & 15) as u32
}

/// The user-data dword `USER_VIEW_BIAS` of the root view at `slot` of
/// `roots`: the bytes it begins past 16 in the host copy `bias_of` gives for
/// its address (`State::root_uav`, `State::root_srv`), or in a block
/// of `blocks` the list handed out (on 16 bytes in title memory and in the
/// list's upload memory alike).
/// shortcut: found again here, not taken from the list's slot.
fn view_bias(
    roots: &[Root],
    blocks: &[UploadBlock],
    slot: u8,
    bias_of: impl FnOnce(u64) -> Option<u32>,
) -> u32 {
    let Some(&Root::View(address, _)) = roots.get(usize::from(slot)) else {
        return 0;
    };
    if blocks.iter().any(|b| b.start <= address && address - b.start < b.len) {
        return (address & 15) as u32;
    }
    bias_of(address).unwrap_or(0)
}

/// Brings a root shader resource view at `address` in `shadow` up to date
/// for a draw: with a `size` from the engine's setter (`crate::rootsize`)
/// that many bytes, copied whole at submission with nothing asked of the
/// guards (`Shadow::refresh_exact`); without one `len` bytes from there,
/// as root views always were. Counted either way (diagnostics).
fn refresh_root_srv(list: &HostList, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: u64, size: u64, len: u64) {
    let left = shadow.left(address);
    if size != 0 {
        let len = size.min(left);
        #[cfg(feature = "diagnostics")]
        {
            crate::rootsize::used(false, address, size, len, left);
            crate::finals::view_bound(address as usize, len as usize);
        }
        shadow.refresh_exact(list, address, len, Ask::sized(Who::RootSrvSized, size));
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::rootsize::used(false, address, size, len, left);
    shadow.refresh(list, address, len, Ask::sizeless(Who::RootSrv));
}

#[inline(never)]
fn null_zero_gpu_va() -> Option<u64> {
    crate::shadow::zeros()
}

/// Binds host address `gpu` as the root SRV at `param`, or with none the
/// buffer of zeros (`crate::shadow::zeros`): what a null view reads. False
/// if there is nothing to bind.
fn root_srv_at(sent: &mut Sent, list: &HostList, gpu: Option<u64>, param: u32, compute: bool) -> bool {
    let Some(gpu) = gpu.or_else(null_zero_gpu_va) else {
        return false;
    };
    // SAFETY: an open list; the address is in a buffer the list holds, or
    // in the buffer of zeros, which lives as long as the process.
    unsafe { sent.set(list, compute, param, Arg::Srv, gpu) };
    true
}

/// A kind of root argument a bind sends a host list ([`Sent`]).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Arg {
    Srv = 1,
    Cbv,
    Uav,
    Table,
    Constants,
}

/// One root parameter's argument as the host list has it.
#[derive(Default)]
struct Had {
    /// 0 while not known, else the [`Arg`].
    kind: u8,
    /// A view's address or a table's handle.
    value: u64,
    /// A block of constants.
    words: Vec<u32>,
}

/// The root arguments the host list has, by bind point (graphics, compute)
/// and root parameter, as the binds sent them under the root signature set
/// there ([`State::host_roots`]): a bind sends an argument only if it is
/// another than the list has. A list keeps its root arguments from draw to
/// draw while the root signature stays, and vkd3d-proton does not compare
/// them: every set marks its parameter dirty, and the next draw sends the
/// driver what is dirty (the constants, the tables' offsets, the root
/// descriptors), equal or not.
///
/// Known from the root signature's set on ([`Sent::begin`]). Whatever else
/// sets root arguments on the list, a pass of the layer's, sets its own
/// root signature for them, after which the next bind sets the pipeline's
/// again (`State::host_compute_lost`, `State::set_again`). A dword written
/// alone into a block of constants leaves the block not known
/// ([`Sent::forget`]).
#[derive(Default)]
struct Sent {
    had: [Vec<Had>; 2],
    fast: Option<Box<v2_bind::FastSent>>,
    legacy_epochs: Option<Box<([(u64, u64, u64); 2], [u64; 2], [u64; 2])>>,
}

#[cfg(test)]
thread_local! {
    static LEGACY_ELISIONS: std::cell::Cell<v2_bind::Elisions> = std::cell::Cell::new(Default::default());
}

#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RootEvent {
    Cbv(u32, u64),
    Constants(u32, usize, Vec<u32>),
    Mesh,
}

#[cfg(test)]
thread_local! {
    static ROOT_EVENTS: std::cell::RefCell<Option<Vec<RootEvent>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn note_root_event(event: impl FnOnce() -> RootEvent) {
    ROOT_EVENTS.with_borrow_mut(|events| {
        if let Some(events) = events {
            events.push(event());
        }
    });
}

#[cfg(test)]
fn root_events_during(record: impl FnOnce()) -> Vec<RootEvent> {
    ROOT_EVENTS.set(Some(Vec::new()));
    record();
    ROOT_EVENTS.take().unwrap()
}

#[cfg(test)]
fn note_legacy_elision(update: impl FnOnce(&mut v2_bind::Elisions)) {
    let mut counts = LEGACY_ELISIONS.get();
    update(&mut counts);
    LEGACY_ELISIONS.set(counts);
}

impl Sent {
    fn fast_mut(&mut self) -> Option<&mut v2_bind::FastSent> {
        if v2_bind::enabled() {
            #[cfg(test)]
            for point in &mut self.had {
                point.iter_mut().for_each(|h| h.kind = 0);
            }
            Some(self.fast.get_or_insert_with(|| Box::new(v2_bind::FastSent::new())))
        } else {
            #[cfg(test)]
            if let Some(fast) = self.fast.as_deref_mut() {
                fast.invalidate_all();
            }
            None
        }
    }

    /// A root signature was set at the bind point: none of its arguments is
    /// known.
    fn begin(&mut self, compute: bool) {
        if let Some(fast) = self.fast_mut() {
            fast.begin(compute);
        } else {
            let bp = usize::from(compute);
            self.had[bp].iter_mut().for_each(|h| h.kind = 0);
            if let Some(ep) = self.legacy_epochs.as_deref_mut() {
                ep.0[bp] = (0, 0, 0);
                ep.1[bp] = 0;
                ep.2[bp] = 0;
            }
        }
    }

    fn begin_at(&mut self, compute: bool, epochs: (u64, u64, u64)) {
        if let Some(fast) = self.fast_mut() {
            fast.begin_at(compute, epochs);
        } else {
            let bp = usize::from(compute);
            self.had[bp].iter_mut().for_each(|h| h.kind = 0);
            let ep = self.legacy_epochs.get_or_insert_with(|| Box::new(([(0, 0, 0); 2], [0; 2], [0; 2])));
            ep.0[bp] = epochs;
            ep.1[bp] = 0;
            ep.2[bp] = 0;
        }
    }

    fn sync_epochs(
        &mut self,
        compute: bool,
        epochs: (u64, u64, u64),
        static_data_params: u64,
        rtas_params: u64,
    ) {
        if let Some(fast) = self.fast_mut() {
            fast.sync_epochs(compute, epochs, static_data_params, rtas_params);
        } else {
            let bp = usize::from(compute);
            let ep = self.legacy_epochs.get_or_insert_with(|| Box::new(([(0, 0, 0); 2], [0; 2], [0; 2])));
            if ep.0[bp].0 != epochs.0 {
                if ep.0[bp].0 == 0 {
                    ep.0[bp] = epochs;
                } else {
                    self.had[bp].iter_mut().for_each(|h| h.kind = 0);
                    ep.0[bp] = epochs;
                    ep.1[bp] = 0;
                    ep.2[bp] = 0;
                    return;
                }
            } else {
                if ep.0[bp].1 != epochs.1 {
                    ep.1[bp] = u64::MAX;
                }
                if ep.0[bp].2 != epochs.2 {
                    ep.2[bp] = u64::MAX;
                }
                ep.0[bp] = epochs;
            }
            let stale_static = ep.1[bp] & static_data_params;
            ep.1[bp] &= !stale_static;
            let stale_rt = ep.2[bp] & rtas_params;
            ep.2[bp] &= !stale_rt;
            let mut stale = stale_static | stale_rt;
            while stale != 0 {
                let param = stale.trailing_zeros() as usize;
                stale &= stale - 1;
                if let Some(h) = self.had[bp].get_mut(param) {
                    h.kind = 0;
                }
            }
        }
    }

    fn invalidate_all(&mut self) {
        if let Some(fast) = self.fast.as_deref_mut() {
            fast.invalidate_all();
        }
        for point in &mut self.had {
            point.iter_mut().for_each(|h| h.kind = 0);
        }
        if let Some(ep) = self.legacy_epochs.as_deref_mut() {
            *ep = ([(0, 0, 0); 2], [0; 2], [0; 2]);
        }
    }

    fn current_cbv(&self, list: &HostList, compute: bool, param: u32) -> Option<u64> {
        if v2_bind::enabled() {
            return self.fast.as_deref()?.current_cbv(compute, param, Arg::Cbv as u8, list.root_data_epoch());
        }
        self.had[usize::from(compute)]
            .get(param as usize)
            .filter(|h| h.kind == Arg::Cbv as u8)
            .map(|h| h.value)
    }

    fn forget(&mut self, compute: bool, param: u32) {
        if let Some(fast) = self.fast_mut() {
            fast.forget(compute, param, Arg::Constants as u8);
        } else if let Some(h) = self.had[usize::from(compute)].get_mut(param as usize) {
            h.kind = 0;
        }
    }

    fn track_constants(&mut self, compute: bool, param: u32, values: &[u32]) -> Option<(usize, usize)> {
        if let Some(fast) = self.fast_mut() {
            fast.check_and_update_constants(compute, param, Arg::Constants as u8, values)
        } else {
            let had = self.at(compute, param);
            let prev = (had.kind == Arg::Constants as u8).then_some(had.words.as_slice());
            let span = constant_span(prev, values);
            if span.is_empty() {
                #[cfg(test)]
                if !values.is_empty() {
                    note_legacy_elision(|counts| counts.constants += 1);
                }
                None
            } else {
                if had.kind == Arg::Constants as u8 && had.words.len() == values.len() {
                    had.words[span.clone()].copy_from_slice(&values[span.clone()]);
                } else {
                    had.kind = Arg::Constants as u8;
                    had.words.clear();
                    had.words.extend_from_slice(values);
                }
                Some((span.start, span.len()))
            }
        }
    }

    fn at(&mut self, compute: bool, param: u32) -> &mut Had {
        let had = &mut self.had[usize::from(compute)];
        if had.len() <= param as usize {
            had.resize_with(param as usize + 1, Had::default);
        }
        &mut had[param as usize]
    }

    /// Sets the view at address `value`, or the table at handle `value`, at
    /// root parameter `param`, unless the list has it there.
    ///
    /// # Safety
    /// An open list with the root signature of `param` set; the address is
    /// in memory that lives until the list has run, the handle in the bound
    /// heap.
    unsafe fn set(&mut self, list: &HostList, compute: bool, param: u32, kind: Arg, value: u64) {
        unsafe { self.emit_set(list, compute, param, kind, value); }
    }

    // Same safety contract. The PC recorder also counts skipped calls.
    unsafe fn emit_set(&mut self, list: &HostList, compute: bool, param: u32, kind: Arg, value: u64) -> bool {
        use crate::tablefill::{N, add};
        let table = kind == Arg::Table;
        let emit = if let Some(fast) = self.fast_mut() {
            if !fast.gpu_writes_seen(list.root_data_epoch()) {
                list.with_root_data_writes(|log, writes| fast.sync_gpu_writes(log, writes, Arg::Cbv as u8));
            }
            fast.check_and_update_slot(compute, param, kind as u8, value)
        } else {
            let had = self.at(compute, param);
            let next = (kind as u8, value);
            let emit = (had.kind, had.value) != next;
            #[cfg(test)]
            if !emit {
                note_legacy_elision(|counts| counts.slots += 1);
            }
            (had.kind, had.value) = next;
            emit
        };
        if !emit {
            add(if table { N::RootTablesSame } else { N::RootViewsSame }, 1);
            return false;
        }
        add(if table { N::RootTables } else { N::RootViews }, 1);
        let l = list.resource_free_commands();
        // SAFETY: the caller's.
        unsafe {
            match (kind, compute) {
                (Arg::Srv, false) => l.SetGraphicsRootShaderResourceView(param, value),
                (Arg::Srv, true) => l.SetComputeRootShaderResourceView(param, value),
                (Arg::Cbv, false) => {
                    crate::pipeline::gfx_canon::cbv_sent();
                    #[cfg(test)]
                    note_root_event(|| RootEvent::Cbv(param, value));
                    l.SetGraphicsRootConstantBufferView(param, value);
                }
                (Arg::Cbv, true) => l.SetComputeRootConstantBufferView(param, value),
                (Arg::Uav, false) => l.SetGraphicsRootUnorderedAccessView(param, value),
                (Arg::Uav, true) => l.SetComputeRootUnorderedAccessView(param, value),
                (Arg::Table, false) => l.SetGraphicsRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value }),
                (Arg::Table, true) => l.SetComputeRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value }),
                (Arg::Constants, _) => unreachable!("constants are set whole (Sent::constants)"),
            }
        }
        true
    }

    /// Sets the constants `values`, the whole of root parameter `param`,
    /// unless the list has them there.
    ///
    /// # Safety
    /// An open list with the root signature of `param` set; `values` covers
    /// the parameter.
    unsafe fn constants(&mut self, list: &HostList, compute: bool, param: u32, values: &[u32]) {
        unsafe { self.emit_constants(list, compute, param, values); }
    }

    // Same safety contract. The PC recorder also counts skipped calls.
    unsafe fn emit_constants(&mut self, list: &HostList, compute: bool, param: u32, values: &[u32]) -> bool {
        use crate::tablefill::{N, add};
        let changed = self.track_constants(compute, param, values);
        let Some((start, count)) = changed else {
            add(N::RootConstantsSame, 1);
            return false;
        };
        add(N::RootConstants, 1);
        let l = list.resource_free_commands();
        let count = count as u32;
        let dest_offset = start as u32;
        // SAFETY: the caller's; the changed span lies within `values`.
        unsafe {
            let ptr = values.as_ptr().add(start).cast();
            if compute {
                l.SetComputeRoot32BitConstants(param, count, ptr, dest_offset);
            } else {
                #[cfg(test)]
                note_root_event(|| RootEvent::Constants(param, start, values[start..start + count as usize].to_vec()));
                l.SetGraphicsRoot32BitConstants(param, count, ptr, dest_offset);
            }
        }
        true
    }

    /// Overwrites a single 32-bit root constant dword at `index` of `param`, keeping
    /// dedup state consistent with the command list without disturbing `Sent::constants`.
    ///
    /// # Safety
    /// An open list with the root signature of `param` set; `index` is within `param`'s dwords.
    #[cold]
    #[inline(never)]
    unsafe fn patch_constant_dword(
        &mut self,
        list: &HostList,
        compute: bool,
        param: u32,
        index: u32,
        value: u32,
    ) {
        use crate::tablefill::{N, add};
        let emit = if let Some(fast) = self.fast_mut() {
            fast.patch_constant_dword(compute, param, Arg::Constants as u8, index, value)
        } else {
            let had = self.at(compute, param);
            let idx = index as usize;
            if had.kind == Arg::Constants as u8 && idx < had.words.len() {
                if had.words[idx] == value {
                    #[cfg(test)]
                    note_legacy_elision(|counts| counts.constants += 1);
                    false
                } else {
                    had.words[idx] = value;
                    true
                }
            } else {
                had.kind = 0;
                true
            }
        };
        if !emit {
            add(N::RootConstantsSame, 1);
            return;
        }
        add(N::RootConstants, 1);
        let l = list.list();
        // SAFETY: the caller's; `value` is a live u32 for `index`.
        unsafe {
            let ptr = (&raw const value).cast();
            if compute {
                l.SetComputeRoot32BitConstants(param, 1, ptr, index);
            } else {
                l.SetGraphicsRoot32BitConstants(param, 1, ptr, index);
            }
        }
    }
}

#[cold]
#[inline(never)]
fn warn_once(done: &std::sync::atomic::AtomicBool, once: &std::sync::Once, f: impl FnOnce()) {
    once.call_once(f);
    done.store(true, Ordering::Relaxed);
}

#[inline(always)]
fn check_warn_once(done: &std::sync::atomic::AtomicBool, once: &std::sync::Once, f: impl FnOnce()) {
    if !done.load(Ordering::Relaxed) {
        warn_once(done, once, f);
    }
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        static ONCE: std::sync::Once = std::sync::Once::new();
        check_warn_once(&DONE, &ONCE, || tracing::warn!($($arg)*));
    }};
}

pub(crate) mod mesh_batch;
pub mod mesh_contract;
pub(crate) mod pc_pass;
pub(crate) use pc_pass::{NATIVE_FLUSH_WORDS, native_free_horizon, native_free_ticket, native_view_tracker};

/// The scratch (or vertex-range) size `rects * factor * stride`, refusing
/// overflow instead of wrapping: a wrapped size would hand the GPU a tiny
/// buffer for a huge draw.
fn rects_scratch_len(rects: u64, factor: u64, stride: u64) -> Option<u64> {
    rects.checked_mul(factor)?.checked_mul(stride)
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

#[inline]
fn select_table_picks<'a>(
    plan: &'a TablePlan,
    use_provenance: bool,
    selected: &'a mut Vec<u32>,
    mut user_constant: impl FnMut(&larp_shader::resource::RootIndexedView) -> u32,
) -> &'a [u32] {
    let base_picks = if use_provenance { &plan.halves_with_provenance } else { &plan.halves };
    if plan.indexed.is_empty() && base_picks.last().is_none_or(|&k| k < LIST_MOST) {
        return base_picks;
    }
    selected.clear();
    selected.extend(plan.indexed.iter().map(|index| {
        let constant = user_constant(index);
        // The shader adds i32 byte offsets and shifts by 5.
        index.byte_offset.wrapping_add(constant << index.shift) / 32
    }));
    selected.extend_from_slice(base_picks);
    if !plan.indexed.is_empty() {
        selected.sort_unstable();
    }
    selected.dedup();
    if selected.last().is_some_and(|&k| k >= LIST_MOST) {
        let slot = plan.slot;
        once!(slot, "table entry: one selected past the most a list holds is not written");
        selected.retain(|&k| k < LIST_MOST);
    }
    selected
}

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        self.clear();
        self.pipeline = pipeline as usize;
        self.sun_seed = crate::rr_sun::recording_seed();
    }

    #[cfg(test)]
    pub(crate) fn seed_word(&self) -> u32 {
        self.host_word(true, larp_shader_abi::emit::sites::sun_shadows_abi::USER_SUN_SEED, 0, 0, None)
    }

    pub(crate) fn set_sun_seed(&mut self, seed: u32) {
        self.sun_seed = seed;
    }

    #[inline]
    pub(crate) fn pane_noise(&self) -> Option<&crate::rrhit::PaneNoise> {
        self.pane.as_deref().filter(|noise| noise.pipeline == self.pipeline && noise.open())
    }

    pub(crate) fn enter_pane(&mut self, noise: std::sync::Arc<crate::rrhit::PaneNoise>) {
        self.pane = Some(noise);
    }

    pub(crate) fn leave_pane(&mut self, noise: &std::sync::Arc<crate::rrhit::PaneNoise>) {
        self.pane.take_if(|pane| std::sync::Arc::ptr_eq(pane, noise));
    }

    /// What dropping it and taking `State::default()` did, keeping the
    /// containers' capacity (`crate::host::Reuse`): the dynamic slots given
    /// back first, as [`Drop`] does, then each field in the order of its
    /// declaration, the order they were dropped in (what the slots showed,
    /// `held`, the state's place in the order of lists and the root slots'
    /// copies, goes after the slots).
    #[inline(never)]
    pub(crate) fn clear(&mut self) {
        use crate::host::Reuse;
        let State {
            hud_radar_group,
            half_target,
            null_flat_word,
            null_flat_gpu,
            promo_deltas,
            promo_deltas_wide,
            promo_kept,
            promo_fast_use_at: _,
            pipeline,
            sun_seed,
            pane,
            heaps,
            graphics,
            compute,
            vertex,
            vertex_end,
            index,
            targets,
            depth,
            fixed_state_owed,
            depth_native,
            private_depth_bound,
            targets_key,
            depth_state,
            targets_noted,
            topology,
            topology_set,
            target_handles,
            depth_handle,
            targets_set,
            target_views,
            depth_view,
            viewports,
            scissors,
            blend,
            stencil,
            depth_bounds,
            quad_mask,
            quad_classed,
            quad_bits,
            #[cfg(feature = "diagnostics")]
            quad_unused,
            #[cfg(feature = "diagnostics")]
            views,
            host_pipeline,
            host_depth_bias,
            host_roots,
            sent,
            host_heaps,
            host_view_heap_id,
            view_heap_id,
            heap_tables,
            dynamic,
            held,
            live,
            seen,
            stand_records,
            const_raw_srv,
            root_uav_slots,
            table_slots,
            persistent,
            built_pool,
            lent,
            singles,
            list_views,
            nvapi_views,
            static_view_tables,
            byte_views,
            own_cache_list,
            own_table_cache,
            tables_gone,
            transient_tables,
            transient_tables_v2,
            upload_blocks,
            part,
            scratch_lease,
            scratch,
            memo,
            input_vertex,
            input_index,
            input_copies,
            host_input,
            local_drawn,
            local_dispatched,
            consts_gen,
            bind_cache,
            heap_pass_owed,
            heap_pass_heap,
            rect_indirect_cache,
            pc,
            native,
            frozen,
        } = self;
        if let Some(pc) = pc {
            pc.leave_list();
        }
        if let Some(native) = native {
            native.leave_list();
        }
        if let Some(frozen) = frozen {
            frozen.forget();
        }
        if *local_drawn != 0 {
            DRAWN.0.fetch_add(*local_drawn, Ordering::Relaxed);
            *local_drawn = 0;
        }
        if *local_dispatched != 0 {
            DISPATCHED.0.fetch_add(*local_dispatched, Ordering::Relaxed);
            *local_dispatched = 0;
        }
        for &(heap, first, n) in dynamic.iter() {
            crate::descriptor::release_dynamic(heap, first, n);
        }
        *hud_radar_group = 0;
        *half_target = false;
        *null_flat_word = 0;
        *null_flat_gpu = 0;
        *promo_deltas = 0;
        *promo_deltas_wide = [0; 4];
        *promo_kept = KeepCache::default();
        *pipeline = 0;
        *sun_seed = 0;
        *pane = None;
        *heaps = [0; 2];
        graphics.reuse();
        compute.reuse();
        vertex[..usize::from(*vertex_end)].fill(VertexView::default());
        *vertex_end = 0;
        *index = IndexView::default();
        targets.reuse();
        *depth = 0;
        *fixed_state_owed = false;
        *depth_native = 0;
        *private_depth_bound = false;
        *targets_key = 0;
        *depth_state = 0;
        *targets_noted = None;
        *topology = 0;
        *topology_set = false;
        target_handles.reuse();
        *depth_handle = 0;
        *targets_set = false;
        target_views.reuse();
        *depth_view = None;
        viewports.reuse();
        scissors.reuse();
        *blend = None;
        *stencil = None;
        *depth_bounds = None;
        *quad_mask = None;
        *quad_classed = None;
        *quad_bits = 0;
        #[cfg(feature = "diagnostics")]
        {
            *quad_unused = false;
        }
        #[cfg(feature = "diagnostics")]
        if let Some(views) = views.as_deref_mut() {
            views.reuse();
        }
        *host_pipeline = 0;
        *host_depth_bias = None;
        *host_roots = [0; 2];
        sent.invalidate_all();
        *host_heaps = [0; 2];
        *host_view_heap_id = 0;
        *view_heap_id = 0;
        *heap_tables = [(0, [0; 2], 0); 2];
        dynamic.reuse();
        held.reuse();
        live.end();
        seen.clear();
        stand_records.clear();
        if let Some(cache) = const_raw_srv {
            cache.forget();
        }
        root_uav_slots.reuse();
        // (Kept with bounded vectors' room: a list reset forgets them.)
        table_slots.iter_mut().flatten().for_each(SlotTable::forget);
        persistent.drain_to_pool(built_pool, true);
        if let Some(b) = lent.as_mut() {
            b.reuse();
        }
        singles.0 = (0, 0);
        singles.1.reuse();
        list_views.reuse();
        if let Some(views) = nvapi_views.as_deref_mut() {
            views.reuse();
        }
        if let Some(tables) = static_view_tables.as_deref_mut() {
            tables.clear();
        }
        byte_views.reuse();
        *own_cache_list = 0;
        own_table_cache.reuse();
        *tables_gone = false;
        forget_transient_tables(transient_tables);
        forget_transient_tables_v2(transient_tables_v2);
        upload_blocks.reuse();
        *part = 0;
        *scratch_lease = ScratchLease::default();
        scratch.clear();
        memo.clear();
        *input_vertex = None;
        *input_index = None;
        host_input.clear();
        input_copies.reuse();
        *consts_gen = [0; 2];
        bind_cache[0].valid = false;
        bind_cache[1].valid = false;
        *heap_pass_owed = 0;
        *heap_pass_heap = 0;
        if let Some(c) = rect_indirect_cache.as_deref_mut() { c.clear(); }
    }

    /// The list handed `[at, at + len)` out to the title (`list.rs`,
    /// `allocate_upload`).
    pub(crate) fn upload_block(&mut self, at: u64, len: u64) {
        if len > 0 {
            self.upload_blocks.push(UploadBlock { start: at, len, copy: None });
            self.bind_cache[0].valid = false;
            self.bind_cache[1].valid = false;
        }
    }

    /// Whether `address` lies in a block the list handed out.
    fn in_upload_block(&self, address: u64) -> bool {
        self.upload_blocks.iter().any(|b| b.start <= address && address - b.start < b.len)
    }

    /// For a root view at `address` inside a block the list handed out:
    /// the buffer of `list`'s upload memory that holds the block's bytes,
    /// the offset of `address` there, its host GPU address and the bytes
    /// of the block from there on. The bytes are filled when the list is
    /// submitted, once per block and host list.
    /// Returns `(offset, gpu_address)` into the upload block's scratch copy
    /// without cloning its `ID3D12Resource`.
    fn upload_view(&mut self, list: &HostList, address: u64) -> Option<(u64, u64)> {
        let block = self.upload_blocks.iter_mut().find(|b| b.start <= address && address - b.start < b.len)?;
        if block.copy.is_none() {
            let (buffer, offset, gpu, to) = list.scratch_view(block.len)?;
            list.defer_fill(to, block.start as *const u8, block.len as usize, crate::host::StepFrom::FillUpload);
            block.copy = Some((buffer.to_owned(), offset, gpu));
        }
        let (_, offset, gpu) = block.copy.as_ref()?;
        let into = address - block.start;
        #[cfg(feature = "diagnostics")]
        {
            UPLOAD_VIEWS[0].fetch_add(1, Ordering::Relaxed);
            UPLOAD_VIEWS[1].fetch_add(block.len - into, Ordering::Relaxed);
        }
        Some((offset + into, gpu + into))
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    fn cache_topology(&mut self, topology: u32) -> bool {
        if self.topology_set && self.topology == topology {
            return false;
        }
        self.topology = topology;
        self.topology_set = true;
        true
    }

    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        let changed = self.cache_topology(topology);
        if self.fixed_state_owed {
            return;
        }
        if changed || v2_bind::enabled() {
            emit_topology_dedup(list, &mut self.sent, topology);
        } else {
            #[cfg(test)]
            note_legacy_elision(|counts| counts.topology += 1);
        }
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        let next = pipeline as usize;
        if self.pipeline != next || self.quad_mask.is_some() {
            self.bind_cache[0].valid = false;
            self.bind_cache[1].valid = false;
        }
        self.pipeline = next;
        // A pipeline set puts its own sample mask back on the four pixels of
        // the quad.
        #[cfg(feature = "diagnostics")]
        if std::mem::take(&mut self.quad_unused) {
            quad_count(QuadN::ResetUnused, 1);
        }
        self.quad_mask = None;
        self.quad_classed = None;
    }

    /// The title's quad sample mask (slot 142, vt+0x470): sixteen bits of
    /// sample enables for each pixel of a 2 x 2 quad, from the low bits up the
    /// pixels at (x even, y even), (x odd, y even), (x even, y odd) and (x odd,
    /// y odd) of the window. In place of the pipeline's sample mask until the
    /// next pipeline set. (The order of the four is inferred from the
    /// hardware's layout of these masks, not read in code.)
    pub(crate) fn set_quad_mask(&mut self, mask: u64) {
        if self.quad_mask != Some(mask) {
            self.bind_cache[0].valid = false;
        }
        self.quad_mask = Some(mask);
        self.quad_classed = None;
        #[cfg(feature = "diagnostics")]
        {
            quad_count(QuadN::Set, 1);
            if mask != u64::MAX {
                quad_count(QuadN::SetOther, 1);
                self.quad_unused = true;
            }
            quad_value_seen(mask);
        }
    }

    /// What the quad sample mask does to a draw with `p`.
    fn quad_class(&mut self, p: &HostPipeline) -> Quad {
        let Some(mask) = self.quad_mask else {
            return Quad::Whole;
        };
        // The mask and the pipeline's samples and sample mask say it all: kept
        // until the title sets either.
        let key = std::ptr::from_ref(p) as usize;
        if let Some((k, class)) = self.quad_classed
            && k == key
        {
            return class;
        }
        let class = Self::quad_class_of(mask, p);
        self.quad_classed = Some((key, class));
        class
    }

    fn quad_class_of(mask: u64, p: &HostPipeline) -> Quad {
        // Only the target's samples count: bit 0 alone for one sample.
        let all = if p.samples >= 16 { 0xffff } else { (1u32 << p.samples) - 1 };
        let fields = [0, 1, 2, 3].map(|i| (mask >> (16 * i)) as u32 & all);
        if fields.iter().all(|&f| f == p.sample_mask & all) {
            return Quad::Whole;
        }
        let pixels = fields.iter().enumerate().fold(0, |b, (i, &f)| b | u32::from(f != 0) << i);
        Quad::Pixels(pixels, fields.iter().any(|&f| f != 0 && f != all))
    }

    /// A draw with the bound pipeline whose quad sample mask enables no pixel
    /// and whose first stage stores nothing: it is not recorded (no pixel of
    /// it exists, and its vertices leave nothing behind).
    fn masked_out(&mut self) -> bool {
        if self.quad_mask.is_none() {
            return false;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let out = matches!(self.quad_class(p), Quad::Pixels(0, _))
            && !p.stages.first().is_some_and(|s| s.translated().stores || s.translated().stores_images);
        #[cfg(feature = "diagnostics")]
        if out {
            quad_count(QuadN::Skipped, 1);
            self.quad_used();
        }
        out
    }

    /// The host pipeline a draw with `p`, the bound pipeline's, runs with:
    /// its quad mask variant (`crate::pipeline::quad_pipeline`) when the quad
    /// sample mask leaves out pixels of the quad, with their bits for its
    /// pixel stage; `p` itself otherwise, and while the variant is being made
    /// or when it cannot be (drawn whole, as without the mask).
    fn quad_pipeline<'p>(&mut self, p: &'p HostPipeline) -> &'p HostPipeline {
        #[cfg(feature = "diagnostics")]
        if self.quad_mask.is_some() {
            self.quad_used();
        }
        let Quad::Pixels(pixels, _partial) = self.quad_class(p) else {
            return p;
        };
        #[cfg(feature = "diagnostics")]
        {
            quad_count(QuadN::Pixels0 as usize + pixels.count_ones() as usize, 1);
            if _partial {
                quad_count(QuadN::Partial, 1);
            }
        }
        match crate::pipeline::quad_pipeline(self.pipeline as This) {
            // (the same geometry stage, or none, as the draw was checked for)
            Some(v) if v.rects == p.rects && v.mesh == p.mesh && v.rect_mesh_sig.is_some() == p.rect_mesh_sig.is_some() => {
                #[cfg(feature = "diagnostics")]
                quad_count(QuadN::Variant, 1);
                self.quad_bits = pixels;
                v
            }
            _ => {
                #[cfg(feature = "diagnostics")]
                quad_count(QuadN::Whole, 1);
                p
            }
        }
    }

    /// Diagnostics: a draw used the quad sample mask set last.
    #[cfg(feature = "diagnostics")]
    fn quad_used(&mut self) {
        if std::mem::take(&mut self.quad_unused) {
            quad_count(QuadN::UsedSets, 1);
        }
    }

    /// Evicts per-list cached descriptor slots belonging to destroyed view-heap
    /// generations at `addr` (heap-address ABA guard across `nvapi_views`,
    /// `list_views`, and `root_uav_slots`).
    fn prune_stale_view_heap_caches(&mut self, addr: usize, live_paging_id: u64) {
        if let Some(views) = self.nvapi_views.as_deref_mut() {
            views.retain(|&(a, id), _| a != addr || id == live_paging_id);
        }
        if let Some(tables) = self.static_view_tables.as_deref_mut() {
            tables.prune_heap(addr, live_paging_id);
        }
        self.list_views.retain(|&(a, id, _), _| a != addr || id == live_paging_id);
        self.root_uav_slots.retain(|&(a, _, id), _| a != addr || id == live_paging_id);
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let mut next = [0usize; 2];
        let mut next_view_id = 0u64;
        for &h in heaps {
            if !h.is_null() {
                let heap = crate::descriptor::heap(h);
                let samplers = heap.samplers();
                next[usize::from(samplers)] = h as usize;
                if !samplers {
                    next_view_id = heap.host().map_or(0, crate::descriptor::host::HostHeap::paging_id);
                }
            }
        }
        if self.heaps != next || self.view_heap_id != next_view_id {
            forget_transient_tables(&mut self.transient_tables);
            forget_transient_tables_v2(&mut self.transient_tables_v2);
            if next[0] != 0 && (self.heaps[0] != next[0] || self.view_heap_id != next_view_id) {
                self.prune_stale_view_heap_caches(next[0], next_view_id);
            }
            self.heaps = next;
            self.view_heap_id = next_view_id;
            self.heap_tables = Default::default();
            self.bind_cache[0].valid = false;
            self.bind_cache[1].valid = false;
        }
    }

    fn heaps_bound(&self) -> bool {
        self.host_heaps == self.heaps && self.host_view_heap_id == self.view_heap_id
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    /// The title binds the view table at `handle` at root parameter `slot`:
    /// the slot takes what describes it (`crate::tablefill`). A table the
    /// thread has just filled is a new table with that fill's layout,
    /// whatever the slot had. With no fill before it, the address the slot
    /// had last is the table it had (the title binds a table again with no
    /// fill only within the list it filled it in) and nothing changes;
    /// another address is a persistent table's or nothing described it,
    /// and a slot nothing described asks again at its next bind (the
    /// persistent tables are read once the title has made them).
    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        self.set_table_noted(compute, slot, handle, crate::tablefill::noted(handle));
    }

    pub(crate) fn set_table_noted(&mut self, compute: bool, slot: u32, handle: u64, noted: Option<u64>) {
        if self.bind_table(compute, slot, handle, noted) {
            let roots = if compute { &self.compute } else { &self.graphics };
            if let Some(frozen) = self.frozen.as_deref_mut() {
                frozen.table_bound(compute, slot as usize, handle, noted, roots);
            }
        }
    }

    fn bind_table(&mut self, compute: bool, slot: u32, handle: u64, noted: Option<u64>) -> bool {
        let ci = usize::from(compute);
        let slots = &mut self.table_slots[ci];
        let s = slot as usize;
        if slots.len() <= s {
            slots.resize_with(s + 1, SlotTable::default);
        }
        let at = &mut slots[s];
        at.used = true;
        let mut changed = false;
        if let Some(layout) = noted {
            // (Whether the list of the fill before stands: a build from it.)
            at.built.prior = at.built.made;
            (at.table, at.described, at.built.made) = (handle, Described::Transient(layout), false);
            changed = true;
        } else if at.table != handle || at.described == Described::None {
            (at.table, at.described, at.built.made) = (handle, crate::tablefill::unfilled(handle), false);
            changed = true;
        }
        let roots = self.roots(compute);
        if !changed && roots.get(s) != Some(&Root::Table(handle)) {
            changed = true;
        }
        let replaced_view = matches!(roots.get(s), Some(Root::View(..)));
        set(roots, slot, Root::Table(handle));
        if changed {
            self.bind_cache[ci].valid = false;
            if replaced_view && let Some(frozen) = self.frozen.as_deref_mut() {
                frozen.view_moved(compute);
            }
        }
        changed
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64, size: u64) {
        let ci = usize::from(compute);
        let next = Root::View(address, size);
        let roots = self.roots(compute);
        if roots.get(slot as usize) != Some(&next) {
            let replaced_table = matches!(roots.get(slot as usize), Some(Root::Table(_)));
            set(roots, slot, next);
            self.bind_cache[ci].valid = false;
            if let Some(frozen) = self.frozen.as_deref_mut() {
                frozen.view_moved(compute);
                if replaced_table {
                    frozen.table_moved(compute, slot as usize);
                }
            }
        }
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let ci = usize::from(compute);
        let roots = self.roots(compute);
        let s = slot as usize;
        let mut changed = false;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            let replaced_table = matches!(roots.get(s), Some(Root::Table(_)));
            set(roots, slot, Root::Constants(RootConstants::new()));
            if let Some(frozen) = self.frozen.as_deref_mut() {
                frozen.view_moved(compute);
                if replaced_table {
                    frozen.table_moved(compute, s);
                }
            }
            changed = true;
        }
        let roots = self.roots(compute);
        if let Root::Constants(c) = &mut roots[s] {
            let start = offset as usize;
            let end = start + values.len();
            if c.len() < end {
                c.resize_zeroed(end);
                changed = true;
            }
            if c[start..end] != *values {
                c[start..end].copy_from_slice(values);
                changed = true;
            }
        }
        if changed {
            self.consts_gen[ci] = self.consts_gen[ci].wrapping_add(1);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        self.input_vertex = None;
        let start = (start as usize).min(self.vertex.len());
        let count = views.len().min(self.vertex.len() - start);
        if count != 0 {
            let end = start + count;
            self.vertex[start..end].copy_from_slice(&views[..count]);
            self.vertex_end = self.vertex_end.max(end as u8);
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        self.input_vertex = None;
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            *slot = VertexView::default();
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.input_index = None;
        self.index = view.copied().unwrap_or_default();
    }

    /// Render targets and depth, set on the host list at once.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        if crate::host::host().is_none() {
            return;
        }
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.target_views.clear();
        for &h in handles {
            match crate::descriptor::rtv_record(h) {
                Some(record) => self.target_views.push(record),
                None => once!(
                    handle = format_args!("{h:#x}"),
                    "render target: no recorded view"
                ),
            }
        }
        self.depth_view = crate::descriptor::dsv_record(depth);
        if self.depth_view.is_some_and(|record| crate::resource::depth_and_unordered(record.resource)) {
            crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
        }
        self.targets_viewed(list);
    }

    /// The targets the title set last, set on `list`: host views of the
    /// views its handles named then.
    fn targets_viewed(&mut self, list: &HostList) {
        let Some(host) = crate::host::host() else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        CELLS_READ.with(|c| c.set((0, 0, 0)));
        self.targets_noted = None;
        self.bind_cache[0].valid = false;
        self.bind_cache[1].valid = false;
        self.targets.clear();
        self.half_target = false;
        let mut rtvs = std::mem::take(&mut self.scratch.rtvs);
        rtvs.clear();
        let mut rtv_keys = [v2_bind::OmTargetKey::default(); v2_bind::MAX_RTVS];
        let mut cacheable = true;
        let mut halves: [usize; 2] = [0, 0];
        for record in &self.target_views {
            let Some((texture, bounds)) = crate::resource::host_resource_with_bounds(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    let slot = rtvs.len();
                    if slot < v2_bind::MAX_RTVS
                        && let Some(resolved) = record.resolved_view_key()
                    {
                        rtv_keys[slot] = v2_bind::OmTargetKey {
                            host_resource: 0,
                            bounds: (0, 0),
                            described: 1,
                            desc: resolved,
                        };
                    } else {
                        cacheable = false;
                    }
                    rtvs.push(host.rtv(slot as u32, None, Some(&desc)));
                }
                continue;
            };
            halves[usize::from(crate::ui_half::is_halved(texture))] += 1;
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            let slot = rtvs.len();
            if slot < v2_bind::MAX_RTVS {
                let (described, raw_desc) = record.view_key();
                rtv_keys[slot] = v2_bind::OmTargetKey {
                    host_resource: windows::core::Interface::as_raw(texture) as usize,
                    bounds,
                    described,
                    desc: raw_desc,
                };
            } else {
                cacheable = false;
            }
            rtvs.push(host.rtv_with_bounds(slot as u32, Some(texture), Some(bounds), record.desc().as_ref()));
        }
        self.depth = 0;
        self.depth_native = 0;
        self.private_depth_bound = false;
        self.depth_state = DEPTH_WRITE;
        let mut dsv_key = None;
        let dsv = self.depth_view.and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            let depth_desc = record.depth_desc();
            let handle = host.dsv(texture, depth_desc.as_ref())?;
            halves[usize::from(crate::ui_half::is_halved(texture))] += 1;
            self.depth = record.resource as usize;
            self.depth_native = windows::core::Interface::as_raw(texture) as usize;
            self.depth_state = depth_state(texture, depth_desc.as_ref());
            let (described, raw_desc) = record.view_key();
            dsv_key = Some(v2_bind::OmDepthKey {
                host_resource: self.depth_native,
                described,
                desc: raw_desc,
            });
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some(handle)
        });
        self.half_target = crate::ui_half::rescales(halves);
        self.targets_key = self.targets.iter().fold(self.depth as u64, |key, &t| key.rotate_left(17) ^ t as u64) << 2 | 2;
        let key_slice = &rtv_keys[..rtvs.len().min(v2_bind::MAX_RTVS)];
        if !self.fixed_state_owed {
            emit_targets_dedup(list, &mut self.sent, &rtvs, dsv, key_slice, dsv_key, cacheable);
        }
        self.scratch.rtvs = rtvs;
    }

    /// The bound targets for a zone's name (`crate::cardzones`): the size
    /// of the first one's texture (the depth texture's with none), and how
    /// many there are.
    fn targets_name(&self) -> std::borrow::Cow<'static, str> {
        let first = self.targets.first().copied().or((self.depth != 0).then_some(self.depth));
        let Some(texture) = first.and_then(|t| crate::resource::host_resource(t as crate::object::This)) else {
            return "draws, no target".into();
        };
        // SAFETY: a live host texture.
        let desc = unsafe { texture.GetDesc() };
        let depth = if self.depth != 0 { " and depth" } else { "" };
        match self.targets.len() {
            0 => format!("draws {}x{}, depth only", desc.Width, desc.Height).into(),
            1 => format!("draws {}x{}, 1 target{depth}", desc.Width, desc.Height).into(),
            n => format!("draws {}x{}, {n} targets{depth}", desc.Width, desc.Height).into(),
        }
    }

    /// Viewports, scissors, the blend factor, stencil ref, and depth bounds:
    /// skip redundant D3D12 setter calls while keeping cached values for [`State::replay`].
    fn cache_viewports(&mut self, viewports: &[D3D12_VIEWPORT]) -> bool {
        if !self.viewports.is_empty() && viewports_eq(&self.viewports, viewports) {
            return false;
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        true
    }

    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        if self.cache_viewports(viewports) && !self.fixed_state_owed {
            crate::draw::viewports(list, viewports);
        }
    }

    fn cache_scissors(&mut self, rects: &[RECT]) -> bool {
        if !self.scissors.is_empty() && rects_eq(&self.scissors, rects) {
            return false;
        }
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        true
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        if self.cache_scissors(rects) && !self.fixed_state_owed {
            crate::draw::scissors(list, rects);
        }
    }

    fn cache_blend_factor(&mut self, factor: Option<&[f32; 4]>) -> bool {
        if let (Some(prev), Some(next)) = (self.blend, factor)
            && f32_array_eq(&prev, next)
        {
            return false;
        }
        self.blend = factor.copied();
        true
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        if self.cache_blend_factor(factor) && !self.fixed_state_owed {
            crate::draw::blend_factor(list, factor);
        }
    }

    fn cache_stencil_ref(&mut self, reference: u32) -> bool {
        if self.stencil == Some(reference) {
            return false;
        }
        self.stencil = Some(reference);
        true
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        if self.cache_stencil_ref(reference) && !self.fixed_state_owed {
            crate::draw::stencil_ref(list, reference);
        }
    }

    fn cache_depth_bounds(&mut self, min: f32, max: f32) -> bool {
        if let Some(prev) = self.depth_bounds
            && f32_array_eq(&prev, &[min, max])
        {
            return false;
        }
        self.depth_bounds = Some([min, max]);
        true
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        if self.cache_depth_bounds(min, max) && !self.fixed_state_owed {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// Work of the layer's recorded on the host list set its own compute root signature and
    /// pipeline (`crate::rt`): the next dispatch sets the title's again.
    pub(crate) fn host_compute_lost(&mut self) {
        self.host_pipeline = 0;
        self.host_depth_bias = None;
        self.host_roots[1] = 0;
        self.sent.begin(true);
        self.bind_cache[1].valid = false;
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the lists that name
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list has run or is reset.
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.part += 1;
        if let Some(c) = self.rect_indirect_cache.as_deref_mut() { c.clear(); }
        for block in &mut self.upload_blocks {
            block.copy = None;
        }
        self.forget_sent(list, false);
        self.fixed_state_owed = !list.is_compute();
    }

    /// Something not of ours recorded into `list` and left it in a state of
    /// its own (NGX, `crate::dlss`): as for a new list ([`Self::replay`]),
    /// the next draw or dispatch sets the heaps, root signatures and
    /// pipeline, and the fixed-function state the title set is set again.
    pub(crate) fn after_foreign(&mut self, list: &HostList) {
        self.set_again(list);
    }

    /// The host list has none of the state the title set: the pipeline, root
    /// signatures and heaps are set by the next bind, the rest here.
    fn set_again(&mut self, list: &HostList) {
        self.set_again_with(list, false);
    }

    fn set_again_with(&mut self, list: &HostList, heaps_kept: bool) {
        self.forget_sent(list, heaps_kept);
        self.set_fixed_state(list);
    }

    fn forget_sent(&mut self, list: &HostList, heaps_kept: bool) {
        self.sent.invalidate_all();
        self.host_pipeline = 0;
        self.host_depth_bias = None;
        self.host_roots = [0; 2];
        if !heaps_kept {
            self.host_heaps = [0; 2];
            self.host_view_heap_id = 0;
            list.views_unbound();
        }
        self.bind_cache[0].valid = false;
        self.bind_cache[1].valid = false;
        self.input_vertex = None;
        self.input_index = None;
        self.host_input.clear();
    }

    #[inline(never)]
    fn set_fixed_state(&mut self, list: &HostList) {
        self.fixed_state_owed = false;
        if list.is_compute() {
            return;
        }
        if self.topology_set {
            emit_topology_dedup(list, &mut self.sent, self.topology);
        }
        if self.targets_set {
            self.targets_viewed(list);
        } else {
            // The title set none: none of ours stays set (the depth target
            // of the pass that draws a twin into its depth plane).
            // SAFETY: an open list.
            unsafe { list.list().OMSetRenderTargets(0, None, false, None) };
            if let Some(fast) = self.sent.fast_mut() {
                fast.set_om_empty();
            }
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table: outside the bound heaps, read as 0"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "root argument: a shader reads one the title did not set, it reads 0"
                );
                0
            }
        }
    }

    /// The title address of the ray-tracing structure the view at dword `dword` of the
    /// descriptor table of root parameter `slot` names (`crate::bvh::structure_view`).
    fn structure_view_address(&self, compute: bool, slot: u8, dword: u32) -> Option<u64> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        crate::descriptor::view(table + u64::from(dword) * 4).as_ref().and_then(crate::bvh::structure_view)
    }

    /// A user-data dword the host computes for a translated shader
    /// (`larp_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    #[inline(never)]
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use larp_shader::emit::{
            USER_GROUP_BASE, USER_MEMORY_BASE, USER_PROMO_DELTAS, USER_PROMO_DELTAS_WIDE,
            USER_QUAD_MASK, USER_VIEW_ADDRESS, USER_VIEW_BIAS, USER_ZERO,
        };
        if let Some(word) = crate::rr_sun::word(kind, slot, self.pane_noise(), self.sun_seed) {
            return word;
        }
        if kind == USER_PROMO_DELTAS {
            return self.promo_deltas;
        }
        if kind == USER_PROMO_DELTAS_WIDE {
            return self.promo_deltas_wide.get(dword as usize).copied().unwrap_or(0);
        }
        // Set between the parts of a large dispatch (`group_base`).
        if kind == USER_GROUP_BASE {
            return 0;
        }
        // Added to the row of every other user-data read on NVIDIA graphics stages (`USER_ZERO`).
        if kind == USER_ZERO {
            return 0;
        }
        if kind == larp_shader::emit::USER_WINDOW_NIGHT {
            return crate::WINDOW_NIGHT.load(std::sync::atomic::Ordering::Relaxed);
        }
        // The pixels of the quad the draw enables ([`State::quad_pipeline`]).
        if kind == USER_QUAD_MASK {
            return self.quad_bits;
        }
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        if kind == USER_VIEW_BIAS {
            // ([`view_bias`]; a bind takes it with the list's memo,
            // `State::bind`.)
            return view_bias(self.roots_raw(compute), &self.upload_blocks, slot, |a| {
                crate::descriptor::host::find_in_list(a, 1).map(|s| shadow_bias(&s, a))
            });
        }
        if kind.wrapping_sub(larp_shader::emit::sites::USER_RTAS) < u32::from(larp_shader::emit::sites::RTAS_VIEWS) {
            // The host structure view a ray query traces (`bind` binds it); the shader
            // does not read the dword.
            return 0;
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "host value: a shader reads one this build does not know, it reads 0");
            return 0;
        }
        // The title address of the buffer view at that dword of the table,
        // or of the ray-tracing structure a view names (the passes that walk
        // structures read the view's address dwords as numbers).
        let view = self.native_table_view(compute, slot, dword).unwrap_or_else(|| {
            match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
                _ => None,
            }
        });
        let address = view
            .as_ref()
            .and_then(|view| {
                crate::descriptor::host::buffer_range(view)
                    .map(|range| range.0)
                    .or_else(|| crate::bvh::structure_view(view))
            })
            .unwrap_or(0);
        if address == 0 {
            once!(slot, dword, view = ?view, "buffer view address: a shader takes it of a view that is not there, it reads 0");
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages of the root views the list has set made ready.
    #[inline(never)]
    fn memory_ready(
        &mut self,
        list: &HostList,
        compute: bool,
        writes: bool,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let mut addresses = std::mem::take(&mut self.scratch.addresses);
        let mut constants = std::mem::take(&mut self.scratch.constants);
        addresses.clear();
        constants.clear();
        for root in self.roots_raw(compute) {
            match root {
                Root::View(address, _) => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        let ready = crate::memory::ready(list, heap, &addresses, &constants, writes);
        self.scratch.addresses = addresses;
        self.scratch.constants = constants;
        ready
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            crate::flicker::missing(|| crate::pipeline::indirect_missing(self.pipeline as This));
            return false;
        };
        if p.compute || p.mesh != mesh {
            once!(mesh, "draw: a draw or mesh dispatch with another kind of pipeline is dropped");
            return false;
        }
        self.prepare_with_pipeline(list, p, indexed)
    }

    /// Like [`State::prepare_with_pipeline`], returning the actually bound
    /// pipeline (which may be the quad-mask variant of `p`).
    #[inline(never)]
    fn prepare_bound_pipeline<'p>(
        &mut self,
        list: &HostList,
        p: &'p HostPipeline,
        indexed: bool,
    ) -> Option<&'p HostPipeline> {
        if p.rects != RectMode::None && self.topology != RECTANGLES {
            // A zero-GS rectangle pipeline must never run on non-rectangle topology draws.
            once!("rectangle pipeline: drawn with another topology");
            if matches!(p.rects, RectMode::MeshShader | RectMode::ExpandTriangles) {
                return None;
            }
        }
        let p = self.quad_pipeline(p);
        if !self.bind(list, p, false) {
            return None;
        }
        if !self.input_buffers(list, p.slots, indexed) {
            return None;
        }
        if !self.local_shadow_draw(list, p) {
            self.targets_used(list, p.writes_stencil);
        }
        #[cfg(feature = "diagnostics")]
        {
            use std::hash::{Hash, Hasher};
            let mut key = std::collections::hash_map::DefaultHasher::new();
            (&self.target_handles, self.depth_handle).hash(&mut key);
            crate::barriers::drawn(list, key.finish());
        }
        Some(p)
    }

    #[inline(never)]
    fn prepare_with_pipeline(&mut self, list: &HostList, p: &HostPipeline, indexed: bool) -> bool {
        self.prepare_bound_pipeline(list, p, indexed).is_some()
    }

    /// The vertex buffers the pipeline's input layout reads (`slots`) and,
    /// for an indexed draw, the index buffer, on the host list, each brought
    /// up to date when the list is submitted. Recorded where the title set
    /// them anew or what a recording rests on moved ([`InputKey`]); a draw
    /// that finds both as recorded notes its use of the copies and records
    /// nothing. False if the index buffer has no host copy (the draw is
    /// dropped).
    #[inline(never)]
    fn input_buffers(&mut self, list: &HostList, slots: u32, indexed: bool) -> bool {
        // Before the finds: a change they do not see moves the count after.
        let at = (list.refresh_key(), crate::descriptor::stage::buffer_seq(), crate::frame::current());
        let vertex_key = (at.0, at.1, at.2, slots);
        let index_key = (at.0, at.1, at.2, 0);
        let vertex_stands = self.input_vertex == Some(vertex_key);
        let index_stands = !indexed || self.input_index == Some(index_key);
        // What stands: its copies' use noted.
        for (index, shadow, address, len) in &self.input_copies {
            let (stands, who) = if *index { (indexed && index_stands, Who::Index) } else { (vertex_stands, Who::Vertex) };
            if stands {
                shadow.used_by(list, *address, *len, Ask::sized(who, *len));
            }
        }
        #[cfg(feature = "diagnostics")]
        INPUT_SETS[usize::from(vertex_stands && index_stands)].fetch_add(1, Ordering::Relaxed);
        if !vertex_stands {
            self.input_vertex = None;
            self.input_copies.retain(|c| c.0);
            // Whether every slot the layout reads got its host copy (one
            // without is asked again by the next draw).
            let mut whole = true;
            let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
            let mut count = 0;
            for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
                if slots & 1 << slot == 0 {
                    continue;
                }
                count = slot + 1;
                if v.address == 0 || v.size == 0 {
                    continue;
                }
                let Some(shadow) = self.memo.find(v.address, u64::from(v.size), Asker::Vertex) else {
                    whole = false;
                    continue;
                };
                shadow.refresh(list, v.address, u64::from(v.size), Ask::sized(Who::Vertex, u64::from(v.size)));
                *view = D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: shadow.gpu(v.address),
                    SizeInBytes: v.size,
                    StrideInBytes: v.stride,
                };
                self.input_copies.push((false, shadow.clone(), v.address, u64::from(v.size)));
            }
            if count > 0
                && !vertex_views_match(
                    &self.host_input.vertex,
                    self.host_input.vertex_count,
                    &views[..count],
                )
            {
                // SAFETY: an open list; the views name live host buffers.
                unsafe {
                    list.list().IASetVertexBuffers(0, Some(&views[..count]));
                }
                self.host_input.vertex[..count].copy_from_slice(&views[..count]);
                self.host_input.vertex_count = count as u8;
            }
            if whole {
                self.input_vertex = Some(vertex_key);
            }
        }
        if !index_stands {
            self.input_index = None;
            self.input_copies.retain(|c| !c.0);
            let v = self.index;
            let Some(shadow) = self.memo.find(v.address, u64::from(v.size), Asker::Index) else {
                return false;
            };
            shadow.refresh(list, v.address, u64::from(v.size), Ask::sized(Who::Index, u64::from(v.size)));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size,
                Format: DXGI_FORMAT(v.format as i32),
            };
            if !index_view_match(self.host_input.index(), view) {
                // SAFETY: an open list; the view names a live host buffer.
                unsafe { list.list().IASetIndexBuffer(Some(&view)) };
                self.host_input.bind_index(view);
            }
            self.input_copies.push((true, shadow.clone(), v.address, u64::from(v.size)));
            self.input_index = Some(index_key);
        }
        true
    }

    #[inline]
    fn local_shadow_draw(&mut self, list: &HostList, p: &HostPipeline) -> bool {
        if self.depth == 0 || self.depth_state != DEPTH_WRITE || !self.target_handles.is_empty() {
            return false;
        }
        if self.private_depth_bound {
            return true;
        }
        let stages = || match p.stages.as_slice() {
            [mesh, pixel] => Some((mesh.shader.hash.as_str(), pixel.shader.hash.as_str())),
            _ => None,
        };
        let Some(handle) = list.local_shadow.drawn((self.depth, self.depth_native), stages) else {
            return false;
        };
        // SAFETY: this list owns a stable DSV from clear through retirement.
        // The title may have set its targets before the auxiliary clear.
        unsafe { list.list().OMSetRenderTargets(0, None, false, Some(&raw const handle)) };
        if let Some(fast) = self.sent.fast.as_deref_mut() {
            fast.clear_om();
        }
        self.private_depth_bound = true;
        true
    }

    /// The render targets and the depth texture noted as the draw uses
    /// them (`HostList::uses`: the title's barriers have them in the
    /// layouts it needs), unless the list's last uses are as the last note
    /// of these targets left them.
    #[inline(never)]
    fn targets_used(&mut self, list: &HostList, writes_stencil: bool) {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        const RENDER_TARGET: u32 = 0x4;
        let depth_state = if self.depth == 0 { 0 } else { self.depth_state };
        let pt_stencil = writes_stencil && self.depth != 0 && self.depth_state == DEPTH_WRITE
            && crate::pt::tracks_stencil_write(self.depth);
        let before_key = list.uses_key();
        if let Some((key, state, stencil_noted)) = self.targets_noted
            && key == before_key && state == depth_state
        {
            if pt_stencil && !stencil_noted {
                crate::list::bump_content_epoch(list, self.depth as This);
                self.targets_noted = Some((key, state, true));
            }
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::TARGETS_SKIPPED, 1);
                self.check_targets(list, RENDER_TARGET, depth_state);
            }
        } else {
            for &t in &self.targets {
                crate::list::uses(list, t as This, RENDER_TARGET);
            }
            if self.depth != 0 {
                if pt_stencil {
                    crate::list::uses_depth(list, self.depth as This, depth_state, true);
                } else {
                    crate::list::uses(list, self.depth as This, depth_state);
                }
            }
            self.targets_noted = Some((list.uses_key(), depth_state, pt_stencil));
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::TARGETS_NOTED, 1);
        }
    }

    #[cfg(test)]
    pub(crate) fn test_depth_targets(depth: usize, depth_state: u32) -> Self {
        let mut s = Self::default();
        s.depth = depth;
        s.depth_state = depth_state;
        s
    }

    #[cfg(test)]
    pub(crate) fn test_targets_used(&mut self, list: &HostList, writes_stencil: bool) {
        self.targets_used(list, writes_stencil);
    }

    /// Diagnostics builds, at skipped notes: each target and the
    /// depth texture looked up in the list's last uses; one whose last use
    /// is another than the draw's counted, the first 16 said.
    #[cfg(feature = "diagnostics")]
    fn check_targets(&self, list: &HostList, target_state: u32, depth_state: u32) {
        use crate::descriptor::host::drawstat;
        let wanted = self
            .targets
            .iter()
            .map(|&t| (t, target_state))
            .chain((self.depth != 0).then_some((self.depth, depth_state)));
        for (t, state) in wanted {
            let Some(copy) = crate::resource::host_copy_made(t as This) else { continue };
            drawstat::add(drawstat::TARGETS_COMPARED, 1);
            let want = crate::host::use_class(crate::host::legal_for(copy.flags(), state));
            let found = list.last_use(&copy);
            if found == Some(want) {
                continue;
            }
            drawstat::add(drawstat::TARGETS_DIFFERENT, 1);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
                tracing::warn!(
                    texture = format_args!("{t:#x}"),
                    wanted = format_args!("{want:#x}"),
                    found = ?found,
                    key = ?list.uses_key(),
                    "bind path check: a draw skipped the note of its targets with a target last used otherwise (the \
                     first 16 are said)"
                );
            }
        }
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    #[inline(never)]
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let ok = self.bind_with_dispatch_scope(list, p, compute, false);
        self.post_bind_vignette_cb(list, p, compute, ok)
    }

    #[inline(always)]
    fn post_bind_vignette_cb(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        compute: bool,
        ok: bool,
    ) -> bool {
        if !ok {
            return false;
        }
        if let Some(target) = p.vignette_cb {
            self.apply_vignette_cb_override(list, p, compute, target);
        }
        true
    }

    fn bind_with_dispatch_scope(&mut self, list: &HostList, p: &HostPipeline, compute: bool, resource_free: bool) -> bool {
        let use_provenance = crate::perf_flags::store_provenance();
        let use_bind_plan = bind_plan_enabled();
        if crate::uber_guard::enabled() && p.stages.iter().any(|stage| {
            if use_bind_plan {
                let plan = &stage.plan;
                unknown_buffer_writes(
                    use_provenance,
                    &plan.store_provenance,
                    plan.stores,
                    plan.stores_by_address,
                    plan.replaced,
                    plan,
                )
            } else {
                let t = stage.translated();
                unknown_buffer_writes(
                    use_provenance,
                    &t.host.store_provenance,
                    t.stores,
                    t.stores_by_address,
                    t.replaced,
                    &stage.plan,
                )
            }
        }) {
            list.uber_unknown_write();
        }
        if crate::t4::enabled() {
            let &(prep, unproven) = p.t4_shader_facts.get_or_init(|| {
                use crate::pipeline::replaced::{Stores, classify};
                let prep = p.compute && p.stages.iter().any(|stage| crate::t4::preparation(&stage.shader.hash));
                let unproven = p.stages.iter().any(|stage| {
                    let t = stage.translated();
                    if use_provenance {
                        let stores = &t.host.store_provenance;
                        // Keep the buffer-writer veto for the separate T4 queue.
                        // The exact destinations serve single-queue copyback.
                        stores.writes_any_unknown_buffer()
                            || stores.writes_root_uav()
                            || stores.store_flags & larp_shader::emit::StoreProvenance::STORES_FIXED_TABLE_BUF != 0
                    } else if t.replaced {
                        t.dxil_bytes(&stage.shader).and_then(|bytes| classify(&bytes)) != Some(Stores::Image)
                    } else {
                        t.stores_by_address || t.stores
                    }
                });
                (prep, unproven)
            });
            list.t4_note_shader(prep, unproven);
        }
        if !compute && crate::flicker::enabled() {
            for (stage_index, stage) in p.stages.iter().enumerate() {
                for &(_, slot, dword) in &stage.const_user_data {
                    let missing = !matches!(self.graphics.get(usize::from(slot)),
                        Some(Root::Constants(words)) if words.get(dword as usize).is_some());
                    let id = ((stage_index as u64) << 40) | (u64::from(slot) << 32) | u64::from(dword);
                    crate::flicker::slot("root_constant_nullness", id, missing);
                }
            }
        }
        let _zone = larp_tracy::zone_fine!("draw: bind (pipeline, roots, tables)");
        // Loom C51/C67B: flush pending title/RT/copy barriers right before GPU work.
        // Compute dispatches narrow pure-shading SyncAfter to SYNC_COMPUTE_SHADING
        // and defer graphics shading sync until the next draw/copy/close.
        if compute && !crate::flicker::force_barrier_flush() {
            crate::barriers::flush_for_shader_dispatch(list, resource_free);
        } else if !self.scratch.mesh_deferred {
            crate::barriers::flush(list);
        }
        // Scope thread-local weak shadow lookups (`descriptor::host::find_in_list`)
        // to this list while binding this draw/dispatch (zero TLS traffic when off).
        let _memo = crate::descriptor::host::copy_memo()
            .then(|| crate::descriptor::host::memo_scope(std::ptr::from_ref(list) as usize));
        // The pass that gave a depth plane what shaders wrote to its twin
        // (`HostList::twin_out`) left the list with state of its own.
        match list.pass_state_left() {
            crate::host::PassLeft::Nothing => {
                if self.fixed_state_owed && !compute {
                    self.set_fixed_state(list);
                }
            }
            left => self.set_again_with(list, left == crate::host::PassLeft::HeapsKept),
        }
        if compute || crate::cardzones::draws_by_pipeline() {
            crate::cardzones::mark(list, p.pso.as_raw() as u64, || crate::cardzones::pipeline(p));
        } else {
            crate::cardzones::mark(list, self.targets_key | 2, || self.targets_name());
        }
        let ci = usize::from(compute);
        #[cfg(not(feature = "diagnostics"))]
        let fast_bind = p.pc_meta().is_none() && fast_bind_enabled() && p.fast_bind_const_only && p.stages.len() <= 2;
        #[cfg(not(feature = "diagnostics"))]
        if fast_bind {
            let pso = p.pso.as_raw() as usize;
            let root = p.root.as_raw() as usize;
            let heaps_bound = self.heaps_bound();
            let c = &mut self.bind_cache[ci];
            if c.valid
                && c.pso == pso
                && c.root == root
                && self.host_pipeline == pso
                && self.host_roots[ci] == root
                && heaps_bound
                && c.heaps == self.heaps
                && c.quad_bits == self.quad_bits
                && c.list_id == list.id()
                && c.refresh_key == list.refresh_key()
                && c.texture_writes == list.texture_writes()
                && c.live_serial == self.live.serial()
                && c.moved == crate::descriptor::stage::moved()
                && c.opened == crate::bufobj::opened()
                && c.seq == crate::descriptor::stage::seq()
                && c.table_writes == crate::tablefill::any_writes()
                && c.frame == crate::frame::current()
            {
                if let Some(bias) = p.depth_bias {
                    if self.host_depth_bias != Some(bias)
                        && let Some(list9) = list.list9()
                    {
                        // SAFETY: the bound PSO was created with dynamic depth bias on this device.
                        unsafe { list9.RSSetDepthBias(bias[0], bias[1], bias[2]) };
                        self.host_depth_bias = Some(bias);
                    }
                } else {
                    self.host_depth_bias = None;
                }
                let cur_gen = self.consts_gen[ci];
                if c.consts_gen != cur_gen {
                    let roots = if compute { &self.compute } else { &self.graphics };
                    for (stage_i, stage) in p.stages.iter().enumerate() {
                        if let Some((param, _)) = stage.user_data
                            && !stage.const_user_data.is_empty()
                        {
                            let cached = &mut c.stage_values[stage_i];
                            for &(idx, slot, dword) in &stage.const_user_data {
                                cached[idx as usize] = match roots.get(usize::from(slot)) {
                                    Some(Root::Constants(vals)) => vals.get(dword as usize).copied().unwrap_or(0),
                                    _ => 0,
                                };
                            }
                            // SAFETY: an open list; `cached` covers `param`.
                            unsafe { self.sent.constants(list, compute, param, cached) };
                        }
                    }
                    c.consts_gen = cur_gen;
                }
                if larp_core::phase::parity_active() {
                    self.record_parity_bind(p, compute);
                }
                return true;
            }
        }
        #[cfg(not(feature = "diagnostics"))]
        let snap = if fast_bind {
            Some((
                list.id(),
                list.refresh_key(),
                list.texture_writes(),
                crate::descriptor::stage::moved(),
                crate::bufobj::opened(),
                crate::descriptor::stage::seq(),
                crate::tablefill::any_writes(),
                crate::frame::current(),
            ))
        } else {
            None
        };
        self.bind_cache[ci].valid = false;
        let l = list.list();
        CAST_USE.with_borrow_mut(CastUse::clear);
        #[cfg(feature = "diagnostics")]
        self.watch_picks(p, compute);
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them.
        let pc = p.pc_meta();
        if pc.is_some() {
            self.prepare_pc_point(list, compute);
        }
        let heaps_reset = !if pc.is_some() { self.pc_heaps_bound() } else { self.heaps_bound() };
        if heaps_reset && pc.is_some() {
            if !self.set_pc_heaps(list) {
                return false;
            }
        } else if heaps_reset {
            let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
            let mut n = 0usize;
            let mut ring = None;
            for &h in &self.heaps {
                if h != 0
                    && let Some(host_heap) = crate::descriptor::heap(h as This).host()
                {
                    list.keep(&host_heap.heap);
                    if ring.is_none() {
                        ring = host_heap.plane_ring();
                    }
                    if n < heaps.len() {
                        heaps[n] = Some(host_heap.heap.clone());
                        n += 1;
                    }
                }
            }
            // SAFETY: an open list and shader-visible heaps.
            unsafe { l.SetDescriptorHeaps(&heaps[..n]) };
            list.note_views_bound(ring);
            self.host_heaps = self.heaps;
            self.host_view_heap_id = self.view_heap_id;
            self.host_roots = [0; 2];
        }
        let pso = p.pso.as_raw() as usize;
        if self.host_roots[ci] == p.root.as_raw() as usize
            && self.host_pipeline == pso
            && p.depth_bias.is_none()
        {
            self.sync_bound_root(list, p, compute);
        } else {
            self.apply_root_and_pipeline(list, l, p, (compute, heaps_reset));
        }
        #[cfg(feature = "diagnostics")]
        let fast_bind = false;
        if pc.is_none() {
            list.note_open_textures(
                crate::queues::OpenTextureReason::LegacyNoPcMeta,
                p.stages.first().map_or("", |stage| &stage.shader.hash),
            );
            if crate::pc_bindless::identity_mode() {
                self.bind_legacy_fallback(compute);
            }
        }
        let bound = match pc {
            Some(meta) => self.bind_pc(list, p, meta, compute),
            None => self.bind_stages(list, p, compute, fast_bind),
        };
        if !bound {
            return false;
        }
        #[cfg(feature = "diagnostics")]
        if CAST_USE.with_borrow(|c| c.both) {
            crate::formatviews::both_ways(p.name);
        }
        #[cfg(not(feature = "diagnostics"))]
        if let Some((list_id, refresh_key, texture_writes, moved, opened, seq, table_writes, frame)) = snap {
            // Only populate cache if none of the snapshots drifted during this bind
            // (e.g. a newly created copy bumped `seq` or `list.refresh_key()`).
            if list_id == list.id()
                && refresh_key == list.refresh_key()
                && texture_writes == list.texture_writes()
                && moved == crate::descriptor::stage::moved()
                && opened == crate::bufobj::opened()
                && seq == crate::descriptor::stage::seq()
                && table_writes == crate::tablefill::any_writes()
                && frame == crate::frame::current()
            {
                let c = &mut self.bind_cache[ci];
                c.pso = pso;
                c.root = p.root.as_raw() as usize;
                c.heaps = self.heaps;
                c.quad_bits = self.quad_bits;
                c.list_id = list_id;
                c.refresh_key = refresh_key;
                c.texture_writes = texture_writes;
                c.live_serial = self.live.serial();
                c.moved = moved;
                c.opened = opened;
                c.seq = seq;
                c.table_writes = table_writes;
                c.frame = frame;
                c.consts_gen = self.consts_gen[ci];
                c.valid = true;
            }
        }
        if larp_core::phase::parity_active() {
            self.record_parity_bind(p, compute);
        }
        true
    }

    #[inline]
    fn sync_bound_root(&mut self, list: &HostList, p: &HostPipeline, compute: bool) {
        self.sent.sync_epochs(
            compute,
            (list.id(), list.texture_writes(), list.rt_write_epoch()),
            p.static_data_params,
            p.rtas_params,
        );
    }

    #[inline(never)]
    fn apply_root_and_pipeline(
        &mut self,
        list: &HostList,
        l: &ID3D12GraphicsCommandList,
        p: &HostPipeline,
        (compute, heaps_reset): (bool, bool),
    ) {
        let ci = usize::from(compute);
        let root = p.root.as_raw() as usize;
        if self.host_roots[ci] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    if list.refuse_graphics_on_compute(crate::queues::FALLBACK_GFX_ROOT) {
                        return;
                    }
                    crate::pipeline::gfx_canon::root_set(self.host_roots[0], heaps_reset, p.gfx_canon);
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[ci] = root;
            self.sent.begin_at(compute, (list.id(), list.texture_writes(), list.rt_write_epoch()));
        } else {
            self.sync_bound_root(list, p, compute);
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        let pso = &p.pso;
        let changed_pipeline = self.host_pipeline != pso.as_raw() as usize;
        if changed_pipeline {
            p.first_bind.set(l, pso);
            self.host_pipeline = pso.as_raw() as usize;
            self.host_depth_bias = None;
            // The title may release the pipeline before it submits the list.
            list.keep_pipeline(pso, &p.root, p.name);
        }
        // Binding a PSO resets its bias; two title variants can also share the bound PSO.
        if let Some(bias) = p.depth_bias
            && (changed_pipeline || self.host_depth_bias != Some(bias))
            && let Some(list9) = list.list9()
        {
            // SAFETY: the bound PSO was created with dynamic depth bias on this device.
            unsafe { list9.RSSetDepthBias(bias[0], bias[1], bias[2]) };
            self.host_depth_bias = Some(bias);
        }
    }

    // Keep per-stage binding separate from list, pipeline, and cache setup.
    #[inline(never)]
    fn bind_stages(&mut self, list: &HostList, p: &HostPipeline, compute: bool, fast_bind: bool) -> bool {
        #[cfg(not(feature = "diagnostics"))]
        let ci = usize::from(compute);
        #[cfg(feature = "diagnostics")]
        let _ = fast_bind;
        list.note_open_textures(
            crate::queues::OpenTextureReason::BindStagesLegacy,
            p.stages.first().map_or("", |stage| &stage.shader.hash),
        );
        let use_bind_plan = bind_plan_enabled();
        for (stage_i, stage) in p.stages.iter().enumerate() {
            #[cfg(feature = "diagnostics")]
            let _ = stage_i;
            let plan = &stage.plan;
            let (stores, stores_by_address, store_provenance, list_inputs, user_data) = if use_bind_plan {
                (
                    plan.stores,
                    plan.stores_by_address,
                    &plan.store_provenance,
                    StageListInputs::from_plan(
                        plan,
                        #[cfg(feature = "diagnostics")]
                        stage.translated(),
                    ),
                    StageUserData::Plan(&plan.user_data_steps),
                )
            } else {
                let t = stage.translated();
                (
                    t.stores,
                    t.stores_by_address,
                    &t.host.store_provenance,
                    StageListInputs::from_translated(t),
                    StageUserData::Legacy(&t.host.user_data),
                )
            };
            // Diagnostics, with the fed heap's check: what the stage's roots
            // and tables ask of the fed heap is this program's.
            #[cfg(feature = "diagnostics")]
            let _fed = crate::heapfeed::Binding::stage(stage.shader.stage, &stage.shader.hash);
            #[cfg(feature = "diagnostics")]
            if plan.memory || plan.structures {
                crate::bvh::walker_bound(&stage.shader.hash);
            }
            if stage.walks_listed {
                crate::rt::walks_bound(&stage.shader.hash);
            }
            // Structures it picks from the view heap: kept for the list, or the dispatch is
            // dropped before the host side is ready.
            if stage.heap_structures && !stage_heap_structures(list, &stage.shader.hash) {
                return false;
            }
            // A program that reads title memory by address and traces no host structure walks
            // the console's structures, which nothing builds.
            if plan.memory && !plan.structures {
                crate::rt::walks_unbuilt(&stage.shader.hash);
            }
            STORES.set(stores);
            #[cfg(feature = "diagnostics")]
            crate::nullviews::begin();
            // A stage that reads a view descriptor through a table reads
            // its view tables through lists (`t<SLOT_TABLES>` and/or `space3`/`space2`).
            let mut made = std::mem::take(&mut self.scratch.made);
            let mut flat_vas = std::mem::take(&mut self.scratch.flat_vas);
            let mut table_ats = std::mem::take(&mut self.scratch.table_ats);
            let mut promo_vas = std::mem::take(&mut self.scratch.promo_vas);
            made.clear();
            flat_vas.clear();
            table_ats.clear();
            promo_vas.clear();
            let list_view = if plan.lists {
                match self.table_lists(list, list_inputs, plan, compute, &mut made, &mut flat_vas, &mut table_ats) {
                    Some(view) => view,
                    None => {
                        made.clear();
                        made.push((0, u32::MAX));
                        None
                    }
                }
            } else {
                #[cfg(feature = "diagnostics")]
                if !plan.table_used.is_empty() {
                    crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::LIST_NONE, 1);
                }
                self.sampler_tables(list, plan, compute);
                None
            };
            #[cfg(feature = "diagnostics")]
            crate::nullviews::end(stage.shader.stage, &stage.shader.hash);
            STORES.set(true);
            if made.iter().any(|m| m.1 == u32::MAX) {
                self.scratch.made = made;
                self.scratch.flat_vas = flat_vas;
                self.scratch.table_ats = table_ats;
                self.scratch.promo_vas = promo_vas;
                once!(
                    "draw: dropped, its tables' lists could not be made (a table nothing described, no scratch memory or \
                     no free slot)"
                );
                return false;
            }
            self.promo_deltas = 0;
            self.promo_deltas_wide = [0; 4];
            if !stage.promo_cbvs.is_empty() {
                let wide = stage.promo_window;
                let max_delta = if wide { 4096u32 } else { 16u32 };
                let fast_use_at = self.promo_fast_use_at.0;
                let mut ok = true;
                for &(cbv, param) in &stage.promo_cbvs {
                    let Some((va, delta)) = self.resolve_promo_cbv(list, compute, &table_ats, cbv, param, wide, fast_use_at) else {
                        ok = false;
                        break;
                    };
                    if va == 0 || !va.is_multiple_of(PROMO_ALIGN) || delta >= max_delta {
                        once!(cbv.reg, va, delta, wide, "space2 promo CBV VA is null/misaligned or delta out of range; draw dropped");
                        ok = false;
                        break;
                    }
                    if wide {
                        pack_promo_delta_wide(&mut self.promo_deltas_wide, cbv.reg, delta);
                    } else {
                        self.promo_deltas = pack_promo_delta(self.promo_deltas, cbv.reg, delta);
                    }
                    promo_vas.push((param, va));
                }
                if !ok {
                    self.scratch.made = made;
                    self.scratch.flat_vas = flat_vas;
                    self.scratch.table_ats = table_ats;
                    self.scratch.promo_vas = promo_vas;
                    return false;
                }
            }
            let static_views_gpu = if let Some(param) = stage.static_views_param {
                let Some(gpu) = self.resolve_static_views(list, compute, &table_ats, &stage.static_views) else {
                    self.scratch.made = made;
                    self.scratch.flat_vas = flat_vas;
                    self.scratch.table_ats = table_ats;
                    self.scratch.promo_vas = promo_vas;
                    once!("space4 static views table could not be made (no view heap or free contiguous slots); dispatch dropped");
                    return false;
                };
                Some((param, gpu))
            } else {
                None
            };
            self.scratch.table_ats = table_ats;
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let provenance = crate::perf_flags::store_provenance().then_some(store_provenance);
            // Root-indexed views are table-list entries and were handled
            // above. This controls copyback only for root UAV descriptors.
            let writes = provenance.map_or(stores, |p| p.writes_root_uav());
            // Title memory by address: what the shader finds it by.
            let memory = if plan.memory {
                // A shader that stores only through its views declares no copy of title memory
                // by address written (every one was, each list: GBs a frame compared on the
                // CPU).
                let writes = provenance.map_or(stores && stores_by_address, |p| p.stores_raw_memory());
                let Some(ready) = self.memory_ready(list, compute, writes) else {
                    once!("draw: dropped, its shader reads title memory by address and no view heap holds its views");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            if let Some((param, dwords)) = stage.user_data {
                let n = dwords as usize;
                let mut stack_values = [0u32; 32];
                let mut heap_values = if n > stack_values.len() {
                    let mut v = std::mem::take(&mut self.scratch.values);
                    zero_grow_u32(&mut v, n);
                    Some(v)
                } else {
                    None
                };
                let values: &mut [u32] = match heap_values.as_mut() {
                    Some(v) => &mut v[..n],
                    None => &mut stack_values[..n],
                };
                match user_data {
                    StageUserData::Plan(steps) => {
                        self.fill_user_data_plan(compute, steps, &made, memory.as_ref(), values);
                    }
                    StageUserData::Legacy(entries) => {
                        self.fill_user_data_legacy(compute, entries, &made, memory.as_ref(), values);
                    }
                }
                // SAFETY: an open list; `values` covers the parameter.
                unsafe { self.sent.constants(list, compute, param, values) };
                #[cfg(not(feature = "diagnostics"))]
                if fast_bind {
                    let dst = &mut self.bind_cache[ci].stage_values[stage_i];
                    dst.clear();
                    dst.extend_from_slice(values);
                }
                if let Some(v) = heap_values {
                    self.scratch.values = v;
                }
            }
            if let Some(param) = stage.layer_constants {
                let values = crate::tonemap::constants();
                let bytes = std::mem::size_of_val(&values);
                let Some((gpu, mapped)) = list.scratch(bytes as u64) else {
                    once!("draw: dropped, no scratch space for the HDR layer CBV");
                    return false;
                };
                // SAFETY: the list owns this aligned upload allocation until GPU completion.
                unsafe {
                    std::ptr::copy_nonoverlapping(values.as_ptr().cast::<u8>(), mapped, bytes);
                    self.sent.set(list, compute, param, Arg::Cbv, gpu);
                }
                crate::tonemap::DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            self.scratch.made = made;
            if !stage.flat_tables.is_empty() {
                let mut ok = true;
                for &(slot, param) in &stage.flat_tables {
                    let gpu = match flat_vas.iter().find(|m| m.0 == slot) {
                        Some(&(_, va)) => va,
                        None => match self.null_flat_table_gpu() {
                            Some(va) => va,
                            None => {
                                ok = false;
                                break;
                            }
                        },
                    };
                    if gpu == 0 || !gpu.is_multiple_of(PROMO_ALIGN) {
                        once!(slot, gpu, "space3 flat-table Root CBV VA is null or misaligned; draw dropped");
                        ok = false;
                        break;
                    }
                    // SAFETY: an open list; `gpu` is 256B aligned with >= 64 KiB scratch backing.
                    unsafe { self.sent.set(list, compute, param, Arg::Cbv, gpu) };
                }
                if !ok {
                    self.scratch.flat_vas = flat_vas;
                    self.scratch.promo_vas = promo_vas;
                    return false;
                }
            }
            self.scratch.flat_vas = flat_vas;
            for &(param, gpu) in &promo_vas {
                // SAFETY: an open list; `gpu` is 256B aligned with live backing held by `list`.
                unsafe { self.sent.set(list, compute, param, Arg::Cbv, gpu) };
            }
            self.scratch.promo_vas = promo_vas;
            if let Some((param, gpu)) = static_views_gpu {
                // SAFETY: contiguous block held by `self.dynamic` on the bound view heap.
                unsafe { self.sent.set(list, compute, param, Arg::Table, gpu) };
            }
            if let Some(param) = stage.nvapi_extn_param {
                let key = self.heaps[0];
                if key == 0 { return false }
                let Some(heap) = crate::descriptor::heap(key as This).host() else { return false };
                let Some(index) = self.nvapi_extn_slot((key, heap.paging_id()), |state| {
                    let index = state.single(key, heap)?;
                    crate::nvapi::null_extn_view(heap, index);
                    Some(index)
                }) else { return false };
                // SAFETY: the slot is held with the list and belongs to its bound heap.
                unsafe { self.sent.set(list, true, param, Arg::Table, heap.gpu_handle(index).ptr) };
            }
            if !stage.canon_unused_cbvs.is_empty() && (p.gfx_canon || !cs_canon_skip_zero_fill_enabled()) {
                let mut zero_va = 0u64;
                for &param in &stage.canon_unused_cbvs {
                    if self.sent.current_cbv(list, compute, param).is_some() {
                        if p.gfx_canon {
                            crate::pipeline::gfx_canon::unused_skipped(1);
                        }
                        continue;
                    }
                    if zero_va == 0 {
                        let Some(&(_, va)) = zero_cb() else {
                            return false;
                        };
                        zero_va = va;
                    }
                    // SAFETY: an open list; `zero_cb` lives for the process.
                    unsafe { self.sent.set(list, compute, param, Arg::Cbv, zero_va) };
                }
            }
            if !self.bind_stage_root_views(list, stage, compute, memory.as_ref(), list_view, writes) {
                return false;
            }
        }
        true
    }

    fn fill_user_data_legacy(
        &mut self,
        compute: bool,
        entries: &[larp_shader::emit::UserData],
        made: &[(u8, u32)],
        memory: Option<&crate::memory::Ready>,
        values: &mut [u32],
    ) {
        for u in entries {
            if u.root == RootType::Other(larp_shader::emit::USER_VIEW_BIAS) {
                let roots = if compute { &self.compute } else { &self.graphics };
                values[u.index as usize] = view_bias(roots, &self.upload_blocks, u.slot, |a| {
                    self.memo.find(a, 1, Asker::ViewBias).map(|s| shadow_bias(s, a))
                });
                continue;
            }
            if let RootType::Other(kind) = u.root {
                values[u.index as usize] =
                    self.host_word(compute, kind, u.slot, u.dword, memory);
                continue;
            }
            let listed = made
                .iter()
                .find(|m| m.0 == u.slot && u.root == RootType::Table);
            values[u.index as usize] = match listed {
                Some(&(_, offset)) => offset,
                None => self.user_value(compute, u.slot, u.root, u.dword),
            };
        }
    }

    fn fill_user_data_plan(
        &mut self,
        compute: bool,
        steps: &[crate::pipeline::host::UserDataStep],
        made: &[(u8, u32)],
        memory: Option<&crate::memory::Ready>,
        values: &mut [u32],
    ) {
        use crate::pipeline::host::UserDataStep;
        for &step in steps {
            match step {
                UserDataStep::Constant { index, slot, dword } => {
                    let roots = if compute { &self.compute } else { &self.graphics };
                    values[index as usize] = match roots.get(usize::from(slot)) {
                        Some(Root::Constants(c)) => c.get(dword as usize).copied().unwrap_or(0),
                        _ => self.user_value(compute, slot, RootType::Constants, dword),
                    };
                }
                UserDataStep::Table { index, slot } => {
                    values[index as usize] = match made.iter().find(|m| m.0 == slot) {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, slot, RootType::Table, 0),
                    };
                }
                UserDataStep::ViewBias { index, slot } => {
                    let roots = if compute { &self.compute } else { &self.graphics };
                    values[index as usize] = view_bias(roots, &self.upload_blocks, slot, |a| {
                        self.memo.find(a, 1, Asker::ViewBias).map(|s| shadow_bias(s, a))
                    });
                }
                UserDataStep::PromoDeltas { index } => {
                    values[index as usize] = self.promo_deltas;
                }
                UserDataStep::PromoDeltasWide { index, dword } => {
                    values[index as usize] = self.promo_deltas_wide.get(dword as usize).copied().unwrap_or(0);
                }
                UserDataStep::QuadMask { index } => {
                    values[index as usize] = self.quad_bits;
                }
                UserDataStep::MemoryBase { index } => {
                    values[index as usize] = memory.map_or(0, |m| m.base);
                }
                UserDataStep::ViewAddressLo { index, slot, dword } => {
                    values[index as usize] =
                        self.host_word(compute, larp_shader::emit::USER_VIEW_ADDRESS, slot, dword, memory);
                }
                UserDataStep::ViewAddressHi { index, slot, dword } => {
                    values[index as usize] =
                        self.host_word(compute, larp_shader::emit::USER_VIEW_ADDRESS + 1, slot, dword, memory);
                }
                UserDataStep::Zero { index } => {
                    values[index as usize] = 0;
                }
                UserDataStep::UnknownHost { index, kind, slot } => {
                    values[index as usize] = self.host_word(compute, kind, slot, 0, memory);
                }
                UserDataStep::UnlistedRoot { index, slot, root } => {
                    values[index as usize] = self.user_value(compute, slot, root.into_root_type(), 0);
                }
            }
        }
    }

    // Leave the stage's root-view loop outside table and constant binding.
    fn bind_stage_root_views(
        &mut self,
        list: &HostList,
        stage: &crate::pipeline::host::Stage,
        compute: bool,
        memory: Option<&crate::memory::Ready>,
        list_view: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
        writes: bool,
    ) -> bool {
        let plan = &stage.plan;
        // The instance arrays of the top levels bound to the structure views (`crate::rt`).
        let mut arrays = [None; larp_shader::emit::sites::RTAS_VIEWS as usize];
        for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
            for &(slot, param) in views {
                if srv && slot == larp_shader::emit::SLOT_MEMORY {
                    list.note_open_picks();
                    // Ours: the directory of title memory by address.
                    if let Some(m) = memory {
                        // SAFETY: an open list; the directory lives as
                        // long as the process and the list holds it.
                        unsafe { self.sent.set(list, compute, param, Arg::Srv, m.directory) };
                    }
                    continue;
                }
                if srv && larp_shader::emit::sites::is_rtas_slot(slot) {
                    // Ours: the host top level of the structure view the shader's
                    // query traces (`crate::rt`).
                    let k = u32::from(slot - larp_shader::emit::sites::SLOT_RTAS);
                    let title = plan.structure_user[k as usize]
                        .and_then(|(slot, dword)| self.structure_view_address(compute, slot, dword));
                    let Some((gpu, array)) = crate::rt::structure(list, title, &stage.shader.hash, k) else {
                        return false;
                    };
                    // (its instance array, from the same look-up, for `u<SLOT_INSTANCES + k>`)
                    arrays[k as usize] = Some(array);
                    // SAFETY: an open list; the structure lives while the list holds it.
                    unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) };
                    continue;
                }
                if srv && slot == larp_shader::emit::SLOT_TABLES {
                    // Ours: the stage's table lists, a one-view table of
                    // the scratch chunk that holds them.
                    if let Some(handle) = list_view {
                        // SAFETY: an open list; the slot is in the bound
                        // view heap and the list holds the chunk.
                        unsafe { self.sent.set(list, compute, param, Arg::Table, handle.ptr) };
                    }
                    continue;
                }
                if srv && slot == larp_shader::emit::SLOT_STRIDES {
                    list.note_open_picks();
                    // Ours, not the title's: the shader picks buffers
                    // from the view heap by an index it computes.
                    match self.heap_buffers(list) {
                        // SAFETY: an open list; the table lives as long
                        // as the heap the list holds.
                        Some(gpu) => unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) },
                        None => once!("view heap: a shader picks buffers from one that is not set"),
                    }
                    continue;
                }
                if srv && slot == larp_shader::emit::SLOT_SHIFTS {
                    list.note_open_picks();
                    // Ours, not the title's: the bytes each raw buffer
                    // view of the bound view heap begins before the
                    // title's view, which the shader adds to its offsets.
                    match self.view_shifts(list) {
                        // SAFETY: an open list; the list holds the table.
                        Some(gpu) => unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) },
                        None => once!("view heap: a shader reads buffers through one that is not set"),
                    }
                    continue;
                }
                let Some(&Root::View(address, size)) = self.roots_ref(compute).get(usize::from(slot))
                else {
                    if !srv && !compute && crate::flicker::enabled() {
                        crate::flicker::slot("root_cbv_nullness", u64::from(param), true);
                    }
                    once!(slot, "root view: a shader reads one the title did not set");
                    // A root view left unset is undefined: zeros.
                    if srv && !root_srv_at(&mut self.sent, list, None, param, compute) {
                        return false;
                    }
                    continue;
                };
                if srv {
                    #[cfg(feature = "diagnostics")]
                    crate::nullviews::clear();
                    // The shader adds the bytes a raw view begins early by.
                    let gpu = self.root_srv(list, address, size, plan.biased(slot));
                    if !root_srv_at(&mut self.sent, list, gpu, param, compute) {
                        return false;
                    }
                    #[cfg(feature = "diagnostics")]
                    crate::nullviews::root_made(stage.shader.stage, &stage.shader.hash);
                    continue;
                }
                // A constant buffer view inside a block the list handed
                // out: the block's bytes (on 256 bytes of it only).
                let block = self
                    .upload_view(list, address)
                    .map(|(_, gpu)| gpu)
                    .filter(|gpu| gpu % 256 == 0);
                let gpu = block.or_else(|| root_view(list, &mut self.memo, address, size));
                if !compute && crate::flicker::enabled() {
                    crate::flicker::slot("root_cbv_nullness", u64::from(param),
                        address == 0 || size == 0 || gpu.is_none());
                }
                let Some(gpu) = gpu else { continue };
                // SAFETY: an open list; the address is in live memory.
                unsafe { self.sent.set(list, compute, param, Arg::Cbv, gpu) };
            }
        }
        for &(slot, param) in &stage.root_uavs {
            if crate::rt::is_positions_slot(slot) {
                // Ours: the positions' pool, or the instance array of the top level bound
                // to structure view k (`crate::rt`; a replacement that declares positions).
                let gpu = match crate::rt::instances_view(slot) {
                    Some(k) => arrays[k],
                    None => crate::rt::pool(),
                };
                let Some(gpu) = gpu else {
                    once!(slot, "dispatch: dropped, its shader reads positions the host side does not have (or its structure view is not bound)");
                    return false;
                };
                // SAFETY: an open list; the pool lives as long as the process, the array
                // while the list holds it.
                unsafe { self.sent.set(list, compute, param, Arg::Uav, gpu) };
                continue;
            }
            if slot == larp_shader::emit::sites::SLOT_RT_COUNTS {
                // Ours: comparison mode's counters (`crate::rt`).
                let Some(gpu) = crate::rt::counters() else { return false };
                // SAFETY: an open list; the buffer lives as long as the process.
                unsafe { self.sent.set(list, compute, param, Arg::Uav, gpu) };
                continue;
            }
            if slot == larp_shader::emit::SLOT_FAULTS {
                // Ours: where shaders note the pages they found empty.
                if let Some(m) = memory {
                    // SAFETY: an open list; the buffer lives as long as
                    // the process and the list holds it.
                    unsafe { self.sent.set(list, compute, param, Arg::Uav, m.faults) };
                }
                continue;
            }
            let address = match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address, _)) => Some(address),
                _ => {
                    once!(slot, "root view: a shader writes through one the title did not set");
                    None
                }
            };
            #[cfg(feature = "diagnostics")]
            crate::nullviews::clear();
            if !self.root_uav(list, address, param, compute, writes) {
                return false;
            }
            #[cfg(feature = "diagnostics")]
            crate::nullviews::root_made(stage.shader.stage, &stage.shader.hash);
        }
        true
    }

    #[cold]
    #[inline(never)]
    fn record_parity_bind(&self, p: &HostPipeline, compute: bool) {
        let ci = usize::from(compute);
        let roots = if compute { &self.compute } else { &self.graphics };

        let mut shader_hash: u64 = 0xcbf2_9ce4_8422_2325;
        for stage in &p.stages {
            for &b in stage.shader.stage.as_bytes() {
                shader_hash ^= u64::from(b);
                shader_hash = shader_hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
            for &b in stage.shader.hash.as_bytes() {
                shader_hash ^= u64::from(b);
                shader_hash = shader_hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }

        let mut root_mask: u64 = 0;
        let mut const_hash: u64 = 0xcbf2_9ce4_8422_2325;
        for (i, r) in roots.iter().enumerate() {
            let non_empty = match r {
                Root::None => false,
                Root::Table(addr) => *addr != 0,
                Root::View(addr, _) => *addr != 0,
                Root::Constants(vals) => {
                    for &v in vals {
                        const_hash ^= u64::from(v);
                        const_hash = const_hash.wrapping_mul(0x0000_0100_0000_01b3);
                    }
                    !vals.is_empty()
                }
            };
            if non_empty && i < 64 {
                root_mask |= 1u64 << i;
            }
        }

        let title_null = if self.heaps[0] != 0 {
            crate::descriptor::heap(self.heaps[0] as This)
                .host()
                .map(|h| h.title_null())
        } else {
            None
        };
        let null_const = self.list_views.get(&(self.heaps[0], self.view_heap_id, 0)).copied();

        let mut null_root_views: u32 = 0;
        let mut null_table_entries: u32 = 0;
        for stage in &p.stages {
            for tp in &stage.plan.tables {
                let slot = usize::from(tp.slot);
                match roots.get(slot) {
                    Some(Root::Table(addr)) if *addr != 0 => {
                        if let Some(st) = self.table_slots[ci].get(slot) {
                            let built = match st.described {
                                Described::Transient(_) => Some(st.built.as_ref()),
                                Described::Persistent(idx) => self.persistent.get(idx),
                                Described::None => None,
                            };
                            if let Some(b) = built {
                                for (k, named) in tp.named.iter().enumerate() {
                                    if named.is_some() {
                                        let is_null_word = b.words.get(k).is_some_and(|&w| {
                                            title_null == Some(w) || null_const == Some(w)
                                        });
                                        let is_refused = b.at.get(k).copied().unwrap_or(0)
                                            .checked_sub(1)
                                            .and_then(|ei| b.entries.get(ei as usize))
                                            .is_some_and(|&e| Own::of(e) == Own::Refused);
                                        if is_null_word || is_refused {
                                            null_table_entries += 1;
                                            if larp_core::phase::parity_role() == 2 {
                                                static LOGGED: AtomicU64 = AtomicU64::new(0);
                                                if LOGGED.fetch_add(1, Ordering::Relaxed) < 32 {
                                                    tracing::info!(
                                                        shader = %stage.shader.hash,
                                                        stage = stage.shader.stage,
                                                        root_slot = slot,
                                                        entry = k,
                                                        kind = ?named,
                                                        is_null_word,
                                                        is_refused,
                                                        "PARITY_NULL_TBL_ENTRY"
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            } else {
                                null_root_views += 1;
                            }
                        }
                    }
                    _ => {
                        null_root_views += 1;
                    }
                }
            }
            for &(slot, _) in &stage.root_cbvs {
                if !matches!(roots.get(usize::from(slot)), Some(Root::View(a, _)) if *a != 0) {
                    null_root_views += 1;
                }
            }
            for &(slot, _) in &stage.root_srvs {
                if slot == larp_shader::emit::SLOT_MEMORY
                    || slot == larp_shader::emit::SLOT_TABLES
                    || slot == larp_shader::emit::SLOT_STRIDES
                    || slot == larp_shader::emit::SLOT_SHIFTS
                    || larp_shader::emit::sites::is_rtas_slot(slot)
                {
                    continue;
                }
                if !matches!(roots.get(usize::from(slot)), Some(Root::View(a, _)) if *a != 0) {
                    null_root_views += 1;
                }
            }
            for &(slot, _) in &stage.root_uavs {
                if slot == larp_shader::emit::SLOT_FAULTS
                    || slot == larp_shader::emit::sites::SLOT_RT_COUNTS
                    || crate::rt::is_positions_slot(slot)
                {
                    continue;
                }
                if !matches!(roots.get(usize::from(slot)), Some(Root::View(a, _)) if *a != 0) {
                    null_root_views += 1;
                }
            }
        }

        let (vp_w, vp_h) = self
            .viewports
            .first()
            .map(|v| (v.Width as u32, v.Height as u32))
            .unwrap_or((0, 0));

        larp_core::phase::parity_record(larp_core::phase::ParityDraw {
            role: 0,
            marker: 0,
            compute,
            rt_count: self.targets.len() as u8,
            has_dsv: self.depth != 0,
            shader_hash,
            vp_w,
            vp_h,
            root_mask,
            null_roots: (null_root_views << 16) | (null_table_entries & 0xFFFF),
            const_hash,
        });
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer.
    fn root_uav(&mut self, list: &HostList, address: Option<u64>, param: u32, compute: bool, writes: bool) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        let find = |a: u64| {
            let s = crate::descriptor::host::find_in_list(a, 1)?;
            let flags = s.host_shape().1;
            if flags.0 & UNORDERED == 0 {
                once!("root UAV: of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a);
            #[cfg(feature = "diagnostics")]
            crate::rootsize::used(true, a, 0, len, s.left(a));
            s.refresh(list, a, len, Ask::sizeless(Who::RootUav));
            if writes {
                s.gpu_writes_sizeless(list, a, len);
            }
        };
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("draw: dropped, a root UAV without a bound view heap");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0), host.paging_id());
        let index = if let Some((index, shadow)) = self.root_uav_slots.get(&key) {
            if let (Some(a), Some(s)) = (address, shadow) {
                ready(a, s);
            }
            *index
        } else {
            let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
            let Some(index) = host.dynamic(1) else {
                return false;
            };
            #[cfg(feature = "diagnostics")]
            crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::SLOTS_ROOT_UAVS, 1);
            self.dynamic.push(((key.0, host.paging_id()), index, 1));
            if let Some((a, s)) = &shadow {
                let offset = s.buffer_offset(*a);
                // Raw views start on 16 bytes: from the 16 bytes
                // below, and the shader adds the rest to its offsets
                // (`larp_shader::emit::USER_VIEW_BIAS`).
                let bias = offset & 15;
                let len = s.left(*a);
                host.raw_uav_at(index, &s.buffer, offset - bias, len + bias);
                ready(*a, s);
            }
            if shadow.is_none() {
                host.null_raw_uav_at(index);
                #[cfg(feature = "diagnostics")]
                if let Some(a) = address {
                    use crate::descriptor::host::buffer_null as w;
                    crate::nullviews::path(crate::nullviews::PATH_ROOT);
                    crate::nullviews::made_null(if crate::shadow::find(a, 1).is_some() { w::NOT_WRITABLE } else { w::NO_COPY });
                }
            }
            self.root_uav_slots
                .insert(key, (index, shadow.map(|(_, s)| s)));
            index
        };
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe { self.sent.set(list, compute, param, Arg::Table, handle.ptr) };
        true
    }

    /// The host address a root SRV at `address` is bound at
    /// ([`root_srv_at`]): of its bytes in a block the list handed out
    /// (`UploadBlock`: the block's bytes in this host list's upload memory,
    /// no copy of title memory, nothing to bring up to date), or in the
    /// title buffer's host copy, brought up to date and held by the list
    /// ([`refresh_root_srv`]); from the 16 bytes below for a shader that
    /// adds the rest (`larp_shader::emit::USER_VIEW_BIAS`). None, for
    /// zeros: a null address, no host copy, or an address not on 16 bytes
    /// of a shader that adds nothing (its every read would be shifted).
    ///
    /// A root descriptor, not a view: the title binds a root SRV at every
    /// draw by its address alone, and a descriptor is that address in the
    /// host copy, with no slot taken and no view made for a bind. Nothing
    /// bounds the shader's reads; the copy reaches to its buffer's end.
    /// shortcut: a root view has no size; without the engine's
    /// (`crate::rootsize`) all that is left of its buffer is brought up to
    /// date. (Root views were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
    /// streams of a cutscene frame reach further, and what lay past the
    /// first megabyte was never brought up to date - meshes without bodies,
    /// exploded triangles.)
    fn root_srv(&mut self, list: &HostList, address: u64, size: u64, biased: bool) -> Option<u64> {
        #[cfg(feature = "diagnostics")]
        let null = |why: u8| {
            crate::nullviews::path(crate::nullviews::PATH_ROOT);
            crate::nullviews::made_null(why);
        };
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::buffer_null;
        if crate::shadow::in_null_page(address) {
            return None;
        }
        let (gpu, offset) = if self.in_upload_block(address) {
            let Some((offset, gpu)) = self.upload_view(list, address) else {
                #[cfg(feature = "diagnostics")]
                null(buffer_null::NO_COPY);
                return None;
            };
            (gpu, offset)
        } else {
            let Some(s) = self.memo.find(address, 1, Asker::RootSrv) else {
                #[cfg(feature = "diagnostics")]
                null(buffer_null::NO_COPY);
                return None;
            };
            refresh_root_srv(list, s, address, size, s.left(address));
            (s.gpu(address), s.buffer_offset(address))
        };
        match (biased, offset & 15) {
            (true, bias) => Some(gpu - bias),
            (false, 0) => Some(gpu),
            (false, _) => {
                once!(address = format_args!("{address:#x}"), "root SRV: not on 16 bytes, it reads zeros");
                #[cfg(feature = "diagnostics")]
                null(buffer_null::ROOT_OFF_16);
                None
            }
        }
    }

    /// `LARP_FAST_HEAP_TABLES=0` disables the early `(list.id(), heaps)` cache
    /// check in `heap_buffers` and `view_shifts` (default: on).
    #[inline]
    fn fast_heap_tables() -> bool {
        crate::perf_flags::fast_heap_tables()
    }

    /// For a shader that reads buffers through descriptors from tables or
    /// the view heap: the GPU address of the bound view heap's table of raw
    /// view shifts by host slot (`larp_shader::emit::SLOT_SHIFTS`), held
    /// by `list`.
    fn view_shifts(&mut self, list: &HostList) -> Option<u64> {
        let id = list.id();
        if Self::fast_heap_tables()
            && self.heap_tables[1].0 == id
            && self.heap_tables[1].1 == self.heaps
            && self.heap_tables[1].2 != 0
        {
            return Some(self.heap_tables[1].2);
        }
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.shifts_gpu()?;
        let asked = (id, self.heaps, gpu);
        if self.heap_tables[1] == asked {
            return Some(gpu);
        }
        self.heap_tables[1] = asked;
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.shifts_buffer()
            && list.first_use(buffer.as_raw() as usize)
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&mut self, list: &HostList) -> Option<u64> {
        let _zone = larp_tracy::zone_fine!("draw: heap buffer views pass");
        let id = list.id();
        if Self::fast_heap_tables()
            && self.heap_tables[0].0 == id
            && self.heap_tables[0].1 == self.heaps
            && self.heap_tables[0].2 != 0
        {
            return Some(self.heap_tables[0].2);
        }
        let (object, heap) = self
            .heaps
            .iter()
            .copied()
            .filter(|&h| h != 0)
            .map(|h| (h, crate::descriptor::heap(h as This)))
            .find(|(_, h)| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        let asked = (id, self.heaps, gpu);
        if self.heap_tables[0] == asked {
            return Some(gpu);
        }
        self.heap_tables[0] = asked;
        // The sweep is once per list, but every bound table must live until
        // execution, including a second heap bound after the first sweep.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // One key per list, as textures have: no title resource is there.
        const ONCE: usize = crate::heapahead::ASKED;
        if !list.first_use(ONCE) {
            return Some(gpu);
        }
        // `LARP_HEAP_AHEAD=1`: the frame's pass was started ahead of the frame
        // on our background thread and its list will be submitted before us.
        if let Some(pass) = crate::heapahead::serves(object) {
            list.set_heap_ahead_pass(pass);
            return Some(gpu);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame.
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        // Publish `DONE_FRAME` / `COMPLETED_FRAME` only after mirroring changed
        // buffer descriptors and queueing shadow refreshes under `HostHeap::picks`,
        // so concurrent recording threads cannot record `BatchCullMeshlets`
        // against stale descriptors while another thread is mid-pass.
        // With `LARP_HEAP_PASS_CLAIM` (default ON), the winning
        // recorder atomically claims `stamp = frame.saturating_add(1)` before
        // acquiring `HostHeap::picks`, so the other 7 subrender workers return
        // immediately instead of stalling behind the mutex.

        static CLAIMED_FRAME: AtomicU64 = AtomicU64::new(0);
        static COMPLETED_FRAME: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        if let Some(pass) = crate::heapahead::made_in_order(heap, host, frame) {
            list.set_heap_ahead_pass(pass);
            return Some(gpu);
        }
        if crate::perf_flags::heap_pass_claim() {
            let stamp = frame.saturating_add(1);
            if CLAIMED_FRAME.load(Ordering::Acquire) >= stamp {
                return Some(gpu);
            }
            let completed = COMPLETED_FRAME.load(Ordering::Acquire);
            if DEFER_HEAP_PASS.with(|d| d.get())
                && completed > 0
                && frame <= (completed - 1).saturating_add(1)
            {
                return Some(gpu);
            }
            if CLAIMED_FRAME.fetch_max(stamp, Ordering::AcqRel) >= stamp {
                return Some(gpu);
            }
            Self::heap_buffers_pass_with_done(list, heap, host, frame, Some((&COMPLETED_FRAME, stamp)));
        } else {
            let stamp = frame.saturating_add(1);
            let completed = HEAP_PASS.completed.load(Ordering::Acquire);
            if completed >= stamp {
                return Some(gpu);
            }
            if DEFER_HEAP_PASS.with(|d| d.get())
                && completed > 0
                && frame <= (completed - 1).saturating_add(1)
            {
                return Some(gpu);
            }
            match HEAP_PASS.turn(stamp, !heap_pass_defer_wait()) {
                PassTurn::Done => {}
                PassTurn::Owed => {
                    self.heap_pass_owed = self.heap_pass_owed.max(stamp);
                    self.heap_pass_heap = self.heaps[0];
                    HEAP_PASS_OWED.fetch_add(1, Ordering::Relaxed);
                }
                PassTurn::Run(pass) => {
                    Self::heap_buffers_pass_with_done(list, heap, host, frame, None);
                    pass.finish();
                }
            }
        }
        Some(gpu)
    }

    /// Settles any deferred heap pass owed by this list part before closing it.
    pub(crate) fn settle_before_close(&mut self, list: &HostList) {
        let owed = std::mem::replace(&mut self.heap_pass_owed, 0);
        let heap_handle = std::mem::replace(&mut self.heap_pass_heap, 0);
        if owed == 0 || HEAP_PASS.completed.load(Ordering::Acquire) >= owed {
            return;
        }
        HEAP_PASS_SETTLE_WAITS.fetch_add(1, Ordering::Relaxed);
        let started = std::time::Instant::now();
        if let PassTurn::Run(pass) = HEAP_PASS.turn(owed, true)
            && heap_handle != 0
        {
            let heap = crate::descriptor::heap(heap_handle as This);
            if let Some(host) = heap.host() {
                Self::heap_buffers_pass_with_done(list, heap, host, owed.saturating_sub(1), None);
                pass.finish();
            }
        }
        HEAP_PASS_SETTLE_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    /// Cold once-per-frame body of [`State::heap_buffers`], kept out-of-line so
    /// [`State::bind`] stays compact in I-cache.
    #[inline(never)]
    pub(crate) fn heap_buffers_pass(
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
    ) {
        Self::heap_buffers_pass_with_done(list, heap, host, frame, None);
    }

    #[inline(never)]
    fn heap_buffers_pass_with_done(
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        done_gate: Option<(&AtomicU64, u64)>,
    ) {
        let started = std::time::Instant::now();
        let fast = fast_heap_pass();
        // Diagnostics: the pass is a phase of its own (`crate::vmcalls`).
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::HeapPass);
        // Per host heap: what each slot's buffer view reads, kept from pass
        // to pass ([`Picks`]; to look at all 83,000 slots takes 0.1 s at
        // best). A pass looks again at the slots something named since the
        // last one: the title wrote the slot (`HostHeap::buffer_changes`),
        // a release ended its view (`descriptor::ended_in`), or the host
        // copies of its memory changed (`descriptor::stage::changes_in`).
        // At a heap's first pass, and after more releases or changes than
        // their logs keep, it looks at all of them.
        let mut kept = host.picks().lock().unwrap_or_else(|e| e.into_inner());
        if let Some((d, stamp)) = done_gate {
            let done = if stamp == u64::MAX {
                d.load(Ordering::Acquire) == frame
            } else {
                d.load(Ordering::Acquire) >= stamp
            };
            if done {
                return;
            }
        }
        let picks: &mut Picks = kept.get_or_insert_with(Default::default);
        let (slots, named) = Self::heap_buffer_slots(host, picks, fast);
        Self::refresh_heap_buffer_picks(heap, host, picks, &slots, named, fast);
        // Per host copy, the span its picked views cover ([`Picks`]' own).
        let views = picks.views;
        let (spans_len, bytes): (usize, u64) = if fast {
            let bytes = if tracing::enabled!(tracing::Level::DEBUG) {
                picks.spans_vec.iter().map(|s| s.2 - s.1).sum()
            } else {
                0
            };
            let len = picks.spans_vec.len();
            #[cfg(not(feature = "diagnostics"))]
            if heap_held_snap_enabled() {
                let snap = picks.held_snapshot();
                list.refresh_heap_held(&snap, frame);
                if let Some((d, stamp)) = done_gate {
                    if stamp == u64::MAX {
                        d.store(frame, Ordering::Release);
                    } else {
                        d.fetch_max(stamp, Ordering::Release);
                    }
                }
                drop(kept);
            } else {
                list.refresh_heap_spans(&picks.spans_vec, frame);
                if let Some((d, stamp)) = done_gate {
                    if stamp == u64::MAX {
                        d.store(frame, Ordering::Release);
                    } else {
                        d.fetch_max(stamp, Ordering::Release);
                    }
                }
                drop(kept);
            }
            #[cfg(feature = "diagnostics")]
            {
                list.refresh_heap_spans(&picks.spans_vec, frame);
                if let Some((d, stamp)) = done_gate {
                    if stamp == u64::MAX {
                        d.store(frame, Ordering::Release);
                    } else {
                        d.fetch_max(stamp, Ordering::Release);
                    }
                }
                drop(kept);
            }
            (len, bytes)
        } else {
            let spans = match picks.spans_cache.as_ref() {
                Some(cached) => std::sync::Arc::clone(cached),
                None => {
                    let rebuilt: Vec<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> = picks
                        .spans
                        .values()
                        .filter_map(|span| Some((span.shadow.clone(), *span.from.keys().next()?, *span.to.keys().next_back()?)))
                        .collect();
                    let arc = std::sync::Arc::new(rebuilt);
                    picks.spans_cache = Some(std::sync::Arc::clone(&arc));
                    arc
                }
            };
            let bytes: u64 = if tracing::enabled!(tracing::Level::DEBUG) {
                spans.iter().map(|s| s.2 - s.1).sum()
            } else {
                0
            };
            // Memory that is not write-watched is copied whole by every refresh.
            // It was once refreshed only every 120 frames (unmapped pages read
            // one by one cost 14 GB a frame in one run, before they were
            // remembered): streamed geometry then drew from stale buffers, and
            // the garbage ended runs (the card stopped answering 14-90 frames
            // into the opening cutscene; with every frame it ran on). The pass
            // costs some 30 ms a frame this way.
            if crate::perf_flags::whole_atomic() {
                for (shadow, from, to) in spans.iter() {
                    const EVERY: u64 = 1;
                    if shadow.unwatched() {
                        shadow.refresh_whole_once(frame, EVERY, *from, *to, |from, to| {
                            shadow.refresh(list, from, to - from, Ask::sized(Who::HeapViews, to - from));
                        });
                    } else {
                        shadow.refresh(list, *from, to - from, Ask::sized(Who::HeapViews, to - from));
                    }
                }
            } else {
                for (shadow, from, to) in spans.iter() {
                    for (from, to) in shadow.unrefreshed_in_frame(frame, *from, *to).into_iter().flatten() {
                        shadow.refresh(list, from, to - from, Ask::sized(Who::HeapViews, to - from));
                    }
                }
            }
            if let Some((d, stamp)) = done_gate {
                if stamp == u64::MAX {
                    d.store(frame, Ordering::Release);
                } else {
                    d.fetch_max(stamp, Ordering::Release);
                }
            }
            drop(kept);
            (spans.len(), bytes)
        };
        HEAP_PASS_VIEWS[0].fetch_add(slots.len() as u64, Ordering::Relaxed);
        HEAP_PASS_VIEWS[1].fetch_add(spans_len as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        // The first pass and every growth of the set by half.
        let seen = LOGGED.load(Ordering::Relaxed);
        if u64::from(views) > seen + seen / 2 {
            LOGGED.store(u64::from(views), Ordering::Relaxed);
            tracing::debug!(
                slots = slots.len(),
                views,
                copies = spans_len,
                mb = bytes >> 20,
                ms = started.elapsed().as_millis(),
                "buffer views picked by index: those of the heap made ready"
            );
        }
    }

    #[inline(never)]
    fn heap_buffer_slots(
        host: &crate::descriptor::host::HostHeap, picks: &mut Picks, fast: bool,
    ) -> (Vec<u32>, usize) {
        // The counts before anything is resolved: what this pass finds
        // shows every change and release up to them, and a later one names
        // its slots at the next pass.
        let seq = crate::descriptor::stage::seq();
        let ended = crate::descriptor::ended_count();
        let changes = crate::descriptor::stage::changes_in(picks.seq, seq);
        let entries = crate::descriptor::ended_in(picks.ended, ended);
        let mut slots = host.buffer_changes();
        let mut why = [0u64; 5];
        let all = match (picks.passes, changes, entries) {
            (1.., Some(changes), Some(entries)) => {
                let written = slots.len();
                for entry in entries {
                    if let Some(at) = picks.by_entry.get(&entry) {
                        at.extend_to(&mut slots);
                    }
                }
                let released = slots.len();
                if !changes.is_empty() {
                    let changes = joined(changes);
                    if fast {
                        picks.by_watch.collect_meeting(&changes, &mut slots);
                    } else {
                        picks.by_watch.collect_meeting_linear(&changes, &mut slots);
                    }
                }
                why[0] = written as u64;
                why[1] = (released - written) as u64;
                why[2] = (slots.len() - released) as u64;
                false
            }
            _ => {
                slots.extend(host.buffer_slots());
                slots.extend(picks.slots.keys().copied());
                true
            }
        };
        slots.sort_unstable();
        slots.dedup();
        if all {
            why[3] = slots.len() as u64;
        }
        picks.seq = seq;
        picks.ended = ended;
        picks.passes += 1;
        // In a diagnostics build, the sweep: a share of the heap's buffer
        // slots at every pass, named or not, so that each is looked at once
        // in `SWEEP_PASSES` passes. It checks the events above: a slot it
        // finds changed that none of them named is counted and said
        // (`HEAP_SWEEP_FOUND`), and brought up to date as a named one is.
        // (One run: none found in 45 reports, 16,000 slots swept a frame.)
        // Without it a slot is looked at when an event names it, and at no
        // other time.
        let named = slots.len();
        #[cfg(feature = "diagnostics")]
        if !all {
            let share = host.buffer_slot_count().div_ceil(SWEEP_PASSES);
            let swept = host.buffer_slots_from(picks.cursor, share);
            picks.cursor = match swept.last() {
                Some(&last) if swept.len() == share => last.saturating_add(1),
                _ => 0,
            };
            for slot in swept {
                if slots[..named].binary_search(&slot).is_err() {
                    slots.push(slot);
                }
            }
            why[4] = (slots.len() - named) as u64;
        }
        for (count, n) in HEAP_PASS_WHY.iter().zip(why) {
            count.fetch_add(n, Ordering::Relaxed);
        }
        (slots, named)
    }

    #[inline(never)]
    fn refresh_heap_buffer_picks(
        heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap,
        picks: &mut Picks, slots: &[u32], named: usize, fast: bool,
    ) {
        // Whether the device was there before the pass: a view that removes
        // it is named below.
        #[cfg(feature = "diagnostics")]
        let (seq, ended) = (picks.seq, picks.ended);
        #[cfg(feature = "diagnostics")]
        let _ = fast;
        #[cfg(not(feature = "diagnostics"))]
        let _ = (named, host);
        static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let mut alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
        for (n, &index) in slots.iter().enumerate() {
            #[cfg(feature = "diagnostics")]
            let _before = picks.take(index);
            // For a slot of the sweep's share: whether the title wrote it
            // since the pass began, and the counts now. Taken before the
            // look, which may make a copy itself.
            #[cfg(feature = "diagnostics")]
            let swept = (n >= named)
                .then(|| (host.buffer_changed(index), crate::descriptor::stage::seq(), crate::descriptor::ended_count()));
            let handle = heap.handle(index);
            let peek = handle.and_then(crate::descriptor::host::HeapPickPeek::at);
            let view = match &peek {
                Some(peek) if peek.skips_making() => Some(peek.view.clone()),
                _ => handle.and_then(|handle| host.mirror(index, handle, true)),
            };
            let now = match (&view, handle) {
                (Some(view), Some(handle)) => {
                    // Every 64 views while the device lives (a cheap query).
                    if alive
                        && n % 64 == 63
                        && let Some(why) = crate::descriptor::host::device_removed()
                    {
                        alive = false;
                        GONE.store(true, Ordering::Relaxed);
                        let last: Vec<String> = slots[n - 63..=n]
                            .iter()
                            .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
                            .map(|s| s.chars().take(200).collect())
                            .collect();
                        tracing::error!(why, slot = index, "host device: removed while buffer views of the heap were made; one of: {last:#?}");
                        crate::host::log_removal_context();
                    }
                    // The copy the slot shows (`buffer_copy`), not the one
                    // the view's range alone would find.
                    let pick = match peek {
                        Some(peek) => peek.pick(view),
                        None => crate::descriptor::host::buffer_copy_watched_for_pick(view),
                    };
                    pick.map(|(found, watch)| {
                        let copy = found.map(|((shadow, address, len), _)| {
                            #[cfg(feature = "diagnostics")]
                            if host.shows(index, &shadow.buffer) == Some(false) {
                                HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
                            }
                            (shadow.shared(), address, address + len)
                        });
                        Picked { copy, watch, entry: crate::descriptor::entry_at(handle) }
                    })
                }
                _ => None,
            };
            #[cfg(feature = "diagnostics")]
            if let Some((written, seq_then, ended_then)) = swept
                && let before = &_before
                && let Some(what) = Picks::unheard(before.as_ref(), view.is_some(), now.as_ref())
                && !written
            {
                // Named since the pass began, for the next pass: by a
                // change of the copies of its memory, or by a release that
                // ended its view. (A log that lost some counts as naming.)
                let watches = [before.as_ref().map(|p| p.watch), now.as_ref().map(|p| p.watch)];
                let changed = crate::descriptor::stage::changes_in(seq, seq_then).is_none_or(|told| {
                    let told = joined(told);
                    watches.iter().flatten().any(|watch| meets(&told, *watch))
                });
                let released = crate::descriptor::ended_in(ended, ended_then).is_none_or(|gone| {
                    before.as_ref().and_then(|p| p.entry).is_some_and(|entry| gone.contains(&entry))
                });
                if !changed && !released {
                    HEAP_SWEEP_FOUND[what].fetch_add(1, Ordering::Relaxed);
                    static SAID: AtomicU64 = AtomicU64::new(0);
                    if SAID.fetch_add(1, Ordering::Relaxed) < 32 {
                        const WHAT: [&str; 5] = [
                            "its view had ended",
                            "its memory has no copy any more",
                            "its memory has a copy where it had none",
                            "its memory has another copy",
                            "its view reads another range of the same copy",
                        ];
                        let text: String =
                            view.as_ref().map(|v| format!("{v:?}")).unwrap_or_default().chars().take(200).collect();
                        tracing::warn!(
                            slot = index,
                            found = WHAT[what],
                            watched = ?before.as_ref().map(|p| format!("{:#x}..{:#x}", p.watch.0, p.watch.1)),
                            entry = ?before.as_ref().and_then(|p| p.entry),
                            view = %text,
                            "buffer views picked by index: the sweep found a slot changed that no event had named (the \
                             first 32 are said)"
                        );
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            if let Some(now) = now {
                picks.put(index, now);
            }
            #[cfg(not(feature = "diagnostics"))]
            if fast {
                picks.replace(index, now);
            } else {
                picks.take(index);
                if let Some(now) = now {
                    picks.put(index, now);
                }
            }
        }
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written.
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a, size) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        if *size != 0 {
                            let _ = write!(text, " of {size} bytes");
                        }
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Diagnostics: a draw, dispatch or indirect execution was recorded
    /// into `list` (`compute`: with the compute roots). Its unordered access
    /// views ([`State::view_keys`]) are compared with those bound earlier in
    /// the host list (`crate::barriers` counts):
    /// - `indirect`, an indirect execution of the title's record: `None`
    ///   when clamped, else the record's range. As
    ///   [`crate::barriers::Execution`] has it: the record in a view bound
    ///   earlier in the list, and
    ///   whether a title barrier ordering execute-indirect stands after the
    ///   last such bind; or bound nowhere earlier in it.
    /// - Whether a command that may store bound one of the views earlier in
    ///   the list with no barrier call since: on the host nothing orders the
    ///   two (texture transitions the layer records at binds are not
    ///   counted as barrier calls: an upper bound).
    #[cfg(feature = "diagnostics")]
    fn note_views(&mut self, list: &HostList, compute: bool, indirect: Option<Option<(u64, u64)>>) {
        let (calls, ordering) = crate::barriers::epochs(list);
        let id = list.id();
        let mut views = self.views.take().unwrap_or_default();
        if views.list != id {
            views.bound.clear();
            views.indirect = false;
            views.list = id;
        }
        views.keys.clear();
        let stores = self.view_keys(compute, &mut views.keys);
        if let Some(record) = indirect {
            use crate::barriers::Execution;
            let first = !std::mem::replace(&mut views.indirect, true);
            let e = match record {
                None => Execution::Clamped,
                Some((at, len)) => {
                    let r = ViewKey::Range(at, at.saturating_add(len.max(1)));
                    match views.bound.iter().filter(|b| b.key.meets(&r)).map(|b| b.ordering).max() {
                        Some(last) => Execution::Bound(last < ordering),
                        None => Execution::Elsewhere,
                    }
                }
            };
            crate::barriers::execution(e, first);
        }
        if views.keys.iter().any(|k| views.bound.iter().any(|b| b.stored == Some(calls) && b.key.meets(k))) {
            crate::barriers::unordered(indirect.is_some());
        }
        let Views { bound, keys, .. } = views.as_mut();
        for k in keys.iter() {
            match bound.iter_mut().find(|b| b.key == *k) {
                Some(b) => {
                    b.ordering = ordering;
                    if stores {
                        b.stored = Some(calls);
                    }
                }
                None => bound.push(Bound { key: *k, ordering, stored: stores.then_some(calls) }),
            }
        }
        self.views = Some(views);
    }

    /// Diagnostics: the unordered access views the bound pipeline's stages
    /// name, into `keys`: root views by the title's address and the size
    /// its setter stored (4 bytes when none), the first view of each table
    /// entry the program reads as unordered access (buffers by the range
    /// they view, textures by resource); the layer's own slots and the views
    /// a program picks from the heap by index are not seen. Whether a stage
    /// may store.
    #[cfg(feature = "diagnostics")]
    fn view_keys(&self, compute: bool, keys: &mut Vec<ViewKey>) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let roots = self.roots_ref(compute);
        let mut stores = false;
        for stage in &p.stages {
            let t = stage.translated();
            stores |= t.stores || t.stores_images;
            for &(slot, _) in &stage.root_uavs {
                if slot >= larp_shader::emit::sites::SLOT_RTAS {
                    continue;
                }
                if let Some(&Root::View(address, size)) = roots.get(usize::from(slot)) {
                    keys.push(ViewKey::Range(address, address.saturating_add(size.max(4))));
                }
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Uav) {
                let Some(&Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                    continue;
                };
                let Some(view) = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) else {
                    continue;
                };
                let key = match (crate::descriptor::host::buffer_range(&view), &view) {
                    (Some((at, len)), _) => ViewKey::Range(at, at.saturating_add(len.max(1))),
                    (None, View::Unordered(r, _, desc)) => match crate::resource::buffer_bytes(*r as This) {
                        Some((base, size)) if desc.is_none() => {
                            ViewKey::Range(base as u64, (base as u64).saturating_add(size.max(1)))
                        }
                        _ => ViewKey::Texture(*r),
                    },
                    (None, View::Placed(true, _, desc)) => {
                        ViewKey::Texture((u64::from(desc[10]) | u64::from(desc[11]) << 32) as usize)
                    }
                    _ => continue,
                };
                keys.push(key);
            }
        }
        stores
    }

    #[cold]
    #[inline(never)]
    fn mini_pix_pso(&self, pipeline: This, host: Option<&HostPipeline>, state: &'static str) -> crate::mini_pix::PsoDictEntry {
        let (key_opt, _) = crate::pipeline::indirect_drop_identity(pipeline);
        let hash_128 = key_opt
            .map(|k| format!("{k:032x}"))
            .unwrap_or_else(|| format!("ptr_{:x}", pipeline as usize));
        let mut vs = None;
        let mut ps = None;
        let mut cs = None;
        let mut ms = None;
        let mut as_stage = None;
        let mut replace_hit = false;
        let mut replace_file = None;
        let mut shader_class = None;
        if let Some(p) = host {
            for st in &p.stages {
                let h = st.shader.hash.clone();
                if let Some(rf) = crate::shader_replace::lookup_replace_file(&h, st.shader.stage, p.pc_meta.is_some()) {
                    replace_hit = true;
                    if replace_file.is_none() {
                        replace_file = Some(rf);
                    }
                }
                if shader_class.is_none() {
                    if h == "55679a0547649d0b" || h == "89d08e561897d4e5" {
                        shader_class = Some("tree_batch_cull".to_owned());
                    } else if h == "17af15c4015cb4b6" {
                        shader_class = Some("prop_batch_cull".to_owned());
                    } else if st.shader.shadow {
                        shader_class = Some("shadow".to_owned());
                    } else if st.shader.cull {
                        shader_class = Some("cull".to_owned());
                    }
                }
                match st.shader.stage {
                    "vertex" | "vs" => vs = Some(h),
                    "pixel" | "ps" => ps = Some(h),
                    "compute" | "cs" => cs = Some(h),
                    "mesh" | "ms" => ms = Some(h),
                    "amplification" | "as" => as_stage = Some(h),
                    _ => {}
                }
            }
        }
        crate::mini_pix::PsoDictEntry {
            hash_128,
            vs,
            ps,
            cs,
            ms,
            as_stage,
            replace_hit,
            replace_file,
            shader_class,
            state,
        }
    }

    #[cold]
    #[inline(never)]
    fn mini_pix_null_slots(&self, host: Option<&HostPipeline>, compute: bool) -> Vec<u32> {
        let mut nulls = Vec::new();
        let Some(p) = host else { return nulls };
        let roots = self.roots_ref(compute);
        for st in &p.stages {
            for &(slot, _) in &st.root_cbvs {
                let is_null = match roots.get(usize::from(slot)) {
                    Some(&Root::View(addr, _)) => addr == 0,
                    _ => true,
                };
                if is_null && !nulls.contains(&u32::from(slot)) {
                    nulls.push(u32::from(slot));
                }
            }
        }
        nulls
    }

    #[cold]
    #[inline(never)]
    fn mini_pix_cull_uavs_and_cbvs(&self, host: &HostPipeline, compute: bool, pso_hash: &str) -> Vec<u64> {
        let mut uavs = Vec::new();
        // Watch CS_Tree_BatchCull / CS_Prop_BatchCull 5-buffer heap UAV offsets (from wt-flicker-flight-recorder).
        const TREE_OFFSETS: &[(usize, u32)] = &[(4, 5920), (5, 32), (5, 64), (5, 96), (5, 128)];
        let Some(stage) = host.stages.first() else { return uavs };
        let watched_offsets: Option<&[(usize, u32)]> = match stage.shader.hash.as_str() {
            "55679a0547649d0b" | "89d08e561897d4e5" => Some(TREE_OFFSETS),
            "17af15c4015cb4b6" => Some(&TREE_OFFSETS[..4]),
            _ => None,
        };
        if let Some(offsets) = watched_offsets {
            let mut user_data = [None; 12];
            for word in &stage.translated().host.user_data {
                if let Some(slot) = user_data.get_mut(word.index as usize) {
                    *slot = Some(self.user_value(compute, word.slot, word.root, word.dword));
                }
            }
            if let Some(&handle) = self.heaps.first().filter(|&&h| h != 0) {
                let heap = crate::descriptor::heap(handle as This);
                for &(word, offset) in offsets {
                    let Some(slot) = user_data[word].and_then(|base| base.checked_add(offset)).map(|b| b / 32) else {
                        continue;
                    };
                    let Some(record) = heap.handle(slot) else { continue };
                    let Some(view) = crate::descriptor::view_safe(record, heap.owns_memory()) else { continue };
                    if matches!(view, View::Unordered(..) | View::Placed(true, ..))
                        && let Some((address, bytes)) = crate::descriptor::host::buffer_range(&view)
                        && bytes != 0
                        && let Some(copy) = crate::shadow::peek_existing(address, bytes)
                    {
                        uavs.push(copy.id());
                        crate::mini_pix::note_resource(crate::mini_pix::ResDictEntry {
                            title_addr: address,
                            kind: "uav",
                            fmt: 0,
                            w: bytes.min(u64::from(u32::MAX)) as u32,
                            h: 1,
                            mips: 1,
                            pool: "copies",
                            resident: true,
                            only_held: copy.only_held(),
                            unwatched: copy.unwatched(),
                        });
                    }
                }
            }
            // Opportunistically stage root CBV slices (<=4 KB) for watched cull passes.
            let roots = self.roots_ref(compute);
            for &(slot, _) in &stage.root_cbvs {
                if let Some(&Root::View(addr, size)) = roots.get(usize::from(slot))
                    && addr != 0
                    && let Some(len) = cbv_snapshot_len(size)
                {
                    let mut buf = vec![0u8; len];
                    if crate::safecopy::read(addr as *const u8, buf.as_mut_ptr(), buf.len()) {
                        crate::mini_pix::stage_buffer_snapshot(0, pso_hash.to_owned(), "cbv", u32::from(slot), addr, &buf);
                    }
                }
            }
        }
        uavs
    }

    #[cold]
    #[inline(never)]
    fn mini_pix_record_draw(
        &self,
        list: &HostList,
        k: &'static str,
        host: Option<&HostPipeline>,
        state: &'static str,
        grid: [u32; 3],
        compute: bool,
        ind: Option<(u64, u32, bool, bool)>,
    ) {
        let pso = self.mini_pix_pso(self.pipeline as This, host, state);
        let null_slots = self.mini_pix_null_slots(host, compute);
        let heap_uavs = host
            .map(|p| self.mini_pix_cull_uavs_and_cbvs(p, compute, &pso.hash_128))
            .unwrap_or_default();
        let (rt, ds) = if compute {
            (Vec::new(), None)
        } else {
            (
                self.targets.iter().copied().filter(|&t| t != 0).map(|t| t as u64).collect(),
                (self.depth != 0).then_some(self.depth as u64),
            )
        };
        let (ind_buf, ind_cnt, ind_clamped, ind_dropped) = match ind {
            Some((addr, cnt, clamped, dropped)) => {
                // Stage indirect argument buffer slice (<=64 KB) for potential anomaly dumps.
                if addr != 0 && !dropped {
                    let bytes_len = (cnt as usize).saturating_mul(32).clamp(64, 65_536);
                    let mut buf = vec![0u8; bytes_len];
                    if crate::safecopy::read(addr as *const u8, buf.as_mut_ptr(), buf.len()) {
                        crate::mini_pix::stage_buffer_snapshot(0, pso.hash_128.clone(), "ind", 0, addr, &buf);
                    }
                }
                (Some(addr), cnt, clamped, dropped)
            }
            None => (None, 0, false, false),
        };
        crate::mini_pix::push_list_op(
            list.id(),
            crate::mini_pix::OpKind::Draw {
                k,
                pso,
                grid,
                rt,
                ds,
                ind_buf,
                ind_cnt,
                ind_clamped,
                ind_dropped,
                null_slots,
                heap_uavs,
            },
        );
    }

    fn flicker_compute_writer(&self, list: &HostList, pipeline: &HostPipeline) {
        let Some(stage) = pipeline.stages.first() else { return };
        let program = stage.translated();
        if !program.stores || !stage.root_srvs.iter().any(|&(slot, _)| slot == larp_shader::emit::SLOT_STRIDES) {
            return;
        }
        let Ok(shader) = u64::from_str_radix(&stage.shader.hash, 16) else { return };
        let mut note = crate::flicker_indirect::Write { frame: crate::frame::current(), shader, stride: None, target: None };
        if stage.shader.hash.as_str() == crate::flicker_indirect::CHUNK_OFFSETS {
            let word = |index| program.host.user_data.iter().find(|u| u.index == index).map(|u| {
                self.user_value(true, u.slot, u.root, u.dword)
            });
            note.stride = word(8); // DXIL cb0 register 2, x.
            // The third descriptor selected from t252 is at cb[1].x + 64 bytes.
            // This is the live title descriptor range, not GPU descriptor residency proof.
            note.target = word(4).and_then(|base| {
                let &handle = self.heaps.first().filter(|&&h| h != 0)?;
                let heap = crate::descriptor::heap(handle as This);
                let index = base.checked_add(64)? / 32;
                let record = heap.handle(index)?;
                let view = crate::descriptor::view_safe(record, heap.owns_memory())?;
                if !matches!(view, View::Unordered(..) | View::Placed(true, ..)) {
                    return None;
                }
                crate::descriptor::host::buffer_range(&view)
            });
        }
        list.note_flicker_indirect(|notes| notes.writer(note));
    }

    fn flicker_batch_cull(&self, list: &HostList, pipeline: &HostPipeline,
                          groups: Option<[u32; 3]>, indirect: Option<u64>) -> bool {
        let Some(stage) = pipeline.stages.first() else { return false };
        let Some(offsets) = crate::flicker_indirect::batch_cull_offsets(&stage.shader.hash) else { return false };
        let Ok(shader) = u64::from_str_radix(&stage.shader.hash, 16) else { return false };
        let mut user_data = [None; 12];
        for word in &stage.translated().host.user_data {
            if let Some(slot) = user_data.get_mut(word.index as usize) {
                *slot = Some(self.user_value(true, word.slot, word.root, word.dword));
            }
        }
        let mut buffers = Vec::new();
        let mut buffer = |binding, slot, address, bytes| {
            let copy = crate::shadow::peek_existing(address, bytes);
            buffers.push(crate::flicker_indirect::CullBuffer {
                binding, slot, address, bytes,
                copy: copy.as_ref().map(|s| s.id()),
                copy_gpu: copy.as_ref().map(|s| s.gpu(address)),
                only_held: copy.as_ref().map(|s| s.only_held()),
                unwatched: copy.as_ref().map(|s| s.unwatched()),
            });
        };
        if let Some(&handle) = self.heaps.first().filter(|&&h| h != 0) {
            let heap = crate::descriptor::heap(handle as This);
            for &(word, offset) in offsets {
                let Some(slot) = user_data[word].and_then(|base| base.checked_add(offset)).map(|bytes| bytes / 32) else { continue };
                let Some(record) = heap.handle(slot) else { continue };
                let Some(view) = crate::descriptor::view_safe(record, heap.owns_memory()) else { continue };
                if matches!(view, View::Unordered(..) | View::Placed(true, ..))
                    && let Some((address, bytes)) = crate::descriptor::host::buffer_range(&view)
                    && bytes != 0
                {
                    buffer("heap_uav", slot, address, bytes);
                }
            }
        }
        for &(slot, _) in &stage.root_cbvs {
            if let Some(&Root::View(address, bytes)) = self.roots_ref(true).get(usize::from(slot))
                && address != 0
            {
                buffer("root_cbv", u32::from(slot), address, bytes);
            }
        }
        list.note_flicker_indirect(|notes| notes.culls.push(crate::flicker_indirect::CullDispatch {
            title_frame: crate::frame::current(), list: list.id(), shader, groups, indirect, user_data, buffers,
        }));
        true
    }

    /// Runs a dispatch on the host. `threads`: x, y and z count threads
    /// (`DispatchX` with the hardware's `USE_THREAD_DIMENSIONS`), else
    /// thread groups.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, threads: bool) {
        if x == 0 || y == 0 || z == 0 {
            return;
        }
        if crate::pipeline::is_skipped(self.pipeline as This) {
            note_dropped();
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // The console's structure builder never runs (`crate::bvh`): reached only with its
        // calls not hooked.
        if crate::pipeline::is_builder(self.pipeline as This) {
            note_dropped();
            once!("ray-tracing structure builder: a stage of the console's is dispatched (its calls are not hooked), not run");
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why_of(
                self.pipeline as This,
                "a stage of the console's ray-tracing structure builder, which never runs".to_owned(),
            );
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            if crate::mini_pix::active() {
                let st = if matches!(crate::pipeline::indirect_missing(self.pipeline as This), crate::list::indirect_drops::Reason::BeingMade) {
                    "compiling"
                } else {
                    "failed"
                };
                self.mini_pix_record_draw(list, "cs", None, st, [x, y, z], true, None);
            }
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "dispatch: dropped, no host pipeline"
            );
            note_dropped();
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("dispatch: dropped, with a graphics pipeline");
            return;
        }
        // (Without ray tracing: nothing to shade, or the sky's light in rooms; `lighting`.)
        if self.left_out_without_rays(p) {
            return;
        }
        let use_bind_plan = bind_plan_enabled();
        let read_only = crate::perf_flags::store_provenance() && p.uber.is_none() && !p.stages.is_empty()
            && p.stages.iter().all(|s| {
                let provenance = if use_bind_plan {
                    &s.plan.store_provenance
                } else {
                    &s.translated().host.store_provenance
                };
                provenance.is_read_only()
            });
        let resource_free = read_only && p.stages.iter().all(|s| {
            let provenance = if use_bind_plan {
                &s.plan.store_provenance
            } else {
                &s.translated().host.store_provenance
            };
            !provenance.accesses_resources
        });
        let dispatch_start = if crate::mini_pix::active() { crate::host::mini_pix_qpc() } else { 0 };
        let bound = self.bind_with_dispatch_scope(list, p, true, resource_free);
        if !self.post_bind_vignette_cb(list, p, true, bound) {
            note_dropped();
            return;
        }
        let flicker_enabled = crate::flicker::enabled();
        if flicker_enabled {
            self.flicker_compute_writer(list, p);
        }
        let asked = [x, y, z];
        let groups = if threads { groups_of(p, asked) } else { asked };
        let ([x, y, z], clamped) = clamp_direct_dispatch(groups, p.group_base.is_some());
        if clamped {
            once!(
                requested = format_args!("{}x{}x{}", groups[0], groups[1], groups[2]),
                clamped = format_args!("{x}x{y}x{z}"),
                pipeline = %p.name,
                "dispatch: thread groups exceeded D3D12's 65535 per-dimension limit without group_base splitting, clamped (#100)"
            );
        }
        #[cfg(feature = "diagnostics")]
        if threads {
            let all = |n: [u32; 3]| n.iter().map(|n| u64::from(*n)).product();
            crate::list::note_dispatch_x(all(asked), all([x, y, z]));
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        #[cfg(not(feature = "diagnostics"))]
        list.note_program(|| self.program_text("dispatch"));
        #[cfg(feature = "diagnostics")]
        let recorded = self.record_before(list, true, || format!("dispatch {x}x{y}x{z}"));
        if p.exposure_wait {
            crate::barriers::compute_uav(list);
        }
        let gather = far_gather_barriers(p, true);
        if gather.before {
            crate::barriers::sync_wait(list);
        }
        let window_cull = p.stages.first().is_some_and(|s| s.shader.hash == WINDOW_CULL);
        if window_cull {
            crate::barriers::prepare_window_cull(list);
        }
        crate::barriers::mark_dispatch(list, read_only, resource_free);
        if let Some(stage) = p.stages.first() {
            let program = stage.shader.hash.as_str();
            self.capture_resolve_camera(list, program, crate::rrhit::ResolveDispatch::Direct([x, y, z]));
            self.capture_live_ic(program);
            crate::rt_telemetry_dump::maybe_dump(program, self.heaps[0], |slot| match self.roots_ref(true).get(slot) {
                Some(Root::Table(base)) => Some(*base),
                _ => None,
            });
        }
        if x > crate::indirect::PART && let Some((param, dword)) = p.group_base {
            // More than the host runs in one dimension: in parts.
            // SAFETY: an open list with everything set; the parameter
            // and dword are the pipeline's.
            unsafe {
                let mut base = 0;
                while base < x {
                    let part = (x - base).min(crate::indirect::PART);
                    if flicker_enabled {
                        self.flicker_batch_cull(list, p, Some([part, y, z]), None);
                    }
                    list.list().SetComputeRoot32BitConstant(param, base, dword);
                    list.list().Dispatch(part, y, z);
                    base += crate::indirect::PART;
                }
                list.list().SetComputeRoot32BitConstant(param, 0, dword);
            }
            self.sent.forget(true, param);
            self.bind_cache[1].valid = false;
        } else {
            if flicker_enabled {
                self.flicker_batch_cull(list, p, Some([x, y, z]), None);
            }
            self.run_uber(list, Some(p), true, || unsafe { list.list().Dispatch(x, y, z) });
        }
        if window_cull {
            crate::barriers::finish_window_cull(list);
        }
        if gather.after {
            crate::barriers::sync_wait(list);
        }
        #[cfg(feature = "diagnostics")]
        crate::passrec::after(list, recorded);
        #[cfg(feature = "diagnostics")]
        self.note_views(list, true, None);
        if dispatch_start != 0 {
            list.note_mini_pix_dispatch(dispatch_start, crate::host::mini_pix_qpc());
        }
        if crate::mini_pix::active() {
            self.mini_pix_record_draw(list, "cs", Some(p), "ready", [x, y, z], true, None);
        }
        if let Some(c) = self.rect_indirect_cache.as_deref_mut() {
            list.bump_indirect_epoch();
            c.clear();
        }
        self.local_dispatched += 1;
        // The stand-in for traced light after the title's programs it follows (`lighting`).
        self.after_lighting(list, p, false);
    }

    fn run_uber(&self, list: &HostList, p: Option<&HostPipeline>, compute: bool, command: impl Fn()) {
        if let Some(p) = p
            && self.host_pipeline == p.pso.as_raw() as usize
            && self.record_uber(list, p, compute, &command)
        {
            return;
        }
        command();
    }

    fn record_uber(
        &self,
        list: &HostList,
        p: &HostPipeline,
        compute: bool,
        command: &impl Fn(),
    ) -> bool {
        use crate::uber_guard::{ConstKind, Outcome, count};
        let Some(twin) = &p.uber else { return false };
        if self.host_pipeline != p.pso.as_raw() as usize {
            return false;
        }
        if list.queries().open() {
            count(Outcome::Unmapped);
            return false;
        }
        let mut sources = Vec::new();
        for &word in twin.assumptions.as_slice() {
            match word.kind {
                ConstKind::Ud => match self.roots_ref(compute).get(usize::from(word.table_slot)) {
                    Some(Root::Constants(words)) if words.get(word.byte_off as usize) == Some(&word.value) => {}
                    Some(Root::Constants(_)) => {
                        count(Outcome::Mismatch);
                        return false;
                    }
                    _ => {
                        count(Outcome::Unmapped);
                        return false;
                    }
                },
                ConstKind::Cbv => {
                    let Some(source) = self.uber_source(list, compute, word) else {
                        count(Outcome::Unmapped);
                        return false;
                    };
                    sources.push(source);
                }
            }
        }
        let Some((slot, offset)) = list.uber_predicate(sources) else {
            count(Outcome::Unmapped);
            return false;
        };
        list.keep_pipeline(&twin.pso, &p.root, p.name);
        // SAFETY: the twin was created with the same root signature and
        // verified guard profile. The aligned predicate slot remains live.
        unsafe {
            list.list().SetPredication(&slot, offset, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO);
            twin.first_bind.set(list.list(), &twin.pso);
            command();
            list.list().SetPredication(&slot, offset, D3D12_PREDICATION_OP_EQUAL_ZERO);
            p.first_bind.set(list.list(), &p.pso);
            command();
            list.list().SetPredication(None::<&ID3D12Resource>, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
        }
        true
    }

    fn uber_source(&self, list: &HostList, compute: bool, word: crate::uber_guard::ConstAssumption) -> Option<crate::uber_guard::Source> {
        let slot = usize::from(word.table_slot);
        let Some(&Root::Table(handle)) = self.roots_ref(compute).get(slot) else { return None };
        let table = self.table_slots[usize::from(compute)].get(slot)?;
        if handle == 0 || table.table != handle {
            return None;
        }
        let built = match table.described {
            Described::Transient(_) => table.built.as_ref(),
            Described::Persistent(idx) => self.persistent.get(idx)?,
            Described::None => return None,
        };
        if built.list != list.id() {
            return None;
        }
        let index = usize::from(word.entry_idx);
        let at = usize::from(*built.at.get(index)?).checked_sub(1)?;
        let view = crate::descriptor::host::view_of_record(built.records.get(at).copied().flatten()?)?;
        let (word_addr, _) = crate::uber_dump::resolve(&view, word.byte_off)?;
        if crate::regions::touches_owned(word_addr as usize, 4) || *built.words.get(index)? == built.title_null {
            return None;
        }
        let (buffer, offset) = match &view {
            View::Constant(..) => {
                let (_, cached) = built.promo_cache.iter().find(|(idx, _)| *idx == word.entry_idx)?;
                let BuiltPromo::At(at_promo) = cached else { return None };
                let BuiltPromoAt { buffer, offset, raw_bytes, shadow, .. } = at_promo.as_ref();
                if u64::from(word.byte_off) + 4 > *raw_bytes
                    || shadow.as_ref().is_some_and(|(s, _)| s.owned() || s.fed() || s.carded())
                {
                    return None;
                }
                (buffer.clone(), offset.checked_add(u64::from(word.byte_off))?)
            }
            _ => {
                // A raw buffer view may be read from the same host copy
                // the descriptor builder selected. Refuse GPU-owned, fed
                // and card-backed copies, for which CPU reads cannot prove
                // the bytes this command will see.
                let (shadow, first, size) = crate::descriptor::host::buffer_copy(&view)?;
                if shadow.owned() || shadow.fed() || shadow.carded()
                    || word_addr < first || word_addr.checked_add(4)? > first.checked_add(size)?
                {
                    return None;
                }
                (shadow.buffer.clone(), shadow.offset_in(word_addr)?)
            }
        };
        Some(crate::uber_guard::Source { buffer, offset, word_addr, expected: word.value })
    }

    /// With the pass recorder on (`crate::passrec`), before an execution of
    /// the bound pipeline (`what`: the command as recorded): what it reads
    /// is recorded, and what [`crate::passrec::after`] copies of what it
    /// writes.
    #[cfg(feature = "diagnostics")]
    fn record_before(&self, list: &HostList, compute: bool, what: impl FnOnce() -> String) -> Option<crate::passrec::Token> {
        if !crate::passrec::on() {
            return None;
        }
        let p = crate::pipeline::host_pipeline(self.pipeline as This)?;
        let (targets, depth): (&[usize], _) =
            if compute { (&[], None) } else { (&self.targets, Some((self.depth, self.depth_state != DEPTH_READ))) };
        crate::passrec::before(list, p, what, || self.record_views(p, compute), targets, depth)
    }

    /// The views the tables of `p`'s stages name, as the title's records
    /// have them now: each table's entries the stage names and those it
    /// picks by a root constant (a range of several views is named by its
    /// first; a view the program reaches by a heap index it computes is not
    /// here).
    #[cfg(feature = "diagnostics")]
    fn record_views(&self, p: &HostPipeline, compute: bool) -> Vec<crate::passrec::Named> {
        let roots = self.roots_ref(compute);
        let mut out = Vec::new();
        for stage in &p.stages {
            for table_plan in &stage.plan.tables {
                let Some(&Root::Table(table)) = roots.get(usize::from(table_plan.slot)) else {
                    continue;
                };
                let mut entries: Vec<u32> = table_plan
                    .named
                    .iter()
                    .enumerate()
                    .filter(|(_, n)| n.is_some())
                    .map(|(k, _)| k as u32)
                    .collect();
                for index in &table_plan.indexed {
                    let constant = self.user_value(compute, index.constant_slot, RootType::Constants, index.constant_dword);
                    entries.push(index.byte_offset.wrapping_add(constant << index.shift) / 32);
                }
                entries.sort_unstable();
                entries.dedup();
                for k in entries.into_iter().filter(|&k| k < LIST_MOST) {
                    if let Some(view) = crate::descriptor::view(table + u64::from(k) * 32) {
                        out.push(crate::passrec::Named { stage: stage.shader.stage, slot: table_plan.slot, entry: k, view });
                    }
                }
            }
        }
        out
    }

    /// Before a draw in a frame whose targets are dumped: the grid of
    /// pixels of its first target (`capture::probe_cells`), read now or as
    /// the draw before it on this list left it. With the draw's line in the
    /// frame's operations, for [`State::cells_after`].
    #[cfg(feature = "diagnostics")]
    fn cells_before(&self, list: &HostList) -> Option<(u64, usize, u64)> {
        let target = *self.targets.first()?;
        let texture = crate::resource::host_made(target as This)?;
        let (on, of, slot) = CELLS_READ.with(std::cell::Cell::get);
        let before = if on == std::ptr::from_ref(list) as usize && of == target {
            slot
        } else {
            crate::capture::probe_cells(list.list(), texture)?
        };
        Some((crate::capture::last_op(), target, before))
    }

    /// After the draw [`State::cells_before`] was called for: reads the
    /// grid again and notes the two for the frame's `frame-<n>-cells.txt`.
    #[cfg(feature = "diagnostics")]
    fn cells_after(&self, list: &HostList, before: Option<(u64, usize, u64)>) {
        CELLS_READ.with(|c| c.set((0, 0, 0)));
        let Some((op, target, before)) = before else { return };
        let Some(texture) = crate::resource::host_made(target as This) else { return };
        let Some(after) = crate::capture::probe_cells(list.list(), texture) else { return };
        crate::capture::cells_of_draw(op, target, before, after);
        CELLS_READ.with(|c| c.set((std::ptr::from_ref(list) as usize, target, after)));
    }

    /// With `LARP_DUMP_DRAW_BYTES`, in a frame whose targets are dumped,
    /// after the draw's line in the frame's operations and before the draw:
    /// for each stage whose hash the switch names, the views its program
    /// reads, with where the host holds each one's bytes, to
    /// `capture::draw_bytes` (`frame-<n>-bytes.txt`).
    ///
    /// `arguments`: an indirect execution's record, read with the first
    /// named stage. Of a dispatch only that is read.
    #[cfg(feature = "diagnostics")]
    fn draw_bytes(&self, list: &HostList, arguments: Option<crate::capture::ByteView>) {
        let Some(wanted) = crate::capture::bytes_wanted() else { return };
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else { return };
        let mut arguments = arguments;
        // (The draw's line: the dump's own wait adds one.)
        let op = crate::capture::last_op();
        for stage in &p.stages {
            let hash = stage.shader.hash.to_ascii_lowercase();
            let mut entries = wanted.iter().filter(|w| hash.starts_with(w.hash.as_str())).peekable();
            if entries.peek().is_none() {
                continue;
            }
            let follows: Vec<&crate::capture::Follow> = entries.flat_map(|w| &w.follows).collect();
            let (notes, mut views) = if p.compute {
                (vec!["a dispatch: only its arguments are read".to_owned()], Vec::new())
            } else {
                self.bytes_of(stage, &follows)
            };
            if let Some(arguments) = arguments.take() {
                views.insert(0, arguments);
            }
            crate::capture::draw_bytes(list, op, stage.shader.hash.clone(), notes, views);
        }
    }

    /// [`State::draw_bytes`] for one stage of a draw: lines for what is not
    /// read, and the views to read (each with its name in the op record,
    /// its title address, and the host buffer and offset holding its bytes
    /// as the bind found them, or why none is read). Then, per follow, the
    /// source's word and the target's bytes at the offset it gives, or the
    /// bytes of the view its heap pick names.
    #[cfg(feature = "diagnostics")]
    fn bytes_of(
        &self,
        stage: &crate::pipeline::host::Stage,
        follows: &[&crate::capture::Follow],
    ) -> (Vec<String>, Vec<crate::capture::ByteView>) {
        use crate::capture::ByteView;
        // The host buffer, the offset in it, what it is, and the bytes of
        // it from there that hold the view's memory; or why none is read.
        type Host = Result<(ID3D12Resource, u64, String, u64), String>;
        let t = stage.translated();
        let mut notes = Vec::new();
        if t.host.root_srvs.contains(&larp_shader::emit::SLOT_MEMORY) {
            notes.push("reads title memory by address too: those reads are not listed".to_owned());
        }
        if t.host.root_srvs.contains(&larp_shader::emit::SLOT_STRIDES) {
            notes.push("picks buffers from the view heap by index too: only those user data names are listed".to_owned());
        }
        // A host copy at a title address: its buffer and the address's
        // offset there.
        let copy_at = |s: &crate::shadow::Shadow, address: u64| -> (ID3D12Resource, u64, String, u64) {
            let what = format!("copy {} {}", s.id(), s.placement());
            (s.buffer.clone(), s.buffer_offset(address), what, s.left(address))
        };
        // A buffer view's host bytes: the copy the slot's making finds.
        let buffer_view = |view: &View| -> Option<(u64, u64, Host)> {
            let (address, len) = crate::descriptor::host::buffer_range(view)?;
            let host = match crate::descriptor::host::buffer_copy(view) {
                Some((s, a, _)) => Ok(copy_at(&s, a)),
                None if len == 0 => Err("an empty view".to_owned()),
                None => Err("no host copy".to_owned()),
            };
            Some((address, len, host))
        };
        // (name, title address, view bytes if known, host)
        let mut base: Vec<(String, u64, Option<u64>, Host)> = Vec::new();
        for (views, what) in [(&stage.root_cbvs, "cbv"), (&stage.root_srvs, "srv"), (&stage.root_uavs, "uav")] {
            for &(slot, _) in views {
                if slot >= larp_shader::emit::sites::SLOT_RTAS {
                    continue;
                }
                let name = format!("root{slot} {what}");
                let Some(&Root::View(address, size)) = self.roots_ref(false).get(usize::from(slot)) else {
                    notes.push(format!("{name}: not set"));
                    continue;
                };
                if crate::shadow::in_null_page(address) {
                    notes.push(format!("{name} {address:#x}: a null address (a buffer of zeros)"));
                    continue;
                }
                let block = self
                    .upload_blocks
                    .iter()
                    .find(|b| b.start <= address && address - b.start < b.len);
                let host: Host = match block {
                    // A view inside a block the list handed out: the
                    // block's bytes in the list's upload memory.
                    Some(UploadBlock { start, len, copy: Some((buffer, offset, gpu)) })
                        if what != "uav" && (what == "srv" || (gpu + address - start) % 256 == 0) =>
                    {
                        let into = address - start;
                        Ok((buffer.clone(), offset + into, "list upload block".to_owned(), len - into))
                    }
                    Some(UploadBlock { copy: None, .. }) if what != "uav" => {
                        Err("in a list upload block not yet copied".to_owned())
                    }
                    _ => match crate::shadow::find(address, 1) {
                        None => Err("no host copy".to_owned()),
                        // A root constant view not on 256 bytes of a copy
                        // the GPU does not own: filled in scratch (`root_view`).
                        Some(s) if what == "cbv" && s.gpu(address) % 256 != 0 && !s.owned() => Err(
                            "constants not on 256 bytes of their copy: filled from title memory into list scratch at \
                             submission"
                                .to_owned(),
                        ),
                        Some(s) => Ok(copy_at(&s, address)),
                    },
                };
                base.push((name, address, (size != 0).then_some(size), host));
            }
        }
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let kind = format!("{:?}", u.kind).to_ascii_lowercase();
            let name = format!("s{}+{} {kind}", u.slot, u.table_offset_dwords);
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                notes.push(format!("{name}: table not set"));
                continue;
            };
            match crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) {
                None => notes.push(format!("{name}: no view in the title's slot")),
                Some(View::Constant(address, size)) => {
                    let len = u64::from(size);
                    let on_card = crate::shadow::find(address, len).filter(|s| {
                        let (a, end) = (address as usize, (address + len) as usize);
                        (crate::host::late()
                            && crate::host::flights_write(a, end)
                            && !s.writes_stay()
                            && crate::host::flights_write_only(s, a, end))
                            || ((crate::regions::owned(a, size as usize) || crate::pieces::holds(address, len))
                                && s.owned())
                    });
                    let host = match on_card {
                        // Copied on the card from its host copy, on the list.
                        Some(s) => Ok(copy_at(&s, address)),
                        None => Err("constants: filled from title memory into list scratch at submission".to_owned()),
                    };
                    base.push((name, address, Some(len), host));
                }
                Some(view) => {
                    if let Some((address, len, host)) = buffer_view(&view) {
                        base.push((name, address, Some(len), host));
                    }
                }
            }
        }
        // User data that names a slot of the view heap holding a buffer
        // view (as the op record reads them).
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This));
        for u in &t.host.user_data {
            if let RootType::Other(_) = u.root {
                continue;
            }
            let v = self.user_value(false, u.slot, u.root, u.dword);
            let index = if u.root == RootType::Table { v / 32 } else { v };
            let Some(view) = heap.and_then(|h| h.handle(index)).and_then(crate::descriptor::view) else {
                continue;
            };
            if let Some((address, len, host)) = buffer_view(&view) {
                base.push((format!("u{} heap slot {index}", u.sparse), address, Some(len), host));
            }
        }
        // The host side of the bytes `by` past a view's first.
        let shift = |host: &Host, by: u64| -> Host {
            match host.clone()? {
                (_, _, what, left) if by >= left => Err(format!("{what}: {by:#x} is past the bytes it holds ({left:#x})")),
                (buffer, offset, what, left) => Ok((buffer, offset + by, what, left - by)),
            }
        };
        let mut views: Vec<ByteView> = base
            .iter()
            .map(|(name, address, len, host)| ByteView {
                label: name.clone(),
                address: *address,
                // A view of unknown length: its first 128 bytes.
                len: len.unwrap_or(128).min(crate::capture::BYTES_SLOT),
                note: len.map(|l| format!("view {l:#x}")).unwrap_or_default(),
                host: host.clone(),
            })
            .collect();
        let named = |n: &str| base.iter().find(|b| b.0.split(' ').next() == Some(n));
        // `len` bytes of a view from byte `by`, in pieces of what one read
        // holds.
        let pieces = |views: &mut Vec<ByteView>, label: &str, note: String, address: u64, host: &Host, by: u64, len: u64| {
            const PIECE: u64 = 128;
            for at in (0..len).step_by(PIECE as usize) {
                views.push(ByteView {
                    label: if at == 0 { label.to_owned() } else { format!("{label} +{at:#x}") },
                    address: address.wrapping_add(by + at),
                    len: (len - at).min(PIECE),
                    note: if at == 0 { note.clone() } else { String::new() },
                    host: shift(host, by + at),
                });
            }
        };
        for f in follows {
            if let Some(pick) = &f.pick {
                let spec = format!("heap@{}", f.source);
                let Some(u) = t
                    .host
                    .user_data
                    .iter()
                    .find(|u| u.sparse == pick.user && !matches!(u.root, RootType::Other(_)))
                else {
                    notes.push(format!("{spec}: the program has no such user data"));
                    continue;
                };
                let v = u64::from(self.user_value(false, u.slot, u.root, u.dword));
                let slot = v & pick.slot_mask;
                let picked = heap
                    .and_then(|h| h.handle(slot as u32))
                    .and_then(crate::descriptor::view)
                    .and_then(|view| buffer_view(&view));
                let Some((address, len, host)) = picked else {
                    notes.push(format!("{spec}: value {v:#x}, heap slot {slot} holds no buffer view"));
                    continue;
                };
                let by = ((v >> pick.shift) & pick.element_mask).wrapping_mul(f.scale);
                let note = format!(
                    "value {v:#x}: heap slot {slot}, view {address:#x} of {len:#x} bytes, from byte {by:#x}{}",
                    if by >= len { ", past its end" } else { "" }
                );
                pieces(&mut views, &spec, note, address, &host, by, f.len);
                continue;
            }
            let mut spec = format!("{}@{}.{}", f.target, f.source, f.word);
            if f.shift != 0 {
                spec.push_str(&format!(">>{}", f.shift));
            }
            if f.mask != u64::from(u32::MAX) {
                spec.push_str(&format!("&{}", f.mask));
            }
            spec.push_str(&format!("*{}", f.scale));
            if f.count != 1 {
                spec.push_str(&format!("^{}/{}", f.count, f.stride));
            }
            let Some(source) = named(&f.source) else {
                notes.push(format!("{spec}: the program reads no such view"));
                continue;
            };
            // `None`: the heap slot the value names (`slot@`).
            let target = if f.target == "slot" {
                None
            } else {
                let Some(target) = named(&f.target) else {
                    notes.push(format!("{spec}: the program reads no such view"));
                    continue;
                };
                Some(target)
            };
            // Per heap slot named, the elements that name it.
            let mut slots: std::collections::BTreeMap<u64, Vec<u64>> = std::collections::BTreeMap::new();
            let (mut spent, mut unreadable) = (0u64, 0u64);
            for e in 0..f.count {
                let at = e * f.stride + f.word * 4;
                let past = source.2.is_some_and(|l| at + 4 > l);
                if past && f.count > 1 {
                    notes.push(format!("{spec}: element {e} on is past the source view's end"));
                    break;
                }
                if f.count == 1 && target.is_some() {
                    views.push(ByteView {
                        label: format!("{} word {}", f.source, f.word),
                        address: source.1 + at,
                        len: 4,
                        note: if past { "past the view's end".to_owned() } else { String::new() },
                        host: shift(&source.3, at),
                    });
                }
                let mut word = [0u8; 4];
                if !crate::host::read_title((source.1 + at) as *const u8, &mut word) {
                    unreadable += 1;
                    continue;
                }
                let word = u64::from(u32::from_le_bytes(word));
                let by = ((word >> f.shift) & f.mask).wrapping_mul(f.scale);
                let Some(target) = target else {
                    slots.entry(by).or_default().push(e);
                    continue;
                };
                if spent + f.len > crate::capture::FOLLOW_MOST {
                    notes.push(format!("{spec}: elements from {e} on not read (more than the bytes one follow reads)"));
                    break;
                }
                spent += f.len;
                let note = format!(
                    "word {word:#x} -> {by:#x} into the view{}",
                    if target.2.is_some_and(|l| by >= l) { ", past its end" } else { "" }
                );
                let label = if f.count == 1 {
                    format!("{}@{}.{}", f.target, f.source, f.word)
                } else {
                    format!("{}@{}.{}[{e}]", f.target, f.source, f.word)
                };
                pieces(&mut views, &label, note, target.1, &target.3, by, f.len);
            }
            if unreadable > 0 {
                notes.push(format!("{spec}: the source's word is unreadable in {unreadable} element(s)"));
            }
            let view_heap = self
                .heaps
                .iter()
                .filter(|&&h| h != 0)
                .map(|&h| crate::descriptor::heap(h as This))
                .find(|h| !h.samplers());
            for (index, elements) in &slots {
                let mut named_by: Vec<String> = elements.iter().take(8).map(u64::to_string).collect();
                if elements.len() > 8 {
                    named_by.push(format!("and {} more", elements.len() - 8));
                }
                let what = match (u32::try_from(*index), view_heap) {
                    (Err(_), _) => "past any heap".to_owned(),
                    (_, None) => "no view heap set".to_owned(),
                    (Ok(index), Some(h)) => match h.host() {
                        Some(host) => host.describe_pick(index, h.handle(index)),
                        None => "the view heap has no host heap".to_owned(),
                    },
                };
                notes.push(format!(
                    "{spec}: heap slot {index} (named by {} element(s): {}): {what}",
                    elements.len(),
                    named_by.join(" ")
                ));
            }
        }
        (notes, views)
    }

    /// What a draw or dispatch runs, for the device-removed report of a
    /// build without diagnostics (`HostList::note_program`): its kind and
    /// the pipeline, whose name is its programs'.
    #[cfg(not(feature = "diagnostics"))]
    fn program_text(&self, kind: &str) -> String {
        match crate::pipeline::host_pipeline(self.pipeline as This) {
            Some(p) => format!("{kind} {}", p.name),
            None => kind.to_owned(),
        }
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.sparse);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address, _)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        let _ = write!(text, " {{mem {}}}", self.placements(&kind, compute).join(","));
        // The timing run's slowest programs: everything they bind, said in
        // the report (`crate::copystat::where_wanted`).
        if crate::host::timing_run()
            && let Some(key) = crate::copystat::where_wanted(&text)
        {
            crate::copystat::where_note(key, self.where_text(&kind, compute));
        }
        text
    }

    /// `LARP_WATCH_PICKS` (`crate::pickwatch`): for a stage of `p` that
    /// is the watched program, the slots it picks by the indices in its
    /// table, each with what the host heap holds there now, and the four
    /// floats of its constants.
    #[cfg(feature = "diagnostics")]
    fn watch_picks(&self, p: &HostPipeline, compute: bool) {
        use crate::pickwatch;
        let Some(w) = pickwatch::wanted() else { return };
        if self.heaps[0] == 0 {
            return;
        }
        let heap = crate::descriptor::heap(self.heaps[0] as This);
        let Some(host) = heap.host() else { return };
        // The view the listing names `s<slot>+<dword>`.
        let named = |(slot, dword): pickwatch::Named| match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
            _ => None,
        };
        for stage in &p.stages {
            let program = stage.shader.hash.to_string();
            if !program.starts_with(&w.hash) {
                continue;
            }
            let t = stage.translated();
            let Some(u) = t.host.user_data.iter().find(|u| u.sparse == w.user) else { continue };
            let offset = match u.root {
                RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                _ => self.user_value(compute, u.slot, u.root, u.dword),
            };
            let Some(View::Placed(_, _, desc)) = named(w.heap_view) else { continue };
            let table = (u64::from(desc[10]) | u64::from(desc[11]) << 32) + u64::from(offset);
            for &at in &w.offsets {
                let Some(slot) = pickwatch::peek::<u32>(table + u64::from(at)) else { continue };
                let handle = heap.handle(slot);
                if pickwatch::pick_changed(table, at, slot, host.pick_key(slot, handle)) {
                    pickwatch::say_pick(&program, table, at, slot, &host.describe_pick(slot, handle));
                }
            }
            // The floats' view: constants, or a buffer view (the glass reads
            // them from the first record of a buffer view of its draw).
            let floats_at = w.constants.and_then(|(view, byte)| {
                let address = match named(view)? {
                    View::Constant(address, _) => address,
                    view => crate::descriptor::host::buffer_range(&view)?.0,
                };
                Some(address + u64::from(byte))
            });
            if let Some(at) = floats_at
                && let Some(values) = pickwatch::peek::<[f32; 4]>(at)
            {
                pickwatch::floats(&program, table, values);
            }
        }
    }

    /// The heap of the element stride table of the bound view heap
    /// ([`larp_shader::emit::SLOT_STRIDES`]; diagnostics).
    #[cfg(feature = "diagnostics")]
    fn strides_heap(&self) -> Option<String> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        Some(crate::host::heap_kind(heap.host()?.strides_buffer()?))
    }

    /// Everything a command binds, for the timing run's report on the
    /// slowest programs (diagnostics): the command (group counts of a
    /// dispatch; an indirect one's arguments are the card's, written
    /// before it runs, and are not read here), then per stage its root
    /// views and the views its tables name, each with the title range, the
    /// host copy's range and placement ([`crate::shadow::Shadow::placement`])
    /// and the heap its buffer was made in, whether the program may write
    /// it, textures with their size and heap; our directory of title memory
    /// by address with what it numbers, our fault notes and stride table;
    /// a draw's vertex and index buffers.
    #[cfg(feature = "diagnostics")]
    fn where_text(&self, kind: &str, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return format!("{kind}: no host pipeline");
        };
        let copy = |s: &crate::shadow::Shadow| {
            let (start, len) = s.span();
            format!(
                "copy {start:#x}+{len:#x} {} {}{}",
                s.placement(),
                crate::host::heap_kind(&s.buffer),
                if s.writes_pending() { " (shader writes pending)" } else { "" }
            )
        };
        let texture = |r: This| {
            crate::resource::host_made(r).map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!(
                    "texture dim {} {}x{}x{} mips {} f{} {}",
                    d.Dimension.0,
                    d.Width,
                    d.Height,
                    d.DepthOrArraySize,
                    d.MipLevels,
                    d.Format.0,
                    crate::host::heap_kind(t)
                )
            })
        };
        let mut text = format!("{kind} {}", p.name);
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}: stores {} stores-by-address {}", stage.shader.hash, t.stores, t.stores_by_address);
            if t.host.root_srvs.contains(&larp_shader::emit::SLOT_MEMORY) {
                let _ = write!(text, "; reads title memory by address: {}", crate::memory::where_text());
            }
            if t.host.root_srvs.contains(&larp_shader::emit::SLOT_STRIDES) {
                let _ = write!(
                    text,
                    "; picks buffers from the view heap by index (any buffer view of the heap; not listed), stride table {}",
                    self.strides_heap().unwrap_or_else(|| "none".into())
                );
            }
            for (views, what) in [(&stage.root_cbvs, "cbv"), (&stage.root_srvs, "srv"), (&stage.root_uavs, "uav (written)")] {
                for &(slot, _) in views {
                    if slot >= larp_shader::emit::sites::SLOT_RTAS {
                        continue;
                    }
                    match self.roots_ref(compute).get(usize::from(slot)) {
                        Some(&Root::View(address, size)) => {
                            let host = crate::shadow::find(address, 1).map(|s| copy(&s)).unwrap_or_else(|| "no copy".into());
                            let _ = write!(text, "; root {slot} {what} {address:#x} size {size:#x}: {host}");
                        }
                        _ => {
                            let _ = write!(text, "; root {slot} {what} not set");
                        }
                    }
                }
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
                let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                    let _ = write!(text, "; table {}+{} {:?} not set", u.slot, u.table_offset_dwords, u.kind);
                    continue;
                };
                let view = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4);
                let what = match &view {
                    None => "no view".to_owned(),
                    Some(View::Constant(address, size)) => format!("constants {address:#x} size {size:#x} (scratch: up)"),
                    Some(v) => match crate::descriptor::host::buffer_copy(v) {
                        Some((s, address, len)) => format!("buffer {address:#x} size {len:#x}: {}", copy(&s)),
                        None => match v {
                            View::Shader(r, _) | View::Unordered(r, ..) => {
                                texture(*r as This).unwrap_or_else(|| describe(Some(v)))
                            }
                            _ => describe(Some(v)),
                        },
                    },
                };
                let written = matches!(view, Some(View::Unordered(..)) | Some(View::Placed(true, ..)));
                let _ = write!(
                    text,
                    "; table {}+{} {:?}{}: {what}",
                    u.slot,
                    u.table_offset_dwords,
                    u.kind,
                    if written { " (written)" } else { "" }
                );
            }
        }
        if !compute {
            for (slot, v) in self.vertex.iter().enumerate() {
                if p.slots & 1 << slot != 0 && v.address != 0 {
                    let host = crate::shadow::find(v.address, u64::from(v.size.max(1)))
                        .map(|s| copy(&s))
                        .unwrap_or_else(|| "no copy".into());
                    let _ = write!(text, "; vertex {slot} {:#x} size {:#x}: {host}", v.address, v.size);
                }
            }
            if kind.starts_with("indexed") {
                let host = crate::shadow::find(self.index.address, u64::from(self.index.size.max(1)))
                    .map(|s| copy(&s))
                    .unwrap_or_else(|| "no copy".into());
                let _ = write!(text, "; index {:#x} size {:#x}: {host}", self.index.address, self.index.size);
            }
            for &t in &self.targets {
                if let Some(d) = texture(t as This) {
                    let _ = write!(text, "; target {d}");
                }
            }
            if let Some(d) = texture(self.depth as This) {
                let _ = write!(text, "; depth {d}");
            }
        }
        text
    }

    /// Where the buffer memory a command reads lives (diagnostics, for the
    /// timing run's sums by placement, `crate::copystat`): for its root
    /// views, vertex and index buffers and the buffer views of its tables,
    /// each host copy's [`crate::shadow::Shadow::placement`], and "up" for
    /// constant buffer views of tables (filled in scratch memory, or on the
    /// card behind flights). Views picked by index from the heap are not
    /// looked at.
    #[cfg(feature = "diagnostics")]
    fn placements(&self, kind: &str, compute: bool) -> Vec<&'static str> {
        let mut out: Vec<&'static str> = Vec::new();
        let mut add = |what: &'static str| {
            if !out.contains(&what) {
                out.push(what);
            }
        };
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return Vec::new();
        };
        for stage in &p.stages {
            // Our own buffers of a program that reads title memory by
            // address or picks buffers from the heap by index.
            let host = &stage.translated().host;
            if host.root_srvs.contains(&larp_shader::emit::SLOT_MEMORY) {
                match crate::memory::directory_in_pc() {
                    Some(true) => add("dir-pc"),
                    Some(false) => add("dir-card"),
                    None => {}
                }
            }
            if host.root_uavs.contains(&larp_shader::emit::SLOT_FAULTS) {
                add("faults-pc");
            }
            if host.root_srvs.contains(&larp_shader::emit::SLOT_STRIDES)
                && self.strides_heap().is_some_and(|h| h.contains("PC memory"))
            {
                add("strides-pc");
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address, _)) = self.roots_ref(compute).get(usize::from(slot))
                    && let Some(s) = crate::shadow::find(*address, 1)
                {
                    add(s.placement());
                }
            }
            for u in stage.translated().used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
                let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                    continue;
                };
                match crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) {
                    Some(View::Constant(..)) => add("up"),
                    Some(view) => {
                        if let Some((s, _, _)) = crate::descriptor::host::buffer_copy(&view) {
                            add(s.placement());
                        }
                    }
                    None => {}
                }
            }
        }
        if !compute {
            for (slot, v) in self.vertex.iter().enumerate() {
                if p.slots & 1 << slot != 0
                    && v.address != 0
                    && let Some(s) = crate::shadow::find(v.address, u64::from(v.size.max(1)))
                {
                    add(s.placement());
                }
            }
            if kind.starts_with("indexed")
                && let Some(s) = crate::shadow::find(self.index.address, u64::from(self.index.size.max(1)))
            {
                add(s.placement());
            }
        }
        out
    }

    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, groups: [u32; 3]) {
        if !self.try_dispatch_mesh(list, groups) {
            self.queried(list, false);
            note_dropped();
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    fn try_dispatch_mesh(&mut self, list: &HostList, groups: [u32; 3]) -> bool {
        if groups.contains(&0) || self.masked_out() {
            return true;
        }
        let limit = crate::host::host().map_or(65_535, |host| host.caps.max_mesh_1d);
        let [x, y, z] = mesh_grid(groups, limit);
        if groups != [x, y, z] {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(?groups, x, y, z, "mesh dispatch reduced to host limits"));
        }
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        self.drawn_over_interface(list);
        let flicker = crate::flicker::Draw::begin();
        let ran = if self.prepare_for(list, false, true) {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("mesh {x} {y} {z}"), false));
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| self.program_text("mesh"));
            #[cfg(feature = "diagnostics")]
            self.draw_bytes(list, None);
            #[cfg(feature = "diagnostics")]
            let cells = self.cells_before(list);
            #[cfg(feature = "diagnostics")]
            let recorded = self.record_before(list, false, || format!("mesh {x} {y} {z}"));
            list.mark_work();
            self.with_half_ui(true, |rects, views| {
                scissors(list, rects);
                viewports(list, views);
            }, || {
                // SAFETY: an open list with everything set; list7 inherits ID3D12GraphicsCommandList6.
                #[cfg(test)]
                note_root_event(|| RootEvent::Mesh);
                unsafe { list.list7().DispatchMesh(x, y, z) };
            });
            if crate::mini_pix::active() {
                let hp = crate::pipeline::host_pipeline(self.pipeline as This);
                self.mini_pix_record_draw(list, "dm", hp, "ready", [x, y, z], false, None);
            }
            #[cfg(feature = "diagnostics")]
            crate::passrec::after(list, recorded);
            #[cfg(feature = "diagnostics")]
            self.cells_after(list, cells);
            #[cfg(feature = "diagnostics")]
            self.note_views(list, false, None);
            self.local_drawn += 1;
            true
        } else {
            false
        };
        if let Some(flicker) = flicker {
            flicker.finish(self.pipeline as This, false,
                ran.then_some(()).ok_or(crate::list::indirect_drops::Reason::BindFailed));
        }
        if ran {
            self.queried(list, true);
        }
        ran
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if let Some(frozen) = self.frozen.as_deref() {
            frozen.write_owed(compute);
        }
        self.roots_raw(compute)
    }

    #[inline]
    fn roots_raw(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    /// The host slot of the title's slot that the table entry `u` names,
    /// made from the title's record, and the memory of its view made
    /// readable for the draw.
    fn table_entry(
        &self,
        list: &HostList,
        u: &UsedResource,
        compute: bool,
        writes: TableWrites<'_>,
    ) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        crate::nullviews::clear();
        if let Some(view) = host.mirror(index, handle, true) {
            // Why the slot reads nothing: as made now, or as made before.
            #[cfg(feature = "diagnostics")]
            {
                let now = crate::nullviews::last();
                let why = if now != 0 { now } else { host.null_why(index) };
                crate::nullviews::note(why, u.slot, u.table_offset_dwords, &view);
            }
            readable(list, u.kind, &view, None, writes.at(u.table_offset_dwords / 8, u.kind), None);
            #[cfg(feature = "diagnostics")]
            if crate::descriptor::host::is_texture_view(&view) {
                crate::texlevels::bind(std::ptr::from_ref(list) as usize, handle);
            }
        }
    }

    /// Whether the table entry `u` names lies at or past the host heap's
    /// count: the title's slot there has no host slot of its own.
    fn past_host(&self, u: &UsedResource, compute: bool) -> bool {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return false;
        };
        let end = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(table) else {
            return false;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(end)) else {
            return false;
        };
        index >= host.count()
    }

    /// For a stage that reads no table through lists: the host slots of
    /// the entries `used` names in sampler tables, made from the title's
    /// records. (The translator reads every view descriptor of a table
    /// through the stage's lists; such a stage reads samplers alone through
    /// its tables.)
    fn sampler_tables(
        &self,
        list: &HostList,
        plan: &Plan,
        compute: bool,
    ) {
        #[cfg(feature = "diagnostics")]
        let _whole = {
            use crate::descriptor::host::drawstat;
            drawstat::span(drawstat::TABLES, drawstat::TABLES_T)
        };
        let use_provenance = crate::perf_flags::store_provenance();
        for (u, index) in &plan.table_used {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                continue;
            };
            if self.heap_of(table).is_some_and(|h| h.samplers()) && !self.past_host(u, compute) {
                let writes = TableWrites::from_plan(&plan.tables[*index], use_provenance);
                self.table_entry(list, u, compute, writes);
            }
        }
    }

    /// The view tables the stage of `t` reads, as lists of host view slots
    /// in the host list's scratch memory ([`Built`]). Returns the handle of
    /// the raw view of the scratch chunk that holds them (`t<SLOT_TABLES>`)
    /// and puts into `made`, by root parameter, each table's user-data
    /// dword: its list's byte offset in the chunk times 8. None if the stage
    /// cannot run (no view heap, a table nothing described, no scratch
    /// memory, no single slot); `made` is then as it was. `plan`: the
    /// stage's tables, as its host pipeline laid them out.
    #[inline(never)]
    fn null_flat_table_gpu(&mut self) -> Option<u64> {
        let heap = match self.heaps[0] {
            0 => return None,
            h => crate::descriptor::heap(h as This),
        };
        let null_word = heap.host()?.title_null();
        if self.null_flat_word == null_word && self.null_flat_gpu != 0 {
            return Some(self.null_flat_gpu);
        }
        let gpu = null_flat_cb(null_word)?;
        self.null_flat_word = null_word;
        self.null_flat_gpu = gpu;
        Some(gpu)
    }

    #[inline(never)]
    fn resolve_static_views(
        &mut self,
        list: &HostList,
        compute: bool,
        table_ats: &[(u8, At)],
        static_views: &[larp_shader::emit::StaticView],
    ) -> Option<u64> {
        let srv_slots = if compute {
            larp_shader::emit::MAX_STATIC_SRVS_CS
        } else {
            larp_shader::emit::MAX_STATIC_SRVS_PS
        };
        let heap_key = self.heaps[0];
        if heap_key == 0
            || static_views.len() > srv_slots + larp_shader::emit::MAX_STATIC_UAVS
            || static_views.iter().any(|sv| {
                usize::from(sv.reg)
                    >= if sv.uav {
                        larp_shader::emit::MAX_STATIC_UAVS
                    } else {
                        srv_slots
                    }
            })
        {
            return None;
        }
        let heap = crate::descriptor::heap(heap_key as This);
        let host = heap.host()?;
        let heap_id = (heap_key, host.paging_id());
        let staged_here = crate::descriptor::stage::region_in(&host.heap);
        let part = self.part;
        let list_id = list.id();
        let live_serial = self.live.serial();
        let now = Counts {
            moved: crate::descriptor::stage::moved(),
            buffers: self.seen.buffers_emptied,
            textures: self.seen.textures_emptied,
            objects: self.seen.objects_emptied,
        };
        let life = StaticViewLife {
            compute,
            part,
            list: list_id,
            live: live_serial,
            heap: heap_id,
            counts: now,
        };

        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };

        // O(1) pre-walk fast cache keyed on `(static_views slice ptr/len, life, fresh Built versions)`.
        // Avoids the per-slot walk, descriptor lookups, and hashing whenever the same shader and
        // unchanged `Built` tables repeat across draws.
        let fast_probe = if table_ats.len() <= 4 {
            let mut fk = StaticViewFastKey {
                views_ptr: static_views.as_ptr() as usize,
                views_len: static_views.len() as u16,
                tables_len: table_ats.len() as u8,
                tables: [(0, 0, 0); 4],
            };
            let mut fh: u64 = 0xcbf2_9ce4_8422_2325;
            mix(&mut fh, fk.views_ptr as u64);
            mix(&mut fh, u64::from(fk.views_len));
            mix(&mut fh, u64::from(compute));
            let mut ok = true;
            for (ti, &(slot, at)) in table_ats.iter().enumerate() {
                let (at_tag, built_opt): (u64, Option<&Built>) = match at {
                    At::Slot(s) => (
                        u64::from(s),
                        self.table_slots[usize::from(compute)]
                            .get(usize::from(s))
                            .map(|st| st.built.as_ref()),
                    ),
                    At::Persistent(idx) => (
                        (1u64 << 63) | (idx as u64),
                        self.persistent.get(idx),
                    ),
                };
                if let Some(built) = built_opt
                    && built.made
                    && built.version != 0
                    && built.part == part
                    && built.list == list_id
                    && built.live == live_serial
                    && built.heap == heap_key
                    && built.counts == now
                {
                    fk.tables[ti] = (slot, at_tag, built.version);
                    mix(&mut fh, u64::from(slot));
                    mix(&mut fh, at_tag);
                    mix(&mut fh, built.version);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                if let Some(gpu) = self
                    .static_view_tables
                    .as_deref()
                    .and_then(|cache| cache.fast_lookup(fh, life, fk))
                {
                    return Some(gpu);
                }
                Some((fh, fk))
            } else {
                None
            }
        } else {
            None
        };

        let n = static_views.len();
        let mut slot_keys = [ResolvedSlotKey::Null; MAX_STATIC_SLOTS];
        let mut slot_sources = [ResolvedSlotSource::Null; MAX_STATIC_SLOTS];
        let mut owned_raw_bufs: Vec<ID3D12Resource> = Vec::new();
        let mut raw_buf_count = 0usize;
        let mut all_from_built = fast_probe.is_some();
        let card_buf = crate::heapfeed::card_buffer_ref();

        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;

        for (i, sv) in static_views.iter().enumerate() {
            let meta = u64::from(sv.reg)
                | (u64::from(sv.uav) << 8)
                | (u64::from(sv.shape) << 16)
                | (u64::from(sv.comp_ty) << 24);
            mix(&mut hash, meta);

            let Some(&(_, at)) = table_ats.iter().find(|&&(slot, _)| slot == sv.table_slot) else {
                mix(&mut hash, 0);
                continue;
            };

            let k = usize::from(sv.entry_idx);
            let mut resolved = false;
            let mut built_word: Option<u32> = None;
            let mut built_fresh = false;
            let mut rec: [u64; 4] = [0u64; 4];
            let mut rec_loaded = false;

            {
                let built_opt: Option<&Built> = match at {
                    At::Slot(slot) => self.table_slots[usize::from(compute)]
                        .get(usize::from(slot))
                        .map(|s| s.built.as_ref()),
                    At::Persistent(idx) => self.persistent.get(idx),
                };
                if let Some(built) = built_opt {
                    built_fresh = built.made
                        && built.part == part
                        && built.list == list_id
                        && built.live == live_serial
                        && built.heap == heap_key
                        && built.counts == now;
                    if built_fresh
                        && let Some(&word) = built.words.get(k)
                    {
                        built_word = Some(word);
                        if staged_here && (word & larp_shader::emit::BYTES_IN_HEAP) == 0 {
                            let word_slot = table_word_slot(word);
                            match crate::descriptor::stage::static_view_cpu(
                                word_slot,
                                sv.uav,
                                sv.shape == 11,
                            ) {
                                crate::descriptor::stage::StagedStaticCpu::Match(src_cpu) => {
                                    slot_keys[i] = ResolvedSlotKey::Staged(word_slot);
                                    slot_sources[i] = ResolvedSlotSource::StagedCpu(src_cpu);
                                    mix(&mut hash, 1);
                                    mix(&mut hash, u64::from(word_slot));
                                    resolved = true;
                                }
                                crate::descriptor::stage::StagedStaticCpu::NullOrMismatch => {
                                    slot_keys[i] = ResolvedSlotKey::Null;
                                    slot_sources[i] = ResolvedSlotSource::Null;
                                    mix(&mut hash, 0);
                                    resolved = true;
                                }
                                crate::descriptor::stage::StagedStaticCpu::NotStaged => {}
                            }
                        }
                    }
                    if !resolved {
                        if let Some(&idx) = built.at.get(k)
                            && idx != 0
                            && let Some(words) = built.records.get(idx as usize - 1).copied().flatten()
                        {
                            rec = words;
                            rec_loaded = true;
                        } else if u32::from(sv.entry_idx) < built.count
                            && let Some(&Root::Table(table)) =
                                self.roots_ref(compute).get(usize::from(sv.table_slot))
                            && table != 0
                            && let Some(handle) = table.checked_add(u64::from(sv.entry_idx) * 32)
                            && heap.index(handle).is_some()
                        {
                            // Under `LARP_DEFER_LISTS`, hold the per-table read lock ONLY across
                            // the 32-byte snapshot of a persistent table (never across staging/driver).
                            let _reading = match at {
                                At::Persistent(idx) => crate::list::table_reading(idx),
                                At::Slot(_) => None,
                            };
                            rec = crate::descriptor::record_words(handle);
                            rec_loaded = true;
                            all_from_built = false;
                        }
                    }
                }
            }

            if resolved {
                continue;
            }
            if !rec_loaded || rec == [0u64; 4] {
                mix(&mut hash, 0);
                continue;
            }

            // Fast raw-buffer resolution (cacheable!) for `View::Constant` and fed-heap `BYTES_IN_HEAP`.
            if !sv.uav && sv.shape == 11 {
                if crate::descriptor::constant_record(rec) {
                    if let Some(View::Constant(address, size)) = crate::descriptor::view_from_words(rec)
                        && address != 0
                        && size != 0
                    {
                        let bytes = u64::from(size).next_multiple_of(256);
                        let mut found_src: Option<(ResolvedSlotKey, ResolvedSlotSource)> = None;
                        let mut is_zero_const = false;
                        if built_fresh {
                            if let Some(word) = built_word
                                && (word & larp_shader::emit::CONSTANTS_IN_HEAP) != 0
                            {
                                let units = word & 0x0FFF_FFFF;
                                if let Some((buffer, _, _)) = card_buf {
                                    let buf_raw = buffer.as_raw() as usize;
                                    let offset = u64::from(units) * PROMO_ROW;
                                    found_src = Some((
                                        ResolvedSlotKey::RawBuf { buf: buf_raw, offset, bytes },
                                        ResolvedSlotSource::CardBuf { buf_raw, offset, bytes },
                                    ));
                                } else {
                                    is_zero_const = true;
                                }
                            } else {
                                let built_opt: Option<&Built> = match at {
                                    At::Slot(slot) => self.table_slots[usize::from(compute)]
                                        .get(usize::from(slot))
                                        .map(|s| s.built.as_ref()),
                                    At::Persistent(idx) => self.persistent.get(idx),
                                };
                                if let Some(built) = built_opt
                                    && let Some((_, promo)) =
                                        built.promo_cache.iter().find(|(idx, _)| *idx == sv.entry_idx)
                                {
                                    match promo {
                                        BuiltPromo::Zero => is_zero_const = true,
                                        BuiltPromo::At(at_promo) => {
                                            let buf_raw = at_promo.buffer.as_raw() as usize;
                                            let offset = at_promo.offset;
                                            found_src = Some((
                                                ResolvedSlotKey::RawBuf { buf: buf_raw, offset, bytes },
                                                ResolvedSlotSource::PromoBuf {
                                                    at,
                                                    entry_idx: sv.entry_idx,
                                                    buf_raw,
                                                    offset,
                                                    bytes,
                                                },
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                        if !is_zero_const && found_src.is_none() {
                            all_from_built = false;
                            match table_constants(list, host, &mut self.memo, address, size, 0) {
                                Some(Constants::At((buffer, _), offset, _, _)) => {
                                    let buf_raw = buffer.as_raw() as usize;
                                    let buf_idx = owned_raw_bufs.len() as u8;
                                    owned_raw_bufs.push(buffer);
                                    found_src = Some((
                                        ResolvedSlotKey::RawBuf { buf: buf_raw, offset, bytes },
                                        ResolvedSlotSource::OwnedRawBuf {
                                            buf_idx,
                                            buf_raw,
                                            offset,
                                            bytes,
                                        },
                                    ));
                                }
                                Some(Constants::InHeap(units)) => {
                                    if let Some((buffer, _, _)) = card_buf {
                                        let buf_raw = buffer.as_raw() as usize;
                                        let offset = u64::from(units) * PROMO_ROW;
                                        found_src = Some((
                                            ResolvedSlotKey::RawBuf { buf: buf_raw, offset, bytes },
                                            ResolvedSlotSource::CardBuf { buf_raw, offset, bytes },
                                        ));
                                    }
                                }
                                None => {}
                            }
                        }
                        if let Some((key, src)) = found_src {
                            raw_buf_count += 1;
                            slot_keys[i] = key;
                            slot_sources[i] = src;
                            if let ResolvedSlotKey::RawBuf { buf, offset, bytes } = key {
                                mix(&mut hash, 2);
                                mix(&mut hash, buf as u64);
                                mix(&mut hash, offset);
                                mix(&mut hash, bytes);
                            }
                        } else {
                            mix(&mut hash, 0);
                        }
                    } else {
                        mix(&mut hash, 0);
                    }
                    continue;
                }

                if built_fresh
                    && built_word.is_some_and(|w| (w & larp_shader::emit::BYTES_IN_HEAP) != 0)
                    && let Some(r) = crate::descriptor::staged_from_words(rec)
                    && let Some((at_addr, len)) = crate::descriptor::stage::carried_bytes(&r)
                    && len > 0
                    && u64::from(len).is_multiple_of(4)
                    && let Some((buffer, card_start, card_len)) = card_buf
                    && let Some(offset) = at_addr.checked_sub(card_start)
                    && offset.is_multiple_of(16)
                    && offset.checked_add(u64::from(len)).is_some_and(|end| end <= card_len)
                {
                    let bytes = u64::from(len);
                    let buf_raw = buffer.as_raw() as usize;
                    raw_buf_count += 1;
                    slot_keys[i] = ResolvedSlotKey::RawBuf { buf: buf_raw, offset, bytes };
                    slot_sources[i] = ResolvedSlotSource::CardBuf { buf_raw, offset, bytes };
                    mix(&mut hash, 2);
                    mix(&mut hash, buf_raw as u64);
                    mix(&mut hash, offset);
                    mix(&mut hash, bytes);
                    continue;
                }
            }

            // Fallback (rare: secondary view heap, staging full, or non-16B-aligned fed buffer).
            slot_keys[i] = ResolvedSlotKey::Record(rec);
            slot_sources[i] = ResolvedSlotSource::Record(rec);
            mix(&mut hash, 3);
            for &w in &rec {
                mix(&mut hash, w);
            }
        }

        if let Some(gpu) = self
            .static_view_tables
            .as_deref()
            .and_then(|cache| cache.lookup(hash, life, static_views, &slot_keys[..n]))
        {
            if all_from_built
                && let Some((fh, fk)) = fast_probe
                && let Some(tables) = self.static_view_tables.as_deref_mut()
            {
                tables.fast_insert(fh, life, fk, gpu);
            }
            return Some(gpu);
        }

        let (alloc_slots, base_backstep) = static_view_table_layout(
            static_views,
            srv_slots as u32,
            host.dynamic_base(),
            host.dynamic_count(),
            host.total_slots(),
        );
        let first = host.dynamic(alloc_slots)?;
        self.dynamic.push((heap_id, first, alloc_slots));
        let table_base = first - base_backstep;

        let tables = self.static_view_tables.get_or_insert_with(Box::default);
        if (tables.raw_cpu.remaining() as usize) < raw_buf_count {
            tables.raw_cpu.reset_ring();
        }

        let mut copy_dsts = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); MAX_STATIC_SLOTS];
        let mut copy_srcs = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); MAX_STATIC_SLOTS];
        let mut n_copies = 0usize;

        for (i, sv) in static_views.iter().enumerate() {
            let dst = table_base
                + if sv.uav { srv_slots as u32 } else { 0 }
                + u32::from(sv.reg);
            debug_assert!(dst >= first && dst < first + alloc_slots);
            match slot_sources[i] {
                ResolvedSlotSource::StagedCpu(src_cpu) => {
                    copy_dsts[n_copies] = host.cpu(dst);
                    copy_srcs[n_copies] = src_cpu;
                    n_copies += 1;
                }
                ResolvedSlotSource::CardBuf { buf_raw, offset, bytes } => {
                    let (buffer, _, _) = card_buf.expect("card buffer recorded during slot resolution");
                    if let Some(src_cpu) =
                        tables.raw_cpu.get_or_create(buffer, buf_raw, offset, bytes, &mut self.held)
                    {
                        copy_dsts[n_copies] = host.cpu(dst);
                        copy_srcs[n_copies] = src_cpu;
                        n_copies += 1;
                    } else {
                        host.raw_at_fast(dst, buffer, offset, bytes, false);
                    }
                }
                ResolvedSlotSource::PromoBuf { at, entry_idx, buf_raw, offset, bytes } => {
                    let built_opt: Option<&Built> = match at {
                        At::Slot(slot) => self.table_slots[usize::from(compute)]
                            .get(usize::from(slot))
                            .map(|s| s.built.as_ref()),
                        At::Persistent(idx) => self.persistent.get(idx),
                    };
                    let buffer = built_opt
                        .and_then(|b| b.promo_cache.iter().find(|(idx, _)| *idx == entry_idx))
                        .and_then(|(_, p)| match p {
                            BuiltPromo::At(a) => Some(&a.buffer),
                            BuiltPromo::Zero => None,
                        })
                        .expect("promo buffer recorded during slot resolution");
                    if let Some(src_cpu) =
                        tables.raw_cpu.get_or_create(buffer, buf_raw, offset, bytes, &mut self.held)
                    {
                        copy_dsts[n_copies] = host.cpu(dst);
                        copy_srcs[n_copies] = src_cpu;
                        n_copies += 1;
                    } else {
                        host.raw_at_fast(dst, buffer, offset, bytes, false);
                    }
                }
                ResolvedSlotSource::OwnedRawBuf { buf_idx, buf_raw, offset, bytes } => {
                    let buffer = &owned_raw_bufs[usize::from(buf_idx)];
                    if let Some(src_cpu) =
                        tables.raw_cpu.get_or_create(buffer, buf_raw, offset, bytes, &mut self.held)
                    {
                        copy_dsts[n_copies] = host.cpu(dst);
                        copy_srcs[n_copies] = src_cpu;
                        n_copies += 1;
                    } else {
                        host.raw_at_fast(dst, buffer, offset, bytes, false);
                    }
                }
                ResolvedSlotSource::Null => {
                    if let Some(src_cpu) =
                        crate::descriptor::host::null_static_cpu(sv.uav, sv.shape, sv.comp_ty)
                    {
                        copy_dsts[n_copies] = host.cpu(dst);
                        copy_srcs[n_copies] = src_cpu;
                        n_copies += 1;
                    } else {
                        host.make_null_static(dst, sv.uav, sv.shape, sv.comp_ty);
                    }
                }
                ResolvedSlotSource::Record(rec) => {
                    match (sv.uav, crate::descriptor::view_from_words(rec)) {
                        (false, Some(ref view @ (View::Shader(..) | View::Placed(false, ..)))) => {
                            if let Some((resource, lease)) =
                                host.make_held_static(dst, view, false, sv.shape, sv.comp_ty)
                            {
                                self.held.push(HeldResource(resource, lease));
                            }
                        }
                        (true, Some(ref view @ (View::Unordered(..) | View::Placed(true, ..)))) => {
                            if let Some((resource, lease)) =
                                host.make_held_static(dst, view, true, sv.shape, sv.comp_ty)
                            {
                                self.held.push(HeldResource(resource, lease));
                            }
                        }
                        _ => {
                            if let Some(src_cpu) = crate::descriptor::host::null_static_cpu(
                                sv.uav,
                                sv.shape,
                                sv.comp_ty,
                            ) {
                                copy_dsts[n_copies] = host.cpu(dst);
                                copy_srcs[n_copies] = src_cpu;
                                n_copies += 1;
                            } else {
                                host.make_null_static(dst, sv.uav, sv.shape, sv.comp_ty);
                            }
                        }
                    }
                }
            }
        }

        if n_copies > 0
            && let Some(h) = crate::host::host()
        {
            // SAFETY: every source handle lies in a non-shader-visible CPU descriptor heap
            // whose backing descriptors stay immutable across this synchronous call, and every
            // destination handle lies in `[first, first + alloc_slots)` of our shader-visible heap.
            unsafe {
                if n_copies == 1 {
                    h.device.CopyDescriptorsSimple(
                        1,
                        copy_dsts[0],
                        copy_srcs[0],
                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    );
                } else {
                    h.device.CopyDescriptors(
                        n_copies as u32,
                        copy_dsts.as_ptr(),
                        None,
                        n_copies as u32,
                        copy_srcs.as_ptr(),
                        None,
                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    );
                }
            }
        }

        let gpu = host.gpu_handle(table_base).ptr;
        tables.insert(hash, life, static_views, &slot_keys[..n], gpu);
        if all_from_built
            && let Some((fh, fk)) = fast_probe
        {
            tables.fast_insert(fh, life, fk, gpu);
        }
        Some(gpu)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn resolve_promo_cbv(
        &mut self,
        list: &HostList,
        compute: bool,
        table_ats: &[(u8, At)],
        cbv: larp_shader::emit::PromoCbv,
        param: u32,
        wide_window: bool,
        fast_use_at: bool,
    ) -> Option<(u64, u32)> {
        let zero = || zero_cb().map(|&(_, va)| (va, 0u32));
        if cbv.reg >= 8 || cbv.max_bytes == 0 || cbv.max_bytes > larp_shader::emit::PROMO_CBV_MAX_BYTES {
            return None;
        }
        let Some(&(_, at)) = table_ats.iter().find(|&&(slot, _)| slot == cbv.table_slot) else {
            return zero();
        };
        let reach = promoted_reach(cbv.max_bytes);
        let k = usize::from(cbv.entry_idx);
        let built: &mut Built = match at {
            At::Slot(slot) => &mut self.table_slots[usize::from(compute)][usize::from(slot)].built,
            At::Persistent(i) => match self.persistent.get_mut(i) {
                Some(b) => b,
                None => return zero(),
            },
        };
        if k >= built.words.len() {
            return zero();
        }
        let word = built.words[k];
        if (word & larp_shader::emit::CONSTANTS_IN_HEAP) != 0 {
            let units = word & 0x0FFF_FFFF;
            let (card_va, width, len) = card_geometry()?;
            let offset = u64::from(units) * PROMO_ROW;
            if heap_promotion_fits(offset, cbv.max_bytes, len, width) {
                let (va, delta) = if wide_window {
                    let current_va = self.sent.current_cbv(list, compute, param);
                    promoted_window_va(card_va, offset, reach, width, current_va)
                } else {
                    promoted_va(card_va + offset)
                };
                if u64::from(delta) * PROMO_ROW + reach <= ZERO_CB_BYTES {
                    return Some((va, delta));
                }
            }
            let raw_end = len.min(larp_shader::emit::CONSTANTS_REACH);
            let raw = raw_end.checked_sub(offset)?;
            let bytes = cbv_copy_bytes(offset, reach, raw, width)?;
            let (buffer, card_title_start, _) = crate::heapfeed::card_buffer()?;
            let va = stage_card_cbv(list, &buffer, offset, bytes, reach)?;
            if let Some(title_addr) = card_title_start.checked_add(offset)
                && let Some(shadow) = crate::heapfeed::copy_holding(title_addr, bytes)
            {
                list.note_card_read(shadow, title_addr, bytes);
            }
            return Some((va, 0));
        }
        match built.promo_cache.iter_mut().find(|(idx, _)| *idx == cbv.entry_idx) {
            Some((_, BuiltPromo::Zero)) => zero(),
            None if word == built.title_null => zero(),
            None => resolve_non_heap_miss(word, built.title_null, cbv, zero),
            Some((_, BuiltPromo::At(at_promo))) => {
                let BuiltPromoAt {
                    buffer,
                    offset,
                    raw_bytes,
                    width,
                    in_scratch,
                    shadow,
                    staged,
                    direct_va,
                    kept_list_id,
                } = at_promo.as_mut();
                if at_promotion_fits(*offset, cbv.max_bytes, *raw_bytes, *width) {
                    let va = resolve_direct_at(
                        fast_use_at,
                        list.id(),
                        buffer.as_raw() as usize,
                        *offset,
                        kept_list_id,
                        direct_va,
                        &mut self.promo_kept,
                        || list.keep(buffer),
                        || unsafe { buffer.GetGPUVirtualAddress() },
                    );
                    return Some((va, 0));
                }
                let bytes = cbv_copy_bytes(*offset, reach, *raw_bytes, *width)?;
                if !*in_scratch
                    && let Some((sh, title_addr)) = shadow.as_ref()
                {
                    list.note_card_read(sh, *title_addr, bytes);
                }
                resolve_staged_at(list.id(), *in_scratch, staged, reach, || {
                    stage_card_cbv(list, buffer, *offset, bytes, reach)
                })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn table_lists(
        &mut self,
        list: &HostList,
        inputs: StageListInputs<'_>,
        plan: &crate::pipeline::host::Plan,
        compute: bool,
        made: &mut Vec<(u8, u32)>,
        flat_vas: &mut Vec<(u8, u64)>,
        table_ats: &mut Vec<(u8, At)>,
    ) -> Option<Option<D3D12_GPU_DESCRIPTOR_HANDLE>> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        #[cfg(feature = "diagnostics")]
        let _whole = (drawstat::span(drawstat::TABLES, drawstat::TABLES_T), drawstat::span(drawstat::LIST_BINDS, drawstat::LIST_T));
        let mut words = std::mem::take(&mut self.scratch.words);
        let mut starts = std::mem::take(&mut self.scratch.starts);
        let mut selected = std::mem::take(&mut self.scratch.selected);
        words.clear();
        starts.clear();
        let lists = (&mut words, &mut starts, &mut selected);
        let handle = self.stage_lists(list, inputs, plan, compute, made, flat_vas, table_ats, lists);
        self.scratch.words = words;
        self.scratch.starts = starts;
        self.scratch.selected = selected;
        #[cfg(feature = "diagnostics")]
        if handle.is_none() {
            drawstat::add(drawstat::LIST_DROPPED, 1);
        }
        handle
    }

    /// A used-resource record names the first entry of a range. Fixed stores
    /// can also touch later entries. Visit only the requested table's runs of
    /// stores, in dword order, including image stores for descriptor selection.
    #[cfg(test)]
    fn additional_table_stores<'a>(
        provenance: Option<&'a larp_shader::emit::StoreProvenance>,
        slot: u8,
        named: &'a [Option<ResourceType>],
    ) -> impl Iterator<Item = u32> + 'a {
        let entries = provenance.map_or(&[][..], |stores| stores.written_table_uavs.as_slice());
        let entries = match entries.first() {
            Some(first) if first.0 == slot => entries,
            Some(first) if first.0 < slot => &entries[entries.partition_point(|entry| entry.0 < slot)..],
            _ => &[],
        };
        entries.iter().take_while(move |entry| entry.0 == slot).filter_map(move |&(_, dword, _)| {
            let entry = dword / 8;
            (!named.get(entry as usize).is_some_and(Option::is_some)).then_some(entry)
        })
    }

    /// [`State::table_lists`], with the bind's vectors: the words of the
    /// stage's own lists, where it reads each table's list, the entries a
    /// table selects.
    ///
    /// A table's list is built at the first bind that reads it and found at
    /// later ones ([`State::stand`]). The stage reads it as it is, unless it
    /// is shown the unsigned twin of a view at an entry (`crate::halves`),
    /// reads an entry named by its bytes' place that its program does not
    /// take so ([`bytes_word`]), or names or selects an entry at or past the
    /// table's size: then it reads a list of its own, made at this bind, the
    /// table's with the twins and those entries' views in place and the null
    /// slot past the table's end.
    ///
    /// The stage reads its lists through one raw view of a scratch chunk: a
    /// list that lies in another chunk than the bind's is copied into it,
    /// its words only, and lies there from then on.
    // Keep outer stage/table boundaries (`bind_stages`, `stage_lists`) and slow
    // rebuild/miss paths (`rebuild_table_list`, `list_entry`, `list_entry_slow`)
    // as separate PGO bodies while allowing `stand` and small hot leaves to inline.
    // Release PDBs measure `stage_lists` at 37.8 KB (nopgo) and 41.7 KB (PGO v2 +
    // ExtTSP, 8.7% first-half cold-call share -> ~27.5 KiB hot loop front in Zen 5's
    // 32 KiB L1i; `pdbsize_gate.py` enforces <= 128 KiB).
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn stage_lists(
        &mut self,
        list: &HostList,
        inputs: StageListInputs<'_>,
        plan: &crate::pipeline::host::Plan,
        compute: bool,
        made: &mut Vec<(u8, u32)>,
        flat_vas: &mut Vec<(u8, u64)>,
        table_ats: &mut Vec<(u8, At)>,
        (words, starts, selected): (&mut Vec<u32>, &mut Vec<Placed>, &mut Vec<u32>),
    ) -> Option<Option<D3D12_GPU_DESCRIPTOR_HANDLE>> {
        let has_flat = !plan.flat_tables.is_empty();
        let need_t252 = plan.needs_t252;
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let Some(heap) = (match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        }) else {
            once!("draw: dropped, a stage reads its tables through lists without a bound view heap");
            return None;
        };
        let host = heap.host()?;
        let heap_key = std::ptr::from_ref(heap) as usize;
        let staged_here = crate::descriptor::stage::region_in(&host.heap);
        // Live from here, before any look at a staged view
        // (`crate::descriptor::stage::Live`): what the lists name and made
        // readable stands while the state stays live.
        let live = self.live.begin();
        self.seen.begin(list, live);
        // The counts the lists stand under, before any record's slot is
        // loaded: a count that moves after this is found moved at the next
        // bind.
        let now = {
            let moved = crate::descriptor::stage::moved();
            self.seen.refreshes_now(list);
            self.seen.textures_now(list);
            self.seen.objects_now();
            Counts {
                moved,
                buffers: self.seen.buffers_emptied,
                textures: self.seen.textures_emptied,
                objects: self.seen.objects_emptied,
            }
        };
        if inputs.has_half_views {
            crate::halves::add(crate::halves::N::Binds, 1);
        }
        let cache_on = draw_byte_views_cache_on() && !has_flat;
        let list_id = list.id();
        if cache_on && self.own_cache_list != list_id {
            self.own_cache_list = list_id;
            self.own_table_cache.clear();
        }
        let single_table_stage = plan.tables.len() == 1;
        let use_provenance = crate::perf_flags::store_provenance();
        let mut last_own_cache_key: Option<(usize, u64, usize)> = None;
        for table_plan in &plan.tables {
            let slot = table_plan.slot;
            let writes = TableWrites::from_plan(table_plan, use_provenance);
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            // A table of another heap (samplers): as without lists, its
            // entries' host slots made from the title's records. (The view
            // heap is the bound heap `heap_of` asks first, and the other
            // is a sampler heap: the table is of the view heap exactly
            // when it lies in it.)
            let Some(first) = heap.index(table) else {
                for u in &table_plan.used {
                    if !self.past_host(u, compute) {
                        self.table_entry(list, u, compute, writes);
                    }
                }
                continue;
            };
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::LIST_TABLES, 1);
            let described = self.table_slots[usize::from(compute)]
                .get(usize::from(slot))
                .filter(|s| s.table == table)
                .map_or(Described::None, |s| s.described);
            let at = match described {
                Described::None => {
                    once!(
                        slot,
                        table = format_args!("{table:#x}"),
                        "descriptor table: a draw or dispatch reads one nothing described (not the table of its \
                         thread's last fill, not a persistent table), it is dropped"
                    );
                    crate::tablefill::add(crate::tablefill::N::Dropped, 1);
                    return None;
                }
                Described::Transient(_) => At::Slot(slot),
                Described::Persistent(i) => At::Persistent(i),
            };
            // The entries the stage reads beside those it names: those it
            // selects by a root constant, those it moves halves through (a
            // range of several views names only its first).
            let picks = select_table_picks(table_plan, use_provenance, selected, |index| {
                self.user_value(compute, index.constant_slot, RootType::Constants, index.constant_dword)
            });
            let reads = Reads { named: &table_plan.named, bits: &table_plan.named_bits, picks, writes };
            let flat_min = plan.flat_tables.iter().find(|&&(s, _)| s == slot).map(|&(_, m)| m);
            let table_tail = if flat_min.is_some() { FLAT_CBV_BYTES } else { 0 };
            if !(crate::w4::stage_elide() && self.stand_idle(list_id, heap_key, compute, at, described, now, reads, table_tail)) {
                let lent = self.lent.take().unwrap_or_default();
                let mut built = std::mem::replace(self.built_mut(compute, at), lent);
                let stood = self.stand(
                    list,
                    host,
                    heap,
                    heap_key,
                    staged_here,
                    (table, first, described),
                    now,
                    reads,
                    slot,
                    &plan.promo_cbvs,
                    table_tail,
                    need_t252,
                    &mut built,
                    single_read_stand(),
                );
                let held = if stood.is_some() {
                    self.hold_flat_rows(list, heap_key, host, table_tail, need_t252, &mut built)
                } else {
                    None
                };
                self.lent = Some(std::mem::replace(self.built_mut(compute, at), built));
                stood?;
                held?;
            }
            table_ats.push((slot, at));
            let reach = (table_plan.named.len() as u32)
                .max(picks.last().map_or(0, |&k| k + 1))
                .max(flat_min.unwrap_or(0));
            // The entries at which the shader is shown the unsigned twin of
            // a 16-bit float or signed view (`crate::halves`).
            let twins = if table_plan.half_dwords.is_empty() {
                Vec::new()
            } else {
                half_twins(heap, &self.live, table, &table_plan.half_dwords)
            };
            let built = self.built_ref(compute, at);
            if !compute && crate::flicker::enabled() {
                let zero = self.list_views.get(&(heap_key, host.paging_id(), 0)).copied();
                for used in table_plan.used.iter().filter(|used| used.kind == ResourceType::Cbv) {
                    let dword = used.table_offset_dwords;
                    let word = built.words.get((dword / 8) as usize).copied();
                    let null = word.is_none_or(|word| word == host.title_null() || Some(word) == zero);
                    let id = (u64::from(slot) << 32) | u64::from(dword);
                    crate::flicker::slot("table_cbv_nullness", id, null);
                }
            }
            let len = built.words.len();
            let b_chunk = built.chunk;
            let b_offset = built.offset;
            let b_gpu = built.gpu;
            let b_room = built.room;
            let table_plan_ptr = std::ptr::from_ref(table_plan) as usize;
            // The entries named by their bytes' place that the stage reads
            // and whose word its program takes as a slot alone
            // (`slot_views`): each with the class the layout names it as.
            thread_local! {
                static SCRATCH_VIEWED: std::cell::RefCell<Vec<(u32, ResourceType)>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            let needs_views = !built.bytes.is_empty()
                && (table_plan.every_slot || table_plan.slot_bits.iter().any(|&w| w != 0));
            let mut viewed = Vec::new();
            if needs_views {
                viewed = SCRATCH_VIEWED.with(|v| v.take());
                viewed.clear();
                for &k in &built.bytes {
                    let slot = table_plan.slot_bits.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0);
                    if (table_plan.every_slot || slot) && reads.has(u32::from(k)) {
                        if let Some(kind) = built
                            .at
                            .get(k as usize)
                            .and_then(|&pos| usize::from(pos).checked_sub(1))
                            .and_then(|idx| built.entries.get(idx))
                            .map(|&e| entry_kind(e))
                        {
                            viewed.push((u32::from(k), kind));
                        }
                    }
                }
            }
            let recycle_viewed = |viewed| {
                if needs_views {
                    SCRATCH_VIEWED.with(|v| *v.borrow_mut() = viewed);
                }
            };
            let strip_shifts = built.strip_shifts(inputs.packed_shifts);
            let own_cache_key = (cache_on
                && cfg!(not(feature = "diagnostics"))
                && single_table_stage
                && twins.is_empty()
                && cache_derived_table(strip_shifts, !viewed.is_empty(), &plan.promo_cbvs)
                && !viewed.iter().any(|&(k, kind)| writes.at(k, kind) == Some(true))
                && picks.is_empty()
                && reach as usize <= len)
                .then_some((b_chunk, b_offset, table_plan_ptr));
            if !strip_shifts && twins.is_empty() && viewed.is_empty() && reach as usize <= len {
                recycle_viewed(viewed);
                starts.push(Placed { slot, source: Source::Table(at), len, chunk: b_chunk, offset: b_offset, gpu: b_gpu, room: b_room });
            } else if let Some(key) = own_cache_key
                && let Some(&(own_chunk, own_offset, own_len)) = self.own_table_cache.get(&key)
            {
                recycle_viewed(viewed);
                starts.push(Placed {
                    slot,
                    source: Source::Table(at),
                    len: own_len,
                    chunk: own_chunk,
                    offset: own_offset,
                    gpu: 0,
                    room: 0,
                });
            } else {
                if reach > built.count {
                    once!(
                        slot,
                        reach,
                        count = built.count,
                        "table entry: a stage names or selects one at or past the table's size, it reads the null \
                         slot"
                    );
                }
                if has_flat {
                    let rem = words.len() % 64;
                    if rem != 0 {
                        words.resize(words.len() + (64 - rem), host.title_null());
                    }
                }
                let start = words.len();
                words.extend_from_slice(&built.words);
                let own_len = if has_flat { len.max(reach as usize).next_multiple_of(4) } else { len.max(reach as usize) };
                words.resize(start + own_len, host.title_null());
                // Each twin made readable as the kind the layout names its
                // entry as. A place the layout does not name has no twin:
                // the title wrote no record there, and it reads the null
                // slot as in the table's list.
                let kinds: Vec<Option<ResourceType>> = if twins.is_empty() {
                    Vec::new()
                } else {
                    twins
                        .iter()
                        .map(|(k, ..)| built.entries.iter().find(|&&e| e & crate::tablefill::INDEX == *k).map(|&e| entry_kind(e)))
                        .collect()
                };
                if !twins.is_empty() {
                    crate::halves::add(crate::halves::N::Fresh, 1);
                }
                for ((k, view, twin), kind) in twins.iter().zip(kinds) {
                    let Some(kind) = kind else {
                        continue;
                    };
                    let word = self.twin_entry(list, host, heap_key, view, twin, kind, writes.at(*k, kind))?;
                    if let Some(w) = words.get_mut(start + *k as usize) {
                        *w = word;
                    }
                }
                if table_plan.every_slot {
                    crate::tablefill::add(crate::tablefill::N::ByteViewsEvery, viewed.len() as u64);
                }
                for &(k, kind) in &viewed {
                    let Some(word) = self.view_entry(list, host, heap_key, table + u64::from(k) * 32, kind, writes.at(k, kind)) else {
                        recycle_viewed(viewed);
                        return None;
                    };
                    if let Some(w) = words.get_mut(start + k as usize) {
                        *w = word;
                    }
                }
                if !inputs.packed_shifts {
                    strip_table_words_shifts(&mut words[start..]);
                }
                recycle_viewed(viewed);
                starts.push(Placed { slot, source: Source::Own(start), len: words.len() - start, chunk: 0, offset: 0, gpu: 0, room: 0 });
                last_own_cache_key = own_cache_key;
            }
            // Diagnostics: the constant views in the heap view this stage
            // reads past their size (`crate::constcheck::read_past`).
            #[cfg(feature = "diagnostics")]
            if let Some(placed) = starts.last() {
                for &(dword, end, computed) in &table_plan.constant_reads {
                    let k = (dword / 8) as usize;
                    let word = match placed.source {
                        Source::Table(at) => self.built_ref(compute, at).words.get(k).copied(),
                        Source::Own(start) => words[start..start + placed.len].get(k).copied(),
                    };
                    if word.is_some_and(|w| w & larp_shader::emit::CONSTANTS_IN_HEAP != 0)
                        && let Some(View::Constant(address, size)) = crate::descriptor::view(table + k as u64 * 32)
                    {
                        let place = (std::ptr::from_ref(inputs.translated) as usize, slot, dword);
                        crate::constcheck::read_past(place, address, size, end, computed, || program_of(self.pipeline, inputs.translated));
                    }
                }
            }
        }
        // A stage that reads no view table here still reads its view when `t<SLOT_TABLES>` is bound.
        let lone = starts.is_empty();
        if lone && need_t252 {
            words.push(host.title_null());
            starts.push(Placed { slot: 0, source: Source::Own(0), len: 1, chunk: 0, offset: 0, gpu: 0, room: 0 });
        }
        // The stage's own lists, together.
        if !words.is_empty() {
            let own_tail = if has_flat { words.len() as u64 * 4 + FLAT_CBV_BYTES } else { 0 };
            let (chunk, offset, gpu, room) = self.put_tail(list, heap_key, host, words, own_tail, need_t252)?;
            for p in starts.iter_mut() {
                if let Source::Own(start) = p.source {
                    let delta = start as u64 * 4;
                    (p.chunk, p.offset, p.gpu, p.room) = (chunk, offset + delta, gpu + delta, room.saturating_sub(delta));
                }
            }
            if cache_on
                && cfg!(not(feature = "diagnostics"))
                && starts.len() == 1
                && let Some(key) = last_own_cache_key
            {
                self.own_table_cache.insert(key, (starts[0].chunk, starts[0].offset, starts[0].len));
            }
        }
        let view = if need_t252 {
            let mut target = starts.iter().find(|p| matches!(p.source, Source::Own(_))).unwrap_or(&starts[0]).chunk;
            for _ in 0..3 {
                let stride_of = |len: usize| if has_flat { len.max(1).next_multiple_of(64) } else { len };
                let away: usize = starts.iter().filter(|p| p.chunk != target).map(|p| stride_of(p.len)).sum();
                if away == 0 {
                    break;
                }
                let away_tail = if has_flat { away as u64 * 4 + FLAT_CBV_BYTES } else { 0 };
                let (chunk, offset, gpu, room, to) = self.place_tail(list, heap_key, host, away, away_tail, true)?;
                let mut at = 0;
                for p in starts.iter_mut().filter(|p| p.chunk != target) {
                    let rows = if has_flat { p.len.next_multiple_of(4) } else { p.len };
                    {
                        let from: &[u32] = match p.source {
                            Source::Table(table) => &self.built_ref(compute, table).words,
                            Source::Own(start) => &words[start..start + p.len],
                        };
                        // SAFETY: room for `away` words at `to`, of the list's scratch memory.
                        unsafe {
                            std::ptr::copy_nonoverlapping(from.as_ptr(), to.add(at), from.len());
                            for k in from.len()..rows {
                                *to.add(at + k) = host.title_null();
                            }
                        }
                    }
                    let delta = at as u64 * 4;
                    (p.chunk, p.offset, p.gpu, p.room) = (chunk, offset + delta, gpu + delta, room.saturating_sub(delta));
                    if let Source::Table(table) = p.source {
                        let built = self.built_mut(compute, table);
                        (built.chunk, built.offset, built.gpu, built.room, built.rows) = (p.chunk, p.offset, p.gpu, p.room, rows);
                        crate::tablefill::add(crate::tablefill::N::Copied, 1);
                    }
                    at += stride_of(p.len);
                }
                target = chunk;
            }
            #[cfg(feature = "diagnostics")]
            if crate::shows::stale_any() {
                for p in starts.iter() {
                    let list_words: &[u32] = match p.source {
                        Source::Table(table) => &self.built_ref(compute, table).words,
                        Source::Own(start) => &words[start..start + p.len],
                    };
                    crate::shows::listed(list_words, |word| host.cpu(table_word_slot(word)).ptr, || program_of(self.pipeline, inputs.translated));
                }
            }
            let view_key = (heap_key, host.paging_id(), target);
            if starts.iter().all(|p| p.chunk == target)
                && !self.list_views.contains_key(&view_key)
                && let Some((buffer, width)) = list.scratch_chunk_resource(target)
                && let Some(view) = self.single(heap_key, host)
            {
                host.raw_at(view, &buffer, 0, width);
                self.list_views.insert(view_key, view);
            }
            let view = match self.list_views.get(&view_key) {
                Some(&view) if starts.iter().all(|p| p.chunk == target) => view,
                _ => {
                    once!("draw: dropped, a stage's table lists could not be put in one scratch chunk");
                    return None;
                }
            };
            Some(host.gpu_handle(view))
        } else {
            None
        };
        if !lone {
            made.extend(starts.iter().map(|p| (p.slot, (p.offset * 8) as u32)));
            if has_flat {
                for &(slot, _) in &plan.flat_tables {
                    if let Some(p) = starts.iter().find(|p| p.slot == slot) {
                        if p.gpu != 0 && p.gpu.is_multiple_of(PROMO_ALIGN) && p.room >= FLAT_CBV_BYTES {
                            flat_vas.push((slot, p.gpu));
                        } else {
                            let from: &[u32] = match p.source {
                                Source::Table(table) => &self.built_ref(compute, table).words,
                                Source::Own(start) => &words[start..start + p.len],
                            };
                            let copy_words = from.to_vec();
                            let (_, _, gpu, _) = self.put_tail(list, heap_key, host, &copy_words, FLAT_CBV_BYTES, false)?;
                            crate::host::FLAT_TABLE_STATS[1].fetch_add(1, Ordering::Relaxed);
                            flat_vas.push((slot, gpu));
                        }
                    }
                }
            }
        }
        Some(view)
    }

    /// Post-bind override for PostFX composite draws (`PS_Composite*_97148495`, late
    /// composites) and the local-exposure bilateral grid compute dispatch
    /// (`CS_ComputeLuminanceBilateralGrid_fd055897`) when Vignette (Dark Edges) is off:
    /// runs after `bind_stages` (from `State::bind` / `State::dispatch`) so `bind_stages`,
    /// `stage_lists`, and all of their pre-inlined helpers keep 0 CFG diff vs the PGO baseline.
    ///
    /// Reuses the final per-table word lists left in `self.scratch.{starts,words}` by the
    /// target stage (always `p.stages.last()`, excluded from `fast_bind_const_only`), replaces
    /// only `target.table_slot` entry `target.entry_idx` with the neutralized CB slot, uploads
    /// all of the stage's tables contiguously into scratch, and atomically updates `t252` /
    /// `flat_tables` / `promo_cbvs` / `user_data` table offsets only after every allocation succeeds.
    #[cold]
    #[inline(never)]
    fn apply_vignette_cb_override(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        compute: bool,
        target: crate::tonemap::VignetteCbTarget,
    ) {
        use crate::pipeline::host::UserDataStep;

        if !crate::tonemap::vignette_off_now() {
            return;
        }
        let Some(stage) = p.stages.last() else {
            return;
        };
        let plan = &stage.plan;
        if !plan.lists {
            return;
        }
        let Some(table_plan) = plan.tables.iter().find(|tp| tp.slot == target.table_slot) else {
            return;
        };
        if !table_plan.named.get(target.entry_idx as usize).is_some_and(Option::is_some) {
            return;
        }
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(target.table_slot)) else {
            return;
        };
        let heap = match self.heaps[0] {
            0 => return,
            h => crate::descriptor::heap(h as This),
        };
        let Some(host) = heap.host() else {
            return;
        };
        let heap_key = std::ptr::from_ref(heap) as usize;
        let Some(handle) = table.checked_add(u64::from(target.entry_idx) * 32) else {
            return;
        };
        if heap.index(handle).is_none() {
            return;
        }
        if !self.scratch.starts.iter().any(|pl| pl.slot == target.table_slot) {
            return;
        }
        // Reject `own_table_cache` hits before allocating: a cached `Source::Table` points at a
        // derived own copy (which may contain `view_entry` rewrites absent from `built.words`).
        for pl in &self.scratch.starts {
            if let Source::Table(at) = pl.source {
                let built = self.built_ref(compute, at);
                if (pl.chunk, pl.offset) != (built.chunk, built.offset) {
                    return;
                }
            }
        }

        let promo_min_alloc = stage
            .promo_cbvs
            .iter()
            .filter(|(cbv, _)| cbv.table_slot == target.table_slot && u32::from(cbv.entry_idx) == target.entry_idx)
            .map(|(cbv, _)| u64::from(cbv.max_bytes).next_multiple_of(PROMO_ALIGN))
            .max()
            .unwrap_or(0);

        let cb4_persistent = match crate::tablefill::unfilled(table) {
            Described::Persistent(i) => Some(i),
            _ => None,
        };
        let patch_start = target.patch_start;
        let patch_end = patch_start + COMPOSITE_CB4_PATCH_LEN;
        let Some((patched_word, patched_gpu)) = self.patched_vignette_cb_slot(
            list,
            host,
            heap_key,
            handle,
            cb4_persistent,
            promo_min_alloc,
            patch_start,
            patch_end,
        ) else {
            return;
        };
        if promo_min_alloc > 0 && (patched_gpu == 0 || !patched_gpu.is_multiple_of(PROMO_ALIGN)) {
            return;
        }

        let has_flat = !plan.flat_tables.is_empty();
        let need_t252 = plan.needs_t252;
        let strip_shifts = !plan.packed_shifts;
        let title_null = host.title_null();

        let mut own_words: Vec<u32> = Vec::new();
        let mut own_placed: Vec<(u8, usize, usize)> = Vec::with_capacity(self.scratch.starts.len());
        for pl in &self.scratch.starts {
            let src: &[u32] = match pl.source {
                Source::Table(at) => &self.built_ref(compute, at).words,
                Source::Own(start) => match self.scratch.words.get(start..start + pl.len) {
                    Some(slice) => slice,
                    None => return,
                },
            };
            let patch = (pl.slot == target.table_slot).then_some((target.entry_idx as usize, patched_word));
            let (start, len) = append_composite_override_table(
                &mut own_words,
                src,
                pl.len,
                has_flat,
                strip_shifts,
                title_null,
                patch,
            );
            own_placed.push((pl.slot, start, len));
        }
        if own_words.is_empty() {
            return;
        }

        let own_tail = if has_flat { own_words.len() as u64 * 4 + FLAT_CBV_BYTES } else { 0 };
        let Some((chunk, offset, gpu, room)) = self.put_tail(list, heap_key, host, &own_words, own_tail, need_t252) else {
            return;
        };
        let list_view = if need_t252 {
            let Some(&view_slot) = self.list_views.get(&(heap_key, host.paging_id(), chunk)) else {
                return;
            };
            Some(host.gpu_handle(view_slot))
        } else {
            None
        };

        let mut flat_binds: Vec<(u32, u64)> = Vec::with_capacity(stage.flat_tables.len());
        if !stage.flat_tables.is_empty() {
            for &(slot, param) in &stage.flat_tables {
                let Some(&(_, start, len)) = own_placed.iter().find(|p| p.0 == slot) else {
                    continue;
                };
                let delta = start as u64 * 4;
                let tbl_gpu = gpu + delta;
                let tbl_room = room.saturating_sub(delta);
                let bound_gpu = if tbl_gpu != 0 && tbl_gpu.is_multiple_of(PROMO_ALIGN) && tbl_room >= FLAT_CBV_BYTES {
                    tbl_gpu
                } else {
                    let Some((_, _, iso_gpu, _)) =
                        self.put_tail(list, heap_key, host, &own_words[start..start + len], FLAT_CBV_BYTES, false)
                    else {
                        return;
                    };
                    if iso_gpu == 0 || !iso_gpu.is_multiple_of(PROMO_ALIGN) {
                        return;
                    }
                    iso_gpu
                };
                flat_binds.push((param, bound_gpu));
            }
        }

        // All allocations succeeded: commit root updates atomically.
        if let Some(handle) = list_view {
            for &(slot, param) in &stage.root_srvs {
                if slot == larp_shader::emit::SLOT_TABLES {
                    // SAFETY: an open list; `handle` is in the bound view heap and `list` holds `chunk`.
                    unsafe { self.sent.set(list, compute, param, Arg::Table, handle.ptr) };
                }
            }
        }
        for (param, tbl_gpu) in flat_binds {
            // SAFETY: an open list; `tbl_gpu` is 256B aligned with >= 64 KiB scratch backing.
            unsafe { self.sent.set(list, compute, param, Arg::Cbv, tbl_gpu) };
        }
        let mut promo_patched = false;
        for &(cbv, param) in &stage.promo_cbvs {
            if cbv.table_slot == target.table_slot && u32::from(cbv.entry_idx) == target.entry_idx {
                // SAFETY: an open list; `patched_gpu` is 256B aligned with >= `promo_min_alloc` scratch backing.
                unsafe { self.sent.set(list, compute, param, Arg::Cbv, patched_gpu) };
                if stage.promo_window {
                    let idx = usize::from(cbv.reg >> 1);
                    let shift = 12 * u32::from(cbv.reg & 1);
                    self.promo_deltas_wide[idx] &= !(0xFFF << shift);
                } else {
                    let shift = 4 * u32::from(cbv.reg);
                    self.promo_deltas &= !(0xF << shift);
                }
                promo_patched = true;
            }
        }
        if let Some((param, dwords)) = stage.user_data {
            for &step in &plan.user_data_steps {
                match step {
                    UserDataStep::Table { index, slot } if index < dwords => {
                        if let Some(&(_, start, _)) = own_placed.iter().find(|p| p.0 == slot) {
                            let new_offset = ((offset + start as u64 * 4) * 8) as u32;
                            // SAFETY: an open list; `index < dwords` covers `param`.
                            unsafe { self.sent.patch_constant_dword(list, compute, param, index, new_offset) };
                        }
                    }
                    UserDataStep::PromoDeltas { index } if promo_patched && index < dwords => {
                        // SAFETY: an open list; `index < dwords` covers `param`.
                        unsafe { self.sent.patch_constant_dword(list, compute, param, index, self.promo_deltas) };
                    }
                    UserDataStep::PromoDeltasWide { index, dword } if promo_patched && index < dwords => {
                        let v = self.promo_deltas_wide.get(dword as usize).copied().unwrap_or(0);
                        // SAFETY: an open list; `index < dwords` covers `param`.
                        unsafe { self.sent.patch_constant_dword(list, compute, param, index, v) };
                    }
                    _ => {}
                }
            }
        }
    }

    /// Builds a per-draw/per-dispatch patched copy of a PostFX or bilateral-grid constant buffer
    /// when Vignette (Dark Edges) is off, overwriting only `[patch_start..patch_end)` (212 bytes)
    /// with mathematically exact identity constants while copying `[0..patch_start)` and
    /// `[patch_end..size)` live at submission via disjoint `defer_fill` ranges.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn patched_vignette_cb_slot(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        handle: u64,
        persistent_table: Option<u32>,
        min_alloc: u64,
        patch_start: usize,
        patch_end: usize,
    ) -> Option<(u32, u64)> {
        // Under `LARP_DEFER_LISTS`, hold the per-table read lock ONLY across the
        // 32-byte descriptor read (drop before scratch allocation or driver work).
        let view = {
            let _reading = persistent_table.and_then(crate::list::table_reading);
            crate::descriptor::view(handle)
        };
        let Some(View::Constant(address, size)) = view else {
            return None;
        };
        let len = usize::try_from(size).ok()?;
        if address == 0 || len < patch_end {
            return None;
        }
        let end = (address as usize).checked_add(len)?;
        if crate::regions::touches_owned(address as usize, len)
            || crate::regions::touches_taken(address as usize, len)
            || (crate::host::late() && crate::host::flights_write(address as usize, end))
        {
            once!(
                address,
                size,
                "composite/bilateral-grid vignette CB is GPU-owned or in-flight written; skipping edge-gradient strip"
            );
            return None;
        }
        let alloc = u64::from(size).max(min_alloc).next_multiple_of(256);
        let (buffer, offset, gpu, to) = list.scratch_view(alloc)?;
        let pad = (alloc as usize).saturating_sub(len);
        if pad > 0 {
            // SAFETY: `to` points to `alloc` writable bytes owned by `list` scratch.
            unsafe { std::ptr::write_bytes(to.add(len), 0, pad) };
        }
        if patch_start > 0 {
            // Disjoint prefix `[0..patch_start)` filled at submission (never overlaps `[patch_start..patch_end)`).
            list.defer_fill(to, address as *const u8, patch_start, crate::host::StepFrom::FillRoot);
        }
        // SAFETY: `alloc >= len >= patch_end`; neither `defer_fill` writes `[patch_start..patch_end)`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                COMPOSITE_CB4_PATCH_BYTES.as_ptr(),
                to.add(patch_start),
                COMPOSITE_CB4_PATCH_LEN,
            );
        }
        if len > patch_end {
            // Disjoint suffix `[patch_end..len)` filled at submission.
            // SAFETY: `patch_end < len <= alloc`; `address + patch_end` is within `[address, end)`.
            list.defer_fill(
                unsafe { to.add(patch_end) },
                (address + patch_end as u64) as *const u8,
                len - patch_end,
                crate::host::StepFrom::FillRoot,
            );
        }
        let index = self.single(heap_key, host)?;
        host.raw_at(index, &buffer, offset, alloc);
        Some((index, gpu))
    }

    #[allow(clippy::too_many_arguments)]
    fn stand_idle(
        &mut self,
        list: u64,
        heap_key: usize,
        compute: bool,
        at: At,
        described: Described,
        now: Counts,
        reads: Reads<'_>,
        tail: u64,
    ) -> bool {
        let (part, live) = (self.part, self.live.serial());
        let built = match at {
            At::Slot(slot) => self.table_slots[usize::from(compute)].get_mut(usize::from(slot)).map(|at| &mut *at.built),
            At::Persistent(i) => self.persistent.get_mut(i),
        };
        let Some(built) = built else {
            return false;
        };
        let writes = match described {
            Described::Persistent(i) => crate::tablefill::writes(i),
            _ => 0,
        };
        let stands = built.made
            && built.part == part
            && built.list == list
            && built.live == live
            && built.heap == heap_key
            && built.writes == writes
            && built.counts == now
            && (tail == 0 || !flat_rows_short(built, tail));
        if !stands {
            return false;
        }
        if built.owed != 0 {
            let named = built.owing.iter().zip(reads.bits).any(|(owing, bits)| owing & bits != 0);
            if named || reads.picks.iter().any(|&k| !reads.names(k) && built.owes(k)) {
                return false;
            }
        }
        built.found.clear();
        crate::tablefill::add(crate::tablefill::N::Found, 1);
        if built.owed == 0 {
            crate::tablefill::add(crate::tablefill::N::Skipped, 1);
        }
        crate::w4::count(crate::w4::Count::StageStood);
        true
    }

    /// Makes `built` the list of the view table at `table`, descriptor
    /// `first` of `heap`, as `described` lays it out, for a bind by a stage
    /// that reads the entries `reads`, under the counts `now` ([`Built`]).
    /// Where the list does not stand it is built: every entry's slot taken,
    /// the memory of those the stage reads made readable, but for the
    /// entries carried from the list of the fill before ([`Built`]), whose
    /// owed work is then done as a standing list's (and theirs alone: the
    /// build did the work of the entries it found). Where it
    /// stands, a staged slot that may have moved has every entry taken
    /// again, and a count moved leaves owed the work of the entries whose
    /// work lasted until it ([`Lasts`]); then, if any entry is owed, the
    /// work owed by the entries the stage reads is done, and nothing else
    /// is read. None (and the list not made) if the description gives no
    /// layout, an entry needs a single slot and none is free, or there is no
    /// scratch memory.
    #[allow(clippy::too_many_arguments)]
    fn stand(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap: &crate::descriptor::Heap,
        heap_key: usize,
        staged_here: bool,
        (table, _first, described): (u64, u32, Described),
        now: Counts,
        reads: Reads<'_>,
        table_slot: u8,
        promo_cbvs: &[larp_shader::emit::PromoCbv],
        tail: u64,
        need_view: bool,
        built: &mut Built,
        single_read: bool,
    ) -> Option<()> {
        use crate::tablefill::{self, N};
        // The entries with a record: those in the heap ([`entries_in`]).
        let in_heap = entries_in(heap, table);
        // Under `LARP_DEFER_LISTS`, hold the per-thread persistent-table read lock ONLY
        // while pairing `tablefill::writes(i)` with a striped snapshot of the table's
        // records into `self.stand_records`. Never hold it across staging, heap locks,
        // or driver calls.
        let (guard, writes) = match described {
            Described::Persistent(i) => (crate::list::table_reading(i), tablefill::writes(i)),
            _ => (None, 0),
        };
        let stands = built.made
            && built.part == self.part
            && built.list == list.id()
            && built.live == self.live.serial()
            && built.heap == heap_key
            && built.writes == writes;
        let mut persistent_snapshotted = false;
        let mut preloaded_count: Option<u32> = None;
        if let Some(guard) = guard {
            if !stands {
                built.made = false;
                std::mem::swap(&mut built.entries, &mut built.before);
                std::mem::swap(&mut built.bytes, &mut built.before_bytes);
                built.entries.clear();
                built.bytes.clear();
                let Some(count) = tablefill::entries(described, &mut built.entries) else {
                    drop(guard);
                    return None;
                };
                crate::descriptor::read_records_table_batch(
                    table, in_heap, &built.entries, tablefill::INDEX, &mut self.stand_records,
                );
                persistent_snapshotted = true;
                preloaded_count = Some(count);
            } else if built.counts.moved != now.moved || built.counts != now || built.owed != 0 {
                crate::descriptor::read_records_table_batch(
                    table, in_heap, &built.entries, tablefill::INDEX, &mut self.stand_records,
                );
                persistent_snapshotted = true;
            }
            drop(guard);
        }
        let single_read = single_read && matches!(described, Described::Transient(_));
        let handle = |k: u32| table + u64::from(k) * 32;
        let read_record = |k: u32| TableRecord::read(handle(k), k < in_heap, single_read);
        let batch_in_heap = (persistent_snapshotted || (single_read && crate::perf_flags::desc_batch_32())).then_some(in_heap);
        let promo_reaches = (single_read && promo_cbvs.len() > 8 && (!stands || built.counts.moved != now.moved))
            .then(|| table_promo_reaches(promo_cbvs, table_slot));
        let min_reach = |k| {
            if let Some(reaches) = &promo_reaches {
                return reaches.binary_search_by_key(&k, |&(entry, _)| entry)
                    .map_or(0, |i| reaches[i].1);
            }
            promo_cbvs.iter()
                .filter(|c| c.table_slot == table_slot && u32::from(c.entry_idx) == k)
                .map(|c| promoted_reach(c.max_bytes))
                .max()
                .unwrap_or(0)
        };
        if !stands
            && self.rebuild_table_list(
                list, host, heap_key, staged_here, (table, described), now, reads, promo_cbvs,
                tail, need_view, built, single_read, writes, &read_record, &min_reach, batch_in_heap,
                persistent_snapshotted, preloaded_count,
            )?
        {
            return Some(());
        }
        if built.counts.moved != now.moved {
            // Taken again by the function that built it: a word that changed
            // (a staged view's slot moved) is written with the rest anew, as
            // the draws recorded before read the list where it lies.
            tablefill::add(N::Retaken, 1);
            let mut changed = false;
            if let Some(in_heap) = batch_in_heap && !persistent_snapshotted {
                crate::descriptor::read_records_table_batch(table, in_heap, &built.entries, tablefill::INDEX, &mut self.stand_records);
            }
            for (i, e) in built.entries.iter_mut().enumerate() {
                let k = *e & tablefill::INDEX;
                // (Bytes named by their place lie there for the run.)
                if built.bytes.contains(&(k as TableSlot)) {
                    continue;
                }
                let word = &mut built.words[k as usize];
                let kept = match Own::of(*e) {
                    Own::None => None,
                    Own::Place => Some((Own::Place, *word)),
                    own => Some((own, table_word_slot(*word))),
                };
                let input = match batch_in_heap {
                    Some(in_heap) => batched_record(&self.stand_records, i, k, in_heap),
                    None => read_record(k),
                };
                let entry =
                    self.list_entry(list, input, host, heap_key, staged_here, entry_kind(*e), reads.has(k), kept, min_reach(k), ScratchCbvMemo::None, reads.writes.at(k, entry_kind(*e)));
                let Some((entry, promo_upd)) = entry else {
                    built.made = false;
                    return None;
                };
                match promo_upd {
                    PromoUpdate::Keep => {}
                    PromoUpdate::Clear => {
                        if let Some(pos) = built.promo_cache.iter().position(|(idx, _)| *idx == k as TableSlot) {
                            built.promo_cache.swap_remove(pos);
                        }
                    }
                    PromoUpdate::Set(bp) => {
                        if let Some(item) = built.promo_cache.iter_mut().find(|(idx, _)| *idx == k as TableSlot) {
                            item.1 = bp;
                        } else {
                            built.promo_cache.push((k as TableSlot, bp));
                        }
                    }
                }
                changed |= entry.word != *word;
                *word = entry.word;
                *e = walked(*e, &entry);
            }
            built.owe();
            if changed {
                built.has_packed_shifts = has_packed_shift(&built.words);
                let Some((chunk, offset, gpu, room)) = self.put_tail(list, heap_key, host, &built.words, tail, need_view) else {
                    built.made = false;
                    return None;
                };
                (built.chunk, built.offset, built.gpu, built.room) = (chunk, offset, gpu, room);
                built.rows = held_rows(built.words.len(), tail);
            }
            built.bump_version();
            built.counts = now;
            return Some(());
        }
        if built.counts != now {
            // What lasted until a count that moved is owed again: bits
            // emptied, a write lock on a buffer object opened.
            let emptied = (built.counts.buffers, built.counts.textures) != (now.buffers, now.textures);
            let opened = built.counts.objects != now.objects;
            if emptied {
                tablefill::add(N::Emptied, 1);
            }
            if opened {
                tablefill::add(N::Opened, 1);
            }
            for e in &mut built.entries {
                match Lasts::of(*e) {
                    Lasts::Counts if emptied => *e |= OWED,
                    Lasts::Opening if opened => *e |= OWED,
                    _ => {}
                }
            }
            built.owe();
            built.counts = now;
        }
        // Nothing owed by any entry: nothing to read.
        if built.owed == 0 {
            built.found.clear();
            if stands {
                tablefill::add(N::Found, 1);
                tablefill::add(N::Skipped, 1);
            }
            return Some(());
        }
        // The work owed by the entries this stage reads: those it names,
        // then those the bind selects beside them.
        let mut worked = 0;
        let mut work = |state: &mut Self, built: &mut Built, k: u32| {
            let i = usize::from(built.at[k as usize]) - 1;
            let e = built.entries[i];
            worked += 1;
            let input = if single_read && !stands {
                built.records[i].map_or(TableRecord::Missing, TableRecord::Snapshot)
            } else if persistent_snapshotted {
                batched_record(&state.stand_records, i, k, in_heap)
            } else {
                read_record(k)
            };
            let kind = entry_kind(e);
            if let Some(lasts) = state.read_entry(list, input, built.words[k as usize], kind, reads.writes.at(k, kind)) {
                built.entries[i] = e & !(OWED | 3 << LASTS_SHIFT) | (lasts as u32) << LASTS_SHIFT;
                built.owed -= 1;
                built.owing[k as usize / 64] &= !(1 << (k % 64));
            }
        };
        for at in 0..built.owing.len().min(reads.bits.len()) {
            let mut both = built.owing[at] & reads.bits[at] & !built.found.get(at).copied().unwrap_or(0);
            while both != 0 {
                work(self, built, at as u32 * 64 + both.trailing_zeros());
                both &= both - 1;
            }
        }
        for &k in reads.picks {
            if !reads.names(k) && built.owes(k) && !built.found.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0) {
                work(self, built, k);
            }
        }
        built.found.clear();
        if !stands {
            // (A list just built: not a bind of a standing list.)
        } else if worked == 0 {
            tablefill::add(N::Found, 1);
        } else {
            tablefill::add(N::Worked, 1);
            tablefill::add(N::WorkedEntries, worked);
        }
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn rebuild_table_list(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        staged_here: bool,
        (table, described): (u64, Described),
        now: Counts,
        reads: Reads<'_>,
        promo_cbvs: &[larp_shader::emit::PromoCbv],
        tail: u64,
        need_view: bool,
        built: &mut Built,
        single_read: bool,
        writes: u64,
        read_record: &impl Fn(u32) -> TableRecord,
        min_reach: &impl Fn(u32) -> u64,
        batch_in_heap: Option<u32>,
        pre_snapshotted: bool,
        preloaded_count: Option<u32>,
    ) -> Option<bool> {
        use crate::tablefill::{self, N};
        let handle = |k: u32| table + u64::from(k) * 32;
        // Built from the list of the fill before at this root slot
        // ([`Built`]), where that list would stand now but for the new
        // fill: it stood when this fill was bound, in the same part of
        // the title's list, host list, live serial and view heap, with
        // no staged slot moved since its words were taken, and the
        // layout is the same one and, read now, names the same entries.
        let layout = match described {
            Described::Transient(layout) => layout,
            _ => 0,
        };
        let from_before = std::mem::take(&mut built.prior)
            && layout != 0
            && built.layout == layout
            && built.part == self.part
            && built.list == list.id()
            && built.live == self.live.serial()
            && built.heap == heap_key
            && built.counts.moved == now.moved;
        let count = if let Some(count) = preloaded_count {
            count
        } else {
            built.made = false;
            std::mem::swap(&mut built.entries, &mut built.before);
            std::mem::swap(&mut built.bytes, &mut built.before_bytes);
            built.entries.clear();
            built.bytes.clear();
            tablefill::entries(described, &mut built.entries)?
        };
        const SHAPE: u32 = tablefill::INDEX | 3 << tablefill::CLASS_SHIFT;
        let expected_words = count.max(1) as usize;
        let shape_ok = from_before
            && built.entries.len() == built.before.len()
            && built.entries.iter().zip(&built.before).all(|(e, old)| (e ^ old) & SHAPE == 0);
        if from_before && shape_ok && (built.records.len() != built.entries.len() || built.words.len() != expected_words || built.at.len() != expected_words) {
            // Issues #3844 / #4031: rebuild whole when carried slices disagree with entry/word counts.
            once!(
                entries = built.entries.len(),
                records = built.records.len(),
                words = built.words.len(),
                at = built.at.len(),
                count,
                "descriptor tables: carried list size mismatch; rebuilt whole (said once)"
            );
        }
        let from_before = from_before
            && count == built.count
            && shape_ok
            && built.records.len() == built.entries.len()
            && built.words.len() == expected_words
            && built.at.len() == expected_words;
        let emptied = (built.counts.buffers, built.counts.textures) != (now.buffers, now.textures);
        let opened = built.counts.objects != now.objects;
        let reuse_v3 = crate::w4::table_reuse_v3();
        let mut prefetched = Prefetched::none();
        if reuse_v3
            && from_before
            && single_read
            && promo_cbvs.is_empty()
            && !table_memo_probe_enabled()
            && !emptied
            && !opened
            && built.rows >= held_rows(built.words.len(), tail)
            && (!need_view || built.chunk != 0)
        {
            match try_fast_carry_from_before(built, read_record) {
                Ok(()) => {
                    (built.part, built.list, built.live, built.heap, built.writes) =
                        (self.part, list.id(), self.live.serial(), heap_key, writes);
                    built.title_null = host.title_null();
                    (built.counts, built.count, built.layout, built.made) = (now, count, layout, true);
                    built.bump_version();
                    let n = built.entries.len() as u64;
                    tablefill::add(N::BuiltTransient, 1);
                    tablefill::add(N::Entries, n);
                    tablefill::add(N::Bytes, built.bytes.len() as u64);
                    tablefill::add(N::Carries, 1);
                    tablefill::add(N::Carried, n);
                    tablefill::add(N::CarriesInPlace, 1);
                    return Some(false);
                }
                Err(p) => prefetched = p,
            }
        }
        let try_memo_v2 = single_read
            && table_memo_v2_enabled()
            && !table_memo_probe_enabled()
            && (!from_before
                || (reuse_v3
                    && (count as usize) <= TRANSIENT_MEMO_SLOTS
                    && built.entries.len() <= TRANSIENT_MEMO_SLOTS));
        let sorted = if try_memo_v2 {
            let bind = MemoBind {
                heap_key,
                staged_here,
                now,
                need_view,
                tail,
                writes,
                count,
                layout,
                constants: tail != 0 || !promo_cbvs.is_empty(),
            };
            match self.stand_by_memo_v2(list, host, bind, &mut prefetched, read_record, reads, min_reach, built)? {
                MemoStand::Made => return Some(true),
                MemoStand::Sorted(sorted) => Some(sorted),
            }
        } else {
            None
        };
        if !from_before
            && single_read
            && table_memo_enabled()
            && !table_memo_probe_enabled()
            && let Some(input) = TransientInput::read(count, &built.entries, read_record, tail != 0 || !promo_cbvs.is_empty(), |e, r| {
                self.memo_ready_entry(list, host, staged_here, e, r)
            })
        {
            let epoch = TransientEpoch {
                frame: crate::frame::current(),
                part: self.part,
                list: list.id(),
                live: self.live.serial(),
                heap: heap_key,
                host_heap: host.heap.as_raw() as usize,
                title_null: host.title_null(),
                counts: now,
                need_view,
            };
            self.memo_transient_table(list, host, epoch, input, reads, min_reach, tail, built)?;
            (built.part, built.list, built.live, built.heap, built.writes) =
                (epoch.part, epoch.list, epoch.live, heap_key, writes);
            built.title_null = host.title_null();
            (built.counts, built.count, built.layout, built.made) = (now, count, layout, true);
            built.bump_version();
            tablefill::add(N::BuiltTransient, 1);
            tablefill::add(N::Entries, built.entries.len() as u64);
            return Some(true);
        }
        if !from_before {
            built.words.clear();
            built.words.resize(count.max(1) as usize, host.title_null());
            built.promo_cache.clear();
            built.at.clear();
            built.at.resize(built.words.len(), 0);
            built.records.clear();
            built.records.resize(built.entries.len(), None);
        }
        // Whether a word is another than the list before had there (the
        // draws recorded before read that list where it lies).
        let mut changed = !from_before;
        let (mut carried, mut next_bytes) = (0u64, 0);
        built.found.clear();
        if from_before {
            built.found.resize(built.words.len().div_ceil(64), 0);
        }
        let mut memo_probe = (layout != 0 && table_memo_probe_enabled()).then(|| {
            let mut hash = blake3::Hasher::new();
            for part in [layout, heap_key as u64, self.live.serial(), now.moved, u64::from(count)] {
                hash.update(&part.to_le_bytes());
            }
            hash
        });
        let batched = batch_in_heap.filter(|_| sorted.is_none() && !prefetched.probed);
        if let Some(in_heap) = batched && !pre_snapshotted {
            crate::descriptor::read_records_table_batch(table, in_heap, &built.entries, tablefill::INDEX, &mut self.stand_records);
        }
        for i in 0..built.entries.len() {
            let e = built.entries[i];
            let k = e & tablefill::INDEX;
            let slot = k as TableSlot;
            let was_bytes = from_before && built.before_bytes.get(next_bytes) == Some(&slot);
            next_bytes += usize::from(was_bytes);
            let input = match sorted.as_ref().map_or(SortedEntry::Unread, |sorted| sorted.entry(i, host.title_null(), built, &mut changed)) {
                SortedEntry::Listed => continue,
                SortedEntry::Read(record) => record,
                SortedEntry::Unread => match batched {
                    Some(in_heap) => batched_record(&self.stand_records, i, k, in_heap),
                    None => prefetched.read(i, k, &built.records, read_record),
                },
            };
            let record = input.words();
            if let Some(hash) = &mut memo_probe {
                hash.update(&(e & SHAPE).to_le_bytes());
                hash.update(&[u8::from(record.is_some())]);
                if let Some(words) = record {
                    let words = if single_read { words } else { crate::descriptor::record_words(handle(k)) };
                    for word in words {
                        hash.update(&word.to_le_bytes());
                    }
                }
            }
            // The entry of the list before, if its word was found from
            // this very record; and whether its word names bytes by
            // their place (the slots of those are in the entries' order).
            let before = (from_before && record.is_some() && built.records[i] == record).then(|| built.before[i]);
            // Carried: a staged view's slot or the null slot, bytes'
            // place, the place of constants the card reads in place.
            let carries = |old: u32| match Own::of(old) {
                Own::None => true,
                Own::Place => was_bytes || built.words[k as usize] & larp_shader::emit::CONSTANTS_IN_HEAP != 0,
                Own::View | Own::Refused => false,
            };
            let kept = match before {
                Some(old) if carries(old) => {
                    #[cfg(feature = "diagnostics")]
                    self.carry_checked(list, input, host, heap_key, staged_here, handle(k), old, built.words[k as usize], was_bytes);
                    built.entries[i] = match Lasts::of(old) {
                        Lasts::Counts if emptied => old | OWED,
                        Lasts::Opening if opened => old | OWED,
                        _ => old,
                    };
                    if was_bytes {
                        built.bytes.push(slot);
                    }
                    carried += 1;
                    continue;
                }
                // A single slot of the list's own with a view of the
                // record: taken again for the same record, as at a walk
                // again. (A constant view's bytes are taken anew.)
                Some(old) if Own::of(old) != Own::Place => Some((Own::of(old), table_word_slot(built.words[k as usize]))),
                _ => None,
            };
            if from_before {
                built.found[k as usize / 64] |= 1 << (k % 64);
            }
            let (entry, promo_upd) = match bytes_word(list, host, input) {
                Some(word) => {
                    built.bytes.push(slot);
                    (Entry { word, owed: false, lasts: Lasts::List, own: Own::Place }, PromoUpdate::Clear)
                }
                None => {
                    self.list_entry(list, input, host, heap_key, staged_here, entry_kind(e), reads.has(k), kept, min_reach(k), ScratchCbvMemo::None, reads.writes.at(k, entry_kind(e)))?
                }
            };
            match promo_upd {
                PromoUpdate::Keep => {}
                PromoUpdate::Clear => {
                    if let Some(pos) = built.promo_cache.iter().position(|(idx, _)| *idx == slot) {
                        built.promo_cache.swap_remove(pos);
                    }
                }
                PromoUpdate::Set(bp) => {
                    if let Some(item) = built.promo_cache.iter_mut().find(|(idx, _)| *idx == slot) {
                        item.1 = bp;
                    } else {
                        built.promo_cache.push((slot, bp));
                    }
                }
            }
            changed |= entry.word != built.words[k as usize];
            built.words[k as usize] = entry.word;
            built.at[k as usize] = i as u16 + 1;
            built.records[i] = record;
            built.entries[i] = walked(e, &entry);
        }
        if let Some(sorted) = sorted {
            self.transient_tables_v2.get_or_insert_with(Default::default).sorted_scratch = Some(sorted);
        }
        if let Some(hash) = memo_probe {
            count_table_memo_probe(hash);
        }
        built.owe();
        if changed {
            built.has_packed_shifts = has_packed_shift(&built.words);
            (built.chunk, built.offset, built.gpu, built.room) =
                self.put_tail(list, heap_key, host, &built.words, tail, need_view)?;
            built.rows = held_rows(built.words.len(), tail);
        }
        (built.part, built.list, built.live, built.heap, built.writes) =
            (self.part, list.id(), self.live.serial(), heap_key, writes);
        built.title_null = host.title_null();
        (built.counts, built.count, built.layout, built.made) = (now, count, layout, true);
        built.bump_version();
        tablefill::add(if matches!(described, Described::Persistent(_)) { N::BuiltPersistent } else { N::BuiltTransient }, 1);
        tablefill::add(N::Entries, built.entries.len() as u64);
        tablefill::add(N::Bytes, built.bytes.len() as u64);
        if !from_before {
            return Some(true);
        }
        tablefill::add(N::Carries, 1);
        tablefill::add(N::Carried, carried);
        tablefill::add(N::CarriesInPlace, u64::from(!changed));
        // (The work owed by the carried entries this stage reads: below,
        // as a standing list's; not that of the entries found anew,
        // whose work this build did.)
        Some(false)
    }

    /// Revalidate a staged slot before allowing it to take the same path as
    /// the early repeat case in `list_entry`. Entries backed by carried bytes
    /// need their own refresh; entries with work owed use the full walk.
    #[inline(never)]
    fn memo_ready_entry(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        staged_here: bool,
        entry: u32,
        record: crate::descriptor::Record,
    ) -> Option<(u32, Lasts)> {
        use crate::descriptor::stage;
        if !staged_here || stage::carried_bytes(&record).is_some() {
            return None;
        }
        if let Some(word) = plain_word(staged_here, entry_kind(entry), &record) {
            debug_assert!(self.live.serial() != 0);
            return Some((word, Lasts::List));
        }
        let quick = stage::quick(&record)?;
        let n = stage::numbered(quick.index)?;
        if !self.seen.named.test(n) {
            return None;
        }
        let lasts = self.seen.ready(list, n, entry_kind(entry), quick.texture)?;
        let word = if quick.texture { quick.index } else { pack_table_word(quick.index, host) };
        Some((word, lasts))
    }

    /// Resolve constants afresh under the current promotion plan. Only the
    /// finalized table words and their placement are shared across binds.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn memo_transient_table(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        epoch: TransientEpoch,
        mut input: TransientInput<TRANSIENT_MEMO_SLOTS_LEGACY>,
        _reads: Reads<'_>,
        min_reach: &impl Fn(u32) -> u64,
        tail: u64,
        built: &mut Built,
    ) -> Option<()> {
        self.transient_tables.get_or_insert_with(Default::default).begin(epoch);
        let zero = if input.zero != 0 { Some(self.null_constants(epoch.heap, host)?) } else { None };
        built.promo_cache.clear();
        for i in memo_writes(input.constants | input.zero) {
            let k = input.slot(i) as u32;
            if input.zero & (1u64 << i) != 0 {
                built.promo_cache.push((k as TableSlot, BuiltPromo::Zero));
                continue;
            }
            let e = input.entries[i];
            let (resolved, promo) = self.list_constant_snapshot(
                list, input.records[i]?, host, epoch.heap,
                entry_kind(e), min_reach(k), ScratchCbvMemo::V1,
            )?;
            debug_assert!(!resolved.owed);
            input.entries[i] = walked(e, &resolved);
            input.resolved_words[i] = resolved.word;
            if let PromoUpdate::Set(promo) = promo {
                built.promo_cache.push((k as TableSlot, promo));
            }
        }
        let memo = self.transient_tables.as_deref()?;
        let index = (input.hash ^ tail.rotate_right(13)) as usize % memo.entries.len();
        let n = built.entries.len();
        let words = input.count;
        let entry = &memo.entries[index];
        let hit = entry.len == n
            && entry.hash == input.hash
            && entry.count == words
            && entry.tail == tail
            && entry.zero == zero
            && entry.entries[..n] == input.entries[..n]
            && entry.records[..n] == input.records[..n]
            && memo_writes(input.staged | input.constants).all(|i| entry.words[input.slot(i)] == input.resolved_words[i]);

        built.words.clear();
        if hit {
            built.words.extend_from_slice(&entry.words[..words]);
            built.has_packed_shifts = entry.has_packed_shifts;
            (built.chunk, built.offset, built.gpu) = entry.placement;
        } else {
            built.words.resize(words, epoch.title_null);
            if let Some(zero) = zero {
                for i in memo_writes(input.zero) {
                    built.words[input.slot(i)] = zero;
                }
            }
            for i in memo_writes(input.staged | input.constants) {
                built.words[input.slot(i)] = input.resolved_words[i];
            }
            let has_packed_shifts = has_packed_shift(&built.words);
            built.has_packed_shifts = has_packed_shifts;
            let (chunk, offset, gpu, _) = self.put_tail(list, epoch.heap, host, &built.words, tail, epoch.need_view)?;
            let placement = (chunk, offset, gpu);
            let entry = &mut self.transient_tables.as_deref_mut()?.entries[index];
            entry.hash = input.hash;
            entry.len = n;
            entry.count = words;
            entry.tail = tail;
            entry.zero = zero;
            entry.bytes = 0;
            entry.has_packed_shifts = has_packed_shifts;
            entry.entries[..n].copy_from_slice(&input.entries[..n]);
            entry.records[..n].copy_from_slice(&input.records[..n]);
            entry.words[..words].copy_from_slice(&built.words);
            entry.placement = placement;
            (built.chunk, built.offset, built.gpu) = placement;
        }

        // Advertise only the tail this placement was allocated for. A
        // later flat bind of an unpadded table must allocate a padded one.
        built.room = tail;
        built.rows = held_rows(words, tail);
        built.at.clear();
        built.at.extend_from_slice(&input.at[..words]);
        built.records.clear();
        built.records.extend_from_slice(&input.records[..n]);
        built.entries.copy_from_slice(&input.entries[..n]);
        built.owed = 0;
        built.owing.clear();
        built.owing.resize(1, 0);
        built.found.clear();
        Some(())
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn list_constant_snapshot(
        &mut self,
        list: &HostList,
        words: [u64; 4],
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        kind: ResourceType,
        min_reach: u64,
        memo_scratch_cbv: ScratchCbvMemo,
    ) -> Option<(Entry, PromoUpdate)> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let count = |_what: usize| {
            #[cfg(feature = "diagnostics")]
            drawstat::add(_what, 1);
        };
        #[cfg(feature = "diagnostics")]
        let (constant_kind, constant_made_kind, null_kind) =
            (drawstat::LIST_CONSTANT, drawstat::CONSTANTS_MADE, drawstat::LIST_NULL);
        #[cfg(not(feature = "diagnostics"))]
        let (constant_kind, constant_made_kind, null_kind) = {
            let _ = kind;
            (0, 0, 0)
        };
        let constants = |word: u32, upd: PromoUpdate| {
            Some((Entry { word, owed: false, lasts: Lasts::List, own: Own::Place }, upd))
        };
        match crate::descriptor::view_from_words(words) {
            Some(View::Constant(address, size)) if address == 0 || size == 0 => {
                let index = self.null_constants(heap_key, host)?;
                count(constant_kind);
                #[cfg(feature = "diagnostics")]
                drawstat::add(drawstat::CONSTANTS_NULL, 1);
                constants(index, PromoUpdate::Set(BuiltPromo::Zero))
            }
            Some(View::Constant(address, size)) => match table_constants(list, host, &mut self.memo, address, size, min_reach) {
                Some(Constants::InHeap(units)) => {
                    count(constant_kind);
                    #[cfg(feature = "diagnostics")]
                    {
                        list.heap_constants(address, size, self.pipeline);
                        drawstat::add(drawstat::CONSTANTS_OTHER_KIND, u64::from(kind != ResourceType::Cbv));
                    }
                    constants(larp_shader::emit::CONSTANTS_IN_HEAP | units, PromoUpdate::Clear)
                }
                Some(Constants::At((buffer, width), offset, avail_bytes, source)) => {
                    let bytes = u64::from(size).next_multiple_of(256);
                    let in_scratch = matches!(&source, ConstantSource::Scratch | ConstantSource::CardScratch);
                    let (index, made) = if memo_scratch_cbv != ScratchCbvMemo::None && in_scratch {
                        (self.memo_scratch_cbv(host, heap_key, &buffer, offset, bytes, memo_scratch_cbv)?, true)
                    } else if crate::perf_flags::const_raw_srv_cache() {
                        self.table_raw_at(heap_key, host, &buffer, offset, bytes)?
                    } else {
                        let index = self.single(heap_key, host)?;
                        host.raw_at(index, &buffer, offset, bytes);
                        (index, true)
                    };
                    count(constant_kind);
                    if made {
                        count(constant_made_kind);
                    }
                    let shadow = match source {
                        ConstantSource::Shadow(sh) => sh,
                        ConstantSource::Scratch | ConstantSource::CardScratch => None,
                    };
                    constants(
                        index,
                        PromoUpdate::Set(BuiltPromo::At(Box::new(BuiltPromoAt {
                            buffer,
                            offset,
                            raw_bytes: avail_bytes,
                            width,
                            in_scratch,
                            shadow,
                            staged: None,
                            direct_va: 0,
                            kept_list_id: 0,
                        }))),
                    )
                }
                None => {
                    count(null_kind);
                    Some((Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None }, PromoUpdate::Clear))
                }
            },
            other => {
                debug_assert!(other.is_none());
                count(null_kind);
                Some((Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None }, PromoUpdate::Clear))
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn stand_by_memo_v2(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        bind: MemoBind,
        prefetched: &mut Prefetched,
        read_record: &impl Fn(u32) -> TableRecord,
        reads: Reads<'_>,
        min_reach: &impl Fn(u32) -> u64,
        built: &mut Built,
    ) -> Option<MemoStand> {
        let mut sorted = self
            .transient_tables_v2
            .as_deref_mut()
            .and_then(|m| m.sorted_scratch.take())
            .unwrap_or_default();
        let allow_bytes = crate::w4::table_reuse_v3();
        {
            let prev_records = &built.records;
            let mut read = |i: usize, k: u32| prefetched.read(i, k, prev_records, read_record);
            sorted.sort_into(
                bind.count,
                &built.entries,
                &mut read,
                bind.constants,
                allow_bytes,
                |e, r| self.memo_ready_entry(list, host, bind.staged_here, e, r),
                |r| bytes_word_record(list, host, r),
            );
        }
        if !sorted.whole {
            crate::w4::count(crate::w4::Count::MemoSorted);
            return Some(MemoStand::Sorted(sorted));
        }
        let life = TransientLife {
            frame: crate::frame::current(),
            part: self.part,
            list: list.id(),
            live: self.live.serial(),
            heap: bind.heap_key,
            host_heap: host.heap.as_raw() as usize,
            title_null: host.title_null(),
            counts: bind.now,
        };
        let res = self.memo_transient_table_v2(
            list, host, life, bind.need_view, &mut sorted.input, reads, min_reach, bind.tail, built,
        );
        if let Some(m) = self.transient_tables_v2.as_deref_mut() {
            m.sorted_scratch = Some(sorted);
        }
        res?;
        (built.part, built.list, built.live, built.heap, built.writes) =
            (life.part, life.list, life.live, life.heap, bind.writes);
        built.title_null = life.title_null;
        (built.counts, built.count, built.layout, built.made) = (bind.now, bind.count, bind.layout, true);
        built.bump_version();
        crate::tablefill::add(crate::tablefill::N::BuiltTransient, 1);
        crate::tablefill::add(crate::tablefill::N::Entries, built.entries.len() as u64);
        crate::tablefill::add(crate::tablefill::N::Bytes, built.bytes.len() as u64);
        Some(MemoStand::Made)
    }

    #[allow(clippy::too_many_arguments)]
    fn memo_transient_table_v2(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        life: TransientLife,
        need_view: bool,
        input: &mut TransientInput,
        reads: Reads<'_>,
        min_reach: &impl Fn(u32) -> u64,
        tail: u64,
        built: &mut Built,
    ) -> Option<()> {
        self.transient_tables_v2.get_or_insert_with(Default::default).begin(life);
        let zero = self.memo_constants_v2(list, host, life.heap, input, reads, min_reach, built)?;
        let key = input.hash ^ tail.rotate_right(13);
        let n = built.entries.len();
        let memo = self.transient_tables_v2.as_deref()?;
        let stamp = memo.stamp(need_view);
        if let Some(entry) = memo.find(key, stamp, |entry| entry.holds(input, n, tail, zero)) {
            entry.lend(input, built);
            crate::w4::count(crate::w4::Count::MemoReused);
        } else {
            input.write(&mut built.words, life.title_null, zero);
            let has_packed_shifts = has_packed_shift(&built.words);
            built.has_packed_shifts = has_packed_shifts;
            let (chunk, offset, gpu, _) = self.put_tail(list, life.heap, host, &built.words, tail, need_view)?;
            let placement = (chunk, offset, gpu);
            self.transient_tables_v2.as_deref_mut()?.place(key, stamp).keep(
                input, n, tail, zero, &built.words, placement, has_packed_shifts,
            );
            (built.chunk, built.offset, built.gpu) = placement;
            crate::w4::count(crate::w4::Count::MemoPlaced);
        }
        input.finish(n, tail, built);
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    fn memo_constants_v2(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        input: &mut TransientInput,
        reads: Reads<'_>,
        min_reach: &impl Fn(u32) -> u64,
        built: &mut Built,
    ) -> Option<Option<u32>> {
        let zero = if input.zero != 0 { Some(self.null_constants(heap_key, host)?) } else { None };
        built.promo_cache.clear();
        for i in memo_writes(input.constants | input.zero) {
            let k = input.slot(i) as u32;
            if input.zero & (1u64 << i) != 0 {
                built.promo_cache.push((k as TableSlot, BuiltPromo::Zero));
                continue;
            }
            let e = input.entries[i];
            let (resolved, promo) = self.list_entry(
                list, TableRecord::Snapshot(input.records[i]?), host, heap_key, false,
                entry_kind(e), reads.has(k), None, min_reach(k), ScratchCbvMemo::V2, reads.writes.at(k, entry_kind(e)),
            )?;
            debug_assert!(!resolved.owed);
            input.entries[i] = walked(e, &resolved);
            input.resolved_words[i] = resolved.word;
            if let PromoUpdate::Set(promo) = promo {
                built.promo_cache.push((k as TableSlot, promo));
            }
        }
        Some(zero)
    }

    /// Diagnostics builds: the word a build finds
    /// for the record at `handle`, against `word`, which the list carries
    /// for it from the list before as entry `old`. Found as a build finds it
    /// for a stage that does not read the entry (a view not staged yet is
    /// made, nothing is made readable). The first differences are said.
    #[cfg(feature = "diagnostics")]
    #[allow(clippy::too_many_arguments)]
    fn carry_checked(
        &mut self,
        list: &HostList,
        input: TableRecord,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        staged_here: bool,
        handle: u64,
        old: u32,
        word: u32,
        was_bytes: bool,
    ) {
        use crate::tablefill::{self, N};
        let found = if was_bytes {
            bytes_word(list, host, input)
        } else {
            self.list_entry(list, input, host, heap_key, staged_here, entry_kind(old), false, None, 0, ScratchCbvMemo::None, None)
                .filter(|(e, _)| e.own == Own::of(old))
                .map(|(e, _)| e.word)
        };
        tablefill::add(N::CarryCompared, 1);
        if found == Some(word) {
            return;
        }
        // A slot of a set of views of per-frame memory that ended (a new
        // frame began, or the set was full): a build makes the view again
        // in the thread's new set, and the list's word shows the same view
        // until the list ends (`stage::moved`), as a standing list's does.
        let record = input.staged();
        if !was_bytes && Own::of(old) == Own::None && crate::descriptor::stage::of_ended_set(table_word_slot(word)) {
            tablefill::add(N::CarrySetEnded, 1);
            return;
        }
        tablefill::add(N::CarryDifferent, 1);
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                handle = format_args!("{handle:#x}"),
                word = format_args!("{word:#x}"),
                found = ?found.map(|w| format!("{w:#x}")),
                was_bytes,
                own = Own::of(old) as u32,
                record = ?record.map(|r| format!("i {:#x} generation {:#x} carried {:x?}", r.i, r.generation, r.carried)),
                quick = ?record.as_ref().and_then(crate::descriptor::stage::quick).map(|q| format!("{:#x} carried {}", q.index, q.carried)),
                "table lists: a list carries for a record another word than a build finds (the first 8 are said)"
            );
        }
    }

    /// The memory of a list's entry made readable for a stage that reads
    /// it, at a bind after the one that took its slot: `word` is the list's
    /// word for the record at `handle`, an entry its layout names as `kind`,
    /// and stands ([`Built`]). Whether nothing is owed at its next read, and
    /// for how long: the list's bits say its staged slot is ready
    /// ([`Seen`]), or `readable` gave a steady answer. The view is the one
    /// the record names, found with nothing taken or made: a staged view at
    /// the slot the record gives with one load (`stage::quick`), else the
    /// record's own view. The descriptor input was checked against the heap's extent.
    fn read_entry(
        &mut self,
        list: &HostList,
        input: TableRecord,
        word: u32,
        kind: ResourceType,
        writes: Option<bool>,
    ) -> Option<Lasts> {
        use crate::descriptor::stage;
        if matches!(input, TableRecord::Missing) {
            return Some(Lasts::List);
        }
        let word_slot = (word & larp_shader::emit::BYTES_IN_HEAP == 0).then(|| table_word_slot(word));
        if let Some(word_slot) = word_slot
            && let Some(r) = input.staged()
            && let Some(q) = stage::quick(&r)
            && q.index == word_slot
            && let Some(n) = stage::numbered(word_slot)
        {
            if self.seen.named.test(n)
                && let Some(lasts) = self.seen.ready(list, n, kind, q.texture)
            {
                #[cfg(feature = "diagnostics")]
                self.repeat_checked(list, &r, !q.texture);
                count_view(Sight::Repeat);
                return Some(lasts);
            }
            if let Some(taken) = stage::find(&r, &self.live)
                && taken.index() == word_slot
            {
                return match readable(list, kind, taken.view(), Some(&taken), writes, None) {
                    Some(steady) if self.seen.named.test(n) => {
                        self.seen.made_ready(list, n, steady);
                        Some(steady.lasts())
                    }
                    _ => None,
                };
            }
        }
        match input.view() {
            Some(View::Constant(..)) | None => Some(Lasts::List),
            Some(view) => readable(list, kind, &view, None, writes, None).map(Steady::lasts),
        }
    }

    /// The list at `at` (a root slot's of graphics or of compute, or a
    /// persistent table's), made empty where there is none yet.
    fn built_mut(&mut self, compute: bool, at: At) -> &mut Box<Built> {
        match at {
            At::Slot(slot) => {
                let at = &mut self.table_slots[usize::from(compute)][usize::from(slot)];
                at.used = true;
                &mut at.built
            }
            At::Persistent(i) => {
                let pool = &mut self.built_pool;
                self.persistent.get_or_insert_with(i, || pool.pop().unwrap_or_default())
            }
        }
    }

    /// The list at `at`, which [`State::built_mut`] has made.
    fn built_ref(&self, compute: bool, at: At) -> &Built {
        match at {
            At::Slot(slot) => &self.table_slots[usize::from(compute)][usize::from(slot)].built,
            At::Persistent(i) => self
                .persistent
                .get(i)
                .expect("persistent table built_mut preceded built_ref"),
        }
    }

    /// Room for `n` words of lists in `list`'s scratch memory: the chunk
    /// they lie in (its buffer, as a number), their byte offset there and
    /// their CPU address. The chunk's raw view, what a stage reads its
    /// lists through (`t<SLOT_TABLES>`), is made at a single slot of the
    /// list's own when a list first lies in the chunk. None without scratch
    /// memory or a free slot.
    fn place_tail(
        &mut self,
        list: &HostList,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        n: usize,
        tail: u64,
        need_view: bool,
    ) -> Option<(usize, u64, u64, u64, *mut u32)> {
        let raw_bytes = n as u64 * 4;
        let list_id = list.id();
        if let Some((chunk, offset, gpu, room, to, prev_cursor)) =
            self.scratch_lease.try_alloc(list_id, raw_bytes, tail)
        {
            let view_key = (heap_key, host.paging_id(), chunk);
            if need_view && !self.list_views.contains_key(&view_key) {
                let Some((buffer, width)) = list.scratch_chunk_resource(chunk) else {
                    self.scratch_lease.rollback(prev_cursor);
                    return None;
                };
                let Some(view) = self.single(heap_key, host) else {
                    self.scratch_lease.rollback(prev_cursor);
                    return None;
                };
                host.raw_at(view, &buffer, 0, width);
                self.list_views.insert(view_key, view);
            }
            return Some((chunk, offset, gpu, room, to));
        }
        let aligned_len = raw_bytes.max(1).next_multiple_of(256);
        let Some((buffer, chunk_size, at, lease_end, gpu_base, cpu_base)) =
            list.scratch_lease_tail(SCRATCH_LEASE_BYTES, raw_bytes, tail)
        else {
            once!("draw: dropped, no scratch memory for a stage's table lists");
            return None;
        };
        let chunk = buffer.as_raw() as usize;
        self.scratch_lease = ScratchLease {
            list_id,
            chunk_raw: chunk,
            chunk_size,
            cursor: at + aligned_len,
            lease_end,
            gpu_base,
            cpu_base,
        };
        let view_key = (heap_key, host.paging_id(), chunk);
        if need_view && !self.list_views.contains_key(&view_key) {
            let view = self.single(heap_key, host)?;
            // SAFETY: a live buffer.
            let width = unsafe { buffer.GetDesc() }.Width;
            host.raw_at(view, &buffer, 0, width);
            self.list_views.insert(view_key, view);
        }
        Some((
            chunk,
            at,
            gpu_base + at,
            chunk_size - at,
            (cpu_base + at as usize) as *mut u32,
        ))
    }

    fn put_tail(
        &mut self,
        list: &HostList,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        words: &[u32],
        tail: u64,
        need_view: bool,
    ) -> Option<(usize, u64, u64, u64)> {
        let rows = held_rows(words.len(), tail);
        let (chunk, offset, gpu, room, to) = self.place_tail(list, heap_key, host, rows, tail, need_view)?;
        // SAFETY: room for `rows` words of the list's scratch memory.
        unsafe {
            std::ptr::copy_nonoverlapping(words.as_ptr(), to, words.len());
            for k in words.len()..rows {
                *to.add(k) = host.title_null();
            }
        }
        Some((chunk, offset, gpu, room))
    }

    fn hold_flat_rows(
        &mut self,
        list: &HostList,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        tail: u64,
        need_view: bool,
        built: &mut Built,
    ) -> Option<()> {
        if tail == 0 || !flat_rows_short(built, tail) {
            return Some(());
        }
        let Some((chunk, offset, gpu, room)) = self.put_tail(list, heap_key, host, &built.words, tail, need_view) else {
            built.made = false;
            return None;
        };
        (built.chunk, built.offset, built.gpu, built.room) = (chunk, offset, gpu, room);
        built.rows = held_rows(built.words.len(), tail);
        crate::host::FLAT_TABLE_STATS[0].fetch_add(1, Ordering::Relaxed);
        Some(())
    }

    /// The word a table's list holds for the record at `handle`, an entry
    /// its layout names as `kind`: the host view slot of its staged view; a
    /// single slot of the list's own for a view not staged here; the null
    /// slot for no view. For a constant view, where its constants lie: their
    /// offset in the heap view, or a single slot of the list's own made a
    /// raw view of them ([`table_constants`]). `read`: the binding stage
    /// reads the entry, and the view's memory is made readable for `kind`.
    /// The entry says whether that work is owed at its next read by a
    /// stage: unless the list's bits say its staged slot is ready
    /// ([`Seen`]), or `readable` gave a steady answer for a view at a slot
    /// of the list's own; and how long the work done stands ([`Lasts`]). A
    /// constant view's place owes nothing while the list stands: its bytes
    /// were asked for when it was made. None if a single slot is needed and
    /// none is free. The input is missing past the heap's end.
    ///
    /// `kept`: at a walk again of a list, the entry's word as built when it
    /// is the list's own ([`Own`]): taken again where the record still asks
    /// for that kind of word, with its view's memory made readable again and
    /// nothing made.
    ///
    /// A staged slot the list named already whose view the list made
    /// readable with nothing left to do ([`Seen`]) is named with no more
    /// work: its record's slot is found with one load
    /// (`crate::descriptor::stage::quick`). Otherwise the view is taken
    /// (found, or made now; nothing is held for it, [`State::live`]) and
    /// made readable.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn list_entry(
        &mut self,
        list: &HostList,
        input: TableRecord,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        staged_here: bool,
        kind: ResourceType,
        read: bool,
        kept: Option<(Own, u32)>,
        min_reach: u64,
        memo_scratch_cbv: ScratchCbvMemo,
        writes: Option<bool>,
    ) -> Option<(Entry, PromoUpdate)> {
        use crate::descriptor::stage;
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let count = |_what: usize| {
            #[cfg(feature = "diagnostics")]
            drawstat::add(_what, 1);
        };
        #[cfg(feature = "diagnostics")]
        let (staged_kind, null_kind) = (drawstat::LIST_STAGED, drawstat::LIST_NULL);
        #[cfg(not(feature = "diagnostics"))]
        let (staged_kind, null_kind) = (0, 0);
        // Diagnostics: an entry the layout names as constants whose record
        // is another view's (the stage reads that view's slot as a raw view
        // of constants).
        let as_constants = || {
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::CONSTANTS_OTHER_RECORD, u64::from(kind == ResourceType::Cbv));
        };
        if matches!(input, TableRecord::Missing) {
            count(null_kind);
            return Some((Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None }, PromoUpdate::Clear));
        }
        let record = input.staged();
        if let Some(r) = &record
            && let Some(word) = plain_word(staged_here, kind, r)
        {
            debug_assert!(self.live.serial() != 0);
            count(staged_kind);
            return Some((Entry { word, owed: false, lasts: Lasts::List, own: Own::None }, PromoUpdate::Clear));
        }
        // Named by the list already, with nothing left to make readable (or
        // nothing to make readable now: the stage does not read it).
        if staged_here
            && let Some(r) = &record
            && let Some(q) = stage::quick(r)
            && let Some(n) = stage::numbered(q.index)
            && self.seen.named.test(n)
        {
            let ready = self.seen.ready(list, n, kind, q.texture);
            if ready.is_some() || !read {
                #[cfg(feature = "diagnostics")]
                self.repeat_checked(list, r, read && !q.texture);
                count_view(if q.carried { Sight::Carried } else { Sight::Table });
                count_view(Sight::Repeat);
                count(staged_kind);
                as_constants();
                let lasts = ready.unwrap_or(Lasts::Counts);
                return Some((Entry { word: if q.texture { q.index } else { pack_table_word(q.index, host) }, owed: ready.is_none(), lasts, own: Own::None }, PromoUpdate::Clear));
            }
        }
        self.list_entry_slow(list, input, record, host, heap_key, staged_here, kind, read, kept, min_reach, memo_scratch_cbv, writes)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn list_entry_slow(
        &mut self,
        list: &HostList,
        input: TableRecord,
        record: Option<crate::descriptor::Record>,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        staged_here: bool,
        kind: ResourceType,
        read: bool,
        kept: Option<(Own, u32)>,
        min_reach: u64,
        memo_scratch_cbv: ScratchCbvMemo,
        writes: Option<bool>,
    ) -> Option<(Entry, PromoUpdate)> {
        use crate::descriptor::stage::{self, Found, Got};
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let count = |_what: usize| {
            #[cfg(feature = "diagnostics")]
            drawstat::add(_what, 1);
        };
        #[cfg(feature = "diagnostics")]
        let (staged_kind, constant_kind, single_kind, null_kind, elsewhere_kind) =
            (drawstat::LIST_STAGED, drawstat::LIST_CONSTANT, drawstat::LIST_SINGLE, drawstat::LIST_NULL, drawstat::LIST_ELSEWHERE);
        #[cfg(feature = "diagnostics")]
        let constant_made_kind = drawstat::CONSTANTS_MADE;
        #[cfg(not(feature = "diagnostics"))]
        let (staged_kind, constant_kind, single_kind, null_kind, elsewhere_kind, constant_made_kind) = (0, 0, 0, 0, 0, 0);
        // The word kept for the entry, if it was of this kind.
        let kept_as = |own: Own| kept.and_then(|(was, word)| (was == own).then_some(word));
        // Diagnostics: an entry the layout names as constants whose record
        // is another view's (the stage reads that view's slot as a raw view
        // of constants).
        let as_constants = || {
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::CONSTANTS_OTHER_RECORD, u64::from(kind == ResourceType::Cbv));
        };
        // What follows a view's slot: its memory made readable if the stage
        // reads the entry.
        let after = |view: &View, staged: Option<&stage::Taken>| {
            if read { readable(list, kind, view, staged, writes, None) } else { None }
        };
        // A buffer view the stage reads left null: counted by why for the
        // stage's program (`crate::nullviews`).
        #[cfg(feature = "diagnostics")]
        crate::nullviews::clear();
        let null_read = |_view: &View| {
            #[cfg(feature = "diagnostics")]
            if read {
                crate::nullviews::note(crate::nullviews::buffer_why(crate::nullviews::last()), 0, 0, _view);
            }
        };
        let view = match record {
            Some(r) if staged_here => match stage::take(&r, &self.live) {
                Got::Staged(taken) => {
                    // What its making noted (a structured view read raw).
                    #[cfg(feature = "diagnostics")]
                    let why = taken.why();
                    #[cfg(not(feature = "diagnostics"))]
                    let why = 0;
                    #[cfg(feature = "diagnostics")]
                    if read {
                        crate::nullviews::note(crate::nullviews::buffer_why(why), 0, 0, taken.view());
                    }
                    let index = taken.index();
                    let n = stage::numbered(index);
                    count_view(match (taken.made, taken.found) {
                        (true, _) => Sight::Made,
                        (false, Found::Table) => Sight::Table,
                        (false, Found::Carried) => Sight::Carried,
                        (false, Found::Fallback) => Sight::Fallback,
                    });
                    match n {
                        Some(n) if self.seen.named.test(n) => count_view(Sight::Repeat),
                        _ => {
                            count_view(Sight::First);
                            if let Some(n) = n {
                                self.seen.named.set(n);
                            }
                        }
                    }
                    let texture = crate::descriptor::host::is_texture_view(taken.view());
                    // (A view whose making noted something is made
                    // readable at every use: the note is counted so.)
                    if !n.is_some_and(|n| self.seen.ready(list, n, kind, texture).is_some())
                        && let Some(steady) = after(taken.view(), Some(&taken))
                        && let Some(n) = n
                        && why == 0
                    {
                        self.seen.made_ready(list, n, steady);
                    }
                    // Owed at its next read unless the list's bits say the
                    // slot is ready for the kind.
                    let ready = n.and_then(|n| self.seen.ready(list, n, kind, texture));
                    if read && ready.is_none() && texture {
                        crate::flicker::binding_event("staged_texture_unready", u64::from(index));
                    }
                    count(staged_kind);
                    as_constants();
                    let lasts = ready.unwrap_or(Lasts::Counts);
                    return Some((Entry { word: if texture { index } else { pack_table_word(index, host) }, owed: ready.is_none(), lasts, own: Own::None }, PromoUpdate::Clear));
                }
                Got::Direct(view) | Got::Other(view) => Some(view),
                Got::Refused(view) => {
                    if read {
                        crate::flicker::binding_event("staged_view_refused", 0);
                    }
                    null_read(&view);
                    let index = match kept_as(Own::Refused) {
                        Some(index) => index,
                        None => {
                            let index = self.single(heap_key, host)?;
                            host.make_null_for(index, &view);
                            index
                        }
                    };
                    let steady = after(&view, None);
                    count(single_kind);
                    as_constants();
                    return Some((Entry { word: index, owed: steady.is_none(), lasts: lasts_of(steady), own: Own::Refused }, PromoUpdate::Clear));
                }
                Got::Gone => None,
            },
            _ => {
                let view = input.view();
                if record.is_some() && view.as_ref().is_some_and(|v| !matches!(v, View::Constant(..))) {
                    count(elsewhere_kind);
                }
                view
            }
        };
        let constants = |word: u32, upd: PromoUpdate| {
            Some((Entry { word, owed: false, lasts: Lasts::List, own: Own::Place }, upd))
        };
        if let Some(View::Constant(address, size)) = view
            && let Some(word) = kept_as(Own::Place)
            && (address == 0 || size == 0) == (self.list_views.get(&(heap_key, host.paging_id(), 0)) == Some(&word))
        {
            count(constant_kind);
            return constants(word, PromoUpdate::Keep);
        }
        match view {
            Some(View::Constant(address, size)) if address == 0 || size == 0 => {
                let index = self.null_constants(heap_key, host)?;
                count(constant_kind);
                #[cfg(feature = "diagnostics")]
                drawstat::add(drawstat::CONSTANTS_NULL, 1);
                constants(index, PromoUpdate::Set(BuiltPromo::Zero))
            }
            Some(View::Constant(address, size)) => match table_constants(list, host, &mut self.memo, address, size, min_reach) {
                Some(Constants::InHeap(units)) => {
                    count(constant_kind);
                    #[cfg(feature = "diagnostics")]
                    {
                        list.heap_constants(address, size, self.pipeline);
                        drawstat::add(drawstat::CONSTANTS_OTHER_KIND, u64::from(kind != ResourceType::Cbv));
                    }
                    constants(larp_shader::emit::CONSTANTS_IN_HEAP | units, PromoUpdate::Clear)
                }
                Some(Constants::At((buffer, width), offset, avail_bytes, source)) => {
                    let bytes = u64::from(size).next_multiple_of(256);
                    let in_scratch = matches!(&source, ConstantSource::Scratch | ConstantSource::CardScratch);
                    let (index, made) = if memo_scratch_cbv != ScratchCbvMemo::None && in_scratch {
                        (self.memo_scratch_cbv(host, heap_key, &buffer, offset, bytes, memo_scratch_cbv)?, true)
                    } else if crate::perf_flags::const_raw_srv_cache() {
                        self.table_raw_at(heap_key, host, &buffer, offset, bytes)?
                    } else {
                        let index = self.single(heap_key, host)?;
                        host.raw_at(index, &buffer, offset, bytes);
                        (index, true)
                    };
                    count(constant_kind);
                    if made {
                        count(constant_made_kind);
                    }
                    let shadow = match source {
                        ConstantSource::Shadow(sh) => sh,
                        ConstantSource::Scratch | ConstantSource::CardScratch => None,
                    };
                    constants(
                        index,
                        PromoUpdate::Set(BuiltPromo::At(Box::new(BuiltPromoAt {
                            buffer,
                            offset,
                            raw_bytes: avail_bytes,
                            width,
                            in_scratch,
                            shadow,
                            staged: None,
                            direct_va: 0,
                            kept_list_id: 0,
                        }))),
                    )
                }
                None => {
                    count(null_kind);
                    Some((Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None }, PromoUpdate::Clear))
                }
            },
            Some(view) => {
                let index = match kept_as(Own::View) {
                    Some(index) => index,
                    None => {
                        let index = self.single(heap_key, host)?;
                        if let Some((resource, lease)) = host.make_held(index, &view) {
                            self.held.push(HeldResource(resource, lease));
                        }
                        index
                    }
                };
                null_read(&view);
                let steady = after(&view, None);
                count(single_kind);
                as_constants();
                Some((Entry { word: if crate::descriptor::host::is_texture_view(&view) { index } else { pack_table_word(index, host) }, owed: steady.is_none(), lasts: lasts_of(steady), own: Own::View }, PromoUpdate::Clear))
            }
            None => {
                once!("table entry: one its layout names holds no view, it is given the null slot");
                count(null_kind);
                Some((Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None }, PromoUpdate::Clear))
            }
        }
    }

    /// A list's entry for the view whose record is at `handle`, made in a
    /// single slot of the stage's own list, for a stage whose program takes
    /// as a slot alone an entry named by its bytes' place ([`bytes_word`],
    /// `slot_views`); the view's
    /// memory made readable as `kind`, the layout's class of the entry. The
    /// null slot where the record names no view; None if no single slot is
    /// free.
    #[allow(clippy::too_many_arguments)]
    fn view_entry(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        handle: u64,
        kind: ResourceType,
        writes: Option<bool>,
    ) -> Option<u32> {
        let cache_on = draw_byte_views_cache_on();
        let (view, cache_key) = if cache_on {
            let Some((i, generation)) = crate::descriptor::read_view_record_key(handle) else {
                return Some(host.title_null());
            };
            let kind_tag = match kind {
                ResourceType::Srv => 0u8,
                ResourceType::Uav => 1,
                ResourceType::Cbv => 2,
                _ => 3,
            };
            let key = ByteViewKey::new(heap_key, i, generation, kind_tag);
            if let Some(cached) = self.byte_views.get(key) {
                if writes == Some(true) && let Some(view) = crate::descriptor::view_at_record(i, generation) {
                    readable(list, kind, &view, None, writes, None);
                }
                return Some(pack_table_word(cached, host));
            }
            let Some(view) = crate::descriptor::view_at_record(i, generation) else {
                return Some(host.title_null());
            };
            (view, Some(key))
        } else {
            let Some(view) = crate::descriptor::view(handle) else {
                return Some(host.title_null());
            };
            (view, None)
        };
        let index = self.single(heap_key, host)?;
        if let Some((resource, lease)) = host.make_held(index, &view) {
            self.held.push(HeldResource(resource, lease));
        }
        readable(list, kind, &view, None, writes, None);
        crate::tablefill::add(crate::tablefill::N::ByteViews, 1);
        if let Some(key) = cache_key {
            self.byte_views.insert(key, index);
        }
        Some(pack_table_word(index, host))
    }

    /// A list's entry for `view`, at a place the shader moves halves
    /// through, shown as `twin`, its unsigned twin (`crate::halves`): a
    /// single slot of the stage's own list; the view's memory made readable
    /// as `kind`, the layout's class of the entry. None if no single slot is
    /// free.
    #[allow(clippy::too_many_arguments)]
    fn twin_entry(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        view: &View,
        twin: &View,
        kind: ResourceType,
        writes: Option<bool>,
    ) -> Option<u32> {
        let index = self.single(heap_key, host)?;
        if let Some((resource, lease)) = host.make_held(index, twin) {
            self.held.push(HeldResource(resource, lease));
        }
        readable(list, kind, view, None, writes, None);
        crate::halves::add(crate::halves::N::Twins, 1);
        Some(pack_table_word(index, host))
    }

    /// Diagnostics builds, at an entry of
    /// record `r` named with no more work as a staged slot: (`refreshed`: a
    /// buffer view made readable) the list has its refresh, or holds its
    /// copy whose card buffer is the layer's; of a buffer object's copy, if
    /// no write lock on an object opened since the bind's count ([`Seen`])
    /// and one on this object is open, the list noted its use under the open
    /// lock (the lock was open at the ask the slot's bit stands on).
    #[cfg(feature = "diagnostics")]
    fn repeat_checked(&self, list: &HostList, r: &crate::descriptor::Record, refreshed: bool) {
        use crate::descriptor::host::drawstat;
        drawstat::add(drawstat::REPEAT_COMPARED, 1);
        let Some(taken) = crate::descriptor::stage::find(r, &self.live) else {
            return;
        };
        let Some(((shadow, address, len), _, _)) = taken.answer().filter(|_| refreshed) else {
            return;
        };
        if !shadow.refresh_asked(list, address, len) {
            repeat_differs("a staged buffer view's refresh or its copy's hold", address, list.refresh_key().1);
        }
        if let Some(object) = shadow.object()
            && object.in_class()
            && self.seen.opened == crate::bufobj::opened()
            && object.lock_open()
            && !list.noted_open_use(object)
        {
            repeat_differs("a buffer object's use under an open write lock", address, self.seen.opened);
        }
    }

    /// These buffers and slots belong to the active list. Reuse the raw
    /// descriptor only after the current CBV has resolved to the same range.
    fn memo_scratch_cbv(
        &mut self,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        buffer: &ID3D12Resource,
        offset: u64,
        bytes: u64,
        arm: ScratchCbvMemo,
    ) -> Option<u32> {
        if arm == ScratchCbvMemo::V2 {
            return self.memo_scratch_cbv_v2(host, heap_key, buffer, offset, bytes);
        }
        use std::hash::Hasher;
        let key = (buffer.as_raw() as usize, offset, bytes);
        let mut hash = crate::descriptor::stage::KeyHasher::default();
        hash.write_usize(key.0);
        hash.write_u64(offset);
        hash.write_u64(bytes);
        let memo = self.transient_tables.get_or_insert_with(Default::default);
        let bucket = hash.finish() as usize % memo.scratch_cbvs.len();
        if let Some((cached, index)) = memo.scratch_cbvs[bucket]
            && cached == key
        {
            return Some(index);
        }
        let index = self.single(heap_key, host)?;
        host.raw_at(index, buffer, offset, bytes);
        self.transient_tables.get_or_insert_with(Default::default).scratch_cbvs[bucket] = Some((key, index));
        Some(index)
    }

    #[inline(never)]
    fn memo_scratch_cbv_v2(
        &mut self,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        buffer: &ID3D12Resource,
        offset: u64,
        bytes: u64,
    ) -> Option<u32> {
        use std::hash::Hasher;
        let key = (buffer.as_raw() as usize, offset, bytes);
        let mut hash = crate::descriptor::stage::KeyHasher::default();
        hash.write_usize(key.0);
        hash.write_u64(offset);
        hash.write_u64(bytes);
        let memo = self.transient_tables_v2.as_deref()?;
        let bucket = hash.finish() as usize % memo.scratch_cbvs.len();
        let generation = memo.generation;
        let (made_in, cached, index) = memo.scratch_cbvs[bucket];
        if made_in == generation && cached == key {
            return Some(index);
        }
        let index = self.single(heap_key, host)?;
        host.raw_at(index, buffer, offset, bytes);
        self.transient_tables_v2.as_deref_mut()?.scratch_cbvs[bucket] = (generation, key, index);
        Some(index)
    }

    #[inline(never)]
    fn table_raw_at(
        &mut self,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        buffer: &ID3D12Resource,
        offset: u64,
        len: u64,
    ) -> Option<(u32, bool)> {
        let key = (heap_key, host.paging_id(), buffer.as_raw() as usize, offset, len);
        self.table_raw_slot(key, |state| {
            let slot = state.single(heap_key, host)?;
            let State { const_raw_srv, held, .. } = state;
            let cache = const_raw_srv.get_or_insert_with(Box::default);
            cache.held.hold(key.2, || held.push(HeldResource(buffer.clone(), None)));
            host.raw_at_fast(slot, buffer, offset, len, false);
            Some(slot)
        })
    }

    fn nvapi_extn_slot(
        &mut self,
        key: (usize, u64),
        make: impl FnOnce(&mut Self) -> Option<u32>,
    ) -> Option<u32> {
        if let Some(&index) = self.nvapi_views.as_deref().and_then(|views| views.get(&key)) {
            return Some(index);
        }
        let index = make(self)?;
        let views = self.nvapi_views.get_or_insert_with(Box::default);
        views.retain(|&(addr, _), _| addr != key.0);
        views.insert(key, index);
        Some(index)
    }

    fn table_raw_slot(&mut self, key: ConstRawSrvKey, make: impl FnOnce(&mut Self) -> Option<u32>) -> Option<(u32, bool)> {
        if let Some(&slot) = self.const_raw_srv.as_deref().and_then(|cache| cache.slots.get(&key)) {
            return Some((slot, false));
        }
        let slot = make(self)?;
        self.const_raw_srv.get_or_insert_with(Box::default).slots.insert(key, slot);
        Some((slot, true))
    }

    /// The slot of the list's own, in the view heap `heap_key`, that reads
    /// zeros as a raw view: what a table's null constant view is read
    /// through. Made at the list's first such entry, held with its other
    /// dynamic slots; kept in `list_views` under no chunk.
    #[cfg(test)]
    fn list_view_get(&self, heap_key: usize, chunk: usize) -> Option<u32> {
        self.list_views.get(&(heap_key, 0, chunk)).copied()
    }

    #[cfg(test)]
    fn list_view_insert(&mut self, heap_key: usize, chunk: usize, view: u32) {
        self.list_views.insert((heap_key, 0, chunk), view);
    }

    #[cfg(test)]
    fn list_views_clear(&mut self) {
        self.list_views.clear();
    }

    fn null_constants(&mut self, heap_key: usize, host: &crate::descriptor::host::HostHeap) -> Option<u32> {
        let key = (heap_key, host.paging_id(), 0);
        if let Some(&index) = self.list_views.get(&key) {
            return Some(index);
        }
        let index = self.single(heap_key, host)?;
        host.null_raw_at(index);
        self.list_views.insert(key, index);
        Some(index)
    }

    /// A single dynamic slot of the view heap `heap_key`
    /// for this list, taken [`SINGLES_AT_ONCE`] at a time and held with the
    /// list's other dynamic slots until its submission has run.
    fn single(&mut self, heap_key: usize, host: &crate::descriptor::host::HostHeap) -> Option<u32> {
        take_single(&mut self.singles, &mut self.dynamic, heap_key, host)
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    /// With frame generation (`crate::hudless`), before a draw into one
    /// colour target without depth: if the target is one the title
    /// presents, the draw is told there, where the colour without the
    /// interface is copied in front of the title's interface composite.
    /// `triangle`: one triangle, one instance (the composite's shape).
    /// Only copies and barriers are recorded; the target is moved back to
    /// a render target by the draw's own preparation.
    fn before_shown_target(&self, list: &HostList, triangle: bool) -> Option<crate::hudless::Replay> {
        if self.depth != 0 {
            return None;
        }
        let &[target] = self.targets.as_slice() else {
            return None;
        };
        let p = crate::pipeline::host_pipeline(self.pipeline as This)?;
        if p.compute || p.mesh {
            return None;
        }
        crate::hudless::before_target_draw(list, target as This, p, triangle)
    }

    fn drawn_over_interface(&self, list: &HostList) {
        let captured = list.hudless().captured();
        if captured != 0 && self.targets.contains(&captured) {
            list.hudless().spoil();
        }
    }

    fn targets_moved(&mut self) {
        if let Some(fast) = self.sent.fast_mut() {
            fast.clear_om();
        }
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        if vertices == 0 || instances == 0 {
            return;
        }
        if self.masked_out() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        self.drawn_over_interface(list);
        let mut replay =
            if crate::hudless::wanted() { self.before_shown_target(list, vertices == 3 && instances == 1) } else { None };
        let flicker = crate::flicker::Draw::begin();
        let bound_pipeline = if crate::pipeline::is_skipped(self.pipeline as This) {
            None
        } else if let Some(base_p) = crate::pipeline::host_pipeline(self.pipeline as This) {
            if base_p.compute || base_p.mesh {
                once!(false, "draw: a draw or mesh dispatch with another kind of pipeline is dropped");
                None
            } else {
                self.prepare_bound_pipeline(list, base_p, false)
            }
        } else {
            crate::flicker::missing(|| crate::pipeline::indirect_missing(self.pipeline as This));
            None
        };
        let ready = bound_pipeline.is_some();
        let rect_mode = bound_pipeline.map_or(RectMode::None, |p| p.rects);
        let rects = self.topology == RECTANGLES && matches!(rect_mode, RectMode::None | RectMode::ExpandVertexBuffer);
        let rect_mesh = self.topology == RECTANGLES && rect_mode == RectMode::MeshShader;
        let rect_expand = self.topology == RECTANGLES && rect_mode == RectMode::ExpandTriangles;
        let ran = ready && (!rects || self.rectangles(list, vertices, first));
        if rects {
            // (the expansion set vertex buffers of its own on the host list)
            self.input_vertex = None;
        }
        if ran {
            let (count, from) = if rects {
                (crate::indirect::expand_rect_vertices(vertices), 0)
            } else if rect_expand {
                // Zero-IA VS ignores StartVertexLocation in D3D12 (SV_VertexID is always 0-based).
                (crate::indirect::expand_rect_vertices(vertices), 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| self.program_text("draw"));
            #[cfg(feature = "diagnostics")]
            self.draw_bytes(list, None);
            #[cfg(feature = "diagnostics")]
            let cells = self.cells_before(list);
            #[cfg(feature = "diagnostics")]
            let recorded =
                self.record_before(list, false, || format!("draw {count}x{instances} from {from} instance {first_instance}"));
            let hud = self.hud_viewport();
            let frontend = hud.or_else(|| if vertices == 3 && instances == 1 { self.native_frontend_viewport() } else { None });
            if let Some(viewport) = hud { self.set_hud_scissors(list, viewport); }
            if let Some(viewport) = frontend {
                viewports(list, &[viewport]);
            }
            let half = hud.is_none() && frontend.is_none() && self.half_ui(list);
            list.mark_work();
            if rect_mesh {
                if let Some(param) = bound_pipeline.and_then(|p| p.rect_draw_param) {
                    let total_rects = vertices / 3;
                    self.dispatch_rect_mesh_direct(list, param, total_rects, instances);
                    if let Some(replay) = replay.take() {
                        let moved = replay.finish(list, true, || {
                            self.dispatch_rect_mesh_direct(list, param, total_rects, instances);
                        });
                        if moved {
                            self.targets_moved();
                        }
                    }
                }
            } else {
                let pipeline = if crate::uber_guard::enabled() {
                    bound_pipeline
                } else {
                    None
                };
                // SAFETY: an open list with everything set.
                let draw = || unsafe { list.list().DrawInstanced(count, instances, from, first_instance) };
                self.run_uber(list, pipeline, false, draw);
                if let Some(replay) = replay.take() {
                    let moved = replay.finish(list, true, || self.run_uber(list, pipeline, false, draw));
                    if moved {
                        self.targets_moved();
                    }
                }
            }
            if hud.is_some() { scissors(list, &self.scissors); }
            if frontend.is_some() {
                viewports(list, &self.viewports);
            }
            if half {
                scissors(list, &self.scissors);
                viewports(list, &self.viewports);
            }
            #[cfg(feature = "diagnostics")]
            crate::passrec::after(list, recorded);
            #[cfg(feature = "diagnostics")]
            self.cells_after(list, cells);
            #[cfg(feature = "diagnostics")]
            self.note_views(list, false, None);
            if crate::mini_pix::active() {
                let hp = bound_pipeline.or_else(|| crate::pipeline::host_pipeline(self.pipeline as This));
                self.mini_pix_record_draw(list, "di", hp, "ready", [count, instances, 1], false, None);
            }
            self.local_drawn += 1;
        }
        if let Some(replay) = replay {
            replay.finish(list, false, || {});
        }
        if let Some(flicker) = flicker {
            flicker.finish(self.pipeline as This, false,
                ran.then_some(()).ok_or(crate::list::indirect_drops::Reason::BindFailed));
        }
        self.queried(list, ran);
        if !ran {
            if crate::mini_pix::active() {
                let st = if matches!(crate::pipeline::indirect_missing(self.pipeline as This), crate::list::indirect_drops::Reason::BeingMade) {
                    "compiling"
                } else {
                    "failed"
                };
                self.mini_pix_record_draw(list, "di", None, st, [vertices, instances, 1], false, None);
            }
            note_dropped();
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// A title draw on `list`, recorded on the host if `ran`: the title's
    /// occlusion queries open there note it (`crate::query::drawn`), with
    /// the host pipeline's depth, stencil and blend state and the targets
    /// it drew into (diagnostics).
    pub(crate) fn queried(&self, list: &HostList, ran: bool) {
        if !list.queries().open() {
            return;
        }
        crate::query::drawn(list, ran, || match crate::pipeline::host_pipeline(self.pipeline as This) {
            Some(p) if ran => format!(
                "{}; {} colour targets, depth target {}",
                if p.state.is_empty() { "no state" } else { &p.state },
                self.targets.len(),
                self.depth != 0
            ),
            _ => "not drawn".to_owned(),
        });
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn rect_mode(&self) -> RectMode {
        crate::pipeline::host_pipeline(self.pipeline as This)
            .map_or(RectMode::None, |p| p.rects)
    }

    /// Dispatches a direct `TOPO(19)` draw through a `RectMode::MeshShader`
    /// pipeline, chunking over D3D12's 65,535-group X and Y limits if needed.
    fn dispatch_rect_mesh_direct(
        &mut self,
        list: &HostList,
        rect_draw_param: u32,
        total_rects: u32,
        instances: u32,
    ) {
        if total_rects == 0 || instances == 0 {
            return;
        }
        const MAX_INST_CHUNK: u32 = 65_535;
        const TIER1_MAX_GROUPS: u32 = 1u32 << 22;
        let mut inst_off = 0u32;
        while inst_off < instances {
            let inst_n = (instances - inst_off).min(MAX_INST_CHUNK);
            let max_gx = (TIER1_MAX_GROUPS / inst_n.max(1))
                .clamp(1, larp_shader::emit::RECT_MS_MAX_GROUPS_X);
            let max_rects_chunk = max_gx * larp_shader::emit::RECT_MS_GROUP_RECTS;
            let mut rect_off = 0u32;
            while rect_off < total_rects {
                let rect_n = (total_rects - rect_off).min(max_rects_chunk);
                let gx = rect_n.div_ceil(larp_shader::emit::RECT_MS_GROUP_RECTS);
                // D3D12 DrawInstanced SV_VertexID and SV_InstanceID are 0-based;
                // b0[1..2] carry chunk offsets (rect_off, inst_off), b0[3] = chunk instance end.
                let consts = [rect_n, rect_off, inst_off, inst_off.wrapping_add(inst_n)];
                // SAFETY: an open list with `rect_draw_param` bound in the graphics root.
                unsafe {
                    self.sent.constants(list, false, rect_draw_param, &consts);
                    list.list7().DispatchMesh(gx, inst_n, 1);
                }
                rect_off += rect_n;
            }
            inst_off += inst_n;
        }
    }

    /// Draw the legacy frontend projection on its authored canvas.
    fn set_hud_scissors(&self, list: &HostList, viewport: D3D12_VIEWPORT) {
        let rects: Vec<RECT> = self.scissors.iter().map(|r| RECT {
            left: (viewport.TopLeftX + r.left as f32 * viewport.Width / 3840.0).floor() as i32,
            right: (viewport.TopLeftX + r.right as f32 * viewport.Width / 3840.0).ceil() as i32,
            top: (viewport.TopLeftY + r.top as f32 * viewport.Height / 2160.0).floor() as i32,
            bottom: (viewport.TopLeftY + r.bottom as f32 * viewport.Height / 2160.0).ceil() as i32,
        }).collect();
        scissors(list, &rects);
    }

    fn half_ui(&self, list: &HostList) -> bool {
        self.set_half_ui(|rects, views| {
            scissors(list, rects);
            viewports(list, views);
        })
    }

    fn set_half_ui(&self, set: impl FnOnce(&[RECT], &[D3D12_VIEWPORT])) -> bool {
        if !self.half_target {
            return false;
        }
        let rects: Vec<RECT> = self.scissors.iter().map(crate::ui_half::scissor).collect();
        let halved: Vec<D3D12_VIEWPORT> = self.viewports.iter().map(crate::ui_half::viewport).collect();
        set(&rects, &halved);
        true
    }

    #[inline(never)]
    fn with_half_ui(
        &self,
        rasterizes: bool,
        mut set: impl FnMut(&[RECT], &[D3D12_VIEWPORT]),
        run: impl FnOnce(),
    ) {
        let restore = rasterizes && self.set_half_ui(&mut set);
        run();
        if restore {
            set(&self.scissors, &self.viewports);
        }
    }

    fn hud_viewport(&mut self) -> Option<D3D12_VIEWPORT> {
        if !crate::hud_layout::active() {
            return None;
        }
        let &[target] = self.targets.as_slice() else { return None };
        let resource = crate::resource::host_copy_made(target as This)?;
        // SAFETY: the shared host copy remains live for this query.
        let desc = unsafe { resource.texture.GetDesc() };
        let [viewport] = self.viewports.as_slice() else { return None };
        if (desc.Width, desc.Height, desc.Format.0) != (3840, 2160, 28)
            || (viewport.TopLeftX, viewport.TopLeftY, viewport.Width, viewport.Height) != (0.0, 0.0, 3840.0, 2160.0)
        {
            return None;
        }
        let pipeline = crate::pipeline::host_pipeline(self.pipeline as This)?;
        // A stencil quad begins the radar background group. Identify its
        // geometry as well as its shader, since menus use the same shader.
        let stencil_quad = pipeline.stages.iter().any(|s| s.shader.hash == "2372f66e8b65736f");
        let stencil_radar = if stencil_quad {
            (|| {
                let Root::Table(table) = self.roots_ref(false).first()? else { return None };
                let View::Constant(address, 768) = crate::descriptor::view(*table)? else { return None };
                let mut bytes = [0u8; 16];
                if !crate::host::read_into(address as *const u8, &mut bytes) { return None; }
                let x = f32::from_le_bytes(bytes[..4].try_into().ok()?);
                let translation = f32::from_le_bytes(bytes[12..].try_into().ok()?);
                Some((x - 0.3229167).abs() < 0.0001 && (translation + 0.97083336).abs() < 0.0001)
            })().unwrap_or(false)
        } else {
            false
        };
        let minimap = (|| {
            if !pipeline.stages.iter().any(|s| s.shader.hash == "67e814f3c3be6dac")
                || !pipeline.stages.iter().any(|s| s.shader.hash == "46447d58f4954cd1")
            {
                return None;
            }
            let Root::Table(table) = self.roots_ref(false).first()? else { return None };
            let View::Shader(source, _) = crate::descriptor::view(*table)? else { return None };
            let source = crate::resource::host_copy_made(source as This)?;
            // SAFETY: the shared host copy remains live for this query.
            let source = unsafe { source.texture.GetDesc() };
            // The isolated radar surface observed in the retail Series X capture.
            Some((source.Width, source.Height, source.Format.0) == (994, 624, 87))
        })().unwrap_or(false);
        let stat_badge = (|| {
            if !pipeline.stages.iter().any(|s| s.shader.hash == "d166c341988178de") {
                return None;
            }
            let Root::Table(table) = self.roots_ref(false).first()? else { return None };
            let View::Constant(address, 1536) = crate::descriptor::view(*table)? else { return None };
            let mut bytes = [0u8; 32];
            if !crate::host::read_into(address as *const u8, &mut bytes) { return None; }
            let f = |i: usize| -> Option<f32> {
                Some(f32::from_le_bytes(bytes[i * 4..(i + 1) * 4].try_into().ok()?))
            };
            let (r, g, b, mul_r, mul_g, mul_b) = (f(0)?, f(1)?, f(2)?, f(4)?, f(5)?, f(6)?);
            Some(
                r < -0.5
                    && g < -0.5
                    && b < -0.5
                    && (mul_r - 1.0).abs() < 0.01
                    && (mul_g - 1.0).abs() < 0.01
                    && (mul_b - 1.0).abs() < 0.01,
            )
        })().unwrap_or(false);
        let (next_group, in_radar) = advance_hud_radar_group(
            self.hud_radar_group,
            stencil_quad,
            stencil_radar,
            minimap,
            stat_badge,
        );
        self.hud_radar_group = next_group;
        crate::hud_layout::viewport(*viewport, in_radar)
    }

    fn native_frontend_viewport(&self) -> Option<D3D12_VIEWPORT> {
        let &(width, height) = larp_core::NATIVE_OUTPUT.get()?;
        if self.depth != 0 {
            return None;
        }
        let [viewport] = self.viewports.as_slice() else {
            return None;
        };
        if (viewport.TopLeftX, viewport.TopLeftY, viewport.Width, viewport.Height) != (0.0, 0.0, width as f32, height as f32) {
            return None;
        }
        let pipeline = crate::pipeline::host_pipeline(self.pipeline as This)?;
        if !pipeline.stages.iter().any(|stage| stage.shader.hash == "0602c2384acbb3b2")
            || !pipeline.stages.iter().any(|stage| stage.shader.hash == "a78d088fa55aa495")
        {
            return None;
        }
        let Root::Table(table) = self.roots_ref(false).first()? else {
            return None;
        };
        let View::Constant(address, 480) = crate::descriptor::view(table.checked_add(64)?)? else {
            return None;
        };
        let mut matrix = [0u8; 64];
        if !crate::host::read_into(address.checked_add(64)? as *const u8, &mut matrix) {
            return None;
        }
        #[rustfmt::skip]
        let legacy_projection: [f32; 16] = [
            2.0 / 3840.0, 0.0, 0.0, 0.0,
            0.0, -2.0 / 2160.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.0,
            -1.0, 1.0, 0.0, 1.0,
        ];
        if !matrix.as_chunks::<4>().0.iter().zip(legacy_projection).all(|(word, expected)| f32::from_le_bytes(*word) == expected)
        {
            return None;
        }
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| tracing::info!("the frontend's legacy 4K projection drawn on the 1440p target"));
        Some(D3D12_VIEWPORT { Width: 3840.0, Height: 2160.0, ..*viewport })
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&mut self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let corner_aware = p.rects == crate::pipeline::host::RectMode::ExpandVertexBuffer;
        let rects = u64::from(count / 3);
        struct SlotWork {
            slot: u32,
            elements: Vec<(u32, u32)>,
            from: usize,
            to: usize,
            stride: usize,
            system_copy: bool,
            view: D3D12_VERTEX_BUFFER_VIEW,
        }
        let mut work: Vec<SlotWork> = Vec::new();
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            // A product that overflows u64 is refused, not wrapped: a
            // wrapped size would hand the GPU a tiny buffer for a huge
            // draw.
            let (Some(vertex_len), Some(scratch_len)) = (
                rects_scratch_len(rects, 3, stride),
                rects_scratch_len(rects, 6, stride),
            ) else {
                once!(slot, "rectangles: scratch size overflows, not drawn");
                return false;
            };
            // The view's `SizeInBytes` is u32: a scratch that does not fit
            // in u32 would truncate there, so the view would not describe
            // the bytes the CPU filled. Refused before any allocation.
            if scratch_len > u64::from(u32::MAX) {
                once!(slot, "rectangles: scratch size exceeds u32, not drawn");
                return false;
            }
            let vertices_fit = (u64::from(first) + u64::from(count))
                .checked_mul(stride)
                .is_some_and(|end| end <= u64::from(v.size));
            if v.address == 0
                || stride == 0
                || !vertices_fit
                || crate::shadow::find(from, vertex_len).is_none()
            {
                once!(slot, "rectangles: vertices outside their buffer, not drawn");
                return false;
            }
            // Vertices in memory the GPU owns: title memory there holds
            // nothing (said once, counted).
            if crate::regions::touches_owned(from as usize, vertex_len as usize) {
                crate::regions::refused(crate::regions::Refused::Rects, from as usize, vertex_len as usize);
                return false;
            }
            let Some((gpu, to)) = list.scratch(scratch_len) else {
                return false;
            };
            // A piece's address is not memory: its system copy is read
            // (`crate::pieces`).
            let address = from;
            let from = crate::pieces::readable(from, vertex_len, crate::pieces::Reader::Rects);
            // No live piece behind a piece's address: nothing to read.
            if crate::pieces::holds(from, 1) {
                once!(slot, "rectangles: vertices at a piece's address with no piece, not drawn");
                return false;
            }
            // A piece's system copy lies in the streaming allocator's arena,
            // whose blocks' pages are decommitted at their release
            // (`crate::pager`), which nothing orders with the submission
            // that reads them.
            let system_copy = from != address;
            work.push(SlotWork {
                slot,
                elements,
                from: from as usize,
                to: to as usize,
                stride: stride as usize,
                system_copy,
                view: D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: gpu,
                    SizeInBytes: scratch_len as u32,
                    StrideInBytes: v.stride,
                },
            });
        }

        // For opt-in `RectMode::ExpandVertexBuffer`, detect right-angle corners
        // once from the position VB stream (scheduled first in FIFO deferred
        // order) and apply the exact same corner order to every VB slot.
        // For default-OFF (`RectMode::None`), run legacy `expand_rects` with
        // zero behavior change.
        let shared_corners = if corner_aware {
            if let Some(pos_idx) = work
                .iter()
                .position(|w| crate::primitive::has_rect_position_element(w.stride, &w.elements))
            {
                if pos_idx != 0 {
                    work.swap(0, pos_idx);
                }
                Some(std::sync::Arc::new(std::sync::Mutex::new(Vec::<u8>::new())))
            } else {
                None
            }
        } else {
            None
        };

        let n = rects as usize;
        for (idx, w) in work.into_iter().enumerate() {
            let SlotWork {
                slot,
                elements,
                from,
                to,
                stride,
                system_copy,
                view,
            } = w;
            let is_pos_slot = idx == 0 && shared_corners.is_some();
            let corners_slot = shared_corners.clone();
            list.defer_host_read(from as *const u8, n * 3 * stride, move || {
                // The vertices are read in place, at submission: no change
                // of mapping under the read (see
                // `crate::watch::title_memory_reading`).
                let _mapped = crate::watch::title_memory_reading(from, n * 3 * stride);
                // SAFETY: the scratch memory is the list's.
                let dst = unsafe { std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride) };
                let expand = |src: &[u8], dst: &mut [u8]| {
                    if let Some(corners_lock) = &corners_slot {
                        let mut corners = corners_lock.lock().unwrap();
                        if is_pos_slot {
                            crate::primitive::detect_rect_corners(src, stride, &elements, &mut corners);
                        }
                        crate::primitive::expand_rects_with_corners(src, dst, stride, &elements, &corners);
                    } else {
                        crate::primitive::expand_rects(src, dst, stride, &elements);
                    }
                };
                if system_copy {
                    // A piece's system copy may be gone by now: copied with
                    // a read that fails instead of faulting. Gone, the
                    // vertices are zeros: every vertex the same, triangles
                    // of no area, nothing drawn (but by a vertex shader
                    // that places vertices by `SV_VertexID`).
                    let mut src = vec![0u8; n * 3 * stride];
                    if crate::safecopy::copy_known(from as *const u8, src.as_mut_ptr(), src.len()) {
                        expand(&src, dst);
                    } else {
                        if is_pos_slot
                            && let Some(corners_lock) = &corners_slot
                        {
                            corners_lock.lock().unwrap().clear();
                        }
                        dst.fill(0);
                        crate::pieces::rects_gone();
                    }
                    return;
                }
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded).
                let src = unsafe { std::slice::from_raw_parts(from as *const u8, n * 3 * stride) };
                expand(src, dst);
            });
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list().IASetVertexBuffers(slot, Some(&[view])) };
            self.host_input.vertex_count = 0;
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        if indices == 0 || instances == 0 {
            return;
        }
        if self.masked_out() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        self.drawn_over_interface(list);
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let base_mode = self.rect_mode();
        let lost = self.topology == RECTANGLES && base_mode == RectMode::None;
        if lost {
            once!("rectangles: indexed ones not drawn");
        }
        if crate::hudless::wanted() {
            self.before_shown_target(list, false);
        }
        let flicker = crate::flicker::Draw::begin();
        // Invariant #8: indexed TOPO(19) draws may carry arbitrary IB permutations;
        // fall back cleanly to the lazy `RectMode::GeometryShader` sibling.
        let ran = !lost && if self.topology == RECTANGLES
            && matches!(base_mode, RectMode::MeshShader | RectMode::ExpandTriangles | RectMode::ExpandVertexBuffer)
        {
            !crate::pipeline::is_skipped(self.pipeline as This)
                && crate::pipeline::rect_gs_pipeline(self.pipeline as This)
                    .filter(|gs_p| !gs_p.compute && !gs_p.mesh)
                    .is_some_and(|gs_p| self.prepare_with_pipeline(list, gs_p, true))
        } else {
            self.prepare(list, true)
        };
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| self.program_text("indexed"));
            #[cfg(feature = "diagnostics")]
            self.draw_bytes(list, None);
            #[cfg(feature = "diagnostics")]
            let cells = self.cells_before(list);
            #[cfg(feature = "diagnostics")]
            let recorded = self.record_before(list, false, || {
                format!("indexed {indices}x{instances} from {first} base {base} instance {first_instance}")
            });
            let hud = self.hud_viewport();
            if let Some(viewport) = hud {
                self.set_hud_scissors(list, viewport);
                viewports(list, &[viewport]);
            }
            let half = hud.is_none() && self.half_ui(list);
            list.mark_work();
            let pipeline = if crate::uber_guard::enabled() {
                crate::pipeline::host_pipeline(self.pipeline as This)
            } else {
                None
            };
            // SAFETY: an open list with everything set.
            self.run_uber(list, pipeline, false, || unsafe {
                list.list().DrawIndexedInstanced(indices, instances, first, base, first_instance)
            });
            if hud.is_some() || half {
                scissors(list, &self.scissors);
                viewports(list, &self.viewports);
            }
            #[cfg(feature = "diagnostics")]
            crate::passrec::after(list, recorded);
            #[cfg(feature = "diagnostics")]
            self.cells_after(list, cells);
            #[cfg(feature = "diagnostics")]
            self.note_views(list, false, None);
            if crate::mini_pix::active() {
                let hp = pipeline.or_else(|| crate::pipeline::host_pipeline(self.pipeline as This));
                self.mini_pix_record_draw(list, "di", hp, "ready", [indices, instances, 1], false, None);
            }
            self.local_drawn += 1;
        }
        if let Some(flicker) = flicker {
            flicker.finish(self.pipeline as This, false,
                ran.then_some(()).ok_or(crate::list::indirect_drops::Reason::BindFailed));
        }
        self.queried(list, ran);
        if !ran {
            if crate::mini_pix::active() {
                let st = if matches!(crate::pipeline::indirect_missing(self.pipeline as This), crate::list::indirect_drops::Reason::BeingMade) {
                    "compiling"
                } else {
                    "failed"
                };
                self.mini_pix_record_draw(list, "di", None, st, [indices, instances, 1], false, None);
            }
            note_dropped();
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

impl State {
    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    /// Resolves `(source_resource_id, Option<[refl_w, refl_h]>)` from the bound shader-visible
    /// view heap and compute root tables for `rrhit::RESOLVE` (`71883e40620a567a`), verifying
    /// 32-byte slot alignment and checked heap bounds before fault-safe, stripe-coherent reads.
    #[cfg(test)]
    fn rr_resolve_lookup(&self) -> Option<(usize, Option<[f32; 2]>)> {
        let heap = match self.heaps[0] {
            0 => return None,
            h => crate::descriptor::heap(h as This),
        };
        let (heap_start, heap_end) = heap.checked_view_bounds()?;
        let own_memory = heap.owns_memory();
        let (slot, dwords) = crate::rrhit::VIEW;
        let Root::Table(base) = self.roots_ref(true).get(slot)? else {
            return None;
        };
        let view_handle = crate::rrhit::checked_descriptor_handle(*base, dwords, heap_start, heap_end)?;
        let view = crate::descriptor::view_safe(view_handle, own_memory)?;
        let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
        let crate::descriptor::View::Shader(source, _) = view else {
            return None;
        };
        let cbv_refl_size = (|| {
            let (cb_slot, cb_dwords) = crate::rrhit::REFL_CBV;
            let Root::Table(cb_base) = self.roots_ref(true).get(cb_slot)? else {
                return None;
            };
            let cb_handle =
                crate::rrhit::checked_descriptor_handle(*cb_base, cb_dwords, heap_start, heap_end)?;
            let crate::descriptor::View::Constant(addr, size) =
                crate::descriptor::view_safe(cb_handle, own_memory)?
            else {
                return None;
            };
            crate::rrhit::read_cbv_refl_size(addr, size)
        })();
        Some((source, cbv_refl_size))
    }

    // Only the two temporal resolves have these bindings. Never inspect
    // descriptors on ordinary dispatches or use a counted/empty producer.
    fn capture_resolve_camera(&self, list: &HostList, program: &str, dispatch: crate::rrhit::ResolveDispatch) {
        use crate::{descriptor, rrhit};
        let Some(bindings) = rrhit::resolve_camera_bindings(program) else { return };
        if !dispatch.is_certain() || self.heaps[0] == 0 {
            return;
        }
        let (rr, fg) = (crate::dlss::rr_active(), crate::dlssfg::wants_synced_camera());
        if !(rr || fg) {
            return;
        }
        let heap = descriptor::heap(self.heaps[0] as This);
        if heap.samplers() {
            return;
        }
        let read = |(slot, offset): (usize, u64)| {
            let Root::Table(base) = self.roots_ref(true).get(slot)? else { return None };
            let handle = rrhit::checked_descriptor_handle(*base, offset, heap.start, heap.end())?;
            descriptor::view_safe(handle, heap.owns_memory())
        };
        let (addr, size) = match read(bindings.cbv) {
            Some(descriptor::View::Constant(addr, size)) => (addr, size),
            Some(descriptor::View::Placed(_, resource, desc)) if resource[0] == 1 => {
                let sz = u64::from(resource[4]) | (u64::from(resource[5]) << 32);
                let a = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
                (a, sz.min(u64::from(u32::MAX)) as u32)
            }
            _ => return,
        };
        let Some(camera) = rrhit::read_cbv_camera(addr, size) else { return };
        if rr {
            rrhit::note_camera(camera.rr, crate::frame::current());
        }
        if fg {
            let depth = read(bindings.depth).and_then(|view| {
                let view = descriptor::host::placed_texture(&view).unwrap_or(view);
                let descriptor::View::Shader(depth, Some(words)) = view else { return None };
                if !names_a_depth_or_its_stencil(&words) {
                    return None;
                }
                crate::resource::host_copy(depth as This)
            });
            rrhit::note_fg_camera(list, depth, camera.pose);
        }
    }

    fn capture_live_ic(&self, program: &str) {
        if program != crate::rt_telemetry_dump::IC_SHADER_HASH
            || self.heaps[0] == 0
            || !crate::pt::hit_scene_needed()
        {
            return;
        }
        let Some(Root::Table(base)) = self.roots_ref(true).first() else {
            return;
        };
        let heap = crate::descriptor::heap(self.heaps[0] as This);
        if heap.samplers() {
            return;
        }
        let indices = [20u64, 22u64, 8u64, 65u64];
        let mut handles = [0u64; 4];
        let mut slots = [0u32; 4];
        for i in 0..4 {
            let Some(handle) = crate::rrhit::checked_descriptor_handle(
                *base,
                indices[i] * 8,
                heap.start,
                heap.end(),
            ) else {
                return;
            };
            handles[i] = handle;
            slots[i] = ((handle - heap.start) / 32) as u32;
        }
        crate::pt::scene::publish_live_ic(crate::pt::scene::LiveIcBindings {
            handles,
            slots,
            frame: crate::frame::current(),
            reset_epoch: crate::pt::current_epoch(),
            own_memory: heap.owns_memory(),
        });
    }

    pub(crate) fn indirect_drop_identity(&self) -> (Option<u128>, Option<u64>) {
        crate::pipeline::indirect_drop_identity(self.pipeline as This)
    }

    /// Fast read-only check of whether an indirect `DRAW` on the currently bound
    /// state will route through zero-GS `TOPO(19)` rect argument expansion
    /// (`RectMode::MeshShader` or `RectMode::ExpandTriangles`). Returns `false`
    /// in one integer compare whenever topology != `RECTANGLES` or kind != `DRAW`.
    #[inline]
    pub(crate) fn will_indirect_rect_expand(&self, kind: u32) -> bool {
        const DRAW: u32 = 0;
        if kind != DRAW || self.topology != RECTANGLES {
            return false;
        }
        let pipeline = self.pipeline as This;
        if crate::pipeline::is_skipped(pipeline) || crate::pipeline::is_builder(pipeline) {
            return false;
        }
        crate::pipeline::host_pipeline(pipeline).is_some_and(|p| {
            (p.rects == RectMode::MeshShader
                && p.rect_mesh_sig.is_some()
                && p.rect_draw_param.is_some())
                || p.rects == RectMode::ExpandTriangles
        })
    }

    #[cfg(test)]
    #[inline(never)]
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        spec: (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        self.execute_indirect_with_rect_wave(list, spec, (arguments, arguments), count, None)
    }

    #[inline(never)]
    pub(crate) fn execute_indirect_with_rect_wave(
        &mut self,
        list: &HostList,
        spec: (u32, u32, u32),
        addresses: (u64, u64),
        count: Option<u64>,
        rect_wave: Option<&mut crate::indirect::RectExpandWave>,
    ) -> bool {
        let mut loans = [None, None];
        let result = self.record_indirect(list, spec, addresses, count, rect_wave, &mut loans);
        let [args, counter] = loans;
        self.memo.restore_indirect(counter);
        self.memo.restore_indirect(args);
        result
    }

    fn record_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        (buffer_start, arguments): (u64, u64),
        count: Option<u64>,
        rect_wave: Option<&mut crate::indirect::RectExpandWave>,
        [arg_loan, count_loan]: &mut [Option<IndirectLoan>; 2],
    ) -> bool {
        if max == 0 {
            return true;
        }
        use crate::list::indirect_drops::Reason;
        let pipeline = self.pipeline as This;
        let flicker = (kind != 2).then(crate::flicker::Draw::begin).flatten();
        let dropped = |reason| {
            if let Some(flicker) = &flicker {
                flicker.finish(pipeline, true, Err(reason));
            }
            crate::list::indirect_drops::note(Some(kind), reason, || crate::pipeline::indirect_drop_identity(pipeline));
            if !matches!(reason, Reason::Skipped | Reason::Builder) {
                crate::mini_pix::request_anomaly_dump("indirect_drop");
            }
            false
        };
        // Skip before the argument clamp can mutate the indirect buffer.
        if crate::pipeline::is_skipped(self.pipeline as This) {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return dropped(Reason::Skipped);
        }
        if crate::pipeline::is_builder(self.pipeline as This) {
            return dropped(Reason::Builder);
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        // (done: nothing of it exists)
        if kind != DISPATCH {
            if self.masked_out() {
                return true;
            }
            self.drawn_over_interface(list);
        }
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            let reason = crate::pipeline::indirect_missing(pipeline);
            if crate::mini_pix::active() {
                let st = if matches!(reason, Reason::BeingMade) { "compiling" } else { "failed" };
                self.mini_pix_record_draw(list, "ei", None, st, [max, 1, 1], kind == DISPATCH, Some((arguments, max, false, true)));
            }
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return dropped(reason);
        };
        // (As in `dispatch`. Handled: it is not one of the drops told below.)
        if kind == DISPATCH && self.left_out_without_rays(p) {
            return true;
        }
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        // Invariant #8: indexed indirect TOPO(19) draws may rely on arbitrary IB permutations;
        // redirect zero-GS pipelines to their lazy `RectMode::GeometryShader` sibling.
        let p = if self.topology == RECTANGLES
            && ((kind == INDEXED && matches!(p.rects, RectMode::MeshShader | RectMode::ExpandTriangles | RectMode::ExpandVertexBuffer))
                || (kind == DRAW && p.rects == RectMode::ExpandVertexBuffer))
        {
            match crate::pipeline::rect_gs_pipeline(pipeline) {
                Some(gs_p) => gs_p,
                None => {
                    why("indexed TOPO(19) geometry-shader fallback unavailable");
                    return dropped(Reason::BindFailed);
                }
            }
        } else {
            p
        };
        let rect_mesh = self.topology == RECTANGLES
            && kind == DRAW
            && p.rects == RectMode::MeshShader
            && p.rect_mesh_sig.is_some()
            && p.rect_draw_param.is_some();
        let rect_expand = self.topology == RECTANGLES
            && kind == DRAW
            && p.rects == RectMode::ExpandTriangles;
        let made_rects = p.rects == RectMode::None
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("rectangles: indirect ones without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects != RectMode::None)
                    && !p.compute
                    && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return dropped(Reason::PipelineMismatch);
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = self.memo.lend_indirect(arguments, len, arg_loan) else {
            why("arguments outside title buffers");
            return dropped(Reason::ArgumentsOutsideBuffers);
        };
        let counter = match count {
            Some(at) => match self.memo.lend_indirect(at, 4, count_loan) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return dropped(Reason::CountOutsideBuffers);
                }
            },
            None => None,
        };
        if !matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            || (!rect_mesh && !has_host_signature(kind, stride))
            || (rect_mesh && (stride < 16 || !stride.is_multiple_of(4)))
        {
            why("no host signature");
            return dropped(Reason::NoHostSignature);
        }
        let water = if kind == DISPATCH && max == 1 && count.is_none() {
            let records = water::Records { address: arguments, bytes: len, buffer_start };
            self.water_arguments(p, &records, args.span())
                .filter(|r| !r.needs_split || p.group_base.is_some())
        } else {
            None
        };
        let water_split = Self::water_split(water.as_ref(), p);
        let arguments = water.as_ref().map_or(arguments, |r| r.address);
        let offset = args.offset(arguments);
        // A dispatch by a program that takes the number of its first group,
        // which may have more groups than the host runs in one dimension:
        // in parts if its program's record can pass that
        // (`crate::indirect::bounded` says no), else as the title made it.
        #[cfg(feature = "diagnostics")]
        let based = if kind == DISPATCH && max == 1 && count.is_none() {
            p.group_base
        } else {
            None
        };
        #[cfg(feature = "diagnostics")]
        let exempt = based
            .and(p.stages.first())
            .and_then(|stage| crate::indirect::bounded(stage.shader.hash.as_str()))
            .filter(|_| water_split.is_none());
        let split_param = if kind == DISPATCH && max == 1 && count.is_none() {
            p.indirect_split.or(water_split)
        } else {
            None
        };
        let split_n = if water_split.is_some() {
            Some(crate::indirect::SPLIT)
        } else {
            split_param
                .and(p.stages.first())
                .and_then(|stage| {
                    crate::indirect::split_parts(stage.shader.hash.as_str(), |view| self.traced_extent(stage, view))
                })
        };
        // A split signature is shared across recording threads. Only look
        // it up and take a COM reference if this dispatch actually splits.
        let parts = split_param.zip(split_n).filter(|_| has_host_signature(DISPATCH, crate::indirect::PART_BYTES as u32));
        let (clamped, at, exec_stride) = {
            let needs_rect_expand = rect_mesh || rect_expand;
            let batched_rect_expand = needs_rect_expand && rect_wave.is_some();
            if !batched_rect_expand {
                args.refresh(list, arguments, len, Ask::sized(Who::Indirect, len));
            }
            if let Some((s, at)) = &counter {
                s.refresh(list, *at, 4, Ask::sized(Who::Indirect, 4));
            }
            let mut ran_compute = false;
            let (clamped, at, exec_stride) = if needs_rect_expand {
                if let Some(wave) = rect_wave {
                    let count_arg = counter.as_ref().map(|(s, at)| (&**s, *at, s.offset(*at)));
                    match wave.enqueue(
                        list,
                        (args, arguments, len, offset),
                        count_arg,
                        rect_mesh,
                        stride,
                        max,
                    ) {
                        Some((buf, off, dst_stride)) => (Some(buf), off, dst_stride),
                        None => {
                            why("zero-GS rect indirect wave enqueue failed");
                            return dropped(Reason::ClampFailed);
                        }
                    }
                } else {
                    let list_id = list.id();
                    let epoch = list.indirect_epoch();
                    let cache_key = RectIndirectKey {
                        mesh: rect_mesh,
                        kind,
                        stride,
                        max,
                        arguments,
                        count,
                    };
                    if let Some((buf, off, dst_stride)) = self
                        .rect_indirect_cache
                        .as_deref_mut()
                        .and_then(|c| c.lookup(list_id, epoch, cache_key))
                    {
                        (Some(buf), off, dst_stride)
                    } else {
                        let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                        let expanded = if rect_mesh {
                            crate::indirect::expand_rect_mesh(list, (&args.buffer, offset), count_arg, stride, max)
                        } else {
                            crate::indirect::expand_rect_draw(list, (&args.buffer, offset), count_arg, stride, max)
                        };
                        match expanded {
                            Some((buf, off, dst_stride)) => {
                                if max > 0 {
                                    ran_compute = true;
                                }
                                let post_epoch = list.indirect_epoch();
                                self.rect_indirect_cache
                                    .get_or_insert_with(|| Box::new(RectIndirectCache::default()))
                                    .insert(
                                        list_id,
                                        post_epoch,
                                        cache_key,
                                        buf.clone(),
                                        off,
                                        dst_stride,
                                    );
                                (Some(buf), off, dst_stride)
                            }
                            None => {
                                why("zero-GS rect indirect expansion failed");
                                return dropped(Reason::ClampFailed);
                            }
                        }
                    }
                }
            } else if let Some((_, n_parts)) = &parts {
                ran_compute = true;
                match indirect_bound_split(list, (&args.buffer, offset), *n_parts) {
                    Some((buf, at)) => (Some(buf), at, stride),
                    None => {
                        why("not bounded (no clamp, or arguments not 4-byte aligned)");
                        return dropped(Reason::ClampFailed);
                    }
                }
            } else {
                (None, offset, stride)
            };
            #[cfg(feature = "diagnostics")]
            note_based(exempt, parts.is_some().then_some(p));
            // Diagnostics: whether a record executed as made by its count's
            // bound asks more than the host runs.
            #[cfg(feature = "diagnostics")]
            let checked = exempt.is_some() && {
                let tag = p.stages.first().and_then(|s| u32::from_str_radix(s.shader.hash.get(..8)?, 16).ok());
                let bounded_ref = clamped.as_ref().unwrap_or(&args.buffer);
                crate::indirect::record_check(list, (bounded_ref, at), tag.unwrap_or(u32::MAX))
            };
            #[cfg(not(feature = "diagnostics"))]
            let checked = false;
            // (A clamp, inline expansion, or check bound its own compute pipeline and root;
            // a batched zero-GS rect pre-pass runs on its own earlier host list and leaves
            // `list`'s compute state untouched.)
            if ran_compute || checked {
                self.host_compute_lost();
            }
            // Where the record is in what the execution reads: in the
            // scratch buffer, or in the host copy itself.
            (clamped, at, exec_stride)
        };
        let bounded: &ID3D12Resource = clamped.as_ref().unwrap_or(&args.buffer);
        let bound_p = match kind {
            DRAW | INDEXED if !rect_mesh => self.prepare_bound_pipeline(list, p, kind == INDEXED),
            DRAW | MESH => {
                self.native_indirect(true);
                let bound = self.prepare_bound_pipeline(list, p, false);
                self.native_indirect(false);
                bound
            }
            DISPATCH => self.bind(list, p, true).then_some(p),
            _ => None,
        };
        let Some(bound_p) = bound_p else {
            why("prepare failed");
            return dropped(Reason::BindFailed);
        };
        if crate::flicker::enabled() {
            if kind == DISPATCH {
                self.flicker_compute_writer(list, p);
            }
            let watched_dispatch = kind == DISPATCH && self.flicker_batch_cull(list, p, None, Some(arguments));
            if watched_dispatch || crate::pipeline::flicker_shader_class(pipeline) == Some("foliage") {
                let (pso, shader) = crate::pipeline::indirect_drop_identity(pipeline);
                let note = |shadow: &crate::shadow::Shadow, addr, bytes, count| crate::flicker_indirect::Read {
                    frame: crate::frame::current(), pso: pso.unwrap_or_default(), shader: shader.unwrap_or_default(),
                    kind, stride, max, list: list.id(), copy: shadow.id(), addr, bytes,
                    owned: shadow.only_held(), unwatched: shadow.unwatched(), count,
                };
                let read = note(args, arguments, len, false);
                list.note_flicker_indirect(|notes| {
                    notes.reader(read);
                    if let Some((copy, addr)) = &counter {
                        notes.reader(note(copy, *addr, 4, true));
                    }
                });
                if kind == MESH || watched_dispatch {
                    // For a split dispatch sample the title's original first record,
                    // before the indirect split uses its bounded scratch records.
                    let source = if watched_dispatch { (&args.buffer, args.offset(arguments)) } else { (bounded, at) };
                    crate::flicker_indirect::record_check(list, source,
                        counter.as_ref().map(|(copy, addr)| (&copy.buffer, copy.offset(*addr))),
                        crate::flicker_indirect::Read { count: counter.is_some(), ..read });
                }
            }
        }
        let gather = far_gather_barriers(p, kind == DISPATCH);
        if gather.before {
            crate::barriers::sync_wait(list);
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
        });
        #[cfg(not(feature = "diagnostics"))]
        list.note_program(|| self.program_text("indirect"));
        #[cfg(feature = "diagnostics")]
        self.draw_bytes(
            list,
            Some(crate::capture::ByteView {
                label: "indirect arguments".to_owned(),
                address: arguments,
                len,
                note: format!("kind {kind}, {max} record(s) of {stride} bytes, as the execution reads them"),
                host: if parts.is_some() {
                    Err("clamped into the scratch buffer in parts: not read".to_owned())
                } else {
                    Ok((bounded.clone(), at, format!("copy {} {}", args.id(), args.placement()), len))
                },
            }),
        );
        #[cfg(feature = "diagnostics")]
        let cells = if kind == DISPATCH { None } else { self.cells_before(list) };
        #[cfg(feature = "diagnostics")]
        let recorded = self.record_before(list, kind == DISPATCH, || {
            format!("indirect kind {kind} max {max} stride {stride} at {arguments:#x}{}", if parts.is_some() { " in parts" } else { "" })
        });
        let window_cull = kind == DISPATCH && p.stages.first().is_some_and(|s| s.shader.hash == WINDOW_CULL);
        if window_cull {
            crate::barriers::prepare_window_cull(list);
        }
        list.mark_work();
        if kind == DISPATCH && let Some(stage) = p.stages.first() {
            self.capture_resolve_camera(list, stage.shader.hash.as_str(), crate::rrhit::ResolveDispatch::Indirect { max, counted: count.is_some() });
        }
        let count_resource = counter.as_ref().map(|(s, _)| &s.buffer);
        let count_offset = counter.as_ref().map_or(0, |(s, at)| s.offset(*at));
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by the list, and the signature is cached.
        if let Some(((param, dword), n_parts)) = &parts {
            with_host_signature(DISPATCH, crate::indirect::PART_BYTES as u32, |signature| unsafe {
                for part in 0..*n_parts {
                    list.list().SetComputeRoot32BitConstant(*param, part * crate::indirect::PART, *dword);
                    let at = at + u64::from(part) * crate::indirect::PART_BYTES;
                    list.list().ExecuteIndirect(signature, 1, bounded, at, None, 0);
                    #[cfg(test)]
                    INDIRECT_SPLIT_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                list.list().SetComputeRoot32BitConstant(*param, 0, *dword);
            });
            self.sent.forget(true, *param);
            self.bind_cache[1].valid = false;
        } else {
            self.with_half_ui(kind != DISPATCH, |rects, views| {
                scissors(list, rects);
                viewports(list, views);
            }, || {
                // SAFETY: an open list with its scratch buffer and host copies kept alive.
                unsafe {
                    if rect_mesh {
                        if let Some(signature) = bound_p.rect_mesh_sig.as_ref() {
                            list.list().ExecuteIndirect(
                                signature,
                                max,
                                bounded,
                                at,
                                count_resource,
                                count_offset,
                            );
                        }
                    } else {
                        with_host_signature(kind, exec_stride, |signature| {
                            list.list().ExecuteIndirect(
                                signature,
                                max,
                                bounded,
                                at,
                                count_resource,
                                count_offset,
                            );
                        });
                    }
                }
            });
            if rect_mesh && let Some(param) = bound_p.rect_draw_param {
                // ExecuteIndirect CONSTANT overwrote `param` on the GPU.
                self.sent.forget(false, param);
            }
        }
        if window_cull {
            crate::barriers::finish_window_cull(list);
        }
        if gather.after {
            crate::barriers::sync_wait(list);
        }
        #[cfg(feature = "diagnostics")]
        crate::passrec::after(list, recorded);
        #[cfg(feature = "diagnostics")]
        self.cells_after(list, cells);
        #[cfg(feature = "diagnostics")]
        self.note_views(list, kind == DISPATCH, Some(if parts.is_some() { None } else { Some((arguments, len)) }));
        if crate::mini_pix::active() {
            self.mini_pix_record_draw(
                list,
                "ei",
                Some(p),
                "ready",
                [max, 1, 1],
                kind == DISPATCH,
                Some((arguments, max, parts.is_some(), false)),
            );
        }
        if kind == DISPATCH {
            if bound_p.pc_meta.as_ref().is_some_and(|meta| meta.variant == crate::shader_cache::pc::PcVariant::RrHashed.tag())
                && let Some(noise) = self.pane_noise()
            {
                noise.note_dispatch();
            }
            if let Some(c) = self.rect_indirect_cache.as_deref_mut() {
                list.bump_indirect_epoch();
                c.clear();
            }
            self.local_dispatched += 1;
            // The reflections' miss program runs through here only, once for each kind of
            // surface, and with no ray tracing gives what is not found on screen the sky's light.
            self.after_lighting(list, p, true);
        } else {
            self.local_drawn += 1;
            if let Some(flicker) = flicker {
                flicker.finish(pipeline, true, Ok(()));
            }
        }
        true
    }
}

fn far_gather_barriers(p: &HostPipeline, compute: bool) -> crate::bvh::GatherBarriers {
    p.stages
        .first()
        .filter(|_| compute)
        .map_or_else(Default::default, |stage| crate::bvh::gather_barriers(&stage.shader.hash, stage.plan.structures))
}

/// The thread groups that hold `threads` threads in each dimension of a
/// compute pipeline's program: each count divided by the console program's
/// group size, rounded up. The host starts every lane of the last group.
/// Enforces D3D12's 65,535 thread-group limit per dimension on direct
/// `Dispatch(x, y, z)` calls (#100). When `has_group_base` is true, `x > 65535`
/// is left untouched for the caller's `group_base` split loop while `y` and `z`
/// are clamped; without `group_base`, all three axes are clamped to `65535`.
fn clamp_direct_dispatch(groups: [u32; 3], has_group_base: bool) -> ([u32; 3], bool) {
    let max = crate::indirect::PART;
    let x = if has_group_base { groups[0] } else { groups[0].min(max) };
    let y = groups[1].min(max);
    let z = groups[2].min(max);
    let out = [x, y, z];
    (out, out != groups)
}

fn groups_of(p: &HostPipeline, threads: [u32; 3]) -> [u32; 3] {
    let Some(stage) = p.stages.first() else { return threads };
    let Some(group) = stage.translated().threads.filter(|g| !g.contains(&0)) else {
        once!(
            pipeline = %p.name,
            "dispatch: counted in threads, of a program without a thread-group size; the counts are dispatched as \
             groups"
        );
        return threads;
    };
    std::array::from_fn(|d| threads[d].div_ceil(group[d]))
}

/// Diagnostics: indirect dispatches of programs with a group base executed
/// as made, by [`crate::indirect::Bound`], and those split, by program.
#[cfg(feature = "diagnostics")]
static BASED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
#[cfg(feature = "diagnostics")]
static SPLIT_BY: std::sync::Mutex<Option<std::collections::HashMap<String, u64>>> = std::sync::Mutex::new(None);

/// Diagnostics: an indirect dispatch of a program with a group base,
/// executed as made by its count's bound (`exempt`), or split (`split`,
/// its pipeline).
#[cfg(feature = "diagnostics")]
fn note_based(exempt: Option<crate::indirect::Bound>, split: Option<&crate::pipeline::host::HostPipeline>) {
    if let Some(b) = exempt {
        BASED[b as usize].fetch_add(1, Ordering::Relaxed);
    }
    if let Some(p) = split {
        let hash = p.stages.first().map_or("?", |s| s.shader.hash.as_str());
        let mut by = SPLIT_BY.lock().unwrap_or_else(|e| e.into_inner());
        let by = by.get_or_insert_with(Default::default);
        match by.get_mut(hash) {
            Some(n) => *n += 1,
            None => {
                by.insert(hash.to_owned(), 1);
            }
        }
    }
}

/// The split lines (diagnostics): indirect dispatches of programs with a
/// group base, executed as made or in parts, and the check of those
/// executed as made, per frame.
#[cfg(feature = "diagnostics")]
fn split_report(frames: f64) {
    let [cpu, writer, screen, unread] = [0, 1, 2, 3].map(|i| BASED[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let mut by: Vec<(String, u64)> =
        SPLIT_BY.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default().into_iter().collect();
    by.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let split = by.iter().map(|(_, n)| *n).sum::<u64>() as f64 / frames;
    let most: Vec<String> = by.iter().take(16).map(|(h, n)| format!("{h} {:.1}", *n as f64 / frames)).collect();
    tracing::debug!(
        "  indirect dispatches of programs that take their first group's number, per frame: {:.1} executed as the \
         title made them ({cpu:.1} bounded by the CPU's caps, {writer:.1} by their writer's groups, {screen:.1} by \
         the screen's tiles, {unread:.1} with no bound read and nothing read that passes the limit); {split:.1} \
         executed in two parts through our clamp pass ({} programs), by program, most first: {}",
        cpu + writer + screen + unread,
        by.len(),
        most.join(", "),
    );
    let asked = &crate::indirect::EXEMPT_ASKED;
    let [over, largest, tag] = [0, 1, 2].map(|i| asked[i].swap(0, Ordering::Relaxed));
    tracing::debug!(
        "  indirect records executed as made that asked more than 65,535 groups in a dimension (must be 0; a \
         program that does belongs in indirect.rs OVER): {:.1} per frame; the most groups in x one asked: \
         {largest}; a program one of them was of: {}",
        over as f64 / frames,
        if over == 0 { "none".to_owned() } else { format!("{tag:08x}") },
    );
}

// Thread-local cache of host command signatures.
thread_local! {
    static MINE_SIGNATURES: std::cell::RefCell<Vec<((u32, u32), ID3D12CommandSignature)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[inline(never)]
fn stage_heap_structures(list: &HostList, hash: &str) -> bool {
    crate::rt::heap_structures(list, hash)
}

#[inline(never)]
fn indirect_bound_split(
    list: &HostList,
    source: (&ID3D12Resource, u64),
    n_parts: u32,
) -> Option<(ID3D12Resource, u64)> {
    crate::indirect::bound_split(list, source, n_parts)
}

#[inline(never)]
fn has_host_signature(kind: u32, stride: u32) -> bool {
    let hit = MINE_SIGNATURES.with_borrow(|m| m.iter().any(|(k, _)| *k == (kind, stride)));
    if hit {
        return true;
    }
    let Some(signature) = host_signature_made(kind, stride) else {
        return false;
    };
    MINE_SIGNATURES.with_borrow_mut(|m| m.push(((kind, stride), signature)));
    true
}

#[inline]
fn with_host_signature<R>(kind: u32, stride: u32, f: impl FnOnce(&ID3D12CommandSignature) -> R) -> Option<R> {
    MINE_SIGNATURES.with_borrow(|m| m.iter().find(|(k, _)| *k == (kind, stride)).map(|(_, s)| f(s)))
}

fn host_signature_made(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature: refused");
        return None;
    }
    let signature = signature?;
    #[cfg(feature = "diagnostics")]
    crate::passes::signature(&signature, kind);
    made.push(((kind, stride), signature.clone()));
    Some(signature)
}

/// For the table at `table`, the entries among the shader's half places
/// there (`halves`, their dwords, `HostShader::half_views`) whose view has
/// an unsigned twin (`crate::halves::twin`): (entry, view, twin). Each half
/// place's view is counted by its format (`crate::halves::looked`).
fn half_twins(
    heap: &crate::descriptor::Heap,
    live: &crate::descriptor::stage::Live,
    table: u64,
    halves: &[u32],
) -> Vec<(u32, View, View)> {
    let mut twins = Vec::new();
    for &dword in halves {
        let k = dword / 8;
        let handle = table + u64::from(k) * 32;
        // (An entry past the heap's end has no record: the list names the null slot.)
        let view = if heap.index(handle).is_none() {
            None
        } else if let Some(r) = crate::descriptor::staged_record(handle)
            && let Some(taken) = crate::descriptor::stage::find(&r, live)
        {
            Some(taken.view().clone())
        } else {
            crate::descriptor::view(handle)
        };
        if let Some(twin) = crate::halves::looked(view.as_ref())
            && let Some(view) = view
            && !twins.iter().any(|w: &(u32, View, View)| w.0 == k)
        {
            twins.push((k, view, twin));
        }
    }
    twins
}

/// The kind a list's entry is made readable as: its class in the table's
/// layout ([`Built::entries`]).
fn entry_kind(entry: u32) -> ResourceType {
    match entry >> crate::tablefill::CLASS_SHIFT & 3 {
        crate::tablefill::SRV => ResourceType::Srv,
        crate::tablefill::UAV => ResourceType::Uav,
        _ => ResourceType::Cbv,
    }
}

#[inline]
fn batched_record(records: &[[u64; 4]], i: usize, k: u32, in_heap: u32) -> TableRecord {
    if k < in_heap { TableRecord::Snapshot(records[i]) } else { TableRecord::Missing }
}

/// Descriptor input shared by the carry check, view translation and owed work.
#[derive(Clone, Copy)]
enum TableRecord {
    Missing,
    Legacy(u64),
    Snapshot([u64; 4]),
}

impl TableRecord {
    fn read(handle: u64, in_heap: bool, single_read: bool) -> Self {
        if !in_heap {
            Self::Missing
        } else if single_read {
            Self::Snapshot(crate::descriptor::record_words(handle))
        } else {
            Self::Legacy(handle)
        }
    }

    fn words(self) -> Option<[u64; 4]> {
        match self {
            Self::Missing => None,
            // Use the coherent stripe reader so persistent tables never tear against
            // CopyDescriptorsSimple's two-16B stores.
            Self::Legacy(handle) => Some(crate::descriptor::record_words(handle)),
            Self::Snapshot(words) => Some(words),
        }
    }

    fn staged(self) -> Option<crate::descriptor::Record> {
        match self {
            Self::Missing => None,
            Self::Legacy(handle) => crate::descriptor::staged_record(handle),
            Self::Snapshot(words) => crate::descriptor::staged_from_words(words),
        }
    }

    fn view(self) -> Option<View> {
        match self {
            Self::Missing => None,
            Self::Legacy(handle) => crate::descriptor::view(handle),
            Self::Snapshot(words) => crate::descriptor::view_from_words(words),
        }
    }
}

const TRANSIENT_MEMO_SLOTS: usize = 64;
const TRANSIENT_MEMO_SLOTS_LEGACY: usize = 16;

#[inline(always)]
fn transient_memo_limit() -> usize {
    if crate::w4::table_reuse_v3() {
        TRANSIENT_MEMO_SLOTS
    } else {
        TRANSIENT_MEMO_SLOTS_LEGACY
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct TransientEpoch {
    frame: u64,
    part: u64,
    list: u64,
    live: u64,
    heap: usize,
    host_heap: usize,
    title_null: u32,
    counts: Counts,
    need_view: bool,
}

#[derive(Default)]
struct TransientTables {
    epoch: Option<TransientEpoch>,
    entries: [TransientMemoEntry<TRANSIENT_MEMO_SLOTS_LEGACY>; 32],
    scratch_cbvs: [Option<((usize, u64, u64), u32)>; 32],
}

impl TransientTables {
    fn begin(&mut self, epoch: TransientEpoch) {
        if self.epoch != Some(epoch) {
            self.epoch = Some(epoch);
            for entry in &mut self.entries {
                entry.len = 0;
            }
            self.scratch_cbvs.fill(None);
        }
    }
}

struct TransientMemoEntry<const N: usize = TRANSIENT_MEMO_SLOTS> {
    hash: u64,
    len: usize,
    count: usize,
    tail: u64,
    entries: [u32; N],
    records: [Option<[u64; 4]>; N],
    words: [u32; N],
    zero: Option<u32>,
    bytes: u64,
    has_packed_shifts: bool,
    placement: (usize, u64, u64),
}

impl<const N: usize> Default for TransientMemoEntry<N> {
    fn default() -> Self {
        Self {
            hash: 0,
            len: 0,
            count: 0,
            tail: 0,
            entries: [0; N],
            records: [None; N],
            words: [0; N],
            zero: None,
            bytes: 0,
            has_packed_shifts: false,
            placement: (0, 0, 0),
        }
    }
}

struct TransientInput<const N: usize = TRANSIENT_MEMO_SLOTS> {
    hash: u64,
    count: usize,
    entries: [u32; N],
    records: [Option<[u64; 4]>; N],
    at: [u16; N],
    zero: u64,
    staged: u64,
    constants: u64,
    bytes: u64,
    resolved_words: [u32; N],
}

impl<const N: usize> Default for TransientInput<N> {
    fn default() -> Self {
        Self {
            hash: 0,
            count: 0,
            entries: [0; N],
            records: [None; N],
            at: [0; N],
            zero: 0,
            staged: 0,
            constants: 0,
            bytes: 0,
            resolved_words: [0; N],
        }
    }
}

/// Traverse entries in layout order without visiting the ordinary nulls.
fn memo_writes(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let i = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(i)
    })
}

impl<const N: usize> TransientInput<N> {
    fn slot(&self, i: usize) -> usize {
        (self.entries[i] & crate::tablefill::INDEX) as usize
    }
}

// The default memo accepts only 16 slots. Keep the opt-in 64-slot scratch
// and cache footprint off this path, including unsuccessful probes.
impl TransientInput<TRANSIENT_MEMO_SLOTS_LEGACY> {
    fn read(
        count: u32,
        entries: &[u32],
        read: &impl Fn(u32) -> TableRecord,
        resolve_constants: bool,
        mut ready: impl FnMut(u32, crate::descriptor::Record) -> Option<(u32, Lasts)>,
    ) -> Option<Self> {
        use std::hash::Hasher;
        use crate::tablefill::{CLASS_SHIFT, INDEX};

        let count = count as usize;
        let max_slots = TRANSIENT_MEMO_SLOTS_LEGACY;
        if count == 0 || count > max_slots || entries.is_empty() || entries.len() > max_slots {
            return None;
        }
        let mut key = Self { count, ..Self::default() };
        let mut hash = crate::descriptor::stage::KeyHasher::default();
        hash.write_usize(count);
        let mut seen = 0u64;
        for (i, &e) in entries.iter().enumerate() {
            let slot = (e & INDEX) as usize;
            if slot >= count {
                return None;
            }
            let bit = 1u64 << slot;
            // Overlapping layout entries have their own legacy overwrite
            // rules; let the ordinary walk process them.
            if seen & bit != 0 {
                return None;
            }
            seen |= bit;
            let shape = e & (INDEX | 3 << CLASS_SHIFT);
            hash.write_u32(shape);
            key.at[slot] = i as u16 + 1;
            key.entries[i] = shape | (Lasts::List as u32) << LASTS_SHIFT;
            match read(slot as u32) {
                TableRecord::Missing => hash.write_u8(0),
                TableRecord::Snapshot(words) => {
                    if let Some(zero) = crate::descriptor::static_table_entry(words) {
                        if zero {
                            key.zero |= 1u64 << i;
                            key.entries[i] |= (Own::Place as u32) << OWN_SHIFT;
                        }
                    } else if let Some(r) = crate::descriptor::staged_from_words(words) {
                        let (word, lasts) = ready(e, r)?;
                        hash.write_u32(word);
                        key.staged |= 1u64 << i;
                        key.resolved_words[i] = word;
                        key.entries[i] = shape | (lasts as u32) << LASTS_SHIFT;
                    } else if resolve_constants && crate::descriptor::constant_record(words) {
                        key.constants |= 1u64 << i;
                    } else {
                        return None;
                    }
                    key.records[i] = Some(words);
                    hash.write_u8(1);
                    for word in words {
                        hash.write_u64(word);
                    }
                }
                TableRecord::Legacy(_) => return None,
            }
        }
        key.hash = hash.finish();
        Some(key)
    }
}

fn parse_table_memo(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_none_or(|v| {
        v == "1"
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("yes")
    })
}

#[inline(always)]
fn table_memo_enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    !cfg!(feature = "diagnostics")
        && !table_memo_v2_enabled()
        && match STATE.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => init_table_memo_enabled(&STATE),
        }
}

#[cold]
#[inline(never)]
fn init_table_memo_enabled(state: &std::sync::atomic::AtomicU8) -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ENABLED.get_or_init(|| parse_table_memo(std::env::var("LARP_TABLE_MEMO").ok().as_deref()));
    state.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[cfg(test)]
#[test]
fn draw_table_pgo_boundaries_preserve_zen5_l1i_budget() {
    // Keep outer stage entry points (`bind_stages`, `stage_lists`) and slow
    // rebuild/miss bodies (`rebuild_table_list`, `list_entry`, `list_entry_slow`)
    // outlined while `stand` (6.3 KB nopgo) and hot leaves inline into `stage_lists`.
    // Release PDBs verify `bind_stages` = 21,387 B and `stage_lists` = 41,664 B
    // under PGO v2 + ExtTSP (`-hot-callsite-threshold=1000`, 8.7% first-half cold
    // share, `pdbsize_gate.py` <= 131,072 B).
    let source = include_str!("draw.rs");
    for name in [
        "bind_stages",
        "stage_lists",
        "rebuild_table_list",
        "list_entry",
        "list_entry_slow",
    ] {
        let declaration = format!("    fn {name}(");
        let preceding = source.split_once(&declaration).expect("draw method declaration").0;
        assert_eq!(preceding.lines().next_back(), Some("    #[inline(never)]"), "{name}");
    }
}

#[cfg(test)]
#[test]
fn table_memo_defaults_on_and_parses_explicit_values() {
    assert!(parse_table_memo(None));
    for value in ["1", " 1\t\n", " TrUe ", "ON", "yes"] {
        assert!(parse_table_memo(Some(value)), "{value:?}");
    }
    for value in ["0", " FALSE ", "\tOff\n", "No", "", "maybe"] {
        assert!(!parse_table_memo(Some(value)), "{value:?}");
    }
}

fn table_memo_v2_enabled() -> bool {
    !cfg!(feature = "diagnostics") && (crate::w4::memo_v2() || crate::w4::table_reuse_v3())
}

#[inline(always)]
fn bind_plan_enabled() -> bool {
    !cfg!(feature = "diagnostics") && crate::perf_flags::bind_plan()
}

#[inline(always)]
fn unknown_buffer_writes(
    use_provenance: bool,
    provenance: &larp_shader::emit::StoreProvenance,
    stores: bool,
    stores_by_address: bool,
    replaced: bool,
    plan: &crate::pipeline::host::Plan,
) -> bool {
    if use_provenance {
        provenance.writes_any_unknown_buffer()
    } else {
        stores_by_address || replaced || (stores && plan.tables.iter().any(|table| !table.indexed.is_empty()))
    }
}

/// Descriptor table entry index for Table B + 0x540 (the PostFX CB4 constant view).
#[cfg(test)]
const COMPOSITE_CB4_ENTRY_IDX: u32 = 0x540 / 32;
/// Byte offset in PostFX CB4 where the radial falloff (`_1336`, `0x250..0x290`) and
/// vertical/horizontal screen-edge gradient (`0x290..0x324`) parameters begin.
#[cfg(test)]
const COMPOSITE_CB4_PATCH_START: usize = 592;
/// Exclusive byte end in PostFX CB4 (through `CB1(800)` gradient min floor at `0x320..0x324`).
#[cfg(test)]
const COMPOSITE_CB4_PATCH_END: usize = 804;
const COMPOSITE_CB4_PATCH_LEN: usize = 212;

/// Mathematically proven identity constants for `CB4(592..804)` in all 12 `PS_Composite*_97148495`
/// shaders when Vignette (Dark Edges) is off:
/// - `CB4(608).w` (`0x26c`) = `0.0` skips both uses of the radial falloff `_1336` (L397 and L666).
/// - `CB4(656..800)` + `CB1(800)` evaluates vertical (`_970/_971/_964`) and horizontal
///   (`_1144/_1143/_1142`) screen-edge gradients to exact `(1.0, 1.0, 1.0)` for all UVs and finite
///   auto-exposure texels, with zero NaNs/Infs/divisions.
const COMPOSITE_CB4_PATCH_FLOATS: [f32; COMPOSITE_CB4_PATCH_LEN / 4] = [
    // 592 (0x250) CB4(592): radial falloff center/scale (skipped when 608.w == 0)
    0.0, 0.0, 0.0, 0.0,
    // 608 (0x260) CB4(608): .xyz = tint RGB identity (1.0), .w (0x26c) = 0.0 disables _1336
    1.0, 1.0, 1.0, 0.0,
    // 624 (0x270) CB4(624): radial falloff rotation matrix (skipped when 608.w == 0)
    0.0, 0.0, 0.0, 0.0,
    // 640 (0x280) CB4(640): radial falloff radius/slope (skipped when 608.w == 0)
    0.0, 0.0, 0.0, 0.0,
    // 656 (0x290) CB4(656): vertical gradient top RGB = (1, 1, 1), top UV offset = 0
    1.0, 1.0, 1.0, 0.0,
    // 672 (0x2a0) CB4(672): vertical gradient mid RGB = (1, 1, 1), bottom UV start = 0
    1.0, 1.0, 1.0, 0.0,
    // 688 (0x2b0) CB4(688): vertical gradient bottom RGB = (1, 1, 1), bottom UV offset = 0
    1.0, 1.0, 1.0, 0.0,
    // 704 (0x2c0) CB4(704): vertical UV & texel (2,0).xy scales = 0
    0.0, 0.0, 0.0, 0.0,
    // 720 (0x2d0) CB4(720): .x = vertical bottom texel (2,0).z scale = 0, .yzw = horiz left RGB = (1, 1, 1)
    0.0, 1.0, 1.0, 1.0,
    // 736 (0x2e0) CB4(736): .x = horiz left UV offset = 0, .yzw = horiz mid RGB = (1, 1, 1)
    0.0, 1.0, 1.0, 1.0,
    // 752 (0x2f0) CB4(752): .x = horiz right UV start = 0, .yzw = horiz right RGB = (1, 1, 1)
    0.0, 1.0, 1.0, 1.0,
    // 768 (0x300) CB4(768): horiz UV offsets/scales & left texel (3,0).x scale = 0
    0.0, 0.0, 0.0, 0.0,
    // 784 (0x310) CB4(784): horiz mid/right texel scales & vert/horiz mid-blend = 0
    0.0, 0.0, 0.0, 0.0,
    // 800 (0x320) CB1(800): gradient min clamp floor = 0.0
    0.0,
];

const fn build_composite_cb4_patch_bytes() -> [u8; COMPOSITE_CB4_PATCH_LEN] {
    let mut out = [0u8; COMPOSITE_CB4_PATCH_LEN];
    let mut i = 0;
    while i < COMPOSITE_CB4_PATCH_FLOATS.len() {
        let b = COMPOSITE_CB4_PATCH_FLOATS[i].to_le_bytes();
        out[i * 4] = b[0];
        out[i * 4 + 1] = b[1];
        out[i * 4 + 2] = b[2];
        out[i * 4 + 3] = b[3];
        i += 1;
    }
    out
}

const COMPOSITE_CB4_PATCH_BYTES: [u8; COMPOSITE_CB4_PATCH_LEN] = build_composite_cb4_patch_bytes();

#[cold]
fn append_composite_override_table(
    own_words: &mut Vec<u32>,
    src: &[u32],
    placed_len: usize,
    has_flat: bool,
    strip_shifts: bool,
    title_null: u32,
    patch: Option<(usize, u32)>,
) -> (usize, usize) {
    if has_flat {
        let rem = own_words.len() % 64;
        if rem != 0 {
            own_words.resize(own_words.len() + (64 - rem), title_null);
        }
    }
    let start = own_words.len();
    let copy_len = src.len().min(placed_len);
    own_words.extend_from_slice(&src[..copy_len]);
    let target_len = if has_flat { placed_len.next_multiple_of(4) } else { placed_len };
    if own_words.len() < start + target_len {
        own_words.resize(start + target_len, title_null);
    }
    if let Some((entry_idx, word)) = patch
        && let Some(w) = own_words.get_mut(start + entry_idx)
    {
        *w = word;
    }
    if strip_shifts {
        for w in &mut own_words[start..] {
            if *w & larp_shader::emit::BYTES_IN_HEAP == 0 {
                *w &= PACKED_SLOT_MASK;
            }
        }
    }
    (start, own_words.len() - start)
}

#[derive(Clone, Copy)]
struct StageListInputs<'a> {
    has_half_views: bool,
    packed_shifts: bool,
    stage: std::marker::PhantomData<&'a crate::pipeline::Translated>,
    #[cfg(feature = "diagnostics")]
    translated: &'a crate::pipeline::Translated,
}

impl<'a> StageListInputs<'a> {
    #[inline(always)]
    fn from_plan(
        plan: &'a crate::pipeline::host::Plan,
        #[cfg(feature = "diagnostics")] translated: &'a crate::pipeline::Translated,
    ) -> Self {
        Self {
            has_half_views: plan.has_half_views,
            packed_shifts: plan.packed_shifts,
            stage: std::marker::PhantomData,
            #[cfg(feature = "diagnostics")]
            translated,
        }
    }

    #[inline(always)]
    fn from_translated(t: &'a crate::pipeline::Translated) -> Self {
        Self {
            has_half_views: !t.host.half_views.is_empty(),
            packed_shifts: t.packed_shifts,
            stage: std::marker::PhantomData,
            #[cfg(feature = "diagnostics")]
            translated: t,
        }
    }

    #[cfg(test)]
    fn for_test(t: &'a crate::pipeline::Translated, plan: &'a crate::pipeline::host::Plan) -> Self {
        if bind_plan_enabled() {
            Self::from_plan(
                plan,
                #[cfg(feature = "diagnostics")]
                t,
            )
        } else {
            Self::from_translated(t)
        }
    }
}

#[derive(Clone, Copy)]
enum StageUserData<'a> {
    Plan(&'a [crate::pipeline::host::UserDataStep]),
    Legacy(&'a [larp_shader::emit::UserData]),
}

const MEMO_V2_SETS: usize = 32;

struct Prefetched {
    probed: bool,
    mismatch_at: usize,
    mismatch_rec: Option<TableRecord>,
}

impl Prefetched {
    fn none() -> Self {
        Self { probed: false, mismatch_at: 0, mismatch_rec: None }
    }

    fn read(
        &mut self,
        i: usize,
        k: u32,
        prev_records: &[Option<[u64; 4]>],
        read_record: &impl Fn(u32) -> TableRecord,
    ) -> TableRecord {
        if self.probed {
            if i < self.mismatch_at
                && let Some(words) = prev_records.get(i).copied().flatten()
            {
                return TableRecord::Snapshot(words);
            }
            if i == self.mismatch_at
                && let Some(rec) = self.mismatch_rec.take()
            {
                return rec;
            }
        }
        read_record(k)
    }
}

fn try_fast_carry_from_before(
    built: &mut Built,
    read_record: &impl Fn(u32) -> TableRecord,
) -> Result<(), Prefetched> {
    use crate::tablefill::INDEX;

    let mut next_bytes = 0usize;
    for i in 0..built.entries.len() {
        let old = built.before[i];
        let k = old & INDEX;
        let slot = k as TableSlot;
        let was_bytes = built.before_bytes.get(next_bytes) == Some(&slot);
        next_bytes += usize::from(was_bytes);
        let carries = match Own::of(old) {
            Own::None => true,
            Own::Place => was_bytes || built.words[k as usize] & larp_shader::emit::CONSTANTS_IN_HEAP != 0,
            Own::View | Own::Refused => false,
        };
        if !carries || built.records[i].is_none() {
            return Err(Prefetched { probed: true, mismatch_at: i, mismatch_rec: None });
        }
        let rec = read_record(k);
        if rec.words() != built.records[i] {
            return Err(Prefetched { probed: true, mismatch_at: i, mismatch_rec: Some(rec) });
        }
    }
    std::mem::swap(&mut built.entries, &mut built.before);
    std::mem::swap(&mut built.bytes, &mut built.before_bytes);
    built.found.clear();
    Ok(())
}
const MEMO_V2_WAYS: usize = 4;
const MEMO_V2_MAX_GEN: u64 = u64::MAX >> 1;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScratchCbvMemo {
    None,
    V1,
    V2,
}

#[derive(Clone, Copy)]
struct MemoBind {
    heap_key: usize,
    staged_here: bool,
    now: Counts,
    need_view: bool,
    tail: u64,
    writes: u64,
    count: u32,
    layout: u64,
    constants: bool,
}

enum MemoStand {
    Made,
    Sorted(Box<SortedInput>),
}

const _: () = assert!(std::mem::size_of::<MemoStand>() <= 16);

enum SortedEntry {
    Listed,
    Read(TableRecord),
    Unread,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct TransientLife {
    frame: u64,
    part: u64,
    list: u64,
    live: u64,
    heap: usize,
    host_heap: usize,
    title_null: u32,
    counts: Counts,
}

#[derive(Clone, Copy, Default)]
struct MemoTag {
    stamp: u64,
    key: u64,
}

impl MemoTag {
    fn serves(self, stamp: u64) -> bool {
        self.stamp == stamp || self.stamp == stamp | 1
    }
}

struct TransientTablesV2 {
    life: Option<TransientLife>,
    generation: u64,
    tags: [[MemoTag; MEMO_V2_WAYS]; MEMO_V2_SETS],
    turn: [u8; MEMO_V2_SETS],
    entries: Box<[TransientMemoEntry]>,
    scratch_cbvs: [(u64, (usize, u64, u64), u32); 32],
    sorted_scratch: Option<Box<SortedInput>>,
}

impl Default for TransientTablesV2 {
    fn default() -> Self {
        Self {
            life: None,
            generation: 0,
            tags: Default::default(),
            turn: [0; MEMO_V2_SETS],
            entries: std::iter::repeat_with(TransientMemoEntry::default).take(MEMO_V2_SETS * MEMO_V2_WAYS).collect(),
            scratch_cbvs: [(0, (0, 0, 0), 0); 32],
            sorted_scratch: None,
        }
    }
}

impl TransientTablesV2 {
    fn begin(&mut self, life: TransientLife) {
        if self.life != Some(life) {
            self.life = Some(life);
            if self.generation >= MEMO_V2_MAX_GEN {
                self.tags = Default::default();
                self.turn = [0; MEMO_V2_SETS];
                self.scratch_cbvs = [(0, (0, 0, 0), 0); 32];
                self.generation = 1;
            } else {
                self.generation += 1;
            }
        }
    }

    fn stamp(&self, need_view: bool) -> u64 {
        self.generation << 1 | u64::from(need_view)
    }

    fn find(&self, key: u64, stamp: u64, holds: impl Fn(&TransientMemoEntry) -> bool) -> Option<&TransientMemoEntry> {
        let set = key as usize % MEMO_V2_SETS;
        self.tags[set]
            .iter()
            .enumerate()
            .filter(|(_, tag)| tag.key == key && tag.serves(stamp))
            .map(|(way, _)| &self.entries[set * MEMO_V2_WAYS + way])
            .find(|entry| holds(entry))
    }

    fn place(&mut self, key: u64, stamp: u64) -> &mut TransientMemoEntry {
        let set = key as usize % MEMO_V2_SETS;
        let generation = self.generation;
        let tags = &mut self.tags[set];
        let way = tags
            .iter()
            .position(|tag| tag.key == key && tag.stamp | 1 == stamp | 1)
            .or_else(|| tags.iter().position(|tag| tag.stamp >> 1 != generation))
            .unwrap_or_else(|| {
                let way = usize::from(self.turn[set]);
                self.turn[set] = ((way + 1) % MEMO_V2_WAYS) as u8;
                way
            });
        tags[way] = MemoTag { stamp, key };
        &mut self.entries[set * MEMO_V2_WAYS + way]
    }
}

fn forget_transient_tables(memo: &mut Option<Box<TransientTables>>) {
    if let Some(memo) = memo {
        memo.epoch = None;
    }
}

fn forget_transient_tables_v2(memo: &mut Option<Box<TransientTablesV2>>) {
    if let Some(memo) = memo {
        memo.life = None;
    }
}

impl TransientMemoEntry {
    fn holds(&self, input: &TransientInput, n: usize, tail: u64, zero: Option<u32>) -> bool {
        self.len == n
            && self.hash == input.hash
            && self.count == input.count
            && self.tail == tail
            && self.zero == zero
            && self.bytes == input.bytes
            && self.entries[..n] == input.entries[..n]
            && self.records[..n] == input.records[..n]
            && memo_writes(input.staged | input.constants | input.bytes)
                .all(|i| self.words[input.slot(i)] == input.resolved_words[i])
    }

    fn lend(&self, input: &TransientInput, built: &mut Built) {
        built.words.clear();
        built.words.extend_from_slice(&self.words[..input.count]);
        built.has_packed_shifts = self.has_packed_shifts;
        (built.chunk, built.offset, built.gpu) = self.placement;
    }

    #[allow(clippy::too_many_arguments)]
    fn keep(
        &mut self,
        input: &TransientInput,
        n: usize,
        tail: u64,
        zero: Option<u32>,
        words: &[u32],
        placement: (usize, u64, u64),
        has_packed_shifts: bool,
    ) {
        self.hash = input.hash;
        self.len = n;
        self.count = input.count;
        self.tail = tail;
        self.zero = zero;
        self.bytes = input.bytes;
        self.has_packed_shifts = has_packed_shifts;
        self.entries[..n].copy_from_slice(&input.entries[..n]);
        self.records[..n].copy_from_slice(&input.records[..n]);
        self.words[..input.count].copy_from_slice(words);
        self.placement = placement;
    }
}

impl TransientInput {
    fn write(&self, words: &mut Vec<u32>, title_null: u32, zero: Option<u32>) {
        words.clear();
        words.resize(self.count, title_null);
        if let Some(zero) = zero {
            for i in memo_writes(self.zero) {
                words[self.slot(i)] = zero;
            }
        }
        for i in memo_writes(self.staged | self.constants | self.bytes) {
            words[self.slot(i)] = self.resolved_words[i];
        }
    }

    fn finish(&self, n: usize, tail: u64, built: &mut Built) {
        built.room = tail;
        built.rows = held_rows(self.count, tail);
        built.at.clear();
        built.at.extend_from_slice(&self.at[..self.count]);
        built.records.clear();
        built.records.extend_from_slice(&self.records[..n]);
        built.entries.copy_from_slice(&self.entries[..n]);
        built.bytes.clear();
        for i in memo_writes(self.bytes) {
            built.bytes.push(self.slot(i) as TableSlot);
        }
        built.owed = 0;
        built.owing.clear();
        built.owing.resize(self.count.div_ceil(64), 0);
        built.found.clear();
    }
}

#[derive(Default)]
struct SortedInput {
    input: TransientInput,
    sorted: usize,
    simple: u64,
    whole: bool,
}

impl SortedInput {
    #[cfg(test)]
    fn sort(
        count: u32,
        entries: &[u32],
        read: &impl Fn(u32) -> TableRecord,
        resolve_constants: bool,
        ready: impl FnMut(u32, crate::descriptor::Record) -> Option<(u32, Lasts)>,
    ) -> Self {
        Self::sort_with_bytes(count, entries, read, resolve_constants, false, ready, |_| None)
    }

    #[cfg(test)]
    fn sort_with_bytes(
        count: u32,
        entries: &[u32],
        read: &impl Fn(u32) -> TableRecord,
        resolve_constants: bool,
        allow_bytes: bool,
        ready: impl FnMut(u32, crate::descriptor::Record) -> Option<(u32, Lasts)>,
        resolve_bytes: impl FnMut(&crate::descriptor::Record) -> Option<u32>,
    ) -> Self {
        let mut out = Self::default();
        let mut indexed_read = |_i: usize, slot: u32| read(slot);
        out.sort_into(count, entries, &mut indexed_read, resolve_constants, allow_bytes, ready, resolve_bytes);
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn sort_into(
        &mut self,
        count: u32,
        entries: &[u32],
        read: &mut impl FnMut(usize, u32) -> TableRecord,
        resolve_constants: bool,
        allow_bytes: bool,
        mut ready: impl FnMut(u32, crate::descriptor::Record) -> Option<(u32, Lasts)>,
        mut resolve_bytes: impl FnMut(&crate::descriptor::Record) -> Option<u32>,
    ) {
        use std::hash::Hasher;
        use crate::tablefill::{CLASS_SHIFT, INDEX};

        let count = count as usize;
        let max_slots = transient_memo_limit();
        self.sorted = 0;
        self.simple = 0;
        self.whole = false;
        let key = &mut self.input;
        key.hash = 0;
        key.count = count;
        key.zero = 0;
        key.staged = 0;
        key.constants = 0;
        key.bytes = 0;
        if count == 0 || count > max_slots || entries.is_empty() || entries.len() > max_slots {
            return;
        }
        key.at[..count].fill(0);
        let mut hash = crate::descriptor::stage::KeyHasher::default();
        hash.write_usize(count);
        let mut seen = 0u64;
        for (i, &e) in entries.iter().enumerate() {
            let slot = (e & INDEX) as usize;
            if slot >= count || seen & (1u64 << slot) != 0 {
                return;
            }
            seen |= 1u64 << slot;
            let shape = e & (INDEX | 3 << CLASS_SHIFT);
            hash.write_u32(shape);
            key.at[slot] = i as u16 + 1;
            key.entries[i] = shape | (Lasts::List as u32) << LASTS_SHIFT;
            match read(i, slot as u32) {
                TableRecord::Missing => {
                    key.records[i] = None;
                    self.simple |= 1u64 << i;
                    hash.write_u8(0);
                }
                TableRecord::Snapshot(words) => {
                    key.records[i] = Some(words);
                    if let Some(zero) = crate::descriptor::static_table_entry(words) {
                        if zero {
                            key.zero |= 1u64 << i;
                            key.entries[i] |= (Own::Place as u32) << OWN_SHIFT;
                        } else {
                            self.simple |= 1u64 << i;
                        }
                    } else if let Some(r) = crate::descriptor::staged_from_words(words) {
                        if allow_bytes && crate::descriptor::stage::carried_bytes(&r).is_some() {
                            if let Some(word) = resolve_bytes(&r) {
                                hash.write_u32(word);
                                key.bytes |= 1u64 << i;
                                key.resolved_words[i] = word;
                                key.entries[i] =
                                    shape | (Lasts::List as u32) << LASTS_SHIFT | (Own::Place as u32) << OWN_SHIFT;
                            } else {
                                self.sorted = i + 1;
                                return;
                            }
                        } else if let Some((word, lasts)) = ready(e, r) {
                            hash.write_u32(word);
                            key.staged |= 1u64 << i;
                            key.resolved_words[i] = word;
                            key.entries[i] = shape | (lasts as u32) << LASTS_SHIFT;
                        } else {
                            self.sorted = i + 1;
                            return;
                        }
                    } else if resolve_constants && crate::descriptor::constant_record(words) {
                        key.constants |= 1u64 << i;
                    } else {
                        self.sorted = i + 1;
                        return;
                    }
                    hash.write_u8(1);
                    for word in words {
                        hash.write_u64(word);
                    }
                }
                TableRecord::Legacy(_) => return,
            }
            self.sorted = i + 1;
        }
        key.hash = hash.finish();
        self.whole = true;
    }

    fn entry(&self, i: usize, title_null: u32, built: &mut Built, changed: &mut bool) -> SortedEntry {
        if i >= self.sorted {
            return SortedEntry::Unread;
        }
        let input = &self.input;
        let record = input.records[i].map_or(TableRecord::Missing, TableRecord::Snapshot);
        if self.simple & (1u64 << i) == 0 {
            return SortedEntry::Read(record);
        }
        let e = built.entries[i];
        let k = (e & crate::tablefill::INDEX) as usize;
        let found = Entry {
            word: title_null,
            owed: false,
            lasts: Lasts::List,
            own: Own::None,
        };
        if let Some(pos) = built.promo_cache.iter().position(|(idx, _)| usize::from(*idx) == k) {
            built.promo_cache.swap_remove(pos);
        }
        *changed |= found.word != built.words[k];
        built.words[k] = found.word;
        built.at[k] = i as u16 + 1;
        built.records[i] = input.records[i];
        built.entries[i] = walked(e, &found);
        SortedEntry::Listed
    }
}

#[derive(Default)]
struct TableMemoProbe {
    frame: u64,
    period: u64,
    hits: u64,
    misses: u64,
    seen: std::collections::HashSet<[u8; 16]>,
}

#[inline(always)]
fn table_memo_probe_enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_table_memo_probe_enabled(&STATE),
    }
}

#[cold]
#[inline(never)]
fn init_table_memo_probe_enabled(state: &std::sync::atomic::AtomicU8) -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ENABLED.get_or_init(|| std::env::var("LARP_TABLE_MEMO_PROBE").is_ok_and(|v| v.trim() == "1"));
    state.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

fn count_table_memo_probe(hash: blake3::Hasher) {
    thread_local! {
        static PROBE: std::cell::RefCell<TableMemoProbe> = Default::default();
    }
    let mut key = [0; 16];
    key.copy_from_slice(&hash.finalize().as_bytes()[..16]);
    let frame = crate::frame::current();
    PROBE.with_borrow_mut(|probe| {
        if probe.frame != frame {
            probe.frame = frame;
            probe.seen.clear();
        }
        let period = frame / 120;
        if probe.period != period {
            if probe.hits + probe.misses != 0 {
                tracing::info!(
                    recorder = ?std::thread::current().id(),
                    first_frame = probe.period * 120,
                    hits = probe.hits,
                    misses = probe.misses,
                    "transient descriptor table memo probe"
                );
            }
            probe.period = period;
            probe.hits = 0;
            probe.misses = 0;
        }
        if probe.seen.insert(key) {
            probe.misses += 1;
        } else {
            probe.hits += 1;
        }
    });
}

#[inline(always)]
fn single_read_stand() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_single_read_stand(&STATE),
    }
}

#[cold]
#[inline(never)]
fn init_single_read_stand(state: &std::sync::atomic::AtomicU8) -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ENABLED.get_or_init(|| std::env::var("LARP_SINGLE_READ_STAND").as_deref() != Ok("0"));
    state.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Group the promotions for one table by entry, keeping the largest reach.
fn table_promo_reaches(promo_cbvs: &[larp_shader::emit::PromoCbv], table_slot: u8) -> Vec<(u32, u64)> {
    let mut reaches: Vec<_> = promo_cbvs.iter()
        .filter(|c| c.table_slot == table_slot)
        .map(|c| (u32::from(c.entry_idx), promoted_reach(c.max_bytes)))
        .collect();
    reaches.sort_unstable_by_key(|&(entry, reach)| (entry, std::cmp::Reverse(reach)));
    reaches.dedup_by_key(|r| r.0);
    reaches
}

/// The word of the table entry if its record carries bytes of
/// the fed heap (`crate::descriptor::stage::carried_bytes`): their place in
/// the heap view (`larp_shader::emit::BYTES_IN_HEAP`), and the list's
/// read of them noted, as for a table's constants ([`table_constants`]):
/// they are complete before the list is closed, and its submission goes
/// behind their copies. No view is made and nothing is held; the word
/// stands while the list does. None for any other record, and for bytes the
/// heap view does not show on 16 bytes (or with no heap view): that entry
/// is a view like any other.
fn bytes_word(list: &HostList, host: &crate::descriptor::host::HostHeap, record: TableRecord) -> Option<u32> {
    let r = record.staged()?;
    bytes_word_record(list, host, &r)
}

fn bytes_word_record(list: &HostList, host: &crate::descriptor::host::HostHeap, r: &crate::descriptor::Record) -> Option<u32> {
    let (at, len) = crate::descriptor::stage::carried_bytes(r)?;
    let units = host.heap_view(at, len)?;
    let copy = crate::heapfeed::copy_holding(at, u64::from(len))?;
    copy.refresh(list, at, u64::from(len), Ask::sized(Who::TableSrv, u64::from(len)));
    Some(larp_shader::emit::BYTES_IN_HEAP | units)
}

/// A list's entry (its index and class) with what a walk found: what its
/// word is ([`Own`]), whether its work is owed again ([`OWED`]) and how long
/// the work done stands ([`Lasts`]).
fn walked(entry: u32, found: &Entry) -> u32 {
    entry & !(3 << OWN_SHIFT | OWED | 3 << LASTS_SHIFT)
        | (found.own as u32) << OWN_SHIFT
        | if found.owed { OWED } else { 0 }
        | (found.lasts as u32) << LASTS_SHIFT
}

impl Built {
    /// Sets `owed` and `owing` by the entries that are [`OWED`].
    fn owe(&mut self) {
        self.owing.clear();
        self.owing.resize(self.words.len().div_ceil(64), 0);
        self.owed = 0;
        for &e in &self.entries {
            if e & OWED != 0 {
                let k = (e & crate::tablefill::INDEX) as usize;
                self.owing[k / 64] |= 1 << (k % 64);
                self.owed += 1;
            }
        }
    }

    /// Whether the entry at slot `k` of the table is owed.
    fn owes(&self, k: u32) -> bool {
        self.owing.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0)
    }
}

/// How long the work of `readable`'s answer stands; with none, it is owed
/// at every read.
fn lasts_of(steady: Option<Steady>) -> Lasts {
    steady.map_or(Lasts::Counts, Steady::lasts)
}

/// What a depth view does with its texture: `DEPTH_READ` if the view
/// writes no plane the format has (the title's read-only flags, with
/// which the host view is made), else `DEPTH_WRITE`
/// (`State::targets_used` notes each).
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

#[cfg(test)]
pub(crate) fn store_provenance_canary_uav(
    list: &HostList,
    view: &View,
    provenance: &larp_shader::emit::StoreProvenance,
) {
    let writes = crate::perf_flags::store_provenance().then(|| provenance.writes_table_buffer(0, 0));
    readable(list, ResourceType::Uav, view, None, writes, None);
    crate::barriers::flush_store_prov_tls_counters();
}

/// `staged`: the staged view the list took for `view`. What its making
/// resolved is used in place of resolving the view again: a buffer view's
/// copy (`crate::descriptor::stage`'s `Answer`), and what a use of a texture
/// view finds it to be (`crate::descriptor::host::TextureUse`: the view a
/// placed one stands for, the host copy, a cast, an alias). What is left
/// here is the list's and the command's: the note of the use, an alias's
/// copy, the cast's read or write, the twin's hold. Returns what a later use
/// of the view in the same list needs ([`Steady`]); none: all of this again.
///
/// A buffer view's copy whose card buffer is the layer's
/// (`Shadow::only_held`: the fed heap, pieces, memory the GPU owns, a
/// buffer object's copy) needs of the list only that it hold the copy
/// (`Shadow::owned_use`), so the answer stands while the list does; of a
/// buffer object's copy, until a write lock on an object opens (the use
/// under an open lock is noted, `crate::bufobj::opened`). Any other copy
/// gets its refresh step, which stands until the list's refreshes are
/// emptied. Shaders' writes through a copy whose writes do not stay are
/// declared at every use.
fn readable_buffer(
    list: &HostList,
    kind: ResourceType,
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    address: u64,
    len: u64,
    writes: Option<bool>,
    writer: Option<crate::heapfeed::StoreWriter<'_>>,
) -> (usize, Option<Steady>) {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat;
    let who = match kind {
        ResourceType::Srv => Who::TableSrv,
        ResourceType::Uav => Who::TableUav,
        ResourceType::Cbv => Who::TableCbv,
        _ => Who::TableOther,
    };
    let mut steady = None;
    #[cfg(feature = "diagnostics")]
    let found;
    #[cfg(not(feature = "diagnostics"))]
    let found = 0usize;
    // Shaders' writes through it stay in the buffer, with nothing to
    // declare: the fed heap. Through any other copy they are declared at
    // every use.
    // Keep non-fed UAV binds owed even when this shader only reads:
    // a later writer can use the same built table and must declare writes.
    // When `p3` tracks GPU writes on the fed heap, a read-only fed UAV
    // bind must likewise stay owed (and not mark `owned_write`) until an
    // actual writing shader records the `p3` exclusion.
    let will_write = kind == ResourceType::Uav && writes.unwrap_or_else(|| STORES.get());
    let p3_tracks = crate::heapfeed::p3::records_gpu_writes();
    let is_judged_by_shader = shadow.fed() && crate::heapfeed::overlaps_cpu_constants(address, len);
    let stays_owed = p3_tracks && !will_write || is_judged_by_shader;
    let declared = kind == ResourceType::Uav && (!shadow.writes_stay() || stays_owed);
    if shadow.only_held() {
        let _first = shadow.owned_use(list, address, len, Ask::sized(who, len));
        steady = match (shadow.uploaded(), declared) {
            (_, true) => None,
            (true, false) => Some(Steady::Object),
            (false, false) => Some(Steady::Held {
                writes: shadow.writes_stay() && !stays_owed,
            }),
        };
        #[cfg(feature = "diagnostics")]
        {
            found = drawstat::BUFFER_OWNED;
            drawstat::add(if _first { drawstat::OWNED_FIRST } else { drawstat::OWNED_AGAIN }, 1);
            drawstat::add(drawstat::OWNED_OBJECT, u64::from(matches!(steady, Some(Steady::Object))));
        }
    } else {
        shadow.refresh(list, address, len, Ask::sized(who, len));
        if !declared {
            steady = Some(Steady::Read);
        }
        #[cfg(feature = "diagnostics")]
        {
            found = drawstat::BUFFER_REFRESH;
            drawstat::add(drawstat::REFRESHES, 1);
        }
    }
    #[cfg(feature = "diagnostics")]
    drawstat::add(drawstat::UNORDERED_DECLARED, u64::from(declared));
    if kind == ResourceType::Uav {
        // A shader that cannot store to buffers leaves the range as
        // the title has it: nothing to find afterwards.
        if will_write {
            shadow.gpu_writes_sized(list, address, len, writer);
        } else {
            if writes.is_some() && STORES.get() {
                crate::barriers::note_store_prov_readonly_uav_bind_skipped();
            }
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
            }
        }
    }
    (found, steady)
}

pub(crate) fn read_sun_texture(list: &HostList, view: &View) {
    readable(list, ResourceType::Srv, view, None, None, None);
}

fn readable(
    list: &HostList,
    kind: ResourceType,
    view: &View,
    staged: Option<&crate::descriptor::stage::Taken>,
    writes: Option<bool>,
    writer: Option<crate::heapfeed::StoreWriter<'_>>,
) -> Option<Steady> {
    readable_view(list, kind, view, staged, writes, writer).steady
}

struct Readied {
    steady: Option<Steady>,
    /// Whether the view shows a texture the list does not name and a send
    /// could write without waiting for the list.
    ///
    /// A view the event registry takes (`crate::texevents::takes`) is not
    /// one: only `SEND_EVENT_TEXTURES` and `SEND_MIP_HANDLES` write its
    /// texture, and they wait for every flight whatever it names. That holds
    /// only while both stay out of `crate::host::send_can_narrow`
    /// (`open_textures_narrow_keeps_named_overlap_and_none_touch_and_unkeyed_sends`).
    /// A placed UAV, and a placed SRV where an object lies but no texture
    /// could be made, are not the registry's and stay untracked.
    untracked_texture: bool,
}

fn shows_texture(view: &View) -> bool {
    const BUFFER: u32 = 1;
    match view {
        View::Shader(resource, _) | View::Unordered(resource, ..) => {
            *resource != 0 && crate::resource::buffer_bytes(*resource as This).is_none()
        }
        View::Placed(_, resource, _) => resource[0] != BUFFER,
        View::Constant(..) | View::Sampler(..) | View::ConsoleSampler(..) => false,
    }
}

fn readable_view(
    list: &HostList,
    kind: ResourceType,
    view: &View,
    staged: Option<&crate::descriptor::stage::Taken>,
    writes: Option<bool>,
    writer: Option<crate::heapfeed::StoreWriter<'_>>,
) -> Readied {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat;
    #[cfg(feature = "diagnostics")]
    let _timed = drawstat::span(drawstat::READABLE, drawstat::READABLE_T);
    #[cfg(feature = "diagnostics")]
    crate::texevents::picked(view);
    #[cfg(feature = "diagnostics")]
    if let View::Shader(resource, _) = view
        && crate::descriptor::host::is_texture_view(view)
    {
        crate::texevents::drawn_object(*resource as crate::object::This);
    }
    // Diagnostics: what the ask found.
    #[cfg(feature = "diagnostics")]
    let mut found = drawstat::OTHER;
    const UNORDERED_ACCESS: u32 = 0x8;
    // A view of nothing: nothing to make readable, now or later.
    if crate::descriptor::stage::of_nothing(view) {
        #[cfg(feature = "diagnostics")]
        drawstat::add(found, 1);
        return Readied { steady: Some(Steady::Any), untracked_texture: false };
    }
    let mut steady = None;
    let mut tracked = false;
    // A texture view's resolution, kept by its staged view.
    let kept = staged.and_then(crate::descriptor::stage::Taken::texture);
    #[cfg(feature = "diagnostics")]
    if let Some(kept) = kept {
        use crate::descriptor::host::texture_check;
        drawstat::add(drawstat::TEXTURE_KEPT, 1);
        texture_check::compare(view, kept);
    }
    let mut registry = false;
    let fresh_placed;
    let placed = match kept {
        Some(kept) => kept.placed.as_deref(),
        None => {
            registry = crate::texevents::takes(view);
            fresh_placed =
                if registry { None } else { crate::descriptor::host::placed_texture_at_object(view, false) };
            fresh_placed.as_ref()
        }
    };
    let view = placed.unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    let fresh;
    let copy = match staged.and_then(crate::descriptor::stage::Taken::answer) {
        Some((resolved, _stamp, _range)) => {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::RESOLVED_STAGED, 1);
                let (shadow, address, len) = resolved;
                let now = crate::descriptor::host::buffer_copy(view);
                resolved_check::compare(
                    Asker::TableView.words(),
                    "the staged view",
                    address,
                    len,
                    _stamp,
                    Some(_range),
                    Some((shadow, address, len)),
                    now.as_ref().map(|(s, a, l)| (&**s, *a, *l)),
                );
            }
            resolved.0.used_again();
            Some(resolved)
        }
        // A view of a texture has no buffer copy.
        None if kept.is_some() => None,
        None => {
            #[cfg(feature = "diagnostics")]
            if crate::descriptor::host::buffer_range(view).is_some_and(|r| r.1 > 0) {
                drawstat::add(drawstat::FINDS + Asker::TableView as usize, 1);
            }
            fresh = crate::descriptor::host::buffer_copy(view);
            fresh.as_ref().map(|(copy, address, len)| (&**copy, *address, *len))
        }
    };
    if let Some((shadow, address, len)) = copy {
        tracked = true;
        let (_found, next_steady) = readable_buffer(list, kind, shadow, address, len, writes, writer);
        #[cfg(feature = "diagnostics")]
        {
            found = _found;
        }
        steady = next_steady;
    }
    #[cfg(feature = "diagnostics")]
    if found == drawstat::OTHER && view.is_buffer() {
        found = drawstat::BUFFER_NONE;
    }
    // A texture view's host side, asked by the uses below that read it
    // (`crate::descriptor::host::TextureSide`) unless it was kept.
    let mut asked = None;
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            #[cfg(feature = "diagnostics")]
            if found == drawstat::OTHER {
                found = drawstat::TEXTURE;
            }
            let this = *resource as This;
            // Its host side: whether it is a view the title placed in
            // another format that is a view of the texture the host writes
            // there (`crate::formatviews`), its host copy, and an alias.
            let side = match kept {
                Some(kept) => &kept.side,
                None => &*asked.insert(crate::descriptor::host::TextureSide::of(view, placed.is_some())),
            };
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::TEXTURE_RESOLVED, u64::from(side.copy.is_some()));
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let alias = side.alias.map(|source| source as This);
            let aliased = alias.is_some_and(|source| crate::texture::alias(list, this, source));
            // Diagnostics: a use of a texture the title fills.
            #[cfg(feature = "diagnostics")]
            if !aliased
                && let Some(copy) = &side.copy
                && copy.title_written()
            {
                crate::texture::used(this);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = aliased;
            if let Some(copy) = &side.copy {
                tracked = true;
                // Read through a view in another format by a command that
                // also writes it (`CS_ScreenProbes_PrefilterRadianceMips`):
                // the command's use of it is the write, as the console
                // reads the memory as it is.
                let written_here = side.cast && CAST_USE.with_borrow_mut(|c| c.read(*resource));
                if !written_here {
                    const SHADER_READ: u32 = 0x40 | 0x80;
                    list.uses(this, copy, SHADER_READ);
                }
                // Read again in the list, the note stands until a texture
                // of the list is written: but a view placed by the title,
                // an alias's copy, and a depth texture (a draw between may
                // write it) are asked at every use.
                const DEPTH_STENCIL: u32 = 0x2;
                if placed.is_none() && alias.is_none() && copy.flags() & DEPTH_STENCIL == 0 {
                    steady = Some(Steady::Texture);
                }
            }
            #[cfg(feature = "diagnostics")]
            if let Some(copy) = &side.copy {
                // SAFETY: a live resource.
                let d = unsafe { copy.texture.GetDesc() };
                crate::skinstat::read(*resource as usize, &d);
                if d.Flags.0 & 7 == 0 {
                    tracing::trace!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "texture read: a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Placed(false, resource, desc), ResourceType::Srv)
            if resource[0] != 1 && crate::mips::is_handle(u64::from(desc[10]) | u64::from(desc[11]) << 32) =>
        {
            steady = Some(Steady::Texture);
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            if found == drawstat::OTHER {
                found = drawstat::TEXTURE_UNORDERED;
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Its host side: its host copy and a depth texture's twin.
            let side = match kept {
                Some(kept) => &kept.side,
                None => &*asked.insert(crate::descriptor::host::TextureSide::of(view, placed.is_some())),
            };
            #[cfg(feature = "diagnostics")]
            if let Some(copy) = &side.copy {
                drawstat::add(drawstat::TEXTURE_RESOLVED, 1);
                // SAFETY: a live resource.
                let d = unsafe { copy.texture.GetDesc() };
                crate::skinstat::written(*resource as usize, &d);
            }
            if let Some(copy) = &side.copy {
                tracked = true;
                list.uses(*resource as This, copy, UNORDERED_ACCESS);
                match &side.twin {
                    // Unordered access to a depth texture is its colour
                    // twin's, which holds what the texture does from the
                    // title's barrier into that layout on
                    // (`HostList::twin_in`).
                    Some(twin) => list.holds_twin(twin),
                    None => CAST_USE.with_borrow_mut(|c| c.wrote(*resource)),
                }
            }
        }
        _ => {}
    }
    #[cfg(feature = "diagnostics")]
    drawstat::add(found, 1);
    Readied { steady, untracked_texture: !tracked && !registry && shows_texture(view) }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        // A ray-tracing structure (dimension 11): its location.
        Some(View::Shader(0, Some(d))) if d[1] == 11 => {
            format!("structure at {:#x}", u64::from(d[4]) | u64::from(d[5]) << 32)
        }
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // Read through the kernel, not in place.
            let mut bytes = [0u8; 16];
            crate::host::read_into(*address as *const u8, &mut bytes);
            let v: [f32; 4] = std::array::from_fn(|i| f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap_or_default()));
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// What one draw or dispatch does with textures it may also read through
/// a view in another format ([`CAST_USE`]).
struct CastUse {
    written: Vec<usize>,
    /// Diagnostics: those read through such a view, and whether one is
    /// both (counted, `crate::formatviews::both_ways`).
    #[cfg(feature = "diagnostics")]
    read: Vec<usize>,
    #[cfg(feature = "diagnostics")]
    both: bool,
}

impl CastUse {
    fn clear(&mut self) {
        self.written.clear();
        #[cfg(feature = "diagnostics")]
        {
            self.read.clear();
            self.both = false;
        }
    }

    /// The command reads `texture` through a view in another format:
    /// whether it moved it to unordered access already.
    fn read(&mut self, texture: usize) -> bool {
        let written = self.written.contains(&texture);
        #[cfg(feature = "diagnostics")]
        {
            self.read.push(texture);
            self.both |= written;
        }
        written
    }

    /// The command moves `texture` to unordered access.
    fn wrote(&mut self, texture: usize) {
        self.written.push(texture);
        #[cfg(feature = "diagnostics")]
        if !self.read.is_empty() && self.read.contains(&texture) {
            self.both = true;
        }
    }
}

fn map_topology(topology: u32) -> i32 {
    let host = match topology {
        RECTANGLES => 4,
        TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
            once!(topology, "topology: a console topology is drawn as a triangle list");
            4
        }
        t => t,
    };
    host as i32
}

fn emit_topology_dedup(list: &HostList, sent: &mut Sent, topology: u32) {
    if list.refuse_graphics_on_compute(crate::queues::FALLBACK_GFX_ROOT) {
        return;
    }
    let host = map_topology(topology);
    if let Some(fast) = sent.fast_mut()
        && !fast.check_and_update_topology(host)
    {
        return;
    }
    // SAFETY: an open list.
    unsafe { list.resource_free_commands().IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host)) };
}

fn emit_targets_dedup(
    list: &HostList,
    sent: &mut Sent,
    rtvs: &[D3D12_CPU_DESCRIPTOR_HANDLE],
    dsv: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    rtv_keys: &[v2_bind::OmTargetKey],
    dsv_key: Option<v2_bind::OmDepthKey>,
    cacheable: bool,
) {
    if list.refuse_graphics_on_compute(crate::queues::FALLBACK_GFX_ROOT) {
        return;
    }
    if let Some(fast) = sent.fast_mut() {
        if cacheable && rtvs.len() <= v2_bind::MAX_RTVS && rtv_keys.len() == rtvs.len() {
            if !fast.check_and_update_om(rtv_keys, dsv_key) {
                return;
            }
        } else {
            fast.clear_om();
        }
    }
    // SAFETY: an open list and live descriptor handles.
    unsafe {
        list.list().OMSetRenderTargets(
            rtvs.len() as u32,
            (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
            false,
            dsv.as_ref().map(std::ptr::from_ref),
        )
    };
}

fn f32_array_eq<const N: usize>(a: &[f32; N], b: &[f32; N]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn viewports_eq(a: &[D3D12_VIEWPORT], b: &[D3D12_VIEWPORT]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.TopLeftX.to_bits() == y.TopLeftX.to_bits()
                && x.TopLeftY.to_bits() == y.TopLeftY.to_bits()
                && x.Width.to_bits() == y.Width.to_bits()
                && x.Height.to_bits() == y.Height.to_bits()
                && x.MinDepth.to_bits() == y.MinDepth.to_bits()
                && x.MaxDepth.to_bits() == y.MaxDepth.to_bits()
        })
}

fn rects_eq(a: &[RECT], b: &[RECT]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.left == y.left && x.top == y.top && x.right == y.right && x.bottom == y.bottom)
}

pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    if list.refuse_graphics_on_compute(crate::queues::FALLBACK_GFX_ROOT) {
        return;
    }
    // SAFETY: an open list.
    unsafe { list.resource_free_commands().RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    if list.refuse_graphics_on_compute(crate::queues::FALLBACK_GFX_ROOT) {
        return;
    }
    // SAFETY: an open list.
    unsafe { list.resource_free_commands().RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    if list.refuse_graphics_on_compute(crate::queues::FALLBACK_GFX_ROOT) {
        return;
    }
    // SAFETY: an open list.
    unsafe { list.resource_free_commands().OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    if list.refuse_graphics_on_compute(crate::queues::FALLBACK_GFX_ROOT) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.resource_free_commands().OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    if list.refuse_graphics_on_compute(crate::queues::FALLBACK_GFX_ROOT) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds()) {
        // SAFETY: an open list7 (inherits CommandList1) on a device that supports depth bounds.
        unsafe { list.list7().OMSetDepthBounds(min, max) };
    }
}

#[cfg(test)]
mod heap_pass_tests {
    use super::*;

    #[test]
    fn watch_index_matches_linear_across_tiers_and_edges() {
        let mut idx = WatchIndex::default();
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        // Explicit edge cases: 0, 1, touching boundaries, tier boundaries, u64::MAX.
        let edges: [(u64, u64); 10] = [
            (0, 1),
            (0, WATCH_SMALL_MAX),
            (0, WATCH_SMALL_MAX + 1),
            (100, 100),
            (1000, 1000 + WATCH_MED_MAX),
            (1000, 1000 + WATCH_MED_MAX + 1),
            (u64::MAX - 10, u64::MAX),
            (u64::MAX - WATCH_SMALL_MAX, u64::MAX),
            (500, 600),
            (600, 700),
        ];
        for (slot, &w) in edges.iter().enumerate() {
            idx.insert(w, slot as u32);
        }

        // Insert 2,000 random watches across all 3 tiers.
        let mut active: Vec<(u32, (u64, u64))> = Vec::new();
        for slot in 10..2010u32 {
            let base = (next() % 100_000_000) & !0xfff;
            let len = match next() % 3 {
                0 => (next() % WATCH_SMALL_MAX).max(1),
                1 => WATCH_SMALL_MAX + 1 + (next() % (WATCH_MED_MAX - WATCH_SMALL_MAX)),
                _ => WATCH_MED_MAX + 1 + (next() % (8 * 1024 * 1024)),
            };
            let w = (base, base.saturating_add(len));
            idx.insert(w, slot);
            active.push((slot, w));
        }

        // Remove 500 of them to verify removal across tiers.
        for (slot, w) in active.drain(..500) {
            idx.remove(w, slot);
        }

        // Test 100 random multi-interval change sets + edge change sets.
        let edge_changes: Vec<Vec<(u64, u64)>> = vec![
            vec![(0, 0)],
            vec![(0, 1)],
            vec![(100, 100)],
            vec![(599, 600)],
            vec![(600, 601)],
            vec![(u64::MAX - 1, u64::MAX)],
            vec![(u64::MAX, u64::MAX)],
        ];
        for raw in edge_changes {
            let chg = joined(raw);
            let mut fast = Vec::new();
            let mut slow = Vec::new();
            idx.collect_meeting(&chg, &mut fast);
            idx.collect_meeting_linear(&chg, &mut slow);
            fast.sort_unstable();
            fast.dedup();
            slow.sort_unstable();
            slow.dedup();
            assert_eq!(fast, slow, "mismatch on edge change {chg:?}");
        }

        for _ in 0..100 {
            let n = (next() % 12) + 1;
            let mut raw = Vec::with_capacity(n as usize);
            for _ in 0..n {
                let s = (next() % 100_000_000) & !0xfff;
                let l = (next() % (2 * 1024 * 1024)).max(1);
                raw.push((s, s.saturating_add(l)));
            }
            let chg = joined(raw);
            let mut fast = Vec::new();
            let mut slow = Vec::new();
            idx.collect_meeting(&chg, &mut fast);
            idx.collect_meeting_linear(&chg, &mut slow);
            fast.sort_unstable();
            fast.dedup();
            slow.sort_unstable();
            slow.dedup();
            assert_eq!(fast, slow);
        }
    }

    #[test]
    fn watch_slots_transitions_and_dedup() {
        let mut s = WatchSlots::One(7);
        s.insert(7);
        let mut out = Vec::new();
        s.extend_to(&mut out);
        assert_eq!(out, vec![7]);

        s.insert(12);
        s.insert(12);
        s.insert(99);
        out.clear();
        s.extend_to(&mut out);
        out.sort_unstable();
        assert_eq!(out, vec![7, 12, 99]);

        assert!(!s.remove(12));
        assert!(!s.remove(99));
        // Shrunk back to One(7)
        assert!(matches!(s, WatchSlots::One(7)));
        assert!(!s.remove(42));
        assert!(s.remove(7));
    }
}

fn advance_hud_radar_group(
    current: u8,
    stencil_quad: bool,
    stencil_radar: bool,
    minimap: bool,
    stat_badge: bool,
) -> (u8, bool) {
    if stencil_quad {
        let next = u8::from(stencil_radar);
        return (next, next != 0);
    }
    if minimap {
        return (2, true);
    }
    if stat_badge {
        return (0, false);
    }
    (current, current != 0)
}

fn cbv_snapshot_len(declared: u64) -> Option<usize> {
    let len = declared.min(4096) as usize;
    (len > 0).then_some(len)
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_cbv_snapshot_reads_no_further_than_its_declared_view() {
        assert_eq!(super::cbv_snapshot_len(0), None);
        assert_eq!(super::cbv_snapshot_len(16), Some(16));
        assert_eq!(super::cbv_snapshot_len(63), Some(63));
        assert_eq!(super::cbv_snapshot_len(256), Some(256));
        assert_eq!(super::cbv_snapshot_len(4096), Some(4096));
        assert_eq!(super::cbv_snapshot_len(1 << 20), Some(4096));
    }

    use super::*;

    #[test]
    fn hud_radar_group_excludes_trailing_stat_bar_heart_icon() {
        let mut group = 0u8;
        let mut step = |stencil_quad, stencil_radar, minimap, stat_badge| {
            let (next, in_radar) =
                advance_hud_radar_group(group, stencil_quad, stencil_radar, minimap, stat_badge);
            group = next;
            in_radar
        };
        assert!(step(true, true, false, false));
        assert!(step(false, false, false, false));
        assert!(step(false, false, false, false));
        assert!(step(false, false, true, false));
        assert!(step(false, false, false, false));
        assert!(!step(false, false, false, true));
        assert!(!step(false, false, false, false));
        assert!(!step(true, false, false, false));
        assert_eq!(group, 0);
    }

    #[test]
    fn the_radar_group_starts_at_its_stencil_quad_and_ends_at_another() {
        assert_eq!(advance_hud_radar_group(0, true, true, false, false), (1, true));
        assert_eq!(advance_hud_radar_group(1, false, false, true, false), (2, true));
        assert_eq!(advance_hud_radar_group(2, false, false, false, false), (2, true));
        assert_eq!(advance_hud_radar_group(2, true, false, false, false), (0, false));
        assert_eq!(advance_hud_radar_group(2, true, true, false, true), (1, true));
        assert_eq!(advance_hud_radar_group(0, false, false, true, true), (2, true));
        assert_eq!(advance_hud_radar_group(0, false, false, false, false), (0, false));
    }

    #[repr(transparent)]
    pub struct TestAgilityPath(*const u8);
    // SAFETY: points to a static NUL-terminated ASCII string.
    unsafe impl Sync for TestAgilityPath {}

    #[unsafe(no_mangle)]
    #[used]
    pub static D3D12SDKVersion: u32 = 621;

    #[unsafe(no_mangle)]
    #[used]
    pub static D3D12SDKPath: TestAgilityPath = TestAgilityPath(c".\\D3D12\\".as_ptr().cast());

    #[test]
    fn table_constants_return_the_full_resource_width() {
        let Some(gpu) = crate::host::host() else {
            assert!(std::env::var_os("LARP_TEST_REQUIRE_GPU").is_none(), "no D3D12 device");
            eprintln!("skip: no D3D12 device");
            return;
        };
        let list = gpu.new_list().expect("host command list");
        let host = crate::descriptor::host::HostHeap::new(false, 32).expect("host view heap");
        let mut memo = Memo::default();
        let data = [42u32; 16];
        let address = data.as_ptr() as u64;
        for min_reach in [0, 0, 512] {
            let Some(Constants::At((buffer, width), offset, bytes, ConstantSource::Scratch)) =
                table_constants(&list, &host, &mut memo, address, 64, min_reach)
            else {
                panic!("expected scratch constants");
            };
            assert_eq!(width.to_le_bytes(), buffer_width(&buffer).to_le_bytes());
            assert!(width > offset + bytes);
        }
        let (buffer, _) = gpu.upload_buffer(crate::hostmem::Pool::Bind, 4096).unwrap();
        let shadow = Shadow::pieces(buffer, 0, 1024);
        assert_eq!(shadow.resource_width().to_le_bytes(), buffer_width(&shadow.buffer).to_le_bytes());
    }

    #[test]
    fn list_entry_reuses_constant_slots_only_when_nullness_matches() {
        let Some(gpu) = crate::host::host() else {
            eprintln!("skip: no D3D12 adapter available");
            return;
        };
        let list = gpu.new_list().expect("host command list");
        let host = crate::descriptor::host::HostHeap::new(false, 32).expect("host view heap");
        let heap_key = std::ptr::from_ref(&host) as usize;
        let mut state = State::default();
        let data = [42u32; 16];
        let address = data.as_ptr() as u64;

        #[repr(align(32))]
        struct Record([u32; 8]);
        let mut record = Record([0; 8]);
        let handle = (&raw mut record.0) as u64;
        let mut resolve = |address: u64, size, kept| {
            let desc = [address as u32, (address >> 32) as u32, size, 0];
            crate::descriptor::create_cbv(std::ptr::null_mut(), &desc, handle);
            let input = TableRecord::read(handle, true, true);
            state
                .list_entry(&list, input, &host, heap_key, false, ResourceType::Cbv, true, kept, 0, ScratchCbvMemo::None, None)
                .expect("constant slot")
        };

        let (zero, promo) = resolve(0, 64, None);
        assert!(matches!(promo, PromoUpdate::Set(BuiltPromo::Zero)));
        let (kept_zero, promo) = resolve(address, 0, Some((zero.own, zero.word)));
        assert_eq!(kept_zero.word, zero.word);
        assert!(matches!(promo, PromoUpdate::Keep));

        let (live, promo) = resolve(address, 64, Some((kept_zero.own, kept_zero.word)));
        assert_ne!(live.word, zero.word);
        assert!(matches!(promo, PromoUpdate::Set(BuiltPromo::At(_))));
        let (kept_live, promo) = resolve(address, 64, Some((live.own, live.word)));
        assert_eq!(kept_live.word, live.word);
        assert!(matches!(promo, PromoUpdate::Keep));

        let (zero_again, promo) = resolve(address, 0, Some((kept_live.own, kept_live.word)));
        assert_eq!(zero_again.word, zero.word);
        assert!(matches!(promo, PromoUpdate::Set(BuiltPromo::Zero)));
    }

    #[test]
    fn a_view_heap_made_again_at_the_same_address_is_bound_again() {
        let mut state = State::default();
        state.heaps = [7, 9];
        state.view_heap_id = 1;
        state.host_heaps = state.heaps;
        state.host_view_heap_id = state.view_heap_id;
        assert!(state.heaps_bound());
        state.view_heap_id = 2;
        assert!(!state.heaps_bound(), "same title address, new host heap: SetDescriptorHeaps must run again");
        state.host_view_heap_id = state.view_heap_id;
        assert!(state.heaps_bound());
        state.set_heaps(&[]);
        assert!(!state.heaps_bound());
    }

    #[test]
    fn a_part_after_a_cut_stays_unopened_until_its_first_draw_needs_fixed_state() {
        let host = crate::host::host().expect("a D3D12 device");
        let part = |alloc_kind| {
            let list = host.new_closed_list_for(alloc_kind).expect("a host list");
            list.begin_title();
            list
        };
        let list = part(crate::allocators::DIRECT);
        let mut state = State::default();
        state.cache_topology(4);
        state.cache_blend_factor(Some(&[0.5; 4]));
        state.replay(&list);
        state.set_topology(&list, 5);
        state.set_stencil_ref(&list, 3);
        state.set_depth_bounds(&list, 0.25, 0.5);
        state.set_scissors(&list, &[RECT { left: 0, top: 0, right: 8, bottom: 8 }]);
        assert!(state.fixed_state_owed && list.unopened());
        assert_eq!((state.topology, state.stencil, state.depth_bounds), (5, Some(3), Some([0.25, 0.5])));
        state.set_fixed_state(&list);
        assert!(!state.fixed_state_owed && !list.unopened());
        list.close();

        let compute = part(crate::allocators::COMPUTE);
        state.replay(&compute);
        assert!(!state.fixed_state_owed && compute.unopened());
        compute.close();
    }

    #[test]
    fn a_plane_pass_that_kept_the_heaps_leaves_them_bound_for_the_next_bind() {
        let Some(host) = crate::host::host() else {
            eprintln!("skip: no D3D12 adapter available");
            return;
        };
        let heap = crate::perf_flags::with_forced(crate::perf_flags::PLANE_MAIN_HEAP, true, || {
            crate::descriptor::host::HostHeap::new(false, 64)
        })
        .expect("a host view heap");
        let ring = heap.plane_ring().expect("plane views in the heap");
        let list = host.new_list().expect("a host list");
        let mut state = State::default();
        state.host_heaps = [7, 9];
        state.host_roots = [2, 3];
        state.host_pipeline = 5;
        list.note_views_bound(Some(ring.clone()));
        state.set_again_with(&list, true);
        assert_eq!(state.host_heaps, [7, 9]);
        assert_eq!((state.host_roots, state.host_pipeline), ([0, 0], 0));
        assert!(list.bound_ring().is_some_and(|bound| std::sync::Arc::ptr_eq(&bound, &ring)));
        state.set_again_with(&list, false);
        assert_eq!(state.host_heaps, [0, 0]);
        assert!(list.bound_ring().is_none());
        unsafe { list.list().Close() }.expect("close");
    }

    #[test]
    fn set_again_with_on_compute_list_skips_graphics_replay() {
        let Some(host) = crate::host::host() else {
            eprintln!("skip: no D3D12 adapter available");
            return;
        };
        let list = host.new_list_for(crate::allocators::COMPUTE).expect("a compute host list");
        assert!(list.is_compute());
        let before = crate::queues::compute_fallback_direct_counts()[crate::queues::FALLBACK_GFX_ROOT];
        let mut state = State::default();
        state.host_heaps = [7, 9];
        state.host_roots = [2, 3];
        state.host_pipeline = 5;
        state.topology_set = true;
        state.topology = 4;
        state.targets_set = true;
        state.viewports.push(D3D12_VIEWPORT {
            Width: 64.0,
            Height: 64.0,
            MaxDepth: 1.0,
            ..Default::default()
        });
        state.scissors.push(RECT { left: 0, top: 0, right: 64, bottom: 64 });
        state.blend = Some([1.0; 4]);
        state.stencil = Some(1);
        state.depth_bounds = Some([0.0, 1.0]);
        state.set_again_with(&list, true);
        assert_eq!(state.host_heaps, [7, 9]);
        assert_eq!((state.host_roots, state.host_pipeline), ([0, 0], 0));
        assert!(state.input_vertex.is_none());
        assert!(state.input_index.is_none());
        state.replay(&list);
        assert_eq!(state.host_heaps, [0, 0]);
        let after = crate::queues::compute_fallback_direct_counts()[crate::queues::FALLBACK_GFX_ROOT];
        assert_eq!(after, before, "COMPUTE replay must not emit or fall back on graphics-only setters");
        unsafe { list.list().Close() }.expect("close compute list without invalid-API error");
        list.release();
    }

    fn bind_test_root(device: &ID3D12Device) -> ID3D12RootSignature {
        let descriptor = |kind| D3D12_ROOT_PARAMETER {
            ParameterType: kind,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let params = [
            descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV),
            descriptor(D3D12_ROOT_PARAMETER_TYPE_CBV),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 1, RegisterSpace: 0, Num32BitValues: 4 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
            ..Default::default()
        };
        let mut blob = None;
        // SAFETY: the description and root parameters live through serialization.
        unsafe { D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None) }
            .expect("serialize the test root signature");
        let blob = blob.expect("serialized root signature");
        // SAFETY: the blob owns the bytes through CreateRootSignature.
        unsafe {
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            device.CreateRootSignature(0, bytes).expect("test root signature")
        }
    }

    fn bind_test_args(state: &mut State, list: &HostList, compute: bool, address: u64, words: &[u32; 4]) {
        // SAFETY: the list has the test root signature bound; the buffer remains live.
        unsafe {
            state.sent.set(list, compute, 0, Arg::Srv, address);
            state.sent.set(list, compute, 1, Arg::Cbv, address);
            state.sent.constants(list, compute, 2, words);
        }
    }

    #[test]
    fn a_draw_after_the_interface_replay_lands_in_the_title_s_target() {
        let name = concat!(module_path!(), "::a_draw_after_the_interface_replay_lands_in_the_title_s_target");
        crate::cardmem::isolated_gpu_test_env(name, None, &[("LARP_FG_UI_ALPHA", Some("1"))], || {
            use crate::test_images::{Composite, assert_close, filled, over, premultiplied_interface, read};
            const SIZE: [u32; 2] = [48, 40];
            let scene = |x: u32, y: u32| [(x * 4) as u8, (y * 6) as u8, 90, 255];
            let _dedup = v2_bind::BindDedupOverride::new(true);
            let host = crate::host::host().unwrap();
            let shown = crate::hudless::tests::settled_target(SIZE);
            let list = host.new_list().unwrap();
            let readable = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
            let rgba = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
            let interface =
                filled(host, &list, rgba, SIZE, D3D12_RESOURCE_FLAG_NONE, readable, premultiplied_interface);
            let composite = Composite::of(host, &interface, SIZE);
            shown.fill(host, &list, scene);
            let mut view = [0u64; 14];
            let handle = view.as_mut_ptr() as u64;
            crate::descriptor::create_rtv(std::ptr::null(), shown.this(), std::ptr::null(), handle);
            let mut state = State::default();
            let replay = crate::hudless::before_target_draw(
                &list,
                shown.this(),
                &crate::hudless::tests::interface_composite(),
                true,
            )
            .expect("the composite is replayed");
            shown.drawn(&list, || {
                composite.bind(&list);
                state.set_targets(&list, &[handle], 0);
                composite.draw(&list);
                assert!(replay.finish(&list, true, || composite.draw(&list)));
                state.targets_moved();
                composite.draw(&list);
            });
            let picture = shown.read(host, &list);
            list.close();
            host.execute(&[&list]);
            let crate::hudless::Hud::Drawn(captured) = crate::hudless::hud_of(&shown.host.texture) else {
                panic!("no interface was captured")
            };
            let list = host.new_list().unwrap();
            let captured = read(host, &list, &captured, readable);
            list.close();
            host.execute(&[&list]);
            assert_close(&captured.texels::<4>(), |x, y| premultiplied_interface(x, y).map(f32::from), 0.0);
            let twice = |x, y| {
                let interface = premultiplied_interface(x, y);
                over(interface, over(interface, scene(x, y).map(f32::from)))
            };
            assert_close(&picture.texels::<4>(), twice, 1.5);
        });
    }

    pub(super) fn captured_then(record: impl FnOnce(&mut State, &HostList, [u64; 2], u64)) -> crate::hudless::Hud {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D32_FLOAT;
        const SIZE: [u32; 2] = [48, 40];
        let host = crate::host::host().unwrap();
        let shown = crate::hudless::tests::settled_target(SIZE);
        let other = crate::test_images::TitleTarget::new(SIZE);
        let depth = crate::test_images::TitleTarget::of(DXGI_FORMAT_D32_FLOAT, SIZE, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        let mut views = [[0u64; 14]; 3];
        let [presented, elsewhere, behind] = views.each_mut().map(|view| view.as_mut_ptr() as u64);
        crate::descriptor::create_rtv(std::ptr::null(), shown.this(), std::ptr::null(), presented);
        crate::descriptor::create_rtv(std::ptr::null(), other.this(), std::ptr::null(), elsewhere);
        crate::descriptor::create_dsv(std::ptr::null(), depth.this(), std::ptr::null(), behind);
        let list = host.new_list().unwrap();
        let composite = crate::hudless::tests::interface_composite();
        let replay = crate::hudless::before_target_draw(&list, shown.this(), &composite, true).expect("a replay");
        let mut state = State::default();
        shown.drawn(&list, || {
            state.set_targets(&list, &[presented], 0);
            assert!(replay.finish(&list, true, || {}));
            state.targets_moved();
        });
        record(&mut state, &list, [presented, elsewhere], behind);
        list.close();
        host.execute(&[&list]);
        unsafe { host.device.GetDeviceRemovedReason() }.expect("device removed");
        let hud = crate::hudless::hud_of(&shown.host.texture);
        crate::hudless::presented(&shown.host.texture);
        hud
    }

    #[test]
    fn any_later_draw_into_the_presented_target_leaves_the_interface_unknown() {
        let name = concat!(module_path!(), "::any_later_draw_into_the_presented_target_leaves_the_interface_unknown");
        crate::cardmem::isolated_gpu_test_env(name, None, &[("LARP_FG_UI_ALPHA", Some("1"))], || {
            use crate::hudless::Hud;
            type Record = fn(&mut State, &HostList);
            let draws: [(&str, Record); 7] = [
                ("draw", |state, list| state.draw(list, 3, 1, 0, 0)),
                ("indexed", |state, list| state.draw_indexed(list, 3, 1, 0, 0, 0)),
                ("mesh", |state, list| state.dispatch_mesh(list, [1, 1, 1])),
                ("indirect draw", |state, list| _ = state.execute_indirect(list, (0, 16, 1), 0, None)),
                ("indirect indexed", |state, list| _ = state.execute_indirect(list, (1, 20, 1), 0, None)),
                ("indirect mesh", |state, list| _ = state.execute_indirect(list, (10, 12, 1), 0, None)),
                ("indirect counted", |state, list| _ = state.execute_indirect(list, (0, 16, 4), 0, Some(0))),
            ];
            for (what, draw) in draws {
                let into = |bound: fn([u64; 2]) -> Vec<u64>, with_depth: bool| {
                    captured_then(|state, list, colours, depth| {
                        state.set_targets(list, &bound(colours), if with_depth { depth } else { 0 });
                        assert_eq!(state.depth != 0, with_depth, "{what}");
                        draw(state, list);
                    })
                };
                let hidden = |hud: Hud| {
                    let host = crate::host::host().unwrap();
                    let list = host.new_list().unwrap();
                    let format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
                    let state = D3D12_RESOURCE_STATE_RENDER_TARGET;
                    let back = crate::test_images::texture(format, [48, 40], D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, state);
                    let unknown = matches!(hud, Hud::Unknown);
                    let opened = crate::ui_coverage::open(host, &list, &back, format, [48, 40], hud).is_some();
                    list.close();
                    assert_ne!(unknown, opened);
                    unknown
                };
                assert!(hidden(into(|[shown, _]| vec![shown], false)), "{what}: alone");
                assert!(hidden(into(|[shown, _]| vec![shown], true)), "{what}: with depth");
                assert!(hidden(into(|[shown, other]| vec![other, shown], false)), "{what}: with another target");
                assert!(!hidden(into(|[_, other]| vec![other], true)), "{what}: into another target alone");
            }
            let compute = captured_then(|state, list, _, _| _ = state.execute_indirect(list, (2, 12, 1), 0, None));
            assert!(matches!(compute, Hud::Drawn(_)), "a dispatch draws nothing");
        });
    }

    #[test]
    #[ignore = "requires D3D12"]
    fn v2_bind_dedup_invalidates_on_reset_and_foreign_calls() {
        const { assert!(!std::mem::needs_drop::<v2_bind::FastSent>()) };
        let gpu = crate::host::host().expect("D3D12 adapter");
        let root = bind_test_root(&gpu.device);
        let (buffer, _) = gpu.upload_buffer(crate::hostmem::Pool::Bind, 4096).expect("a host buffer");
        let address = unsafe { buffer.GetGPUVirtualAddress() };
        let words = [1, 2, 3, 4];
        let set_roots = |list: &HostList| unsafe {
            list.list().SetGraphicsRootSignature(&root);
            list.list().SetComputeRootSignature(&root);
        };
        let elisions = |state: &State| state.sent.fast.as_ref().unwrap().elisions;

        for fast in [false, true] {
            let _mode = v2_bind::BindDedupOverride::new(fast);
            let list = gpu.new_list().expect("host command list");
            set_roots(&list);
            let mut state = State::default();
            bind_test_args(&mut state, &list, false, address, &words);
            bind_test_args(&mut state, &list, true, address, &words);
            state.set_targets(&list, &[], 0);
            state.set_topology(&list, 4);

            if !fast {
                bind_test_args(&mut state, &list, false, address, &words);
                assert!(state.sent.fast.is_none());
                assert_eq!(state.sent.current_cbv(&list, false, 1), Some(address));
                state.after_foreign(&list);
                assert_eq!(state.sent.current_cbv(&list, false, 1), None);
                unsafe { list.list().Close() }.expect("close the legacy list");
                list.release();
                continue;
            }

            let storage = std::ptr::from_ref(&**state.sent.fast.as_ref().unwrap());
            for _ in 0..256 {
                bind_test_args(&mut state, &list, false, address, &words);
                state.set_targets(&list, &[], 0);
                state.set_topology(&list, 4);
            }
            assert_eq!(elisions(&state), v2_bind::Elisions { slots: 512, constants: 256, om: 256, topology: 256 });
            assert_eq!(std::ptr::from_ref(&**state.sent.fast.as_ref().unwrap()), storage);
            assert!(state.sent.had.iter().all(Vec::is_empty));

            // Scratch RTV/DSV handles reused in place for different content keys must never elide.
            let rt_desc = D3D12_RENDER_TARGET_VIEW_DESC {
                Format: DXGI_FORMAT(28),
                ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                ..Default::default()
            };
            let scratch_rtv = gpu.rtv(0, None, Some(&rt_desc));
            let key_a = v2_bind::OmTargetKey { host_resource: 0x1000, bounds: (64, 64), described: 1, desc: [28, 4, 0, 0, 0, 0] };
            let key_b = v2_bind::OmTargetKey { host_resource: 0x2000, bounds: (64, 64), described: 1, desc: [28, 4, 0, 0, 0, 0] };
            let key_a_mip1 = v2_bind::OmTargetKey { desc: [28, 4, 1, 0, 0, 0], ..key_a };
            let before_om = elisions(&state).om;
            emit_targets_dedup(&list, &mut state.sent, &[scratch_rtv], None, &[key_a], None, true);
            assert_eq!(elisions(&state).om, before_om, "first bind of key_a must emit");
            emit_targets_dedup(&list, &mut state.sent, &[scratch_rtv], None, &[key_a], None, true);
            assert_eq!(elisions(&state).om, before_om + 1, "identical content key elides");
            emit_targets_dedup(&list, &mut state.sent, &[scratch_rtv], None, &[key_b], None, true);
            assert_eq!(elisions(&state).om, before_om + 1, "different texture at same scratch handle must emit");
            emit_targets_dedup(&list, &mut state.sent, &[scratch_rtv], None, &[key_a_mip1], None, true);
            assert_eq!(elisions(&state).om, before_om + 1, "different mip at same scratch handle must emit");
            state.set_targets(&list, &[], 0);

            let before = elisions(&state);
            state.host_compute_lost();
            assert_eq!(state.sent.current_cbv(&list, true, 1), None);
            assert_eq!(state.sent.current_cbv(&list, false, 1), Some(address));
            set_roots(&list);
            bind_test_args(&mut state, &list, true, address, &words);
            assert_eq!(elisions(&state), before, "compute bindings must be sent again");

            unsafe {
                list.list().SetGraphicsRootSignature(None::<&ID3D12RootSignature>);
                list.resource_free_commands().IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(2));
            }
            state.after_foreign(&list);
            assert_eq!(elisions(&state), before, "targets and topology must be restored");
            assert_eq!(state.sent.current_cbv(&list, false, 1), None);
            set_roots(&list);
            bind_test_args(&mut state, &list, false, address, &words);
            assert_eq!(elisions(&state), before, "graphics bindings must be sent again");

            let continuation = gpu.new_list().expect("host command list after a cut");
            state.replay(&continuation);
            assert_eq!(elisions(&state), before, "a fresh list needs fixed-function state");
            set_roots(&continuation);
            bind_test_args(&mut state, &continuation, false, address, &words);
            assert_eq!(elisions(&state), before, "a fresh list needs root arguments");
            continuation.close();
            continuation.reset();
            state.reset(std::ptr::null());
            set_roots(&continuation);
            bind_test_args(&mut state, &continuation, false, address, &words);
            state.set_targets(&continuation, &[], 0);
            state.set_topology(&continuation, 4);
            assert_eq!(elisions(&state), before, "reset clears every host bind cache");

            for recorded in [list, continuation] {
                unsafe { recorded.list().Close() }.expect("close the host list");
                recorded.release();
            }
        }
    }

    #[test]
    #[ignore = "requires D3D12 8-thread benchmark"]
    fn bind_desc_8thread_d3d12_bench() {
        use crate::descriptor::{self, host::{By, HostHeap}, stage};
        use std::sync::{Barrier, atomic::AtomicBool};
        use std::time::Instant;

        const WORKERS: usize = 8;
        const DRAWS: u64 = 4000;
        let _desc_mode = descriptor::v2_fast::DescFastOverride::use_env();
        let _bind_mode = v2_bind::BindDedupOverride::use_env();
        let gpu = crate::host::host().expect("D3D12 adapter");
        let heap = HostHeap::new(false, WORKERS as u32).expect("shader-visible host heap");
        let root = bind_test_root(&gpu.device);
        let (buffer, _) = gpu.upload_buffer(crate::hostmem::Pool::Bind, 4096).expect("a host buffer");
        let base = unsafe { buffer.GetGPUVirtualAddress() };
        // SAFETY: plain heap and null RTV creation. The descriptor stays
        // in its own heap for the duration of the recordings.
        let rtv_heap: ID3D12DescriptorHeap = unsafe {
            gpu.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                ..Default::default()
            })
        }.expect("RTV heap");
        let rtv = unsafe { rtv_heap.GetCPUDescriptorHandleForHeapStart() };
        unsafe {
            gpu.device.CreateRenderTargetView(
                None::<&ID3D12Resource>,
                Some(&D3D12_RENDER_TARGET_VIEW_DESC {
                    Format: DXGI_FORMAT(28),
                    ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                    ..Default::default()
                }),
                rtv,
            );
        }

        #[repr(align(32))]
        struct Record([u32; 8]);
        let mut written = Record([0; 8]);
        let shared = (&raw mut written.0) as u64;
        descriptor::test_write_uniform_record(shared, 0);
        let ready = Barrier::new(WORKERS + 2);
        let done = AtomicBool::new(false);

        let (wall, samples) = std::thread::scope(|scope| {
            let (ready, done) = (&ready, &done);
            let writer = scope.spawn(move || {
                ready.wait();
                let mut generation = 0u32;
                while !done.load(Ordering::Acquire) {
                    generation = generation.wrapping_add(1);
                    let at = 0xFA10_0000_0000_0000 + u64::from(generation % 1024);
                    stage::placed_texture_changed(at);
                    descriptor::test_write_uniform_record(shared, generation);
                }
            });

            let mut workers = Vec::with_capacity(WORKERS);
            for worker in 0..WORKERS {
                let (root, heap) = (&root, &heap);
                workers.push(scope.spawn(move || {
                    ready.wait();
                    let list = gpu.new_list().expect("one host command list per worker");
                    unsafe { list.list().SetGraphicsRootSignature(root) };
                    let mut state = State::default();
                    let mut record = Record([0; 8]);
                    let handle = (&raw mut record.0) as u64;
                    let view = descriptor::test_write_mirror_record(handle);
                    let rtv_key = v2_bind::OmTargetKey {
                        host_resource: 0,
                        bounds: (0, 0),
                        described: 1,
                        desc: [28, 4, 0, 0, 0, 0],
                    };
                    let started = Instant::now();
                    for draw in 0..DRAWS {
                        let group = draw / 64;
                        let address = base + group % 4 * 256;
                        bind_test_args(&mut state, &list, false, address, &[1, 2, group as u32, 4]);
                        emit_targets_dedup(&list, &mut state.sent, &[rtv], None, &[rtv_key], None, true);
                        state.set_topology(&list, if group % 8 == 0 { 5 } else { 4 });
                        let first = heap.dynamic(64).expect("64 dynamic slots");
                        assert_eq!(heap.mirror_by(worker as u32, handle, By::Draw).as_ref(), Some(&view));
                        let [tag, stamp, rest @ ..] = descriptor::read_record::<8>(shared);
                        assert_eq!(tag, u32::from_le_bytes(*b"vVIE"));
                        assert_eq!(rest, [stamp; 6], "torn descriptor record");
                        heap.release(first, 64);
                    }
                    unsafe { list.list().Close() }.expect("close the worker's command list");
                    list.release();
                    let elisions = state.sent.fast.as_ref().map_or_else(|| LEGACY_ELISIONS.get(), |fast| fast.elisions);
                    (started.elapsed(), elisions)
                }));
            }

            let start = Instant::now();
            ready.wait();
            let samples: Vec<_> = workers.into_iter().map(|worker| worker.join()).collect();
            let wall = start.elapsed();
            done.store(true, Ordering::Release);
            writer.join().expect("descriptor writer");
            (wall, samples)
        });

        let mut sum = v2_bind::Elisions::default();
        let mut total_ms = 0.0;
        for sample in samples {
            let (elapsed, elisions) = sample.expect("successful worker recording");
            total_ms += elapsed.as_secs_f64() * 1000.0;
            sum.slots += elisions.slots;
            sum.constants += elisions.constants;
            sum.om += elisions.om;
            sum.topology += elisions.topology;
        }
        println!(
            "BIND_DESC_BENCH desc_fast={} bind_dedup={} wall_ms={:.3} avg_thread_ms={:.3} draws={} elided_slots={} elided_consts={} elided_om={} elided_topo={} torn=0",
            u8::from(descriptor::v2_fast::env_enabled()),
            u8::from(v2_bind::env_enabled()),
            wall.as_secs_f64() * 1000.0,
            total_ms / WORKERS as f64,
            DRAWS * WORKERS as u64,
            sum.slots,
            sum.constants,
            sum.om,
            sum.topology,
        );
    }

    /// Valid draws keep the exact products the unchecked code computed:
    /// `rects * 3 * stride` (vertices) and `rects * 6 * stride` (scratch).
    #[test]
    fn rects_scratch_len_keeps_valid_products() {
        for &(rects, stride) in &[
            (0u64, 16u64),
            (1, 16),
            (1, u64::MAX / 6),
            (1_431_655_765, 16),
            (u64::from(u32::MAX) / 3, 2),
            (1_000_000, 1024),
        ] {
            let vertex = rects.checked_mul(3).unwrap().checked_mul(stride).unwrap();
            let scratch = rects.checked_mul(6).unwrap().checked_mul(stride).unwrap();
            assert_eq!(rects_scratch_len(rects, 3, stride), Some(vertex));
            assert_eq!(rects_scratch_len(rects, 6, stride), Some(scratch));
        }
    }

    /// The evidence's inputs: `rects = u32::MAX / 3`, `stride = u32::MAX`.
    /// Pre-fix, `rects * 6 * stride` wrapped to a wrong small u64; the
    /// helper must refuse instead.
    #[test]
    fn rects_scratch_len_refuses_overflow() {
        let rects = u64::from(u32::MAX) / 3;
        let stride = u64::from(u32::MAX);
        assert_eq!(
            rects.checked_mul(6).and_then(|v| v.checked_mul(stride)),
            None,
            "the pre-fix unchecked product must overflow"
        );
        // The pre-fix unchecked `rects * 6 * stride` wraps to this wrong
        // small value: a tiny scratch buffer for a huge draw.
        assert_eq!(rects.wrapping_mul(6).wrapping_mul(stride), 18446744056529682434);
        assert_eq!(rects_scratch_len(rects, 6, stride), None);
        // The vertex product `rects * 3 * stride` does not overflow here
        // (it wraps only past u64::MAX at the scratch factor 6); the
        // helper keeps it exact.
        assert_eq!(
            rects_scratch_len(rects, 3, stride),
            Some(rects.wrapping_mul(3).wrapping_mul(stride))
        );
    }

    /// A scratch product that fits u64 but not u32 (the reviewer's case:
    /// `rects = 699_050`, `stride = 2_048`) must be refused by the u32 cap
    /// before `list.scratch`: `SizeInBytes` is u32, so an unchecked
    /// `scratch_len as u32` would truncate the view.
    #[test]
    fn rects_scratch_len_refuses_u32_narrowing() {
        let rects = 699_050u64;
        let stride = 2_048u64;
        let vertex = rects_scratch_len(rects, 3, stride).unwrap();
        let scratch = rects_scratch_len(rects, 6, stride).unwrap();
        // The vertex span fits u32 (the source limit), so only the scratch
        // cap catches this shape.
        assert!(vertex <= u64::from(u32::MAX));
        assert_eq!(vertex, 4_294_963_200);
        // The scratch product fits u64 but not u32: the pre-cap code would
        // truncate `scratch as u32` in `SizeInBytes`.
        assert!(scratch > u64::from(u32::MAX));
        assert_eq!(scratch, 8_589_926_400);
        assert_ne!(u64::from(scratch as u32), scratch, "the truncation is lossy");
        // The guard's condition refuses this draw.
        assert!(scratch > u64::from(u32::MAX));
    }

    #[test]
    fn forgetting_a_heap_drops_only_that_heaps_picks() {
        let gone = std::sync::Mutex::new(Some(Box::new(Picks::default())));
        let kept = std::sync::Mutex::new(Some(Box::new(Picks::default())));

        forget_picks_slot(&gone);

        assert!(gone.lock().unwrap().is_none(), "the destroyed heap's picks must go");
        assert!(kept.lock().unwrap().is_some(), "another heap's picks must stay");
        forget_picks_slot(&kept);
    }

    #[test]
    fn persistent_tables_direct_array_and_overflow_drain_active_slots() {
        let mut tables = PersistentTables::default();
        let mut pool = Vec::new();
        for &idx in &[0u32, 63, 64, 123, 124, 250] {
            let built = tables.get_or_insert_with(idx, || Box::new(Built::default()));
            built.count = idx;
        }
        assert_eq!(tables.active_mask[0], 1u64 | (1u64 << 63));
        assert_eq!(tables.active_mask[1], 1u64 | (1u64 << 59));
        for &idx in &[0u32, 63, 64, 123, 124, 250] {
            assert_eq!(tables.get(idx).map(|b| b.count), Some(idx));
        }
        tables.drain_to_pool(&mut pool, true);
        assert_eq!(tables.active_mask, [0, 0]);
        for idx in [0u32, 63, 64, 123, 124, 250] {
            assert!(tables.get(idx).is_none());
        }
        assert!(!pool.is_empty());
    }

    #[test]
    fn byte_views_cache_splits_table_fast_keys_and_inline_records() {
        let mut cache = ByteViewsCache::default();
        let fast_srv = ByteViewKey::new(0x1000, 42, 7, 0);
        let fast_uav = ByteViewKey::new(0x1000, 42, 7, 1);
        let other_heap = ByteViewKey::new(0x2000, 42, 7, 0);
        let inline_cbv = ByteViewKey::new(0x1000, u32::MAX, (1u32 << 30) | 0x1234, 2);

        cache.insert(fast_srv, 11);
        cache.insert(fast_uav, 12);
        cache.insert(other_heap, 13);
        cache.insert(inline_cbv, 14);

        assert_eq!(cache.get(fast_srv), Some(11));
        assert_eq!(cache.get(fast_uav), Some(12));
        assert_eq!(cache.get(other_heap), Some(13));
        assert_eq!(cache.get(inline_cbv), Some(14));

        cache.reuse();
        assert_eq!(cache.get(fast_srv), None);
        assert_eq!(cache.get(other_heap), None);
        assert_eq!(cache.get(inline_cbv), None);
    }

    #[test]
    fn constant_span_finds_minimal_changed_word_range() {
        let a = [1, 2, 3, 4, 5, 6];
        let b = [1, 7, 3, 8, 5, 6];
        assert_eq!(constant_span(None, &a), 0..6);
        assert_eq!(constant_span(Some(&a[..3]), &a), 0..6);
        assert_eq!(constant_span(Some(&a), &a), 0..0);
        assert_eq!(constant_span(Some(&a), &b), 1..4);

        let mut seed = 23u64;
        for len in 1..=32 {
            let mut old = vec![0u32; len];
            for i in 0..200 {
                let mut new = old.clone();
                for _ in 0..i % 7 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    new[(seed >> 32) as usize % len] = seed as u32;
                }
                let r = constant_span((i % 11 != 0).then_some(old.as_slice()), &new);
                if i % 11 == 0 {
                    assert_eq!(r, 0..len);
                }
                old[r.clone()].copy_from_slice(&new[r]);
                assert_eq!(old, new);
            }
        }
    }

    #[test]
    fn host_input_views_match_and_clear() {
        let v0 = D3D12_VERTEX_BUFFER_VIEW { BufferLocation: 0x1000, SizeInBytes: 64, StrideInBytes: 16 };
        let v1 = D3D12_VERTEX_BUFFER_VIEW { BufferLocation: 0x2000, SizeInBytes: 128, StrideInBytes: 32 };
        let ib0 = D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: 0x3000,
            SizeInBytes: 256,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16_UINT,
        };
        let mut bound = HostInputViews::default();
        assert!(!vertex_views_match(&bound.vertex, bound.vertex_count, &[v0]));
        assert!(!index_view_match(bound.index(), ib0));
        bound.vertex[0] = v0;
        bound.vertex[1] = v1;
        bound.vertex_count = 2;
        bound.bind_index(ib0);
        assert!(vertex_views_match(&bound.vertex, bound.vertex_count, &[v0]));
        assert!(vertex_views_match(&bound.vertex, bound.vertex_count, &[v0, v1]));
        assert!(!vertex_views_match(&bound.vertex, bound.vertex_count, &[v1, v0]));
        assert!(index_view_match(bound.index(), ib0));
        bound.clear();
        assert_eq!(bound.vertex_count, 0);
        assert!(bound.index().is_none());
    }
}

#[cfg(test)]
mod table_word_tests {
    use super::{
        PACKED_SHIFT_MASK, PACKED_SLOT_MASK, has_packed_shift, pack_shift_into_word, should_strip_packed_shifts,
        strip_table_word_shift, strip_table_words_shifts, table_word_slot,
    };

    #[test]
    fn pack_table_word_packs_raw_shifts_and_preserves_heap_words() {
        let slot = 0x000A_BCDE;

        // Raw buffer view shifts {0, 4, 8, 12} pack into bits 29..30 (Pack C3 & PixMT6_Calib ABI).
        assert_eq!(pack_shift_into_word(slot, 0), slot);
        assert_eq!(pack_shift_into_word(slot, 4), slot | (1 << 29));
        assert_eq!(pack_shift_into_word(slot, 8), slot | (2 << 29));
        assert_eq!(pack_shift_into_word(slot, 12), slot | (3 << 29));

        for shift in [0u32, 4, 8, 12] {
            let packed = pack_shift_into_word(slot, shift);
            assert_eq!(packed & larp_shader::emit::BYTES_IN_HEAP, 0);
            assert_eq!(packed & !PACKED_SHIFT_MASK & !PACKED_SLOT_MASK, 0);
            assert_eq!(table_word_slot(packed), slot);
            assert_eq!(((packed & PACKED_SHIFT_MASK) >> 29) << 2, shift);
            // Idempotent when re-packed with the same shift.
            assert_eq!(pack_shift_into_word(packed, shift), packed);
        }

        // Never pack RTAS SHIFT_STRUCTURE (0x80), shifts > 12, or unaligned shifts.
        for shift in [1u32, 2, 3, 5, 6, 7, 9, 10, 11, 13, 16, 20, larp_shader::emit::SHIFT_STRUCTURE, 255, 260] {
            let packed = pack_shift_into_word(slot, shift);
            assert_eq!(packed, slot, "unexpected shift bits packed for shift {shift}");
            assert_eq!(packed & PACKED_SHIFT_MASK, 0);
            assert_eq!(table_word_slot(packed), slot);
        }

        // BYTES_IN_HEAP / CONSTANTS_IN_HEAP words must NEVER be altered, even when bits 28..29 are set in units.
        let heap_word = larp_shader::emit::BYTES_IN_HEAP | 0x3234_5678;
        assert_eq!(pack_shift_into_word(heap_word, 0), heap_word);
        assert_eq!(pack_shift_into_word(heap_word, 4), heap_word);
        assert_eq!(pack_shift_into_word(heap_word, 8), heap_word);
        assert_eq!(pack_shift_into_word(heap_word, 12), heap_word);
        assert_eq!(strip_table_word_shift(heap_word), heap_word);

        // Replacement-shader stripping clears bits 28..29 on slots only, leaving BYTES_IN_HEAP intact.
        let mut table = vec![
            pack_shift_into_word(123, 0),
            pack_shift_into_word(456, 4),
            pack_shift_into_word(789, 8),
            pack_shift_into_word(999_999, 12),
            heap_word,
        ];
        assert!(has_packed_shift(&table));
        strip_table_words_shifts(&mut table);
        assert!(!has_packed_shift(&table));
        assert_eq!(table, vec![123, 456, 789, 999_999, heap_word]);
        assert_eq!(table[3] & PACKED_SLOT_MASK, 999_999);

        // A table containing only shift-0 slots and BYTES_IN_HEAP words reports no packed shifts.
        assert!(!has_packed_shift(&[0, 123, 999_999, heap_word]));

        // Shaders with packed_shifts=true (translated or packed_shifts.txt replacements) keep
        // packed shifts intact; legacy replacements (packed_shifts=false) strip them.
        let packed_table = [pack_shift_into_word(456, 4), heap_word];
        assert!(!should_strip_packed_shifts(true, &packed_table));
        assert!(should_strip_packed_shifts(false, &packed_table));
        assert!(!should_strip_packed_shifts(false, &[0, 123, heap_word]));
    }
}


#[cfg(test)]
mod stand_snapshot_tests {
    use super::*;

    #[test]
    #[ignore = "requires D3D12 and initializes process-wide GPU capabilities"]
    fn random_tables_build_the_same_words_from_coherent_snapshots() {
        let required = std::env::var("LARP_REQUIRE_STAND_TEST_GPU").as_deref() == Ok("1");
        if required {
            larp_core::logging::init();
        }
        let Some(gpu) = crate::host::host() else {
            assert!(!required, "stand parity test requires a D3D12 host device");
            eprintln!("stand parity test skipped: no D3D12 host device");
            return;
        };
        let list = gpu.new_list().expect("host command list");
        let host = crate::descriptor::host::HostHeap::new(false, 32).expect("host view heap");
        #[repr(align(32))]
        struct Records([[u32; 8]; 32]);
        let mut slots = Records([[0; 8]; 32]);
        let table = (&raw mut slots.0) as u64;
        let mut heap = crate::descriptor::test_view_heap();
        heap.start = table;
        let mut state = State::default();
        let mut rng = 0x81cb_01c3_89cf_22a1u64;
        let mut layout = [0u32; 38];
        let mut null_seen = false;
        let mut cbv_seen = false;

        for i in 0..48 {
            let count = if i == 0 { 32 } else { 1 + (rng >> 32) as usize % 32 };
            layout[2] = count as u32 | (count as u32) << 24;
            for k in 0..count {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let entry = (rng >> 32) as usize % count;
                layout[6 + k] = (entry as u32) << 16;
                if rng & 2 != 0 {
                    crate::descriptor::create_cbv(std::ptr::null_mut(), &[0, 0, 0, 0], table + 32 * k as u64);
                } else {
                    slots.0[k] = [0; 8];
                }
            }
            let layout_addr = layout.as_ptr() as u64;
            let stand = |state: &mut State, built: &mut Built, enabled| {
                state.stand(
                    &list, &host, &heap, (&*heap as *const _) as usize, false,
                    (table, 0, Described::Transient(layout_addr)),
                    Counts::default(), Reads { named: &[], bits: &[], picks: &[], writes: Default::default() },
                    0, &[], 0, false, built, enabled,
                ).expect("built table");
            };
            let mut legacy = Built::default();
            stand(&mut state, &mut legacy, false);

            let mut snapshot = Built::default();
            if i == 0 {
                // Hold a partial record on the first walked stripe until the
                // snapshot reader hits its backoff. Restore the published record.
                let first = (layout[6] >> 16) as usize;
                let handle = table + first as u64 * 32;
                let complete = slots.0[first];
                let writer = crate::descriptor::writing(handle);
                slots.0[first][0] ^= u32::MAX;
                std::thread::scope(|scope| {
                    let stats = crate::descriptor::read_record_backoffs();
                    scope.spawn(move || {
                        let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
                        while crate::descriptor::read_record_backoffs() == stats
                            && std::time::Instant::now() < until
                        {
                            std::thread::yield_now();
                        }
                        let stalled = std::time::Instant::now() < until;
                        // SAFETY: the caller blocked on this stripe before reading the slot.
                        unsafe { crate::descriptor::store_words(handle, complete) };
                        drop(writer);
                        assert!(stalled, "snapshot reader did not observe the writer");
                    });
                    stand(&mut state, &mut snapshot, true);
                });
            } else {
                stand(&mut state, &mut snapshot, true);
            }
            assert_eq!(snapshot.words, legacy.words);
            assert_eq!(snapshot.records, legacy.records);
            assert_eq!(snapshot.at, legacy.at);
            null_seen |= snapshot.words.contains(&host.title_null());
            cbv_seen |= snapshot.words.iter().any(|&word| word != host.title_null());
        }
        assert!(null_seen && cbv_seen);
        list.close();
        list.release();
    }
}

// OPTIONS22 extends only one-dimensional dispatches. Multi-dimensional
// grids retain the per-axis limit and the 2^22 total group limit.
fn mesh_grid([x, y, z]: [u32; 3], max_1d: u32) -> [u32; 3] {
    if y == 1 && z == 1 {
        return [x.min(max_1d), 1, 1];
    }
    let x = x.min(65_535);
    let y = y.min(65_535).min((1 << 22) / x.max(1));
    [x, y, z.min(65_535).min((1 << 22) / (x * y).max(1))]
}

#[cfg(test)]
#[test]
fn mesh_grid_uses_the_device_limit_only_in_one_dimension() {
    assert_eq!(mesh_grid([100_000, 1, 1], 65_535), [65_535, 1, 1]);
    assert_eq!(mesh_grid([100_000, 1, 1], 200_000), [100_000, 1, 1]);
    assert_eq!(mesh_grid([32, 8, 3], 200_000), [32, 8, 3]);
    assert_eq!(mesh_grid([1 << 16, 256, 2], 200_000), [65_535, 64, 1]);
}

#[cfg(test)]
#[test]
fn mesh_and_graphics_indirect_scope_half_ui_raster_state() {
    let mut state = State::default();
    state.scissors.push(RECT { left: 10, top: 20, right: 3840, bottom: 2160 });
    state.viewports.push(D3D12_VIEWPORT { Width: 3840.0, Height: 2160.0, MaxDepth: 1.0, ..Default::default() });
    for (draw, rasterizes) in [("mesh", true), ("indirect graphics", true), ("indirect compute", false)] {
        for half_target in [true, false] {
            state.half_target = half_target;
            let calls = std::cell::RefCell::new(Vec::new());
            state.with_half_ui(
                rasterizes,
                |rects, views| {
                    let [r] = rects else { panic!("expected one scissor") };
                    let [v] = views else { panic!("expected one viewport") };
                    calls.borrow_mut().push((r.left, r.top, r.right, r.bottom, v.Width, v.Height));
                },
                || calls.borrow_mut().push((0, 0, 0, 0, 0.0, 0.0)),
            );
            let ran = (0, 0, 0, 0, 0.0, 0.0);
            let expected = if rasterizes && half_target {
                vec![(5, 10, 1920, 1080, 1920.0, 1080.0), ran, (10, 20, 3840, 2160, 3840.0, 2160.0)]
            } else {
                vec![ran]
            };
            assert_eq!(calls.into_inner(), expected, "{draw}, half target: {half_target}");
        }
    }
}

#[cfg(test)]
#[test]
fn direct_dispatch_clamps_dimensions_over_65535_without_group_base() {
    // TrailMap 65,536 dispatch without group_base clamps safely to 65,535 (#100).
    assert_eq!(clamp_direct_dispatch([65_536, 1, 1], false), ([65_535, 1, 1], true));
    assert_eq!(clamp_direct_dispatch([65_535, 65_535, 65_535], false), ([65_535, 65_535, 65_535], false));
    assert_eq!(clamp_direct_dispatch([1, 70_000, 80_000], false), ([1, 65_535, 65_535], true));
    // With group_base splitting, x > 65,535 is preserved for the split loop while y/z clamp.
    assert_eq!(clamp_direct_dispatch([131_072, 1, 1], true), ([131_072, 1, 1], false));
    assert_eq!(clamp_direct_dispatch([131_072, 65_536, 2], true), ([131_072, 65_535, 2], true));
}

#[cfg(test)]
static INDIRECT_SPLIT_DISPATCHES: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
fn take_indirect_split_dispatches() -> u64 {
    INDIRECT_SPLIT_DISPATCHES.swap(0, std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
#[test]
fn scratch_lease_suballocates_256b_aligned_and_honors_tail_and_list_id() {
    let mut lease = ScratchLease {
        list_id: 42,
        chunk_raw: 0xBEEF,
        chunk_size: 81_408,
        cursor: 0,
        lease_end: 16_384,
        gpu_base: 0x1000_0000,
        cpu_base: 0x2000_0000,
    };
    // Different list_id misses without advancing cursor.
    assert!(lease.try_alloc(43, 16, 0).is_none());
    assert_eq!(lease.cursor, 0);

    // 16B request rounds to 256B and allows 64 KiB flat CBV tail inside 81_408B chunk.
    let (chunk, off0, gpu0, room0, cpu0, prev0) = lease.try_alloc(42, 16, 65_536).unwrap();
    assert_eq!((chunk, off0, gpu0, room0, cpu0 as usize, prev0), (0xBEEF, 0, 0x1000_0000, 81_408, 0x2000_0000, 0));
    assert_eq!(lease.cursor, 256);

    // Rollback restores cursor cleanly on view-slot failure.
    let (_, off1, _, _, _, prev1) = lease.try_alloc(42, 300, 0).unwrap();
    assert_eq!(off1, 256);
    assert_eq!(lease.cursor, 768);
    lease.rollback(prev1);
    assert_eq!(lease.cursor, 256);

    // Request near chunk tail with 64 KiB flat CBV tail misses when chunk_size - cursor (65_280) < 64 KiB.
    lease.cursor = 16_128;
    assert!(lease.try_alloc(42, 16, 65_536).is_none());
    // Zero-tail 256B request still fits in remaining [16_128 .. 16_384) lease window.
    let (_, off2, _, room2, _, _) = lease.try_alloc(42, 16, 0).unwrap();
    assert_eq!((off2, room2, lease.cursor), (16_128, 81_408 - 16_128, 16_384));
    // Lease window is now exhausted.
    assert!(lease.try_alloc(42, 16, 0).is_none());
}

#[cfg(test)]
#[test]
fn zero_grow_u32_clears_stale_words_across_shrink_and_grow() {
    let mut v = Vec::new();
    {
        let s = zero_grow_u32(&mut v, 40);
        assert_eq!(s.len(), 40);
        assert!(s.iter().all(|&w| w == 0));
        s.fill(0xDEAD_BEEF);
    }
    let cap = v.capacity();
    {
        let s = zero_grow_u32(&mut v, 34);
        assert_eq!(s.len(), 34);
        assert!(s.iter().all(|&w| w == 0));
        s.fill(0xCAFE_BABE);
    }
    assert_eq!(v.len(), 40);
    assert_eq!(v.capacity(), cap);
    {
        let s = zero_grow_u32(&mut v, 48);
        assert_eq!(s.len(), 48);
        assert!(s.iter().all(|&w| w == 0));
    }
}

#[cfg(test)]
#[path = "descriptor/table_memo_tests.rs"]
mod table_memo_tests;

#[cfg(test)]
mod zero_frame_alloc_root_constants_tests {
    use super::*;

    #[test]
    fn root_constants_stays_inline_up_to_16_dwords_and_spills_cleanly() {
        let mut state = State::default();
        state.set_constants(false, 2, &[10, 20, 30, 40], 0);
        let gen1 = state.consts_gen[0];
        assert_ne!(gen1, 0);
        // Same bytes at same offset should not bump consts_gen.
        state.set_constants(false, 2, &[10, 20, 30, 40], 0);
        assert_eq!(state.consts_gen[0], gen1);
        // Offset write up to 16 DWORDs stays inline with zero-fill gap.
        state.set_constants(false, 2, &[99, 100], 14);
        assert_ne!(state.consts_gen[0], gen1);
        match &state.graphics[2] {
            Root::Constants(c @ RootConstants::Inline { .. }) => {
                assert_eq!(c.len(), 16);
                assert_eq!(&c[..4], &[10, 20, 30, 40]);
                assert_eq!(&c[4..14], &[0; 10]);
                assert_eq!(&c[14..16], &[99, 100]);
            }
            other => panic!("expected inline RootConstants, got {other:?}"),
        }
        // Writing beyond 16 DWORDs spills to Heap while preserving prior prefix.
        state.set_constants(false, 2, &[777; 4], 20);
        match &state.graphics[2] {
            Root::Constants(c @ RootConstants::Heap(_)) => {
                assert_eq!(c.len(), 24);
                assert_eq!(&c[..4], &[10, 20, 30, 40]);
                assert_eq!(&c[14..16], &[99, 100]);
                assert_eq!(&c[16..20], &[0; 4]);
                assert_eq!(&c[20..24], &[777; 4]);
            }
            other => panic!("expected spilled Heap RootConstants, got {other:?}"),
        }
        state.clear();
        assert!(state.graphics.is_empty());
    }
}

#[cfg(test)]
mod bind_plan_tests {
    use super::*;
    use crate::pipeline::host::{Plan, UnlistedRootType, UserDataStep};
    use larp_shader::emit::{
        HostShader, StoreKind, StoreProvenance, USER_GROUP_BASE, USER_MEMORY_BASE,
        USER_PROMO_DELTAS, USER_PROMO_DELTAS_WIDE, USER_QUAD_MASK, USER_VIEW_ADDRESS,
        USER_VIEW_BIAS, USER_ZERO, UserData, sites,
    };

    fn make_translated(
        user_data: Vec<UserData>,
        stores: bool,
        stores_by_address: bool,
        packed_shifts: bool,
        half_views: Vec<(u8, u32)>,
        store_provenance: StoreProvenance,
    ) -> crate::pipeline::Translated {
        crate::pipeline::Translated {
            dxil: crate::pipeline::Dxil::default(),
            host: HostShader {
                stage: larp_shader::HwStage::Cs,
                dxil: Vec::new(),
                user_data,
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                global_sampler_regs: false,
                root_cbvs: Vec::new(),
                root_srvs: vec![larp_shader::emit::SLOT_TABLES],
                root_uavs: Vec::new(),
                store_provenance,
                root_indexed_views: Vec::new(),
                half_views,
                half_accesses: 0,
                lds_meetings: [0; 2],
                constant_reads: Vec::new(),
                slot_views: Vec::new(),
                flat_tables: Vec::new(),
                promo_cbvs: Vec::new(),
                static_views: Vec::new(),
            },
            used: Vec::new(),
            stores,
            stores_by_address,
            stores_images: false,
            threads: None,
            replaced: false,
            packed_shifts,
        }
    }

    fn ud(index: u32, slot: u8, root: RootType, dword: u32) -> UserData {
        UserData { index, slot, root, dword, sparse: index }
    }

    #[test]
    fn plan_of_compiles_all_user_data_variants_in_order() {
        let mut entries = vec![
            ud(0, 2, RootType::Constants, 1),
            ud(1, 1, RootType::Table, 0),
            ud(2, 3, RootType::Other(USER_VIEW_BIAS), 0),
            ud(3, 0, RootType::Other(USER_PROMO_DELTAS), 0),
            ud(4, 0, RootType::Other(USER_PROMO_DELTAS_WIDE), 2),
            ud(5, 0, RootType::Other(USER_QUAD_MASK), 0),
            ud(6, 0, RootType::Other(USER_MEMORY_BASE), 0),
            ud(7, 4, RootType::Other(USER_VIEW_ADDRESS), 16),
            ud(8, 4, RootType::Other(USER_VIEW_ADDRESS + 1), 16),
            ud(9, 0, RootType::Other(USER_GROUP_BASE), 0),
            ud(10, 0, RootType::Other(USER_ZERO), 0),
            ud(11, 5, RootType::Other(0xDEAD_BEEF), 7),
            ud(12, 6, RootType::Descriptor, 0),
            ud(13, 7, RootType::ImmediateSampler, 0),
            ud(14, 8, RootType::ResourceHeap, 0),
            ud(15, 9, RootType::SamplerHeap, 0),
        ];
        for k in 0..u32::from(sites::RTAS_VIEWS) {
            entries.push(ud(16 + k, 1, RootType::Other(sites::USER_RTAS + k), k * 8));
        }

        let provenance = StoreProvenance {
            store_flags: StoreProvenance::STORES_ROOT_UAV | StoreProvenance::STORES_FIXED_TABLE_BUF,
            accesses_resources: true,
            written_table_uavs: vec![(0, 8, StoreKind::Buffer), (2, 24, StoreKind::Image)],
        };
        let translated = make_translated(entries, true, false, true, vec![(0, 8)], provenance.clone());
        let plan = Plan::of(&translated);

        assert!(plan.stores);
        assert!(!plan.stores_by_address);
        assert!(plan.packed_shifts);
        assert!(plan.has_half_views);
        assert_eq!(plan.store_provenance, provenance);

        let mut expected = vec![
            UserDataStep::Constant { index: 0, slot: 2, dword: 1 },
            UserDataStep::Table { index: 1, slot: 1 },
            UserDataStep::ViewBias { index: 2, slot: 3 },
            UserDataStep::PromoDeltas { index: 3 },
            UserDataStep::PromoDeltasWide { index: 4, dword: 2 },
            UserDataStep::QuadMask { index: 5 },
            UserDataStep::MemoryBase { index: 6 },
            UserDataStep::ViewAddressLo { index: 7, slot: 4, dword: 16 },
            UserDataStep::ViewAddressHi { index: 8, slot: 4, dword: 16 },
            UserDataStep::Zero { index: 9 },
            UserDataStep::Zero { index: 10 },
            UserDataStep::UnknownHost { index: 11, kind: 0xDEAD_BEEF, slot: 5 },
            UserDataStep::UnlistedRoot { index: 12, slot: 6, root: UnlistedRootType::Descriptor },
            UserDataStep::UnlistedRoot { index: 13, slot: 7, root: UnlistedRootType::ImmediateSampler },
            UserDataStep::UnlistedRoot { index: 14, slot: 8, root: UnlistedRootType::ResourceHeap },
            UserDataStep::UnlistedRoot { index: 15, slot: 9, root: UnlistedRootType::SamplerHeap },
        ];
        for k in 0..u32::from(sites::RTAS_VIEWS) {
            expected.push(UserDataStep::Zero { index: 16 + k });
        }
        assert_eq!(plan.user_data_steps, expected);
    }

    #[test]
    fn fill_user_data_plan_matches_legacy_bit_for_bit_across_all_variants() {
        let mut entries = vec![
            // Constants: valid in-bounds, valid out-of-bounds, unset slot, wrong root type (View).
            ud(0, 0, RootType::Constants, 0),
            ud(1, 0, RootType::Constants, 2),
            ud(2, 0, RootType::Constants, 9),
            ud(3, 15, RootType::Constants, 0),
            ud(4, 3, RootType::Constants, 0),
            // Tables: listed in `made`, and unlisted + unset slot.
            ud(5, 1, RootType::Table, 0),
            ud(6, 5, RootType::Table, 0),
            ud(7, 14, RootType::Table, 0),
            // ViewBias: misaligned view inside upload_blocks (-> 12), aligned view (-> 0), unset slot (-> 0).
            ud(8, 3, RootType::Other(USER_VIEW_BIAS), 0),
            ud(9, 4, RootType::Other(USER_VIEW_BIAS), 0),
            ud(10, 13, RootType::Other(USER_VIEW_BIAS), 0),
            // Promo deltas (compact + wide 0..=4 including out-of-bounds).
            ud(11, 0, RootType::Other(USER_PROMO_DELTAS), 0),
            ud(12, 0, RootType::Other(USER_PROMO_DELTAS_WIDE), 0),
            ud(13, 0, RootType::Other(USER_PROMO_DELTAS_WIDE), 1),
            ud(14, 0, RootType::Other(USER_PROMO_DELTAS_WIDE), 2),
            ud(15, 0, RootType::Other(USER_PROMO_DELTAS_WIDE), 3),
            ud(16, 0, RootType::Other(USER_PROMO_DELTAS_WIDE), 4),
            // QuadMask & MemoryBase.
            ud(17, 0, RootType::Other(USER_QUAD_MASK), 0),
            ud(18, 0, RootType::Other(USER_MEMORY_BASE), 0),
            // ViewAddress lo/hi (unset slot -> 0 on both paths).
            ud(19, 12, RootType::Other(USER_VIEW_ADDRESS), 8),
            ud(20, 12, RootType::Other(USER_VIEW_ADDRESS + 1), 8),
            // Zero-emitting host words + overwrite check (index 21 set non-zero then zeroed).
            ud(21, 0, RootType::Constants, 1),
            ud(21, 0, RootType::Other(USER_ZERO), 0),
            ud(22, 0, RootType::Other(USER_GROUP_BASE), 0),
            ud(23, 0, RootType::Other(sites::USER_RTAS), 0),
            ud(24, 0, RootType::Other(sites::USER_RTAS + u32::from(sites::RTAS_VIEWS) - 1), 8),
            // Unknown Other(kind) + all 4 unlisted RootType variants.
            ud(25, 2, RootType::Other(0xBADC_0FFE), 3),
            ud(26, 2, RootType::Descriptor, 0),
            ud(27, 2, RootType::ImmediateSampler, 0),
            ud(28, 2, RootType::ResourceHeap, 0),
            ud(29, 2, RootType::SamplerHeap, 0),
        ];
        // Include another constant at the end to verify ordering.
        entries.push(ud(30, 0, RootType::Constants, 1));

        let translated = make_translated(entries, false, false, true, Vec::new(), StoreProvenance::no_stores());
        let plan = Plan::of(&translated);
        let made = vec![(1u8, 0x180u32), (5u8, 0x420u32)];

        for compute in [false, true] {
            for memory in [
                None,
                Some(crate::memory::Ready { directory: 0x1000, faults: 0x2000, base: 0xABCD_1234 }),
            ] {
                let mut state = State::default();
                state.set_constants(compute, 0, &[0x1111_0001, 0x2222_0002, 0x3333_0003], 0);
                let roots = if compute { &mut state.compute } else { &mut state.graphics };
                if roots.len() <= 5 {
                    roots.resize(6, Root::None);
                }
                roots[3] = Root::View(0x4000_000C, 64);
                roots[4] = Root::View(0x4000_0020, 64);
                state.upload_blocks.push(UploadBlock { start: 0x4000_0000, len: 0x1000, copy: None });
                state.promo_deltas = 0x55AA_33CC;
                state.promo_deltas_wide = [0x1020_3040, 0x5060_7080, 0x90A0_B0C0, 0xD0E0_F001];
                state.quad_bits = 0x000F_0F0F;

                let mut legacy_values = [0xCAFE_BABEu32; 32];
                let mut plan_values = [0xCAFE_BABEu32; 32];
                state.fill_user_data_legacy(compute, &translated.host.user_data, &made, memory.as_ref(), &mut legacy_values);
                state.fill_user_data_plan(compute, &plan.user_data_steps, &made, memory.as_ref(), &mut plan_values);

                assert_eq!(plan_values, legacy_values, "compute={compute} has_memory={}", memory.is_some());
                // Spot-check non-trivial values to ensure the test exercised real paths, not all zeros.
                assert_eq!(plan_values[0], 0x1111_0001);
                assert_eq!(plan_values[1], 0x3333_0003);
                assert_eq!(plan_values[2], 0);
                assert_eq!(plan_values[5], 0x180);
                assert_eq!(plan_values[6], 0x420);
                assert_eq!(plan_values[8], 12);
                assert_eq!(plan_values[9], 0);
                assert_eq!(plan_values[11], 0x55AA_33CC);
                assert_eq!(plan_values[12], 0x1020_3040);
                assert_eq!(plan_values[15], 0xD0E0_F001);
                assert_eq!(plan_values[16], 0);
                assert_eq!(plan_values[17], 0x000F_0F0F);
                assert_eq!(plan_values[18], memory.as_ref().map_or(0, |m| m.base));
                assert_eq!(plan_values[21], 0);
                assert_eq!(plan_values[30], 0x2222_0002);
                assert_eq!(plan_values[31], 0xCAFE_BABE);
            }
        }
    }

    #[test]
    fn stage_list_inputs_and_store_decisions_match_legacy_across_flag_matrix() {
        let provenances = [
            StoreProvenance::no_stores(),
            StoreProvenance::unknown(),
            StoreProvenance {
                store_flags: StoreProvenance::STORES_ROOT_UAV,
                accesses_resources: true,
                written_table_uavs: Vec::new(),
            },
            StoreProvenance {
                store_flags: StoreProvenance::STORES_RAW_MEMORY_ADDR,
                accesses_resources: true,
                written_table_uavs: Vec::new(),
            },
            StoreProvenance {
                store_flags: StoreProvenance::STORES_FIXED_TABLE_BUF | StoreProvenance::STORES_FIXED_TABLE_IMG,
                accesses_resources: true,
                written_table_uavs: vec![(0, 0, StoreKind::Buffer), (1, 16, StoreKind::Image)],
            },
        ];
        let packed_words = [pack_shift_into_word(7, 4), 12];

        for stores in [false, true] {
            for stores_by_address in [false, true] {
                for packed_shifts in [false, true] {
                    for has_half_views in [false, true] {
                        let half_views = if has_half_views { vec![(0, 16)] } else { Vec::new() };
                        for provenance in &provenances {
                            let t = make_translated(
                                Vec::new(),
                                stores,
                                stores_by_address,
                                packed_shifts,
                                half_views.clone(),
                                provenance.clone(),
                            );
                            let plan = Plan::of(&t);
                            let legacy = StageListInputs::from_translated(&t);
                            let planned = StageListInputs::from_plan(
                                &plan,
                                #[cfg(feature = "diagnostics")]
                                &t,
                            );

                            assert_eq!(planned.has_half_views, legacy.has_half_views);
                            assert_eq!(planned.packed_shifts, legacy.packed_shifts);
                            assert_eq!(plan.store_provenance, t.host.store_provenance);
                            assert_eq!(
                                should_strip_packed_shifts(planned.packed_shifts, &packed_words),
                                should_strip_packed_shifts(legacy.packed_shifts, &packed_words),
                            );
                            assert_eq!(plan.stores, t.stores);
                            assert_eq!(plan.stores && plan.stores_by_address, t.stores && t.stores_by_address);
                            assert_eq!(plan.store_provenance.writes_root_uav(), t.host.store_provenance.writes_root_uav());
                            assert_eq!(plan.store_provenance.stores_raw_memory(), t.host.store_provenance.stores_raw_memory());
                            assert_eq!(plan.store_provenance.is_read_only(), t.host.store_provenance.is_read_only());
                            assert_eq!(plan.store_provenance.accesses_resources, t.host.store_provenance.accesses_resources);
                            assert_eq!(
                                plan.store_provenance.writes_any_unknown_buffer(),
                                t.host.store_provenance.writes_any_unknown_buffer(),
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn bind_plan_gate_toggles_bind_plan_enabled() {
        use crate::perf_flags::{BIND_PLAN, with_forced};
        with_forced(BIND_PLAN, false, || assert!(!bind_plan_enabled()));
        with_forced(BIND_PLAN, true, || assert_eq!(bind_plan_enabled(), !cfg!(feature = "diagnostics")));
    }

    #[test]
    fn plan_unknown_buffer_writes_match_translated_without_provenance() {
        for replaced in [false, true] {
            for stores in [false, true] {
                for stores_by_address in [false, true] {
                    for provenance in [StoreProvenance::no_stores(), StoreProvenance::unknown()] {
                        let mut t = make_translated(Vec::new(), stores, stores_by_address, true, Vec::new(), provenance);
                        t.replaced = replaced;
                        let plan = Plan::of(&t);
                        assert_eq!(plan.replaced, replaced);
                        for use_provenance in [false, true] {
                            let planned = unknown_buffer_writes(
                                use_provenance,
                                &plan.store_provenance,
                                plan.stores,
                                plan.stores_by_address,
                                plan.replaced,
                                &plan,
                            );
                            let legacy = unknown_buffer_writes(
                                use_provenance,
                                &t.host.store_provenance,
                                t.stores,
                                t.stores_by_address,
                                t.replaced,
                                &plan,
                            );
                            assert_eq!(planned, legacy, "replaced={replaced} stores={stores} by_address={stores_by_address}");
                            if !use_provenance && replaced {
                                assert!(planned);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod plain_word_tests {
    use super::*;

    #[test]
    fn a_plain_word_is_the_staged_slot_and_only_for_a_shader_read() {
        crate::cardmem::isolated_gpu_test(
            concat!(module_path!(), "::a_plain_word_is_the_staged_slot_and_only_for_a_shader_read"),
            None,
            check_plain_word,
        );
    }

    fn check_plain_word() {
        use crate::descriptor::stage;
        use crate::perf_flags::{PLAIN_VIEWS, with_forced};
        let handle = crate::mips::HANDLE | (1 << 24) | 0x93;
        let record = stage::test_plain_record(handle, 23, true);
        let unmarked = stage::test_plain_record(handle + 1, 24, false);
        with_forced(PLAIN_VIEWS, true, || {
            assert_eq!(plain_word(true, ResourceType::Srv, &record), Some(23));
            assert_eq!(stage::quick(&record).map(|q| q.index), Some(23));
            assert_eq!(plain_word(true, ResourceType::Uav, &record), None);
            assert_eq!(plain_word(true, ResourceType::Cbv, &record), None);
            assert_eq!(plain_word(false, ResourceType::Srv, &record), None);
            assert_eq!(plain_word(true, ResourceType::Srv, &unmarked), None);
            with_forced(PLAIN_VIEWS, false, || assert_eq!(plain_word(true, ResourceType::Srv, &record), None));
            stage::mips_changed(&[handle]);
            assert_eq!(plain_word(true, ResourceType::Srv, &record), None);
        });
    }

}

#[cfg(test)]
mod stand_batch_tests {
    use super::*;

    #[test]
    fn full_carry_reuses_storage_but_a_partial_hit_leaves_both_lists_intact() {
        let mut built = Built {
            entries: vec![0, 1],
            before: vec![OWED, 1 | (Own::Place as u32) << OWN_SHIFT],
            before_bytes: vec![1],
            records: vec![Some([1; 4]), Some([2; 4])],
            found: vec![3],
            ..Default::default()
        };
        let old = built.before.as_ptr();
        let fresh = built.entries.as_ptr();
        let mut mismatch = try_fast_carry_from_before(&mut built, &|_| TableRecord::Snapshot([1; 4])).err().unwrap();
        assert_eq!(mismatch.mismatch_at, 1);
        assert_eq!(mismatch.read(1, 1, &built.records, &|_| unreachable!()).words(), Some([1; 4]));
        assert_eq!(built.before.as_ptr(), old);
        assert_eq!(built.entries.as_ptr(), fresh);
        assert!(try_fast_carry_from_before(&mut built, &|k| TableRecord::Snapshot([u64::from(k) + 1; 4])).is_ok());
        assert_eq!(built.entries.as_ptr(), old);
        assert_eq!(built.before.as_ptr(), fresh);
        assert_eq!(built.entries[0], OWED);
        assert_eq!(built.bytes, [1]);
        assert!(built.found.is_empty());
    }

    #[test]
    fn batched_stand_records_match_the_single_read_records_entry_by_entry() {
        #[repr(align(32))]
        struct Table([[u64; 4]; 70]);
        let slots = Box::new(Table(std::array::from_fn(|i| std::array::from_fn(|j| (i * 8 + j) as u64 + 7))));
        let table = slots.0.as_ptr() as u64;
        let in_heap = 66;
        let entries: Vec<u32> = [3u32, 65, 66, 0, 69, 31, 32, 3, 64].iter().map(|&k| k | 2 << crate::tablefill::CLASS_SHIFT).collect();
        let mut records = vec![[9; 4]; 1];
        crate::descriptor::read_records_table_batch(table, in_heap, &entries, crate::tablefill::INDEX, &mut records);
        assert_eq!(records.len(), entries.len());
        for (i, &e) in entries.iter().enumerate() {
            let k = e & crate::tablefill::INDEX;
            let single = TableRecord::read(table + u64::from(k) * 32, k < in_heap, true);
            let batched = batched_record(&records, i, k, in_heap);
            assert_eq!(batched.words(), single.words(), "{k}");
            assert_eq!(batched.words(), (k < in_heap).then(|| slots.0[k as usize]), "{k}");
        }
    }
}

#[cfg(test)]
mod const_raw_srv_tests {
    use super::*;

    #[test]
    fn table_const_raw_srv_reuses_a_slot_only_for_the_same_heap_paging_buffer_offset_and_len() {
        let mut state = State::default();
        let mut next = 9u32;
        let mut bind = |s: &mut State, key: ConstRawSrvKey| {
            s.table_raw_slot(key, |_| {
                next += 1;
                Some(next - 1)
            })
            .unwrap()
        };
        let key = (7usize, 3u64, 0x1000usize, 256u64, 256u64);
        assert_eq!(bind(&mut state, key), (9, true));
        assert_eq!(bind(&mut state, key), (9, false));
        for other in [(8, 3, 0x1000, 256, 256), (7, 4, 0x1000, 256, 256), (7, 3, 0x2000, 256, 256), (7, 3, 0x1000, 512, 256), (7, 3, 0x1000, 256, 64)] {
            assert!(state.table_raw_slot(other, |_| None).is_none(), "{other:?}");
        }
        let reused_heap = (7, 4, 0x1000, 256, 256);
        assert_eq!(bind(&mut state, reused_heap), (10, true));
        assert_eq!(bind(&mut state, reused_heap), (10, false));
        assert_eq!(bind(&mut state, key), (9, false));
        state.tables_done();
        assert!(state.const_raw_srv.as_deref().is_some_and(|cache| cache.slots.is_empty()));
        assert_eq!(bind(&mut state, key), (11, true));
        state.clear();
        assert!(state.const_raw_srv.as_deref().is_some_and(|cache| cache.slots.is_empty()));
        assert_eq!(bind(&mut state, key), (12, true));
    }

    #[test]
    fn held_raw_bufs_retain_each_buffer_once_while_in_the_ring() {
        let mut held = HeldRawBufs::default();
        let mut retained = Vec::new();
        for id in [1usize, 2, 1, 3, 4, 2, 5, 1, 1] {
            held.hold(id, || retained.push(id));
        }
        assert_eq!(retained, [1, 2, 3, 4, 5, 1]);
    }

    #[test]
    fn the_hold_ring_forgets_whenever_the_list_lets_its_holds_go() {
        let mut state = State::default();
        let mut retained = 0;
        let mut hold = |s: &mut State| s.const_raw_srv.get_or_insert_with(Box::default).held.hold(0x1000, || retained += 1);
        hold(&mut state);
        hold(&mut state);
        state.tables_done();
        hold(&mut state);
        state.clear();
        hold(&mut state);
        assert_eq!(retained, 3);
    }
}

#[cfg(test)]
mod nvapi_views_tests {
    use super::*;

    #[test]
    fn nvapi_views_same_address_new_paging_id_allocates_fresh_slot() {
        let mut state = State::default();
        let mut next = 100u32;
        let mut allocs = 0u32;
        let mut get = |s: &mut State, addr: usize, paging_id: u64| -> (u32, u32) {
            let idx = s
                .nvapi_extn_slot((addr, paging_id), |_| {
                    allocs += 1;
                    let idx = next;
                    next += 1;
                    Some(idx)
                })
                .unwrap();
            (idx, allocs)
        };

        // Initial bind on heap address 0x1000, generation 1.
        assert_eq!(get(&mut state, 0x1000, 1), (100, 1));
        // Repeat bind on same (address, paging_id) reuses cached slot.
        assert_eq!(get(&mut state, 0x1000, 1), (100, 1));

        // Distinct live heap at 0x2000, generation 2 keeps 0x1000's entry intact.
        assert_eq!(get(&mut state, 0x2000, 2), (101, 2));
        assert_eq!(get(&mut state, 0x1000, 1), (100, 2));

        // Reusing the same title address 0x1000 with a new paging_id (3) must
        // allocate a fresh extension descriptor and evict the stale (0x1000, 1) entry.
        assert_eq!(get(&mut state, 0x1000, 3), (102, 3));
        assert!(!state.nvapi_views.as_deref().is_some_and(|v| v.contains_key(&(0x1000, 1))));
        assert_eq!(state.nvapi_views.as_deref().and_then(|v| v.get(&(0x1000, 3))), Some(&102));
        assert_eq!(state.nvapi_views.as_deref().and_then(|v| v.get(&(0x2000, 2))), Some(&101));
        assert_eq!(get(&mut state, 0x1000, 3), (102, 3));

        // tables_done() and clear() both invalidate cached extension slots.
        state.tables_done();
        assert!(state.nvapi_views.as_deref().is_none_or(|v| v.is_empty()));
        assert_eq!(get(&mut state, 0x1000, 3), (103, 4));
        state.clear();
        assert!(state.nvapi_views.as_deref().is_none_or(|v| v.is_empty()));
        assert_eq!(get(&mut state, 0x1000, 3), (104, 5));

        // On a D3D12 host (e.g. GB202 hardware), also exercise real HostHeap
        // generations + null_extn_view at the same title address.
        if let Some(host) = crate::host::host() {
            let heap1 = crate::descriptor::host::HostHeap::new(false, 64).expect("host view heap 1");
            let heap2 = crate::descriptor::host::HostHeap::new(false, 64).expect("host view heap 2");
            assert_ne!(heap1.paging_id(), heap2.paging_id());

            let same_addr = 0x1000usize;
            let mut hw_state = State::default();
            let mut hw_allocs = 0u32;
            let mut bind_hw = |s: &mut State, h: &crate::descriptor::host::HostHeap| -> (u32, u32) {
                let idx = s
                    .nvapi_extn_slot((same_addr, h.paging_id()), |st| {
                        hw_allocs += 1;
                        let idx = st.single(same_addr, h)?;
                        crate::nvapi::null_extn_view(h, idx);
                        Some(idx)
                    })
                    .expect("allocated nvapi extn slot");
                (idx, hw_allocs)
            };

            let (idx1, a1) = bind_hw(&mut hw_state, &heap1);
            assert_eq!(a1, 1);
            assert_eq!(bind_hw(&mut hw_state, &heap1), (idx1, 1));

            let (idx2, a2) = bind_hw(&mut hw_state, &heap2);
            assert_eq!(a2, 2, "new paging_id at same address must allocate a fresh extension descriptor");
            assert!(!hw_state.nvapi_views.as_deref().is_some_and(|v| v.contains_key(&(same_addr, heap1.paging_id()))));
            assert_eq!(hw_state.nvapi_views.as_deref().and_then(|v| v.get(&(same_addr, heap2.paging_id()))), Some(&idx2));
            assert_eq!(hw_state.singles.0, (same_addr, heap2.paging_id()));
            assert_eq!(hw_state.dynamic.len(), 2);
            assert_eq!(hw_state.dynamic[0].0, (same_addr, heap1.paging_id()));
            assert_eq!(hw_state.dynamic[1].0, (same_addr, heap2.paging_id()));
            hw_state.tables_done();
            assert!(hw_state.nvapi_views.as_deref().is_none_or(|v| v.is_empty()));
            // SAFETY: live device handle.
            unsafe { host.device.GetDeviceRemovedReason() }.unwrap();
        }
    }

    #[test]
    fn list_views_and_root_uav_slots_isolate_same_address_heap_generations() {
        let mut state = State::default();
        let reused_addr = 0x5000usize;
        let other_addr = 0x6000usize;
        let chunk = 0xBEEFusize;
        let buf_addr = 0x8000_1000u64;

        // Generation 1 at reused_addr and Generation 2 at other_addr.
        state.list_views.insert((reused_addr, 1, 0), 10);
        state.list_views.insert((reused_addr, 1, chunk), 11);
        state.list_views.insert((other_addr, 2, chunk), 21);
        state.root_uav_slots.insert((reused_addr, buf_addr, 1), (30, None));
        state.root_uav_slots.insert((other_addr, buf_addr, 2), (40, None));

        // Heap at reused_addr is destroyed and recreated with paging_id = 3 (ABA).
        state.prune_stale_view_heap_caches(reused_addr, 3);

        // Old generation 1 entries at reused_addr must be evicted; lookups for gen 3 must miss.
        assert!(!state.list_views.contains_key(&(reused_addr, 1, 0)));
        assert!(!state.list_views.contains_key(&(reused_addr, 1, chunk)));
        assert!(!state.list_views.contains_key(&(reused_addr, 3, 0)));
        assert!(!state.list_views.contains_key(&(reused_addr, 3, chunk)));
        assert!(!state.root_uav_slots.contains_key(&(reused_addr, buf_addr, 1)));
        assert!(!state.root_uav_slots.contains_key(&(reused_addr, buf_addr, 3)));

        // Unrelated live heap at other_addr (generation 2) must stay intact.
        assert_eq!(state.list_views.get(&(other_addr, 2, chunk)), Some(&21));
        assert_eq!(state.root_uav_slots.get(&(other_addr, buf_addr, 2)).map(|r| r.0), Some(40));

        // Fresh gen 3 entries insert cleanly and survive same-generation prune.
        state.list_views.insert((reused_addr, 3, chunk), 51);
        state.root_uav_slots.insert((reused_addr, buf_addr, 3), (61, None));
        state.prune_stale_view_heap_caches(reused_addr, 3);
        assert_eq!(state.list_views.get(&(reused_addr, 3, chunk)), Some(&51));
        assert_eq!(state.root_uav_slots.get(&(reused_addr, buf_addr, 3)).map(|r| r.0), Some(61));
    }

    #[test]
    fn composite_cb4_patch_neutralizes_screen_gradients_and_radial_falloff_exactly() {
        // Exact HLSL equations from `4e8f1a8:shaders/replace/7c649c422f6208e4.pixel.hlsl`
        // lines 204..461 and 660..685 evaluated against `COMPOSITE_CB4_PATCH_BYTES`.
        let mut cb = [0u8; 1024];
        // Fill unrelated CB4 regions with non-trivial sentinel values to prove they are untouched.
        for (i, chunk) in cb.chunks_exact_mut(4).enumerate() {
            chunk.copy_from_slice(&(0.1234f32 + i as f32).to_le_bytes());
        }
        cb[COMPOSITE_CB4_PATCH_START..COMPOSITE_CB4_PATCH_END]
            .copy_from_slice(&COMPOSITE_CB4_PATCH_BYTES);

        let cb1 = |off: usize| -> f32 {
            f32::from_le_bytes(cb[off..off + 4].try_into().unwrap())
        };
        let cb4 = |off: usize| -> [f32; 4] {
            [cb1(off), cb1(off + 4), cb1(off + 8), cb1(off + 12)]
        };
        let saturate = |x: f32| -> f32 { x.clamp(0.0, 1.0) };
        let mul_legacy = |a: f32, b: f32| -> f32 {
            if a == 0.0 || b == 0.0 { 0.0 } else { a * b }
        };
        let max_gcn = |a: f32, b: f32| -> f32 {
            let au = a.to_bits();
            let bu = b.to_bits();
            if ((au | bu) & 0x7FFF_FFFF) == 0 {
                f32::from_bits(au & bu)
            } else {
                a.max(b)
            }
        };
        let max_zero = |x: f32| -> f32 { if x > 0.0 { x } else { 0.0 } };

        // Verify exact byte offsets & untouched neighbor bytes.
        assert_eq!(COMPOSITE_CB4_PATCH_START, 592);
        assert_eq!(COMPOSITE_CB4_PATCH_END, 804);
        assert_eq!(COMPOSITE_CB4_PATCH_BYTES.len(), 212);
        assert_eq!(cb1(588), 0.1234f32 + (588 / 4) as f32);
        assert_eq!(cb1(804), 0.1234f32 + (804 / 4) as f32);

        let r620 = cb4(784);
        let r665 = cb4(656);
        let r685 = cb4(672);
        let r705 = cb4(688);
        let r725 = cb4(704);
        let r769 = cb1(800);
        let r838 = cb4(720);
        let r858 = cb4(736);
        let r878 = cb4(752);
        let r898 = cb4(768);
        let r2181 = cb4(608);

        // Sweep full screen UV grid [0.0..=1.0]^2 plus varied auto-exposure texels and scene RGB.
        let texel_samples: &[[f32; 3]] = &[
            [0.0, 0.0, 0.0],
            [0.25, 0.5, 1.0],
            [4.5, 12.0, 100.0],
            [-0.5, -2.0, 0.001],
        ];
        let scene_samples: &[[f32; 3]] = &[
            [0.0, 0.0, 0.0],
            [0.18, 0.42, 0.87],
            [1.0, 1.0, 1.0],
            [12.5, 0.0001, 4.25],
        ];
        for iy in 0..=16 {
            let uv_y = iy as f32 / 16.0;
            for ix in 0..=16 {
                let uv_x = ix as f32 / 16.0;
                for &t2 in texel_samples {
                    for &t3 in texel_samples {
                        // --- Vertical screen gradient (L220-305) ---
                        let _737 = saturate(uv_y - r685[3]);
                        let _744 = saturate(saturate(mul_legacy(r725[0], _737)) - r705[3]);
                        let _789 = saturate(r665[3] + saturate(mul_legacy(r725[1], uv_y)));
                        let _804 = max_gcn(r769, r725[2].mul_add(t2[0], r665[0]));
                        let _811 = max_gcn(r769, r725[2].mul_add(t2[0], r665[1]));
                        let _818 = max_gcn(r769, r725[2].mul_add(t2[0], r665[2]));
                        let _909 = max_gcn(r769, r725[3].mul_add(t2[1], r685[1]));
                        let _916 = max_gcn(r769, r725[3].mul_add(t2[1], r685[0]));
                        let _923 = max_gcn(r769, r725[3].mul_add(t2[1], r685[2]));
                        let _936 = max_gcn(r769, r838[0].mul_add(t2[2], r705[0]));
                        let _943 = max_gcn(r769, r838[0].mul_add(t2[2], r705[1]));
                        let _950 = max_gcn(r769, r838[0].mul_add(t2[2], r705[2]));
                        let _954 = r620[2].mul_add((_936 + _804).mul_add(0.5, -_916), _916);
                        let _955 = r620[2].mul_add((_943 + _811).mul_add(0.5, -_909), _909);
                        let _956 = r620[2].mul_add((_950 + _818).mul_add(0.5, -_923), _923);
                        let _957 = (_954 - _804).mul_add(_789, _804);
                        let _958 = (_955 - _811).mul_add(_789, _811);
                        let _959 = (_956 - _818).mul_add(_789, _818);
                        let _964 = ((_950 - _956).mul_add(_744, _956) - _959).mul_add(uv_y, _959);
                        let _970 = ((_936 - _954).mul_add(_744, _954) - _957).mul_add(uv_y, _957);
                        let _971 = ((_943 - _955).mul_add(_744, _955) - _958).mul_add(uv_y, _958);
                        assert!(_970.is_finite() && _971.is_finite() && _964.is_finite());
                        assert_eq!((_970, _971, _964), (1.0, 1.0, 1.0), "vert grad at ({uv_x},{uv_y})");

                        // --- Horizontal screen gradient (L298-377) ---
                        let _963 = saturate(uv_x - r878[0]);
                        let _972 = saturate(saturate(mul_legacy(r898[1], _963)) - r898[0]);
                        let _983 = saturate(r858[0] + saturate(mul_legacy(r898[2], uv_x)));
                        let _1050 = max_gcn(r769, r620[1].mul_add(t3[2], r878[1]));
                        let _1008 = max_gcn(r769, r898[3].mul_add(t3[0], r838[1]));
                        let _1083 = max_gcn(r769, r620[1].mul_add(t3[2], r878[2]));
                        let _1101 = max_gcn(r769, r620[1].mul_add(t3[2], r878[3]));
                        let _1046 = max_gcn(r769, r898[3].mul_add(t3[0], r838[2]));
                        let _1058 = max_gcn(r769, r898[3].mul_add(t3[0], r838[3]));
                        let _1065 = max_gcn(r769, r620[0].mul_add(t3[1], r858[1]));
                        let _1072 = max_gcn(r769, r620[0].mul_add(t3[1], r858[2]));
                        let _1079 = max_gcn(r769, r620[0].mul_add(t3[1], r858[3]));
                        let _1117 = ((_1050 + _1008).mul_add(0.5, -_1065)).mul_add(r620[3], _1065);
                        let _1123 = r620[3].mul_add((_1101 + _1058).mul_add(0.5, -_1079), _1079);
                        let _1126 = ((_1083 + _1046).mul_add(0.5, -_1072)).mul_add(r620[3], _1072);
                        let _1132 = (_1117 - _1008).mul_add(_983, _1008);
                        let _1136 = (_1123 - _1058).mul_add(_983, _1058);
                        let _1138 = (_1126 - _1046).mul_add(_983, _1046);
                        let _1142 = ((_1101 - _1123).mul_add(_972, _1123) - _1136).mul_add(uv_x, _1136);
                        let _1143 = ((_1083 - _1126).mul_add(_972, _1126) - _1138).mul_add(uv_x, _1138);
                        let _1144 = ((_1050 - _1117).mul_add(_972, _1117) - _1132).mul_add(uv_x, _1132);
                        assert!(_1144.is_finite() && _1143.is_finite() && _1142.is_finite());
                        assert_eq!((_1144, _1143, _1142), (1.0, 1.0, 1.0), "horiz grad at ({uv_x},{uv_y})");

                        // --- Scene RGB multiply (L378-389) ---
                        for &rgb in scene_samples {
                            let out_r = mul_legacy(mul_legacy(_970, rgb[0]), _1144);
                            let out_g = mul_legacy(mul_legacy(_971, rgb[1]), _1143);
                            let out_b = mul_legacy(mul_legacy(_964, rgb[2]), _1142);
                            assert_eq!([out_r, out_g, out_b], rgb);
                        }

                        // --- Radial falloff _1336 (L394-440 & L666-685) ---
                        let _2185 = r2181[3];
                        assert_eq!(_2185.to_bits(), 0u32);
                        let mut _1336 = 0u32;
                        if _2185.to_bits() != 0 {
                            let r1228 = cb4(592);
                            let r1248 = cb4(624);
                            let r1262 = cb4(640);
                            let dx = uv_x - r1228[0];
                            let dy = uv_y - r1228[1];
                            let _1272 = r1248[3].mul_add(dy, mul_legacy(r1248[2], dx));
                            let _1273 = r1248[1].mul_add(dy, mul_legacy(r1248[0], dx));
                            let _1277 = mul_legacy(r1228[3], _1272);
                            let _1281 = mul_legacy(r1228[2], _1273);
                            let _1283 = _1281.mul_add(_1281, _1277.mul_add(_1277, -r1262[0]));
                            let _1293 = max_zero(mul_legacy(r1262[3], _1283));
                            let _1330 = if 1.0 > _1293 {
                                1.0 - (-10.0 * _1293).exp2()
                            } else {
                                0.99805 + if _1293 - 1.0 > 0.0 { (10.0 * (_1293 - 2.0)).exp2() } else { 0.0 }
                            };
                            _1336 = mul_legacy(_2185, _1330).to_bits();
                        }
                        assert_eq!(_1336, 0u32);
                        assert_eq!(f32::from_bits(_1336), 0.0);
                    }
                }
            }
        }
    }

    #[test]
    fn composite_cb4_override_table_packs_alignment_patches_slot42_and_strips_shifts() {
        let title_null = 0x0000_00FFu32;
        let heap_word = larp_shader::emit::BYTES_IN_HEAP | 0x1234_5678;
        let table_a = vec![pack_shift_into_word(11, 4), heap_word, pack_shift_into_word(19, 8)];
        let mut table_b = vec![pack_shift_into_word(7, 12); 45];
        table_b[COMPOSITE_CB4_ENTRY_IDX as usize] = larp_shader::emit::CONSTANTS_IN_HEAP | 0x42;
        let patched_slot = 0x0000_7777u32;

        // Flat-table mode: 64-word alignment between tables, 4-word multiple lengths, shift stripping on.
        let mut own = Vec::new();
        let (sa, la) = append_composite_override_table(&mut own, &table_a, table_a.len(), true, true, title_null, None);
        let (sb, lb) = append_composite_override_table(
            &mut own,
            &table_b,
            table_b.len(),
            true,
            true,
            title_null,
            Some((COMPOSITE_CB4_ENTRY_IDX as usize, patched_slot)),
        );
        assert_eq!((sa, la), (0, 4));
        assert_eq!(sb, 64);
        assert_eq!(lb, 48);
        // Table A: shifts stripped, BYTES_IN_HEAP preserved, padded to 4 words with title_null.
        assert_eq!(own[0], 11);
        assert_eq!(own[1], heap_word);
        assert_eq!(own[2], 19);
        assert_eq!(own[3], title_null);
        assert!(own[4..64].iter().all(|&w| w == title_null));
        // Table B: entry 42 replaced with patched_slot, neighbors shift-stripped, padded to 48 words.
        assert_eq!(own[sb + COMPOSITE_CB4_ENTRY_IDX as usize], patched_slot);
        assert_eq!(own[sb + COMPOSITE_CB4_ENTRY_IDX as usize - 1], 7);
        assert_eq!(own[sb + COMPOSITE_CB4_ENTRY_IDX as usize + 1], 7);
        assert!(own[sb + 45..sb + 48].iter().all(|&w| w == title_null));

        // Non-flat, packed-shifts preserved mode.
        let mut own_packed = Vec::new();
        let (sa2, la2) = append_composite_override_table(&mut own_packed, &table_a, table_a.len(), false, false, title_null, None);
        let (sb2, lb2) = append_composite_override_table(
            &mut own_packed,
            &table_b,
            table_b.len(),
            false,
            false,
            title_null,
            Some((COMPOSITE_CB4_ENTRY_IDX as usize, patched_slot)),
        );
        assert_eq!((sa2, la2), (0, 3));
        assert_eq!((sb2, lb2), (3, 45));
        assert_eq!(own_packed[0], pack_shift_into_word(11, 4));
        assert_eq!(own_packed[sb2 + COMPOSITE_CB4_ENTRY_IDX as usize], patched_slot);
        assert_eq!(own_packed[sb2 + 1], pack_shift_into_word(7, 12));
    }

    #[test]
    fn rect_indirect_cache_dedups_within_epoch_and_invalidates_on_bump() {
        let mut cache: RectIndirectCache<u64> = RectIndirectCache::default();
        let k1 = RectIndirectKey {
            mesh: true,
            kind: 0,
            stride: 16,
            max: 1,
            arguments: 0x1000,
            count: None,
        };
        let k2 = RectIndirectKey {
            arguments: 0x2000,
            ..k1
        };
        assert!(cache.lookup(10, 3, k1).is_none());
        cache.insert(10, 3, k1, 0xAAAA, 64, 24);
        cache.insert(10, 3, k2, 0xBBBB, 88, 24);
        // Both consecutive and interleaved keys hit within the same (list_id, epoch).
        assert_eq!(cache.lookup(10, 3, k1), Some((0xAAAA, 64, 24)));
        assert_eq!(cache.lookup(10, 3, k2), Some((0xBBBB, 88, 24)));
        // Different mode (vs vs ms) misses cleanly.
        assert!(cache.lookup(10, 3, RectIndirectKey { mesh: false, ..k1 }).is_none());
        // Epoch bump invalidates all entries!
        assert!(cache.lookup(10, 4, k1).is_none());
        assert!(cache.lookup(10, 4, k2).is_none());
        // List switch invalidates all entries!
        cache.insert(10, 4, k1, 0xCCCC, 112, 24);
        assert!(cache.lookup(11, 4, k1).is_none());
    }

    #[test]
    fn unified_state_lifecycle_prunes_and_resets_wave_a_wave_b_and_cpu_thin_caches() {
        let mut state = Box::<State>::default();
        assert!(state.rect_indirect_cache.is_none());
        let kept_addr = 0x1000usize;
        let stale_addr = 0x2000usize;
        state.heap_pass_owed = 42;
        state.heap_pass_heap = kept_addr;
        let mut cache = Box::<StaticViewTableCache>::default();
        let life_stale = StaticViewLife {
            compute: true,
            part: 0,
            list: 10,
            live: 1,
            heap: (stale_addr, 1),
            counts: Counts::default(),
        };
        let life_kept = StaticViewLife {
            compute: false,
            part: 0,
            list: 10,
            live: 1,
            heap: (kept_addr, 2),
            counts: Counts::default(),
        };
        cache.insert(1, life_stale, &[], &[], 0xDEAD);
        cache.insert(2, life_kept, &[], &[], 0xBEEF);
        state.static_view_tables = Some(cache);
        // Heap-address ABA prune evicts old generation at stale_addr while preserving kept_addr.
        state.prune_stale_view_heap_caches(stale_addr, 2);
        let tables = state.static_view_tables.as_deref().unwrap();
        assert_eq!(tables.live_len(), 1);
        assert_eq!(tables.lookup(1, life_stale, &[], &[]), None);
        assert_eq!(tables.lookup(2, life_kept, &[], &[]), Some(0xBEEF));

        // `tables_done` clears `static_view_tables`, `rect_indirect_cache`, and `bind_cache`.
        state.bind_cache[0].valid = true;
        state.bind_cache[1].valid = true;
        state.tables_done();
        assert_eq!(state.static_view_tables.as_deref().unwrap().live_len(), 0);
        assert!(!state.bind_cache[0].valid && !state.bind_cache[1].valid);

        // `reset` clears `heap_pass_owed` / `heap_pass_heap`, `static_view_tables`, and `rect_indirect_cache`.
        state
            .static_view_tables
            .as_deref_mut()
            .unwrap()
            .insert(3, life_kept, &[], &[], 0xCAFE);
        state.reset(std::ptr::null());
        assert_eq!(state.heap_pass_owed, 0);
        assert_eq!(state.heap_pass_heap, 0);
        assert_eq!(state.static_view_tables.as_deref().unwrap().live_len(), 0);
    }

    #[test]
    fn static_view_versions_are_disjoint_across_recorders_and_block_rollover() {
        let first = std::thread::spawn(next_built_version).join().unwrap();
        let other = std::thread::spawn(next_built_version).join().unwrap();
        assert_ne!(first, other);
        assert_ne!(first, 0);
        let start = next_built_version();
        for _ in 0..BUILT_VERSION_BLOCK {
            let version = next_built_version();
            assert!(![0, start, first, other].contains(&version));
        }
    }

    #[test]
    fn packed_shift_selection_follows_words_through_reuse() {
        let mut built = Built::default();
        assert!(!built.strip_shifts(false));
        built.words.push(pack_shift_into_word(7, 4));
        built.has_packed_shifts = has_packed_shift(&built.words);
        assert!(built.strip_shifts(false));
        assert!(!built.strip_shifts(true));
        built.reuse();
        assert!(!built.strip_shifts(false));
    }

    #[test]
    fn static_view_fast_cache_o1_hit_and_invalidation() {
        let mut cache = StaticViewTableCache::default();
        let life1 = StaticViewLife {
            compute: false,
            part: 1,
            list: 42,
            live: 7,
            heap: (0x1000, 1),
            counts: Counts::default(),
        };
        let life2 = StaticViewLife { heap: (0x2000, 2), ..life1 };
        let key_v1 = StaticViewFastKey {
            views_ptr: 0xABCD,
            views_len: 24,
            tables_len: 2,
            tables: [(0, 0, 11), (1, 1, 22), (0, 0, 0), (0, 0, 0)],
        };
        let key_v2 = StaticViewFastKey {
            tables: [(0, 0, 11), (1, 1, 23), (0, 0, 0), (0, 0, 0)],
            ..key_v1
        };

        // Empty prune is an O(1) no-op.
        cache.prune_heap(0x1000, 99);
        assert_eq!(cache.live_count, 0);

        cache.fast_insert(77, life1, key_v1, 0x1111_0000);
        assert_eq!(cache.fast_lookup(77, life1, key_v1), Some(0x1111_0000));
        // Bumping Built::version misses cleanly (no stale descriptor table reuse).
        assert_eq!(cache.fast_lookup(77, life1, key_v2), None);
        // Same-heap live paging_id prune keeps the entry intact.
        cache.prune_heap(0x1000, 1);
        assert_eq!(cache.fast_lookup(77, life1, key_v1), Some(0x1111_0000));

        // Insert a second heap entry and verify ABA prune evicts ONLY stale heap 0x1000 gen 1.
        cache.fast_insert(88, life2, key_v2, 0x2222_0000);
        cache.prune_heap(0x1000, 2);
        assert_eq!(cache.fast_lookup(77, life1, key_v1), None);
        assert_eq!(cache.fast_lookup(88, life2, key_v2), Some(0x2222_0000));

        // Epoch clear invalidates fast_sets as well as sets.
        cache.clear();
        assert_eq!(cache.fast_lookup(88, life2, key_v2), None);
        assert_eq!(cache.live_count, 0);
    }

    #[test]
    fn static_view_table_layout_tight_slots_and_bounds_safety() {
        use larp_shader::emit::StaticView;
        let sv = |reg: u8, uav: bool| StaticView {
            table_slot: 0,
            entry_idx: u16::from(reg),
            reg,
            uav,
            shape: 11,
            comp_ty: 0,
            comp_count: 1,
        };
        let cs = larp_shader::emit::MAX_STATIC_SRVS_CS as u32;
        let ps = larp_shader::emit::MAX_STATIC_SRVS_PS as u32;
        // Real view heap geometry: dynamic_base=600_000, dynamic=131_072, total=993_216 (STAGED=262_144 tail).
        let (db, dc, tot) = (600_000u32, 131_072u32, 993_216u32);
        // CS SRV-only (t0..t3): 4 slots instead of 48, base_backstep=0.
        assert_eq!(static_view_table_layout(&[sv(0, false), sv(3, false)], cs, db, dc, tot), (4, 0));
        // CS UAV-only (u0..u1): 2 slots instead of 48, base_backstep=32 -> table_base = first - 32.
        let (alloc, back) = static_view_table_layout(&[sv(0, true), sv(1, true)], cs, db, dc, tot);
        assert_eq!((alloc, back), (2, 32));
        // Even at worst-case first = db + dc - alloc, table_base + 48 <= total_slots and table_base >= 0.
        let worst_first = db + dc - alloc;
        let table_base = worst_first.checked_sub(back).expect("no underflow");
        assert!(table_base + 48 <= tot);
        // CS Mixed SRV (t0..t5) + UAV (u0..u2): 32 + 3 = 35 slots instead of 48.
        assert_eq!(
            static_view_table_layout(&[sv(5, false), sv(2, true)], cs, db, dc, tot),
            (35, 0)
        );
        // Tiny synthetic heap with zero tail headroom falls back safely to full 48 slots.
        assert_eq!(static_view_table_layout(&[sv(0, false), sv(2, false)], cs, 10, 64, 74), (48, 0));
        // Tiny synthetic heap with dynamic_base < 32 cannot backstep UAV-only; allocates 32 + u + 1 with tail room.
        assert_eq!(static_view_table_layout(&[sv(1, true)], cs, 8, 64, 200), (34, 0));
        // PS 64-SRV layout: SRV-only t0..t47 -> tight 48 slots; t0..t63 -> 64 slots; mixed t5+u2 -> 67 slots; zero-tail -> 80 slots.
        assert_eq!(static_view_table_layout(&[sv(0, false), sv(47, false)], ps, db, dc, tot), (48, 0));
        assert_eq!(static_view_table_layout(&[sv(0, false), sv(63, false)], ps, db, dc, tot), (64, 0));
        assert_eq!(static_view_table_layout(&[sv(0, true), sv(1, true)], ps, db, dc, tot), (2, 64));
        assert_eq!(static_view_table_layout(&[sv(5, false), sv(2, true)], ps, db, dc, tot), (67, 0));
        assert_eq!(static_view_table_layout(&[sv(0, false), sv(2, false)], ps, 10, 64, 74), (80, 0));
    }

    #[test]
    fn static_view_table_cache_keys_raw_constants_and_holds_over_256_entries() {
        use larp_shader::emit::StaticView;
        let mut cache = StaticViewTableCache::default();
        let life = StaticViewLife {
            compute: true,
            part: 1,
            list: 42,
            live: 7,
            heap: (0x1000, 3),
            counts: Counts::default(),
        };
        let views = [StaticView {
            table_slot: 0,
            entry_idx: 0,
            reg: 0,
            uav: false,
            shape: 11,
            comp_ty: 0,
            comp_count: 1,
        }];
        let k1 = [ResolvedSlotKey::RawBuf { buf: 0xAAAA, offset: 256, bytes: 512 }];
        let k2 = [ResolvedSlotKey::RawBuf { buf: 0xAAAA, offset: 512, bytes: 512 }];
        cache.insert(10, life, &views, &k1, 0x1111);
        cache.insert(10, life, &views, &k2, 0x2222);
        // Same bucket, 2-way associative: both distinct constant offsets hit without thrashing!
        assert_eq!(cache.lookup(10, life, &views, &k1), Some(0x1111));
        assert_eq!(cache.lookup(10, life, &views, &k2), Some(0x2222));
        // Different counts invalidates cleanly.
        let mut life_moved = life;
        life_moved.counts.moved = 1;
        assert_eq!(cache.lookup(10, life_moved, &views, &k1), None);
        // Inserting 256 distinct buckets holds all 256 (vs old 32-entry linear Vec cap).
        cache.clear();
        for i in 0..256u64 {
            let k = [ResolvedSlotKey::Staged(i as u32)];
            cache.insert(i, life, &views, &k, 0x10_000 + i);
        }
        assert_eq!(cache.live_len(), 256);
        for i in 0..256u64 {
            let k = [ResolvedSlotKey::Staged(i as u32)];
            assert_eq!(cache.lookup(i, life, &views, &k), Some(0x10_000 + i));
        }
    }

    #[test]
    fn bilateral_grid_cs_cb_patch_preserves_prefix_suffix_and_neutralizes_gradients_and_falloff() {
        // Exact layout of `CS_ComputeLuminanceBilateralGrid_fd055897` (`fd46520032208bed`)
        // CB at Table 1 + 0x80 (entry 4):
        //   [0x00..0x08): s[4:5] secondary blend params (preserved live)
        //   [0x10..0xE4): 212-byte radial falloff + vertical/horizontal gradient block (-576 vs PS_Composite)
        //   [0xF0..0x100): s[76:79] (1/width, 1/height, width, height) (preserved live)
        let target = crate::tonemap::vignette_cb_target(crate::tonemap::BILATERAL_GRID_SHADER)
            .expect("bilateral grid CS target");
        assert_eq!((target.table_slot, target.entry_idx, target.patch_start), (1, 4, 16));
        let patch_end = target.patch_start + COMPOSITE_CB4_PATCH_LEN;
        assert_eq!(patch_end, 228);

        let mut cb = [0u8; 256];
        let put_f32 = |buf: &mut [u8], off: usize, v: f32| buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        put_f32(&mut cb, 0, 0.25);
        put_f32(&mut cb, 4, 0.75);
        put_f32(&mut cb, 240, 1.0 / 3840.0);
        put_f32(&mut cb, 244, 1.0 / 2160.0);
        put_f32(&mut cb, 248, 3840.0);
        put_f32(&mut cb, 252, 2160.0);

        cb[target.patch_start..patch_end].copy_from_slice(&COMPOSITE_CB4_PATCH_BYTES);

        let cb1 = |off: usize| f32::from_le_bytes(cb[off..off + 4].try_into().unwrap());
        let cb4 = |off: usize| [cb1(off), cb1(off + 4), cb1(off + 8), cb1(off + 12)];

        // Prefix [0..16) and suffix [228..256) are completely untouched.
        assert_eq!(cb1(0), 0.25);
        assert_eq!(cb1(4), 0.75);
        assert_eq!(cb4(240), [1.0 / 3840.0, 1.0 / 2160.0, 3840.0, 2160.0]);

        // Offset 0x2C (44) -> s98 radial falloff strength is exactly +0.0, skipping 0450..04cc.
        assert_eq!(cb1(44).to_bits(), 0u32);
        // Offset 0xE0 (224) -> s29 gradient min clamp floor is 0.0.
        assert_eq!(cb1(224).to_bits(), 0u32);

        // Shift -576 maps PS_Composite [656..804) -> CS [80..228): verify vertical & horizontal
        // gradients evaluate to exact (1.0, 1.0, 1.0) across all UVs and exposure texels.
        let r80 = cb4(80);
        let r96 = cb4(96);
        let r112 = cb4(112);
        let r128 = cb4(128);
        let r144 = cb4(144);
        let r160 = cb4(160);
        let r176 = cb4(176);
        let r192 = cb4(192);
        let r208 = cb4(208);
        let floor = cb1(224);
        assert_eq!([r80[0], r80[1], r80[2]], [1.0, 1.0, 1.0]);
        assert_eq!([r96[0], r96[1], r96[2]], [1.0, 1.0, 1.0]);
        assert_eq!([r112[0], r112[1], r112[2]], [1.0, 1.0, 1.0]);
        assert_eq!(r128, [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(r144, [0.0, 1.0, 1.0, 1.0]);
        assert_eq!(r160, [0.0, 1.0, 1.0, 1.0]);
        assert_eq!(r176, [0.0, 1.0, 1.0, 1.0]);
        assert_eq!(r192, [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(r208, [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(floor, 0.0);

        // Verify `append_composite_override_table` patches Table 1 entry 4 in non-flat `t252` mode
        // (matching `CS_ComputeLuminanceBilateralGrid_fd055897` `flat_tables = []`, `needs_t252 = true`).
        let title_null = 0x0000_00FFu32;
        let table0 = vec![10u32, 11, 12, 13, 14];
        let mut table1 = vec![20u32, 21, 22, 23, larp_shader::emit::CONSTANTS_IN_HEAP | 0x99];
        let patched_slot = 0x0000_5555u32;
        let mut own = Vec::new();
        let (s0, l0) = append_composite_override_table(&mut own, &table0, table0.len(), false, false, title_null, None);
        let (s1, l1) = append_composite_override_table(
            &mut own,
            &table1,
            table1.len(),
            false,
            false,
            title_null,
            Some((target.entry_idx as usize, patched_slot)),
        );
        assert_eq!((s0, l0), (0, 5));
        assert_eq!((s1, l1), (5, 5));
        assert_eq!(&own[s0..s0 + l0], &table0[..]);
        assert_eq!(own[s1 + 3], 23);
        assert_eq!(own[s1 + 4], patched_slot);
        table1[4] = patched_slot;
        assert_eq!(&own[s1..s1 + l1], &table1[..]);
    }

    #[test]
    fn a_whole_heap_store_is_judged_again_for_the_next_shader_of_the_list() {
        let name = concat!(module_path!(), "::a_whole_heap_store_is_judged_again_for_the_next_shader_of_the_list");
        crate::cardmem::isolated_gpu_test(name, None, || {
            use crate::heapfeed;
            let _tracking = heapfeed::p3::TestScope::enter(heapfeed::p3::Mode::Off);
            let (base, len) = (0x7fff_fedc_0000, 0x10_0000);
            heapfeed::test_cpu_constant_pools(base);
            let fed = crate::shadow::Shadow::fed_copy_for_test(base, len).expect("fed copy");
            let list = crate::host::host().unwrap().new_list().expect("host list");
            let bind = |kind, at, len, writes, pipeline: Option<&str>| {
                let writer = pipeline.map(|pipeline| heapfeed::StoreWriter { pipeline, can_store: true });
                readable_buffer(&list, kind, &fed, at, len, writes, writer).1
            };
            let audited = Some("[compute 1c4b3c0547e3e6fa]");
            let elsewhere = bind(ResourceType::Uav, base, 0x100, Some(true), None);
            assert!(matches!(elsewhere, Some(Steady::Held { writes: true })), "no pool is in reach");
            let read = bind(ResourceType::Srv, base, len, None, None);
            assert!(matches!(read, Some(Steady::Held { writes: false })), "a read leaves the write owed");
            assert!(bind(ResourceType::Uav, base, len, Some(false), None).is_none(), "a shader that only reads leaves the write owed");
            assert!(bind(ResourceType::Uav, base, len, Some(true), audited).is_none(), "the next shader is judged by its own name");
            assert_eq!((heapfeed::certified_alias_views(), heapfeed::pool_decertified_mask()), (1, 0));
            assert!(bind(ResourceType::Uav, base, len, Some(true), Some("[compute 1c4b3c0547e3e6fb]")).is_none());
            assert_eq!((heapfeed::certified_alias_unaudited(), heapfeed::pool_decertified_mask()), (1, 3));
            list.close();
            list.release();
        });
    }

    #[test]
    fn p3_readonly_then_write_uav_on_same_list_records_exclusion() {
        let Some(host) = crate::host::host() else {
            panic!("expected D3D12 host for p3_readonly_then_write_uav_on_same_list_records_exclusion");
        };
        let _scope = crate::heapfeed::p3::TestScope::enter(crate::heapfeed::p3::Mode::WholeAux);
        let start = 0x3000_0000u64;
        let heap_len = 0x10_0000u64;
        let fed = crate::shadow::Shadow::fed_copy_for_test(start, heap_len).expect("fed copy");
        let list = host.new_list().expect("host list");

        let mut seen = Seen::default();
        seen.begin(&list, 1);
        let slot = 3usize;
        seen.named.set(slot);
        let uav_addr = start + 0x4000;
        let uav_len = 0x200u64;

        // 1. First bind on this list is an SRV on the fed heap: marks `owned_read`
        //    but MUST NOT mark `owned_write` while `p3` tracks GPU writes.
        let (_, srv_steady) = readable_buffer(&list, ResourceType::Srv, &fed, uav_addr, uav_len, Some(false), None);
        let srv_steady = srv_steady.expect("fed SRV is steady for reads");
        seen.made_ready(&list, slot, srv_steady);
        assert!(seen.ready(&list, slot, ResourceType::Srv, false).is_some());
        assert!(
            seen.ready(&list, slot, ResourceType::Uav, false).is_none(),
            "fed SRV bind must not mark owned_write while p3 tracks GPU writes",
        );

        // 2. Next bind on the SAME list is a read-only UAV (`writes = Some(false)`):
        //    must stay owed (`None`), leave `owned_write` unset, and record no exclusion.
        let (_, ro_steady) = readable_buffer(&list, ResourceType::Uav, &fed, uav_addr, uav_len, Some(false), None);
        assert!(ro_steady.is_none(), "read-only fed UAV bind must stay owed under p3");
        assert!(
            seen.ready(&list, slot, ResourceType::Uav, false).is_none(),
            "read-only fed UAV must not mark owned_write",
        );
        assert!(
            _scope.tracked_spans(start as usize, (start + heap_len) as usize).is_empty(),
            "read-only UAV must not record a p3 GPU write exclusion",
        );

        // 3. Subsequent writing shader on the SAME list & SAME slot (`writes = Some(true)`):
        //    `Seen::ready` still misses, so `readable_buffer` runs, records the p3 exclusion,
        //    and now marks `owned_write` for the rest of this list.
        assert!(seen.ready(&list, slot, ResourceType::Uav, false).is_none());
        let (_, wr_steady) = readable_buffer(&list, ResourceType::Uav, &fed, uav_addr, uav_len, Some(true), None);
        let wr_steady = wr_steady.expect("writing fed UAV becomes steady once exclusion is recorded");
        seen.made_ready(&list, slot, wr_steady);
        assert!(
            seen.ready(&list, slot, ResourceType::Uav, false).is_some(),
            "writing fed UAV now marks owned_write for the remainder of the list",
        );
        assert_eq!(
            _scope.tracked_spans(start as usize, (start + heap_len) as usize),
            vec![(uav_addr as usize, (uav_addr + uav_len) as usize)],
            "writing shader after read-only UAV on the same list must record p3 exclusion",
        );

        list.close();
        list.release();
    }
}

fn names_a_depth_or_its_stencil(words: &[u32; 10]) -> bool {
    const STENCIL_PLANE: u32 = 1;
    let srv = unsafe { std::ptr::from_ref(words).cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>().read_unaligned() };
    if srv.ViewDimension != D3D12_SRV_DIMENSION_TEXTURE2D {
        return false;
    }
    let view = unsafe { srv.Anonymous.Texture2D };
    view.MostDetailedMip == 0 && view.PlaneSlice <= STENCIL_PLANE
}
