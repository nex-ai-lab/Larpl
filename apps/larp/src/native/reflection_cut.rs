//! Phase 0x4b opaque resolve. Patch only verified direct edges before entry.
//! Register alongside the native mode table with reflection_cut::install(base).
use anyhow::{Result, ensure};
use larp_gpu::rrdecode::frontdoor as rr;
use larp_gpu::rrhit::{self, PanePrepass, PanePrepassError};
use larp_hle::rtultra;
use std::cell::{Cell, RefCell};
use std::sync::Mutex;
use std::sync::atomic::{
    AtomicBool, AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};

static BASE: AtomicUsize = AtomicUsize::new(0);
static DIRTY: [AtomicBool; LAYERS] = [const { AtomicBool::new(false) }; LAYERS];

// Work issued before a live handback still belongs to the recording thread.
static OPEN_TICKETS: AtomicUsize = AtomicUsize::new(0);

struct Ticket;

impl Ticket {
    fn new() -> Self {
        OPEN_TICKETS.fetch_add(1, Relaxed);
        Self
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        OPEN_TICKETS.fetch_sub(1, Relaxed);
    }
}

fn has_open_ticket() -> bool {
    OPEN_TICKETS.load(Relaxed) != 0
}

struct Resolved {
    ctx: usize,
    epoch: u64,
    _ticket: Ticket,
}

struct PendingPrepass {
    result: Result<Prepass, Outcome>,
    _ticket: Ticket,
}

struct Prepass {
    generation: Generation,
    recording: PanePrepass,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Generation {
    toggle: u64,
    recreation: u64,
    reset: u64,
}

impl Generation {
    fn current(index: usize) -> Self {
        Self {
            toggle: rrhit::pane_toggle_epoch(index),
            recreation: RECREATIONS.load(Acquire),
            reset: larp_gpu::pt::current_epoch(),
        }
    }

    fn unchanged(self, now: Self) -> Result<(), Outcome> {
        if self.recreation != now.recreation {
            Err(Outcome::PaneRecreated)
        } else if self != now {
            Err(Outcome::PrepassStale)
        } else {
            Ok(())
        }
    }
}

thread_local! {
    static RESOLVED: [RefCell<Option<Resolved>>; LAYERS] = const { [const { RefCell::new(None) }; LAYERS] };
    static PREPASS: [Cell<Option<PendingPrepass>>; LAYERS] = const { [const { Cell::new(None) }; LAYERS] };
    static PREPASS_PHASE: Cell<usize> = const { Cell::new(0) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Entered,
    Resolved,
    NoTitleThread,
    OtherLayer,
    ReflectionsOff,
    DenoiserOff,
    NoContext,
    TitleDenoisers,
    CutOff,
    HashedPrepassFallback,
    TrackingOff,
    HistoryIndex,
    HistoryExtent,
    RayExtent,
    MissingInput,
    MissingOutput,
    ResolveRefused,
    HistoryCleared,
    GlassOff,
    PaneRate,
    PrepassList,
    PrepassMissing,
    PrepassUnavailable,
    PrepassRepeated,
    PaneRecreated,
    PrepassStale,
    PanePasses,
}

const OUTCOMES: [(Outcome, &str); 27] = [
    (Outcome::Entered, "entered"),
    (Outcome::Resolved, "resolved"),
    (Outcome::NoTitleThread, "not a title thread"),
    (Outcome::OtherLayer, "unexpected reflection layer"),
    (Outcome::ReflectionsOff, "0x876e10c is off"),
    (Outcome::DenoiserOff, "0x876e1c0 is off"),
    (Outcome::NoContext, "no graphics context"),
    (Outcome::TitleDenoisers, "title denoisers in use"),
    (Outcome::CutOff, "switched off"),
    (Outcome::HashedPrepassFallback, "a ray prepass runs on stock noise"),
    (Outcome::TrackingOff, "state tracking is off"),
    (Outcome::HistoryIndex, "history index out of range"),
    (Outcome::HistoryExtent, "history has no extent"),
    (Outcome::RayExtent, "ray radiance has no extent"),
    (Outcome::MissingInput, "an input has no resource"),
    (Outcome::MissingOutput, "an output has no resource"),
    (Outcome::ResolveRefused, "resolve refused"),
    (Outcome::HistoryCleared, "history cleared"),
    (Outcome::GlassOff, "glass disabled by the title"),
    (Outcome::PaneRate, "pane is not at full ray rate"),
    (Outcome::PrepassList, "the list changed during the prepass"),
    (Outcome::PrepassMissing, "prepass not observed"),
    (Outcome::PrepassUnavailable, "prepass recording unavailable"),
    (Outcome::PrepassRepeated, "multiple pane prepasses"),
    (Outcome::PaneRecreated, "the pane was made again since its prepass"),
    (Outcome::PrepassStale, "the pane was switched or reset since its prepass"),
    (Outcome::PanePasses, "native pane passes are not ready"),
];

impl Outcome {
    fn name(self) -> &'static str {
        OUTCOMES[self as usize].1
    }
}

impl From<PanePrepassError> for Outcome {
    fn from(error: PanePrepassError) -> Self {
        match error {
            PanePrepassError::StockNoise => Self::HashedPrepassFallback,
            PanePrepassError::Unavailable => Self::PrepassUnavailable,
            PanePrepassError::DifferentList => Self::PrepassList,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClearRefusal {
    TrackingOff,
    HistoryIndex,
    HistoryExtent,
    MissingStencil,
    MissingOutput,
    Extent,
    Stencil,
    Surface,
    Alias,
    Heap,
    Pipeline,
    List,
}

const CLEAR_REFUSALS: [(ClearRefusal, &str); 12] = [
    (ClearRefusal::TrackingOff, "state tracking is off"),
    (ClearRefusal::HistoryIndex, "history index out of range"),
    (ClearRefusal::HistoryExtent, "history has no extent"),
    (ClearRefusal::MissingStencil, "the scene stencil does not match"),
    (ClearRefusal::MissingOutput, "an output has no resource"),
    (ClearRefusal::Extent, "invalid extent"),
    (ClearRefusal::Stencil, "stencil not readable"),
    (ClearRefusal::Surface, "history surface not writable"),
    (ClearRefusal::Alias, "aliased history"),
    (ClearRefusal::Heap, "no descriptor heap"),
    (ClearRefusal::Pipeline, "no pipeline"),
    (ClearRefusal::List, "no open direct list"),
];

impl From<rr::ResetRefusal> for ClearRefusal {
    fn from(why: rr::ResetRefusal) -> Self {
        match why {
            rr::ResetRefusal::Extent => Self::Extent,
            rr::ResetRefusal::Stencil => Self::Stencil,
            rr::ResetRefusal::Surface => Self::Surface,
            rr::ResetRefusal::Alias => Self::Alias,
            rr::ResetRefusal::Heap => Self::Heap,
            rr::ResetRefusal::Pipeline => Self::Pipeline,
            rr::ResetRefusal::List => Self::List,
        }
    }
}

static COUNTS: [[AtomicU64; OUTCOMES.len()]; LAYERS] =
    [const { [const { AtomicU64::new(0) }; OUTCOMES.len()] }; LAYERS];
static REFUSED_CLEARS: [[AtomicU64; CLEAR_REFUSALS.len()]; LAYERS] =
    [const { [const { AtomicU64::new(0) }; CLEAR_REFUSALS.len()] }; LAYERS];

static LATER_LIST: [AtomicU64; LAYERS] = [const { AtomicU64::new(0) }; LAYERS];
static HASHED_TO_STOCK: [AtomicU64; LAYERS] = [const { AtomicU64::new(0) }; LAYERS];

fn count(layer: usize, outcome: Outcome) {
    COUNTS[layer][outcome as usize].fetch_add(1, Relaxed);
}

pub(super) fn counter_snapshot(reset: bool) -> serde_json::Value {
    let load = |counter: &AtomicU64| if reset { counter.swap(0, Relaxed) } else { counter.load(Relaxed) };
    let layers = std::array::from_fn::<_, LAYERS, _>(|layer| {
        let totals = COUNTS[layer].each_ref().map(load);
        let mut refusals = OUTCOMES.iter().filter_map(|&(outcome, name)| {
            let n = totals[outcome as usize];
            (n != 0 && !matches!(outcome, Outcome::Entered | Outcome::Resolved | Outcome::HistoryCleared))
                .then_some((name, n))
        }).collect::<Vec<_>>();
        let clears = CLEAR_REFUSALS.map(|(reason, name)| (name, load(&REFUSED_CLEARS[layer][reason as usize])));
        refusals.sort_by_key(|&(reason, n)| (std::cmp::Reverse(n), reason));
        refusals.truncate(8);
        serde_json::json!({
            "entered": totals[Outcome::Entered as usize],
            "resolved": totals[Outcome::Resolved as usize],
            "top_refusals": refusals,
            "history_cleared": totals[Outcome::HistoryCleared as usize],
            "history_clear_refusals": clears.into_iter().filter(|&(_, n)| n != 0).collect::<Vec<_>>(),
        })
    });
    serde_json::json!({"layers": layers})
}

fn report_exit() {
    rr::report_exit();
    for (outcome, name) in OUTCOMES {
        tracing::info!("reflection cut {name}={}", COUNTS[0][outcome as usize].load(Relaxed));
    }
    for (why, name) in CLEAR_REFUSALS {
        tracing::info!("reflection cut history clear refused, {name}={}", REFUSED_CLEARS[0][why as usize].load(Relaxed));
    }
    for layer in 1..LAYERS {
        tracing::info!(
            layer,
            resolved_on_a_later_list = LATER_LIST[layer].load(Relaxed),
            hashed_rays_left_to_the_title = HASHED_TO_STOCK[layer].load(Relaxed),
            "pane prepass pairing"
        );
        for (outcome, name) in OUTCOMES {
            tracing::info!(layer, reason = name, count = COUNTS[layer][outcome as usize].load(Relaxed), "reflection cut");
        }
        for (why, name) in CLEAR_REFUSALS {
            tracing::info!(layer, reason = name, count = REFUSED_CLEARS[layer][why as usize].load(Relaxed), "reflection history clear refused");
        }
    }
    tracing::info!("reflection cut history clear without a stencil layout={}", rr::resets_without_layout());
}

fn base() -> usize {
    BASE.load(Acquire)
}

// All addresses below belong to the installed image, current title TLS,
// or views pinned by the phase. No title callbacks from host recorder scope.
pub(super) unsafe fn read<T: Copy>(at: usize) -> T {
    unsafe { (at as *const T).read_unaligned() }
}

pub(super) unsafe fn global(rva: usize) -> usize {
    unsafe { read(base() + rva) }
}

pub(super) unsafe fn call(rva: usize) {
    let f: unsafe extern "system" fn() = unsafe { std::mem::transmute(base() + rva) };
    unsafe { f() };
}

unsafe fn context_call(rva: usize, arg: usize) {
    let f: unsafe extern "system" fn(usize) = unsafe { std::mem::transmute(base() + rva) };
    unsafe { f(arg) };
}

pub(super) unsafe fn backing(view: usize) -> usize {
    if view == 0 {
        return 0;
    }
    unsafe { read(view + 8) }
}

pub(super) unsafe fn resource(view: usize) -> usize {
    let texture = unsafe { backing(view) };
    if texture == 0 {
        return 0;
    }
    unsafe { read(texture + 0x20) }
}

const WHOLE_TEXTURE_FROM: u16 = 0xf000;

pub(super) unsafe fn target_extent(target: usize) -> Option<[u32; 2]> {
    if target == 0 {
        return None;
    }
    unsafe { mip_extent(backing(target), read::<u8>(target + 0x12) >> 1 & 15) }
}

pub(super) unsafe fn view_extent(view: usize) -> Option<[u32; 2]> {
    if view == 0 {
        return None;
    }
    unsafe {
        let whole = read::<u16>(view + 0x16) >= WHOLE_TEXTURE_FROM;
        let mip = if whole { 0 } else { read::<u8>(view + 0x12) & 15 };
        mip_extent(backing(view), mip)
    }
}

unsafe fn mip_extent(tex: usize, mip: u8) -> Option<[u32; 2]> {
    if tex == 0 {
        return None;
    }
    let size = [0x38, 0x3a].map(|off| u32::from(unsafe { read::<u16>(tex + off) }) >> mip);
    (!size.contains(&0)).then_some(size)
}

unsafe fn refresh() -> bool {
    let ids = [0x9188b40, 0x9188b48, 0x9188b50].map(|rva| unsafe {
        let view = global(rva);
        if view == 0 || read::<u8>(view + 0x13) != (if rva == 0x9188b40 { 29 } else { 28 }) {
            return 0;
        }
        resource(view)
    });
    rr::register_front_door_guides(ids[0], ids[1], ids[2])
}

unsafe extern "system" fn create(arg: usize) {
    unsafe {
        context_call(0x5706610, arg);
        refresh();
        super::pt_frontdoor::create_targets();
    }
}

unsafe extern "system" fn destroy() {
    rr::clear_front_door_guides();
    rr::clear_captures();
    // Reflection histories outlive some G-buffer rebuilds. Keep a pending reset.
    unsafe { super::pt_frontdoor::destroy_targets(); call(0x355cbe0) };
}

const LAYERS: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LayerAddresses {
    raw: usize,
    distance: usize,
    owners: usize,
    spatial: usize,
    mirror: usize,
    parity: usize,
    uavs: [usize; 2],
    srvs: [usize; 2],
}

impl LayerAddresses {
    const fn indexed(layer: usize) -> Self {
        let slot = 8 * layer;
        let pair = 16 * layer;
        Self {
            raw: 0x876e210 + slot,
            distance: 0x876e2d0 + slot,
            owners: 0x876e3a0 + slot,
            spatial: 0x876e330 + slot,
            mirror: 0x876e8a0 + slot,
            parity: 0x876e190 + 4 * layer,
            uavs: [0x876e8f0 + pair, 0x876e8f8 + pair],
            srvs: [0x876e920 + pair, 0x876e928 + pair],
        }
    }

    const fn written(self) -> [usize; 4] {
        [self.spatial, self.mirror, self.uavs[0], self.uavs[1]]
    }

    fn output(self, index: usize, glass_temporal: bool, parity: usize) -> Option<(usize, usize)> {
        if index == 1 && !glass_temporal {
            Some((self.spatial, 0x876e318))
        } else {
            Some((*self.uavs.get(parity)?, *self.srvs.get(parity)?))
        }
    }
}

struct Layer {
    index: usize,
    raw: usize,
    distance: usize,
    owners: usize,
    spatial: usize,
    mirror: usize,
    history: Option<[usize; 2]>,
    target: usize,
    grid: [u32; 2],
    size: [u32; 2],
    epoch: u64,
}

#[derive(Clone, Copy)]
struct EpochInputs {
    grid: [u32; 2],
    size: [u32; 2],
    temporal: bool,
    cut: bool,
    toggle: u64,
    reset: u64,
    camera: Option<larp_gpu::dlssfg::Camera>,
}

static EPOCHS: [AtomicU64; LAYERS] = [const { AtomicU64::new(0) }; LAYERS];
static OBSERVED: [Mutex<Option<EpochInputs>>; LAYERS] = [const { Mutex::new(None) }; LAYERS];
static PANE_EXTENT: AtomicU64 = AtomicU64::new(0);
static RECREATIONS: AtomicU64 = AtomicU64::new(0);

fn camera_cut(a: Option<larp_gpu::dlssfg::Camera>, b: Option<larp_gpu::dlssfg::Camera>) -> bool {
    let (Some(a), Some(b)) = (a, b) else { return false };
    let motion: f32 = (0..3).map(|i| (a.matrix[3][i] - b.matrix[3][i]).powi(2)).sum();
    let forward: f32 = (0..3).map(|i| a.matrix[2][i] * b.matrix[2][i]).sum();
    let lens = (a.fov_degrees.to_radians() * 0.5).tan() / (b.fov_degrees.to_radians() * 0.5).tan();
    !(motion <= 25.0f32.powi(2) && forward >= 0.5 && (1.0 / 1.5..=1.5).contains(&lens))
}

fn next_epoch(seen: &mut Option<EpochInputs>, epoch: &AtomicU64, now: EpochInputs) -> u64 {
    let changed = seen.is_none_or(|old| {
        now.grid != old.grid || now.size != old.size || now.temporal != old.temporal
            || now.cut != old.cut || now.toggle != old.toggle || now.reset != old.reset
            || camera_cut(now.camera, old.camera)
    });
    *seen = Some(now);
    if changed {
        epoch.fetch_add(1, AcqRel) + 1
    } else {
        epoch.load(Acquire)
    }
}

fn layer_index() -> Result<(usize, usize), Outcome> {
    let tls = larp_loader::title_tls_block().ok_or(Outcome::NoTitleThread)?;
    let index = unsafe { read::<u32>(tls + 0x9a0) } as usize;
    if index >= LAYERS {
        return Err(Outcome::OtherLayer);
    }
    unsafe {
        if read::<u8>(base() + 0x876e10c) != 1 {
            return Err(Outcome::ReflectionsOff);
        }
        if read::<u8>(base() + 0x876e1c0) != 1 {
            return Err(Outcome::DenoiserOff);
        }
        if index == 1 && read::<u8>(base() + 0x876e1b0) != 1 {
            return Err(Outcome::GlassOff);
        }
        let ctx: usize = read(tls + 0x12a8);
        if ctx == 0 { Err(Outcome::NoContext) } else { Ok((ctx, index)) }
    }
}

fn switched_on(index: usize) -> bool {
    match index {
        0 => larp_gpu::rrhit::reflection_cut_enabled(),
        1 => larp_gpu::rrhit::glass_cut_enabled(),
        2 => larp_gpu::rrhit::water_cut_enabled(),
        _ => false,
    }
}

unsafe fn camera() -> Option<larp_gpu::dlssfg::Camera> {
    let viewport = base() + 0xa94bbb0 + 0x730 * slot()?;
    let [near, far, fov_degrees, aspect] = unsafe { read::<[f32; 4]>(viewport + 0x6d0) };
    Some(larp_gpu::dlssfg::Camera {
        matrix: unsafe { read(viewport + 0xc0) },
        near,
        far,
        fov_degrees,
        aspect,
    })
}

unsafe fn layer_surfaces(index: usize) -> Result<(Layer, bool), Outcome> {
    let addresses = LayerAddresses::indexed(index);
    unsafe {
        let parity = read::<u32>(base() + addresses.parity) as usize;
        let temporal = index != 1 || read::<u8>(base() + 0x6b4e020) != 0;
        let (write, sample) = addresses.output(index, temporal, parity).ok_or(Outcome::HistoryIndex)?;
        let history = (parity < 2).then(|| [parity, 1 - parity].map(|i| global(addresses.uavs[i])));
        let raw = global(addresses.raw);
        let target = global(write);
        let grid = target_extent(raw).ok_or(Outcome::RayExtent)?;
        let size = if index == 0 {
            view_extent(target).ok_or(Outcome::HistoryExtent)?
        } else {
            if backing(target) == 0 || backing(target) != backing(global(sample)) {
                return Err(Outcome::MissingOutput);
            }
            let size = PANE_EXTENT.load(Acquire);
            [(size >> 32) as u32, size as u32]
        };
        Ok((Layer {
            index,
            raw,
            distance: global(addresses.distance),
            owners: global(addresses.owners),
            spatial: global(addresses.spatial),
            mirror: global(addresses.mirror),
            history,
            target,
            grid,
            size,
            epoch: 0,
        }, temporal))
    }
}

fn layer_context() -> Result<(usize, Layer), Outcome> {
    let (ctx, index) = layer_index()?;
    let (mut layer, temporal) = unsafe { layer_surfaces(index) }?;
    let now = EpochInputs {
        grid: layer.grid,
        size: layer.size,
        temporal,
        cut: switched_on(index),
        toggle: if index == 0 { 0 } else { larp_gpu::rrhit::pane_toggle_epoch(index) },
        reset: larp_gpu::pt::current_epoch(),
        camera: unsafe { camera() },
    };
    layer.epoch = next_epoch(&mut OBSERVED[index].lock().unwrap_or_else(|e| e.into_inner()), &EPOCHS[index], now);
    Ok((ctx, layer))
}

fn begin_epochs() {
    RECREATIONS.fetch_add(1, AcqRel);
    for epoch in &EPOCHS {
        epoch.fetch_add(1, AcqRel);
    }
}

unsafe fn render_extent(arg: usize) -> u64 {
    let [width, height] = [0x7b4dc0, 0x7b4d80].map(|rva| {
        let extent: unsafe extern "system" fn(usize) -> u32 = unsafe { std::mem::transmute(base() + rva) };
        unsafe { extent(arg) }
    });
    u64::from(width) << 32 | u64::from(height)
}

fn whole_extent(size: [u32; 2], grid: Option<[u32; 2]>, outputs: &[(usize, Option<[u32; 2]>)]) -> bool {
    !size.contains(&0)
        && grid == Some(size)
        && outputs.iter().enumerate().all(|(i, &(id, extent))| {
            id != 0 && extent == Some(size) && outputs[..i].iter().all(|&(other, _)| other != id)
        })
}

#[derive(Debug)]
struct PaneTargets {
    size: [u32; 2],
    grid: Option<[u32; 2]>,
    outputs: Vec<(usize, Option<[u32; 2]>)>,
}

impl PaneTargets {
    unsafe fn of(layer: usize) -> Self {
        let addresses = LayerAddresses::indexed(layer);
        let extent = PANE_EXTENT.load(Acquire);
        unsafe {
            let temporal = layer != 1 || read::<u8>(base() + 0x6b4e020) != 0;
            Self {
                size: [(extent >> 32) as u32, extent as u32],
                grid: target_extent(global(addresses.raw)),
                outputs: addresses.written().into_iter().take(if temporal { 4 } else { 2 })
                    .map(|rva| (resource(global(rva)), view_extent(global(rva))))
                    .collect(),
            }
        }
    }

    fn whole(&self) -> bool {
        whole_extent(self.size, self.grid, &self.outputs)
    }
}

fn follow_pane_targets(index: usize, outcome: Outcome) {
    if index != 0 {
        if outcome == Outcome::Resolved {
            rtultra::pane_seen_whole(index - 1);
        }
        return;
    }
    for (pane, short) in rtultra::panes_short_of_full_rate().into_iter().enumerate() {
        if short && unsafe { PaneTargets::of(pane + 1) }.whole() {
            rtultra::pane_seen_whole(pane);
        }
    }
}

fn reflection_pool_views() -> impl Iterator<Item = usize> {
    (0..LAYERS).flat_map(|layer| {
        let a = LayerAddresses::indexed(layer);
        [a.raw, a.distance, a.owners, a.spatial, a.mirror, a.uavs[0], a.uavs[1]]
    }).chain([0x876e290])
}

unsafe extern "system" fn place_reflection_texture(texture: usize, placement: usize) {
    let place: unsafe extern "system" fn(usize, usize) =
        unsafe { std::mem::transmute(base() + 0x131a270) };
    if texture != 0 && reflection_pool_views().any(|rva| unsafe { backing(global(rva)) == texture }) {
        rr::reflection_allocation(|| unsafe { place(texture, placement) });
    } else {
        unsafe { place(texture, placement) };
    }
}

unsafe extern "system" fn recreate_reflections(arg: usize) {
    let (rates, extent) = (rtultra::panes_full_rate(), PANE_EXTENT.swap(0, AcqRel));
    begin_epochs();
    unsafe { context_call(0x1eea9e0, arg) };
    owe_clears(&DIRTY, rates, rtultra::panes_full_rate());
    begin_epochs();
    let extent = if arg == 0 { extent } else { unsafe { render_extent(arg) } };
    PANE_EXTENT.store(extent, Release);
    let targets = [1, 2].map(|layer| unsafe { PaneTargets::of(layer) });
    rtultra::panes_recreated(targets.each_ref().map(PaneTargets::whole));
    for (pane, short) in rtultra::panes_short_of_full_rate().into_iter().enumerate() {
        if short {
            tracing::info!(layer = pane + 1, targets = ?targets[pane], "pane reflection targets are not at the full rate yet");
        }
    }
}

fn owe_clears(dirty: &[AtomicBool; LAYERS], before: [bool; rr::PANES], after: [bool; rr::PANES]) {
    for (dirty, _) in dirty[1..].iter().zip(before.into_iter().zip(after)).filter(|(_, (before, after))| before != after) {
        dirty.store(true, Release);
    }
}

// As in 0x4d5ac0: use the view's six-byte range, including its plane.
// A resource without a tracked state slot needs no SGA transition.
pub(super) unsafe fn transition(ctx: usize, view: usize, usage: u16) {
    let tex = unsafe { backing(view) };
    if tex == 0 {
        return;
    }
    unsafe {
        if read::<u16>(tex + 0x12).wrapping_sub(1) >= read::<u16>(base() + 0xa943ab8) {
            return;
        }
        let mut range = [0u32; 2];
        std::ptr::copy_nonoverlapping((view + 0x12) as *const u8, range.as_mut_ptr().cast(), 6);
        ((ctx + 0x121a4) as *mut u8).write(1);
        let change: unsafe extern "system" fn(usize, usize, usize, *const u32, u16) =
            std::mem::transmute(base() + 0x4dbce00);
        change(ctx, 0, tex, range.as_ptr(), usage);
    }
}

pub(super) unsafe fn open(ctx: usize) -> usize {
    unsafe {
        context_call(0x4e34020, ctx + 0x12780);
        if read::<usize>(ctx + 0x127c8) == 0 {
            context_call(0x188430, ctx + 0x12780);
        }
        read(ctx + 0x127c8)
    }
}

pub(super) fn slot() -> Option<usize> {
    let tls = larp_loader::title_tls_block()?;
    unsafe {
        let flags = read::<u32>(tls + 0x12d8);
        let i = read::<u32>(
            base()
                + if flags & 0x26 != 0 {
                    0xa210d14
                } else {
                    0xa210d10
                },
        );
        (i < 2).then_some(i as usize)
    }
}

pub(super) fn context() -> Option<usize> {
    let tls = larp_loader::title_tls_block()?;
    unsafe {
        let ctx = read::<usize>(tls + 0x12a8);
        (ctx != 0 && read::<u8>(ctx + 0x1220c) == 1).then_some(ctx)
    }
}

pub(super) unsafe fn srv(target: usize) -> Option<usize> {
    let texture = unsafe { backing(target) };
    if texture == 0 {
        return None;
    }
    let v = unsafe { read::<usize>(texture + 0x28) };
    (v != 0).then_some(v)
}

unsafe fn scene_geometry(command: usize) -> Option<rr::SceneGeometry> {
    unsafe {
        let (ctx, s) = (context()?, slot()?);
        let views = [srv(global(0x7665bc0))?, srv(global(0x9188b48))?];
        let count = read::<u16>(base() + 0xa943ab8);
        if views.iter().any(|&view| {
            backing(view) == 0 || read::<u16>(backing(view) + 0x12).wrapping_sub(1) >= count
        }) || open(ctx) != command
        {
            return None;
        }
        for view in views {
            transition(ctx, view, 0x103);
        }
        if open(ctx) != command {
            return None;
        }
        let [depth, normal] = views.map(|view| resource(view));
        let viewport = base() + 0xa94bbb0 + 0x730 * s;
        let [near, far, fov_degrees, aspect] = read::<[f32; 4]>(viewport + 0x6d0);
        Some(rr::SceneGeometry {
            depth,
            normal,
            stencil: resource(global(0x8d41f78)),
            camera: larp_gpu::dlssfg::Camera {
                matrix: read(viewport + 0xc0),
                near,
                far,
                fov_degrees,
                aspect,
            },
        })
    }
}

struct SceneStencil {
    view: usize,
    combined: bool,
}

impl SceneStencil {
    unsafe fn get(size: [u32; 2]) -> Result<Self, Outcome> {
        unsafe {
            let combined_read: unsafe extern "system" fn() -> u32 =
                std::mem::transmute(base() + 0x0f9d20);
            let combined = combined_read() != 0;
            let target = global(if combined { 0x8d41f60 } else { 0x8d41f58 });
            let view = global(0x8d41f78);
            let tex = backing(view);
            if tex == 0
                || tex != backing(target)
                || resource(view) == 0
                || view_extent(view) != Some(size)
                || read::<u16>(tex + 0x12).wrapping_sub(1) >= read::<u16>(base() + 0xa943ab8)
            {
                return Err(Outcome::MissingInput);
            }
            Ok(Self { view, combined })
        }
    }

    unsafe fn read(&self, ctx: usize) {
        unsafe { transition(ctx, self.view, 0x103) };
    }

    unsafe fn restore(&self, ctx: usize) {
        if self.combined {
            unsafe { transition(ctx, self.view, 0x113) };
        }
    }
}

unsafe fn clear_history(ctx: usize, index: usize) -> Result<(), ClearRefusal> {
    unsafe {
        if read::<u8>(ctx + 0x1220c) != 1 {
            return Err(ClearRefusal::TrackingOff);
        }
        let [a, b] = history_for(index).ok_or(ClearRefusal::HistoryIndex)?;
        let size = view_extent(a).ok_or(ClearRefusal::HistoryExtent)?;
        if index != 0 {
            let ids = [a, b].map(|target| resource(target));
            if ids.contains(&0) || view_extent(b) != Some(size) {
                return Err(ClearRefusal::MissingOutput);
            }
            for target in [a, b] {
                transition(ctx, target, 0x105);
            }
            let result = rr::reset_pane_history(open(ctx), size, ids);
            context_call(0x575f0, ctx);
            for target in [a, b] {
                transition(ctx, target, 0x103);
            }
            context_call(0x4e34020, ctx + 0x12780);
            return result.map_err(ClearRefusal::from);
        }
        let targets = [a, b, global(0x876e970), global(0x876e978)];
        let ids = targets.map(|t| resource(t));
        if ids[..2].contains(&0) || (ids[2] == 0) != (ids[3] == 0) {
            return Err(ClearRefusal::MissingOutput);
        }
        let stencil = SceneStencil::get(size).map_err(|_| ClearRefusal::MissingStencil)?;
        stencil.read(ctx);
        for target in targets {
            transition(ctx, target, 0x105);
        }
        let result = rr::reset_history(open(ctx), size, resource(stencil.view), ids);
        context_call(0x575f0, ctx);
        stencil.restore(ctx);
        for target in targets {
            transition(ctx, target, 0x103);
        }
        // Make reset writes visible even to the first spatial history read.
        context_call(0x4e34020, ctx + 0x12780);
        result.map_err(ClearRefusal::from)
    }
}

unsafe fn exposure_srv() -> usize {
    let get: unsafe extern "system" fn() -> usize = unsafe { std::mem::transmute(base() + 0x50cca60) };
    let texture = unsafe { get() };
    if texture == 0 { 0 } else { unsafe { read(texture + 0x28) } }
}

unsafe fn resolve_opaque(ctx: usize, layer: &Layer) -> Result<(), Outcome> {
    unsafe {
        if read::<u8>(ctx + 0x1220c) != 1 {
            return Err(Outcome::TrackingOff);
        }
        let [current, previous] = layer.history.ok_or(Outcome::HistoryIndex)?;
        let (size, grid, mirror) = (layer.size, layer.grid, layer.mirror);
        let exp_srv = exposure_srv();
        let inputs = [layer.raw, layer.distance, layer.owners, global(0x876e290), exp_srv, previous];
        let reads = inputs.map(|v| resource(v));
        let writes = [mirror, current].map(|v| resource(v));
        if reads.contains(&0) {
            return Err(Outcome::MissingInput);
        }
        if writes.contains(&0) {
            return Err(Outcome::MissingOutput);
        }
        let stencil = SceneStencil::get(size)?;
        stencil.read(ctx);
        // 0x3595e10 already queued the ray inputs and spatial UAV.
        transition(ctx, exp_srv, 0x103);
        transition(ctx, previous, 0x103);
        transition(ctx, current, 0x105);
        let command = open(ctx);
        let result = rr::resolve_opaque(
            command,
            rr::OpaqueResolve {
                size,
                grid,
                reads,
                writes,
            },
        );
        context_call(0x575f0, ctx);
        stencil.restore(ctx);
        if result.is_err() {
            return Err(Outcome::ResolveRefused);
        }
        transition(ctx, mirror, 0x103);
        Ok(())
    }
}

type Step<'a, Refusal> = &'a mut dyn FnMut() -> Result<(), Refusal>;

fn wanted(denoising: bool, switched_on: bool, stock_noise: bool) -> Result<(), Outcome> {
    if !denoising {
        Err(Outcome::TitleDenoisers)
    } else if !switched_on {
        Err(Outcome::CutOff)
    } else if stock_noise {
        Err(Outcome::HashedPrepassFallback)
    } else {
        Ok(())
    }
}

fn cut(layer: usize, wanted: Result<(), Outcome>, dirty: &AtomicBool, resolve: Step<Outcome>, clear: Step<ClearRefusal>) -> Outcome {
    let refused = match wanted.and_then(|()| resolve()) {
        Ok(()) => {
            dirty.store(true, Release);
            return Outcome::Resolved;
        }
        Err(why) => why,
    };
    if dirty.load(Acquire) {
        match clear() {
            Ok(()) => {
                dirty.store(false, Release);
                count(layer, Outcome::HistoryCleared);
            }
            Err(why) => {
                REFUSED_CLEARS[layer][why as usize].fetch_add(1, Relaxed);
            }
        }
    }
    refused
}

fn pending_prepass(index: usize) -> Option<Result<Prepass, Outcome>> {
    PREPASS.with(|pending| pending[index].take().map(|pending| pending.result))
}

unsafe extern "system" fn pane_prepass_phase<const INDEX: usize>() {
    if !larp_gpu::dlss::rr_denoising() && !has_open_ticket() {
        unsafe { call(0x3598ef0) };
        return;
    }
    pending_prepass(INDEX);
    let previous = PREPASS_PHASE.with(|phase| phase.replace(INDEX));
    unsafe { call(0x3598ef0) };
    PREPASS_PHASE.with(|phase| phase.set(previous));
}

unsafe extern "system" fn pane_prepass(ctx: usize, arguments: usize, flags: u32) {
    let dispatch: unsafe extern "system" fn(usize, usize, u32) =
        unsafe { std::mem::transmute(base() + 0x248ca90) };
    if !larp_gpu::dlss::rr_denoising() {
        unsafe { dispatch(ctx, arguments, flags) };
        return;
    }
    let index = PREPASS_PHASE.with(Cell::get);
    if index == 0 || !switched_on(index) {
        unsafe { dispatch(ctx, arguments, flags) };
        return;
    }
    let paired = (|| {
        let (current, layer) = layer_index()?;
        if current != ctx || layer != index || arguments == 0 {
            return Err(Outcome::PrepassUnavailable);
        }
        if pending_prepass(index).is_some() {
            return Err(Outcome::PrepassRepeated);
        }
        unsafe {
            let (layer, _) = layer_surfaces(index)?;
            first_refusal(&pane_gates(&layer, &pane_resolve(&layer, 0)))?;
            if !rr::pane_passes_ready() {
                return Err(Outcome::PanePasses);
            }
            let tech = read::<usize>(ctx + 0x10);
            if tech == 0 {
                return Err(Outcome::PrepassUnavailable);
            }
            let pipeline = read::<usize>(tech + 0x120);
            if read::<usize>(ctx + 0x127c8) == 0 {
                context_call(0x188430, ctx + 0x12780);
            }
            let command = read::<usize>(ctx + 0x127c8);
            let generation = Generation::current(index);
            let recording = rrhit::begin_pane_prepass(command, pipeline, index)?;
            Ok(Prepass { generation, recording })
        }
    })();
    unsafe { dispatch(ctx, arguments, flags) };
    let paired = paired.and_then(|prepass| {
        unsafe { prepass.recording.end(read(ctx + 0x127c8)) }?;
        Ok(prepass)
    });
    PREPASS.with(|pending| pending[index].set(Some(PendingPrepass { result: paired, _ticket: Ticket::new() })));
}

fn require_prepass<T>(prepass: Option<Result<T, Outcome>>) -> Result<T, Outcome> {
    prepass.ok_or(Outcome::PrepassMissing)?
}

type Gate = (&'static str, bool, Outcome);

fn first_refusal(gates: &[Gate]) -> Result<(), Outcome> {
    gates.iter().find(|(_, open, _)| !open).map_or(Ok(()), |&(_, _, why)| Err(why))
}

unsafe fn pane_resolve(layer: &Layer, exposure: usize) -> rr::PaneResolve {
    let current = if layer.target == layer.spatial { 0 } else { layer.target };
    rr::PaneResolve {
        layer: layer.index,
        size: layer.size,
        grid: layer.grid,
        reads: [layer.raw, layer.distance, layer.owners, exposure].map(|v| unsafe { resource(v) }),
        writes: [layer.spatial, layer.mirror, current].map(|v| unsafe { resource(v) }),
    }
}

unsafe fn pane_gates(layer: &Layer, resolve: &rr::PaneResolve) -> [Gate; 10] {
    let whole = |view| unsafe { view_extent(view) } == Some(layer.size);
    let ([raw, distance, owners, _], [spatial, mirror, current]) = (resolve.reads, resolve.writes);
    [
        ("full ray rate", layer.size == layer.grid && !layer.size.contains(&0), Outcome::PaneRate),
        ("target extent", whole(layer.target), Outcome::HistoryExtent),
        ("spatial extent", whole(layer.spatial), Outcome::HistoryExtent),
        ("consumer extent", whole(layer.mirror), Outcome::HistoryExtent),
        ("raw input", raw != 0, Outcome::MissingInput),
        ("distance input", distance != 0, Outcome::MissingInput),
        ("owner input", owners != 0, Outcome::MissingInput),
        ("spatial output", spatial != 0, Outcome::MissingOutput),
        ("consumer output", mirror != 0, Outcome::MissingOutput),
        ("history output", layer.target == layer.spatial || current != 0, Outcome::MissingOutput),
    ]
}

unsafe fn record_pane(ctx: usize, layer: &Layer, resolve: rr::PaneResolve, exposure: usize, prepass: &PanePrepass) -> Result<(), Outcome> {
    let noise = prepass.hashed_noise()?.clone();
    let current = if resolve.writes[2] == 0 { 0 } else { layer.target };
    unsafe {
        transition(ctx, exposure, 0x103);
        transition(ctx, current, 0x105);
        let command = open(ctx);
        let later_list = !prepass.same_recording(command);
        let result = rr::resolve_pane(command, resolve, noise);
        context_call(0x575f0, ctx);
        if result.is_err() {
            transition(ctx, current, 0x103);
            return Err(Outcome::ResolveRefused);
        }
        LATER_LIST[layer.index].fetch_add(u64::from(later_list), Relaxed);
        for view in [layer.spatial, layer.mirror, current] {
            transition(ctx, view, 0x103);
        }
    }
    Ok(())
}

unsafe fn resolve_pane(ctx: usize, layer: &Layer, prepass: Option<Result<Prepass, Outcome>>) -> Result<(), Outcome> {
    let prepass = require_prepass(prepass);
    let exposure = unsafe { exposure_srv() };
    let resolve = unsafe { pane_resolve(layer, exposure) };
    let now = Generation::current(layer.index);
    let entry = [
        ("state tracking", unsafe { read::<u8>(ctx + 0x1220c) } == 1, Outcome::TrackingOff),
        ("exposure input", resolve.reads[3] != 0, Outcome::MissingInput),
    ];
    let gates = unsafe { pane_gates(layer, &resolve) };
    let surfaces = rrhit::pane_telemetry().then(|| rr::inspect_pane(&resolve));
    let outcome = prepass.as_ref().map_err(|why| *why).and_then(|prepass| {
        prepass.generation.unchanged(now)?;
        first_refusal(&entry)?;
        first_refusal(&gates)?;
        unsafe { record_pane(ctx, layer, resolve, exposure, &prepass.recording) }
    });
    if let Some(surfaces) = surfaces {
        let mut checks = prepass_checks(prepass.as_ref().map_err(|why| *why), now);
        checks.extend(entry.iter().chain(&gates).map(|&(name, open, why)| (name, open.then_some(()).ok_or(why.name()))));
        let history = layer.history.is_some_and(|views| views.iter().all(|&view| unsafe { resource(view) } != 0));
        checks.push(("history views", history.then_some(()).ok_or(Outcome::HistoryIndex.name())));
        checks.extend(surfaces);
        checks.push(("resolve recorded", outcome.map_err(Outcome::name)));
        unsafe { report_pane(ctx, layer.index, prepass.as_ref().ok(), &checks) };
    }
    outcome
}

fn prepass_checks(prepass: Result<&Prepass, Outcome>, now: Generation) -> Vec<rr::PaneCheck> {
    let with = |check: &dyn Fn(&Prepass) -> Result<(), Outcome>| prepass.and_then(check).map_err(Outcome::name);
    vec![
        ("prepass paired", with(&|_| Ok(()))),
        ("same generation", with(&|prepass| prepass.generation.unchanged(now))),
        ("prepass dispatched", with(&|prepass| prepass.recording.dispatched().then_some(()).ok_or(Outcome::PrepassUnavailable))),
        ("prepass word hashed", with(&|prepass| prepass.recording.worded().then_some(()).ok_or(Outcome::HashedPrepassFallback))),
    ]
}

fn passed_mask(checks: &[rr::PaneCheck]) -> u64 {
    checks.iter().enumerate().fold(0, |mask, (bit, (_, check))| mask | u64::from(check.is_ok()) << bit)
}

fn is_news(reported: &mut (Option<u64>, u8), mask: u64) -> bool {
    const REPORTS_PER_LAYER: u8 = 8;
    let news = reported.0 != Some(mask) && reported.1 < REPORTS_PER_LAYER;
    if news {
        *reported = (Some(mask), reported.1 + 1);
    }
    news
}

unsafe fn report_pane(ctx: usize, layer: usize, prepass: Option<&Prepass>, checks: &[rr::PaneCheck]) {
    static REPORTED: [Mutex<(Option<u64>, u8)>; LAYERS] = [const { Mutex::new((None, 0)) }; LAYERS];
    let passed = passed_mask(checks);
    if !is_news(&mut REPORTED[layer].lock().unwrap_or_else(|e| e.into_inner()), passed) {
        return;
    }
    let command = unsafe { read::<usize>(ctx + 0x127c8) };
    let resolve_list = if command == 0 { None } else { unsafe { rrhit::pane_list_id(command) } };
    let failed: Vec<_> = checks.iter().filter_map(|&(name, check)| check.err().map(|why| (name, why))).collect();
    let names: Vec<_> = checks.iter().map(|&(name, _)| name).collect();
    tracing::info!(
        layer,
        passed = format_args!("{passed:#x}"),
        all = format_args!("{:#x}", (1u64 << checks.len()) - 1),
        ?failed,
        bits = ?names,
        prepass_list = ?prepass.map(|prepass| prepass.recording.list_id()),
        ?resolve_list,
        prepass_list_closed = ?prepass.map(|prepass| command == 0 || !unsafe { prepass.recording.same_recording(command) }),
        prepass_list_submitted = ?prepass.map(|prepass| prepass.recording.submitted()),
        "pane cut gating"
    );
}

fn history_for(index: usize) -> Option<[usize; 2]> {
    let addresses = LayerAddresses::indexed(index);
    let parity = unsafe { read::<u32>(base() + addresses.parity) } as usize;
    (parity < 2).then(|| [parity, 1 - parity].map(|i| unsafe { global(addresses.uavs[i]) }))
}

unsafe extern "system" fn spatial<const INDEX: usize>() {
    let denoising = larp_gpu::dlss::rr_denoising();
    // The opaque edge also follows pane target recreation during an SR fallback.
    if !denoising && !has_open_ticket() && !DIRTY[INDEX].load(Acquire)
        && !(INDEX == 0 && larp_gpu::dlss::rr_requested())
    {
        unsafe { call(0x3596520) };
        return;
    }
    let mut prepass = pending_prepass(INDEX);
    let hashed_rays = matches!(&prepass, Some(Ok(prepass)) if prepass.recording.hashed_noise().is_ok());
    RESOLVED.with(|resolved| resolved[INDEX].take());
    if INDEX != 0 && !switched_on(INDEX) && !DIRTY[INDEX].load(Acquire) {
        if hashed_rays {
            HASHED_TO_STOCK[INDEX].fetch_add(1, Relaxed);
        }
        unsafe { call(0x3596520) };
        return;
    }
    count(INDEX, Outcome::Entered);
    let found = layer_index().and_then(|(ctx, index)| {
        (index == INDEX).then_some(ctx).ok_or(Outcome::OtherLayer)
    });
    let outcome = match found {
        Ok(ctx) => {
            let mut resolved = None;
            let outcome = cut(
                INDEX,
                wanted(
                    denoising,
                    switched_on(INDEX),
                    INDEX == 0 && rrhit::hashed_prepass_fell_back(),
                ),
                &DIRTY[INDEX],
                &mut || unsafe {
                    let (ctx, layer) = layer_context()?;
                    if INDEX == 0 {
                        resolve_opaque(ctx, &layer)?;
                    } else {
                        resolve_pane(ctx, &layer, prepass.take())?;
                    }
                    if layer.target != layer.spatial {
                        resolved = Some(Resolved { ctx, epoch: layer.epoch, _ticket: Ticket::new() });
                    }
                    Ok(())
                },
                &mut || unsafe { clear_history(ctx, INDEX) },
            );
            RESOLVED.with(|layers| layers[INDEX].replace(resolved));
            follow_pane_targets(INDEX, outcome);
            outcome
        }
        Err(why) => why,
    };
    count(INDEX, outcome);
    if outcome != Outcome::Resolved {
        if hashed_rays {
            HASHED_TO_STOCK[INDEX].fetch_add(1, Relaxed);
        }
        unsafe { call(0x3596520) };
    }
}

fn resolved_at<const TAKE: bool>(ctx: usize, index: usize, epoch: u64) -> bool {
    RESOLVED.with(|resolved| {
        let matches = |stamp: &Resolved| stamp.ctx == ctx && stamp.epoch == epoch;
        if TAKE {
            resolved[index].take().as_ref().is_some_and(matches)
        } else {
            resolved[index].borrow().as_ref().is_some_and(matches)
        }
    })
}

fn resolved_here<const TAKE: bool>() -> Option<(usize, usize)> {
    if !has_open_ticket() {
        return None;
    }
    let (ctx, index) = layer_index().ok()?;
    resolved_at::<TAKE>(ctx, index, EPOCHS[index].load(Acquire)).then_some((ctx, index))
}

unsafe extern "system" fn temporal() {
    if resolved_here::<false>().is_none() {
        unsafe { call(0x4d6570) };
    }
}

unsafe extern "system" fn blur() {
    if let Some((ctx, index)) = resolved_here::<true>() {
        if let Some(pair) = history_for(index) {
            for view in pair {
                unsafe { transition(ctx, view, 0x103) };
            }
        }
    } else {
        unsafe { call(0x4d5d90) };
    }
}

/// # Safety
/// Invoke once on the verified mapped build before any title thread starts.
/// A failed installation aborts startup.
pub(super) unsafe fn install(image: usize) -> Result<()> {
    let sites = [
        (
            0x3563140usize,
            0x5706610usize,
            true,
            create as *const () as usize,
        ),
        (0x56fef0c, 0x5706610, false, create as *const () as usize),
        (0x355cb6e, 0x355cbe0, false, destroy as *const () as usize),
        (0x15b637b, 0x3596520, false, spatial::<0> as *const () as usize),
        (0x125930f, 0x3596520, false, spatial::<1> as *const () as usize),
        (0x262322d, 0x3596520, false, spatial::<2> as *const () as usize),
        (0x12590c9, 0x3598ef0, false, pane_prepass_phase::<1> as *const () as usize),
        (0x2623205, 0x3598ef0, false, pane_prepass_phase::<2> as *const () as usize),
        (0x3592a27, 0x248ca90, false, pane_prepass as *const () as usize),
        (0x5c8312c, 0x1eea9e0, false, recreate_reflections as *const () as usize),
        (0x24740d0, 0x131a270, false, place_reflection_texture as *const () as usize),
        (0x4d584a, 0x4d6570, false, temporal as *const () as usize),
        (0x4d5854, 0x4d5d90, false, blur as *const () as usize),
    ];
    let entries = sites.map(|(rva, dst, tail, hook)| {
        let mut bytes = [if tail { 0xe9 } else { 0xe8 }; 5];
        bytes[1..].copy_from_slice(&((dst as i32) - (rva as i32) - 5).to_le_bytes());
        (image + rva, bytes, tail, hook)
    });
    for (at, expected, _, _) in entries {
        ensure!(
            unsafe { read::<[u8; 5]>(at) } == expected,
            "unexpected reflection edge at {:#x}",
            at - image
        );
    }
    ensure!(
        BASE.compare_exchange(0, image, Release, Acquire).is_ok(),
        "reflection producer already installed"
    );
    for (at, bytes, tail, hook) in entries {
        unsafe {
            if tail {
                larp_loader::jmp_site(at, &bytes, hook)
            } else {
                larp_loader::call_site(at, &bytes, hook)
            }
        }
        .map_err(|e| anyhow::anyhow!("reflection edge {:#x} failed: {e:?}", at - image))?;
    }
    unsafe {
        rr::install_refresh(refresh);
        rr::install_target_publisher(super::pt_frontdoor::publish_pool_exempt_targets);
        rr::install_scene_geometry(scene_geometry);
    }
    rtultra::observe_pane_recreation();
    larp_hle::settings::inbox::install_reflection_counters(counter_snapshot);
    larp_hle::modules::lifecycle::log_at_exit(report_exit);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_addresses_follow_the_title_array_layout() {
        let expected = [
            [0x876e210, 0x876e2d0, 0x876e3a0, 0x876e330, 0x876e8a0, 0x876e190, 0x876e8f0, 0x876e8f8, 0x876e920, 0x876e928],
            [0x876e218, 0x876e2d8, 0x876e3a8, 0x876e338, 0x876e8a8, 0x876e194, 0x876e900, 0x876e908, 0x876e930, 0x876e938],
            [0x876e220, 0x876e2e0, 0x876e3b0, 0x876e340, 0x876e8b0, 0x876e198, 0x876e910, 0x876e918, 0x876e940, 0x876e948],
        ];
        let image: std::collections::BTreeMap<_, _> = expected.into_iter().flatten().enumerate()
            .map(|(value, rva)| (rva, value + 1)).collect();
        for (index, expected) in expected.into_iter().enumerate() {
            let a = LayerAddresses::indexed(index);
            let slots = [
                a.raw, a.distance, a.owners, a.spatial, a.mirror, a.parity,
                a.uavs[0], a.uavs[1], a.srvs[0], a.srvs[1],
            ];
            assert_eq!(slots.map(|rva| image[&rva]), expected.map(|rva| image[&rva]));
        }
    }

    #[test]
    fn glass_selects_the_consumer_target_with_or_without_temporal() {
        let glass = LayerAddresses::indexed(1);
        assert_eq!(glass.output(1, false, 0), Some((0x876e338, 0x876e318)));
        assert_eq!(glass.output(1, false, 1), Some((0x876e338, 0x876e318)));
        assert_eq!(glass.output(1, true, 0), Some((0x876e900, 0x876e930)));
        assert_eq!(glass.output(1, true, 1), Some((0x876e908, 0x876e938)));
    }

    #[test]
    fn first_placement_protects_all_reflection_writes_and_native_reads() {
        let views = reflection_pool_views().collect::<Vec<_>>();
        assert_eq!(views.len(), 22);
        for layer in 0..LAYERS {
            let a = LayerAddresses::indexed(layer);
            for rva in a.written().into_iter().chain([a.raw, a.distance, a.owners]) {
                assert!(views.contains(&rva));
            }
        }
        assert!(views.contains(&0x876e290));
    }

    #[test]
    fn glass_resolve_never_authorizes_an_opaque_temporal_or_blur() {
        const CONTEXT: usize = 17;
        const EPOCH: u64 = 23;
        RESOLVED.with(|resolved| resolved[1].replace(Some(Resolved { ctx: CONTEXT, epoch: EPOCH, _ticket: Ticket::new() })));
        assert!(!resolved_at::<false>(CONTEXT, 0, EPOCH));
        assert!(!resolved_at::<true>(CONTEXT, 0, EPOCH));
        assert!(resolved_at::<false>(CONTEXT, 1, EPOCH));
        assert!(resolved_at::<true>(CONTEXT, 1, EPOCH));
        assert!(!resolved_at::<false>(CONTEXT, 1, EPOCH));
    }

    #[test]
    fn grid_camera_reset_and_toggle_invalidate_only_the_layer_observed() {
        let epochs = [const { AtomicU64::new(0) }; LAYERS];
        let mut observations = [None; LAYERS];
        let inputs = EpochInputs {
            size: [100, 100],
            grid: [100, 100],
            temporal: true,
            cut: true,
            toggle: 0,
            reset: 0,
            camera: Some(larp_gpu::dlssfg::Camera {
                matrix: [[0.; 4], [0.; 4], [0., 0., 1., 0.], [0., 0., 0., 1.]],
                near: 0.1,
                far: 600.0,
                fov_degrees: 60.0,
                aspect: 1.0,
            }),
        };
        for i in 0..LAYERS {
            assert_eq!(next_epoch(&mut observations[i], &epochs[i], inputs), 1);
        }
        let mut pane = EpochInputs { grid: [50, 50], ..inputs };
        assert_eq!(next_epoch(&mut observations[1], &epochs[1], pane), 2);
        pane.camera.as_mut().unwrap().matrix[3][0] = 100.0;
        assert_eq!(next_epoch(&mut observations[1], &epochs[1], pane), 3);
        pane.reset = 1;
        assert_eq!(next_epoch(&mut observations[1], &epochs[1], pane), 4);
        pane.toggle = 2;
        assert_eq!(next_epoch(&mut observations[1], &epochs[1], pane), 5);
        assert_eq!(next_epoch(&mut observations[1], &epochs[1], pane), 5);
        assert_eq!(epochs.each_ref().map(|e| e.load(Acquire)), [1, 5, 1]);
    }

    #[test]
    fn each_layer_hands_back_and_reacquires_in_both_boot_orders() {
        let _alone = COUNTING_CLEARS.lock().unwrap_or_else(|e| e.into_inner());
        for rr_first in [true, false] {
            for index in 0..LAYERS {
                let dirty = AtomicBool::new(false);
                let writes = Cell::new(0);
                let clears = Cell::new(0);
                for (denoising, enabled) in [(rr_first, true), (true, true), (true, false), (true, false), (true, true)] {
                    cut(index, wanted(denoising, enabled, false), &dirty, &mut || {
                        writes.set(writes.get() + 1);
                        Ok(())
                    }, &mut || {
                        clears.set(clears.get() + 1);
                        Ok(())
                    });
                }
                assert_eq!(writes.get(), 2 + usize::from(rr_first));
                assert_eq!(clears.get(), 1);
            }
        }
    }

    #[test]
    fn stock_noise_refusal_is_charged_only_to_the_refused_layer() {
        let _alone = COUNTING_CLEARS.lock().unwrap_or_else(|e| e.into_inner());
        let dirty = [const { AtomicBool::new(false) }; LAYERS];
        for refused_layer in 0..LAYERS {
            for (index, dirty) in dirty.iter().enumerate() {
                let result = cut(index, wanted(true, true, refused_layer == index), dirty, &mut || Ok(()), &mut || Ok(()));
                assert_eq!(result, if refused_layer == index { Outcome::HashedPrepassFallback } else { Outcome::Resolved });
            }
        }
    }

    #[test]
    fn a_pane_is_whole_only_when_its_rays_and_every_output_cover_an_odd_extent_too() {
        for size in [[2560, 1440], [1707, 961], [1, 1]] {
            let half = size.map(|side: u32| side.div_ceil(2));
            let outputs = [1, 2, 3, 4].map(|id| (id, Some(size)));
            assert!(whole_extent(size, Some(size), &outputs));
            assert!(whole_extent(size, Some(size), &outputs[..2]));
            assert_eq!(whole_extent(size, Some(half), &outputs), half == size);
            assert!(!whole_extent(size, None, &outputs));
            for i in 0..outputs.len() {
                for wrong in [(0, Some(size)), (i + 1, None), (i + 1, Some([size[0] + 1, size[1]])), ((i + 1) % 4 + 1, Some(size))] {
                    let mut outputs = outputs;
                    outputs[i] = wrong;
                    assert!(!whole_extent(size, Some(size), &outputs), "{wrong:?}");
                }
            }
        }
        assert!(!whole_extent([0, 0], Some([0, 0]), &[]));
    }

    #[test]
    fn only_a_pane_whose_rate_changed_owes_a_history_clear() {
        for before in [[false, false], [true, false], [false, true], [true, true]] {
            for after in [[false, false], [true, false], [false, true], [true, true]] {
                let dirty = [const { AtomicBool::new(false) }; LAYERS];
                owe_clears(&dirty, before, after);
                assert_eq!(dirty.map(AtomicBool::into_inner), [false, before[0] != after[0], before[1] != after[1]]);
            }
        }
    }

    const TEXTURE_SIZE: [u16; 2] = [3840, 2160];
    static COUNTING_CLEARS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct Views {
        texture: Box<[u16; 0x20]>,
        view: Box<[u16; 0x10]>,
    }

    impl Views {
        fn new() -> Self {
            let mut texture = Box::new([0; 0x20]);
            texture[0x1c..0x1e].copy_from_slice(&TEXTURE_SIZE);
            let mut view = Box::new([0; 0x10]);
            let at = texture.as_ptr() as u64;
            for (i, word) in view[4..8].iter_mut().enumerate() {
                *word = (at >> (16 * i)) as u16;
            }
            Self { texture, view }
        }

        fn range(mut self, first: u16, last: u16) -> Self {
            (self.view[9], self.view[11]) = (first, last);
            self
        }

        fn at(&self) -> usize {
            assert_eq!(self.texture[0x1c..0x1e], TEXTURE_SIZE);
            self.view.as_ptr() as usize
        }
    }

    #[test]
    fn a_view_of_the_whole_texture_has_the_texture_s_extent() {
        let whole = Views::new().range(0xffff, 0xffff);
        assert_eq!(unsafe { view_extent(whole.at()) }, Some([3840, 2160]));
        assert_eq!(unsafe { target_extent(whole.at()) }, None);
    }

    #[test]
    fn a_view_s_first_mip_and_a_target_s_mip_halve_the_extent() {
        let plane_one = 1 << 4;
        for (first, size) in [(0, [3840, 2160]), (1, [1920, 1080]), (2 | plane_one, [960, 540])] {
            assert_eq!(unsafe { view_extent(Views::new().range(first, 0).at()) }, Some(size));
        }
        for (mip, size) in [(0u16, [3840, 2160]), (1, [1920, 1080]), (2, [960, 540])] {
            for low_bit in [0, 1] {
                assert_eq!(unsafe { target_extent(Views::new().range(mip << 1 | low_bit, 0xffff).at()) }, Some(size));
            }
        }
        assert_eq!(unsafe { view_extent(0) }, None);
        assert_eq!(unsafe { target_extent(0) }, None);
    }

    #[test]
    fn every_outcome_is_counted_under_its_own_name() {
        for (i, (outcome, _)) in OUTCOMES.iter().enumerate() {
            assert_eq!(*outcome as usize, i);
        }
        let names: std::collections::HashSet<_> = OUTCOMES.iter().map(|(_, name)| name).collect();
        assert_eq!(names.len(), OUTCOMES.len());
    }

    #[test]
    fn a_refused_history_clear_is_counted_under_its_own_reason_and_tried_again() {
        let _alone = COUNTING_CLEARS.lock().unwrap_or_else(|e| e.into_inner());
        let counted = || REFUSED_CLEARS[0].each_ref().map(|count| count.load(Relaxed));
        let names: std::collections::HashSet<_> = CLEAR_REFUSALS.iter().map(|(_, name)| name).collect();
        assert_eq!(names.len(), CLEAR_REFUSALS.len());
        for (i, (why, _)) in CLEAR_REFUSALS.into_iter().enumerate() {
            let dirty = AtomicBool::new(true);
            let mut expected = counted();
            expected[i] += 1;
            let refused = cut(0, Err(Outcome::CutOff), &dirty, &mut || Ok(()), &mut || Err(why));
            assert_eq!(refused, Outcome::CutOff);
            assert_eq!(counted(), expected, "{why:?}");
            assert!(dirty.load(Acquire), "{why:?}: the clear is still owed");
        }
    }

    #[test]
    fn the_cut_hands_back_with_one_history_reset_and_resumes_with_the_denoising() {
        let _alone = COUNTING_CLEARS.lock().unwrap_or_else(|e| e.into_inner());
        let dirty = AtomicBool::new(false);
        let (resolves, clears) = (Cell::new(0), Cell::new(0));
        let step_as = |wanted, resolved: Result<(), Outcome>, cleared: Result<(), ClearRefusal>| {
            cut(
                0,
                wanted,
                &dirty,
                &mut || {
                    resolves.set(resolves.get() + 1);
                    resolved
                },
                &mut || {
                    clears.set(clears.get() + 1);
                    cleared
                },
            )
        };
        let step = |denoising, resolved, cleared| step_as(wanted(denoising, true, false), resolved, cleared);
        assert_eq!(step(false, Ok(()), Ok(())), Outcome::TitleDenoisers);
        assert_eq!((resolves.get(), clears.get()), (0, 0));
        for _ in 0..5 {
            assert_eq!(step(true, Ok(()), Ok(())), Outcome::Resolved);
        }
        assert_eq!((resolves.get(), clears.get()), (5, 0));
        assert_eq!(step(false, Ok(()), Err(ClearRefusal::HistoryIndex)), Outcome::TitleDenoisers);
        for _ in 0..20 {
            assert_eq!(step(false, Ok(()), Ok(())), Outcome::TitleDenoisers);
        }
        assert_eq!((resolves.get(), clears.get()), (5, 2));
        assert_eq!(step(true, Ok(()), Ok(())), Outcome::Resolved);
        assert_eq!(step(true, Err(Outcome::MissingInput), Ok(())), Outcome::MissingInput);
        assert_eq!((resolves.get(), clears.get()), (7, 3));
        assert_eq!(step(true, Ok(()), Ok(())), Outcome::Resolved);
        for _ in 0..3 {
            assert_eq!(step_as(wanted(true, false, false), Ok(()), Ok(())), Outcome::CutOff);
        }
        assert_eq!((resolves.get(), clears.get()), (8, 4));
        assert_eq!(step(true, Ok(()), Ok(())), Outcome::Resolved);
        assert_eq!(wanted(false, false, false), Err(Outcome::TitleDenoisers));
    }

    #[test]
    fn pane_pairing_requires_a_prepass_and_counts_each_refusal_for_both_layers() {
        for layer in [1, 2] {
            let dirty = AtomicBool::new(false);
            let resolves = Cell::new(0);
            let attempt = |prepass| {
                let outcome = cut(
                    layer,
                    wanted(true, true, false),
                    &dirty,
                    &mut || {
                        assert_eq!(require_prepass(prepass)?, layer);
                        resolves.set(resolves.get() + 1);
                        Ok(())
                    },
                    &mut || Ok(()),
                );
                count(layer, outcome);
                outcome
            };
            assert_eq!(attempt(Some(Ok(layer))), Outcome::Resolved);
            for (paired, expected, name) in [
                (Some(Err(Outcome::HashedPrepassFallback)), Outcome::HashedPrepassFallback, "a ray prepass runs on stock noise"),
                (None, Outcome::PrepassMissing, "prepass not observed"),
                (Some(Err(Outcome::PrepassList)), Outcome::PrepassList, "the list changed during the prepass"),
            ] {
                let counter = &COUNTS[layer][expected as usize];
                let before = counter.load(Relaxed);
                assert_eq!(attempt(paired), expected);
                assert_eq!(OUTCOMES[expected as usize], (expected, name));
                assert_eq!(counter.load(Relaxed), before + 1);
            }
            assert_eq!(resolves.get(), 1);
        }
    }

    #[test]
    fn a_prepass_pairs_only_within_its_own_generation() {
        let now = Generation { toggle: 4, recreation: 6, reset: 9 };
        assert_eq!(now.unchanged(now), Ok(()));
        for (stale, expected) in [
            (Generation { toggle: 3, ..now }, Outcome::PrepassStale),
            (Generation { reset: 8, ..now }, Outcome::PrepassStale),
            (Generation { recreation: 4, ..now }, Outcome::PaneRecreated),
        ] {
            assert_eq!(stale.unchanged(now), Err(expected));
        }
    }

    #[test]
    fn the_first_closed_gate_names_the_refusal_and_the_mask_shows_every_one() {
        let gates = |open: [bool; 3]| [
            ("full ray rate", open[0], Outcome::PaneRate),
            ("raw input", open[1], Outcome::MissingInput),
            ("spatial output", open[2], Outcome::MissingOutput),
        ];
        assert_eq!(first_refusal(&gates([true; 3])), Ok(()));
        assert_eq!(first_refusal(&gates([true, false, false])), Err(Outcome::MissingInput));
        let checks = gates([true, false, false]).map(|(name, open, why)| (name, open.then_some(()).ok_or(why.name())));
        assert_eq!(passed_mask(&checks), 0b001);
        assert_eq!(passed_mask(&prepass_checks(Err(Outcome::PrepassMissing), Generation::current(1))), 0);
        assert_eq!(prepass_checks(Err(Outcome::PrepassMissing), Generation::current(1))[0], ("prepass paired", Err("prepass not observed")));
    }

    #[test]
    fn a_gating_mask_is_reported_once_until_it_changes_and_never_without_end() {
        let mut reported = (None, 0);
        assert!(is_news(&mut reported, 5));
        assert!(!is_news(&mut reported, 5));
        assert!(is_news(&mut reported, 7));
        assert_eq!((0..100).filter(|&mask| is_news(&mut reported, mask + 10)).count(), 6);
    }

    #[test]
    fn a_ray_prepass_on_stock_noise_refuses_the_cut_and_clears_the_history_once() {
        let _alone = COUNTING_CLEARS.lock().unwrap_or_else(|e| e.into_inner());
        let dirty = AtomicBool::new(false);
        let (resolves, clears) = (Cell::new(0), Cell::new(0));
        let step = |stock_noise| {
            cut(
                0,
                wanted(true, true, stock_noise),
                &dirty,
                &mut || {
                    resolves.set(resolves.get() + 1);
                    Ok(())
                },
                &mut || {
                    clears.set(clears.get() + 1);
                    Ok(())
                },
            )
        };
        assert_eq!(step(false), Outcome::Resolved);
        for _ in 0..3 {
            assert_eq!(step(true), Outcome::HashedPrepassFallback);
        }
        assert_eq!((resolves.get(), clears.get()), (1, 1));
        assert_eq!(wanted(false, true, true), Err(Outcome::TitleDenoisers));
        assert_eq!(wanted(true, false, true), Err(Outcome::CutOff));
    }
}
