//! Opaque reflection producer and the phase-0x91 guide handoff. Title identities
//! are unwrapped by the native module, never recovered from a bound table.
use super::*;
use crate::pt::live_shaders::{self, Selected};
pub use crate::gbuffer::{clear_front_door_guides, register_front_door_guides};
pub use crate::poolheap::{RR_PT_TARGETS, reflection_allocation, register_rr_pt_targets};
pub const PANES: usize = 2;
use crate::{
    barriers,
    host::{HostList, QueueFence},
    object::This,
    resource::{self, HostTexture},
};

static EXPOSURE_KNEE: OnceLock<AtomicBool> = OnceLock::new();

fn exposure_knee_switch() -> &'static AtomicBool {
    EXPOSURE_KNEE.get_or_init(|| {
        let on = std::env::var("LARP_RR_EXPOSURE_KNEE").ok().as_deref().is_none_or(|value| {
            !matches!(value.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        AtomicBool::new(on)
    })
}

pub fn exposure_knee_enabled() -> bool {
    exposure_knee_switch().load(Relaxed)
}

pub fn set_exposure_knee_enabled(on: bool) {
    exposure_knee_switch().store(on, Relaxed);
}

fn resolve_options(guided: bool, exposure_knee: bool) -> u32 {
    (u32::from(guided) * GUIDED) | (u32::from(!exposure_knee) * SKIP_KNEE)
}

static REFRESH: OnceLock<unsafe fn() -> bool> = OnceLock::new();

/// # Safety
/// Callback remains valid for the life of the image and may read the
/// producer globals on the evaluation thread before entering recorder scope.
pub unsafe fn install_refresh(refresh: unsafe fn() -> bool) {
    let _ = REFRESH.set(refresh);
}

static PUBLISH_TARGETS: OnceLock<unsafe fn()> = OnceLock::new();

pub unsafe fn install_target_publisher(publish: unsafe fn()) {
    let _ = PUBLISH_TARGETS.set(publish);
}

pub fn keeps_wet_targets() -> bool {
    crate::dlss::rr_capable()
}

pub(crate) fn follow_rr_pt_targets() {
    let Some(publish) = PUBLISH_TARGETS.get() else { return };
    unsafe { publish() };
    crate::poolheap::unpool_rr_pt_targets(crate::upscaler::reads_guides() || crate::pt::wants_targets());
}

type ResultOf<T> = Result<T, RecordError>;
use RecordError::Transient as Retry;

#[derive(Clone)]
struct Surface {
    id: usize,
    alias: Option<usize>,
    host: Arc<HostTexture>,
}

impl Surface {
    fn get_many<const N: usize>(ids: [usize; N]) -> [Option<Self>; N] {
        Self::find_many(ids, resource::host_copy_made)
    }

    fn make_many<const N: usize>(ids: [usize; N]) -> [Option<Self>; N] {
        Self::find_many(ids, resource::host_copy)
    }

    fn find_many<const N: usize>(ids: [usize; N], copy: fn(This) -> Option<Arc<HostTexture>>) -> [Option<Self>; N] {
        let live = resource::lock_texture_table();
        ids.map(|id| {
            if id == 0 || !live.contains(&id) {
                return None;
            }
            let alias = resource::alias_of(id as This).map(|p| p as usize);
            let backing = alias.unwrap_or(id);
            if !live.contains(&backing) {
                return None;
            }
            let host = copy(backing as This)?;
            Some(Self { id, alias, host })
        })
    }
    fn texture(&self) -> &ID3D12Resource {
        &self.host.texture
    }
    fn desc(&self) -> D3D12_RESOURCE_DESC {
        *self.host.desc()
    }
    fn usable(&self, extent: [u32; 2], write: bool) -> bool {
        let d = self.desc();
        d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
            && d.DepthOrArraySize == 1
            && d.SampleDesc.Count == 1
            && d.Width >= extent[0] as u64
            && d.Height >= extent[1]
            && if write {
                d.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
            } else {
                !d.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
            }
    }
    fn use_on(&self, list: &HostList, write: bool) {
        list.uses(
            self.alias.unwrap_or(self.id) as This,
            &self.host,
            if write { 8 } else { 0x40 },
        );
        // HostList::uses pins Named::_copy for the list's lifetime.
    }
}

// The mutable token belongs to the DIRECT submission sequencer. Apply events
// in execution order, including events recorded before a buffered producer.
// A consumer can only borrow it while that prefix is held stable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuideEvent {
    DepthClear(usize),
    Discard(usize),
    Alias(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Ownership {
    viewport: u32,
    render_id: u64,
    // Scene depth, coat and the actual flags surface may all be different.
    ids: [usize; 3],
    aliases: [Option<usize>; 3],
    layouts: [u32; 2],
    list: u64,
    writes: [u64; 3],
}

impl Ownership {
    fn unchanged(self, list: u64, writes: [u64; 3]) -> bool {
        writes
            == if list == self.list {
                self.writes
            } else {
                [0; 3]
            }
    }

    fn accepts(&self, viewport: u32, render_id: u64, aliases: [Option<usize>; 3], layouts: [Option<u32>; 2]) -> bool {
        self.viewport == viewport
            && self.render_id == render_id
            && self.aliases == aliases
            && layouts == self.layouts.map(Some)
            && self.layouts.iter().all(|&l| readable_layout(l))
    }
    fn affected(&self, event: GuideEvent) -> bool {
        let (GuideEvent::DepthClear(id) | GuideEvent::Discard(id) | GuideEvent::Alias(id)) = event;
        self.ids.contains(&id) || self.aliases.contains(&Some(id))
    }
}

fn readable_layout(l: u32) -> bool {
    // In particular, 3 and 20 are still UAV, possibly on a twin.
    matches!(
        D3D12_BARRIER_LAYOUT(l as i32),
        D3D12_BARRIER_LAYOUT_COMMON
            | D3D12_BARRIER_LAYOUT_GENERIC_READ
            | D3D12_BARRIER_LAYOUT_RENDER_TARGET
            | D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE
            | D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ
            | D3D12_BARRIER_LAYOUT_SHADER_RESOURCE
            | D3D12_BARRIER_LAYOUT_COPY_SOURCE
            | D3D12_BARRIER_LAYOUT_COPY_DEST
            | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON
            | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ
            | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE
            | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE
            | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST
    )
}

#[derive(Default)]
pub struct PerRenderGuideToken {
    order: u64,
    hit_ready: bool,
    owner: Option<Ownership>,
    held: Option<[Surface; 3]>,
}

impl PerRenderGuideToken {
    fn advance(&mut self, order: u64) -> bool {
        if order <= self.order {
            self.invalidate();
            return false;
        }
        self.order = order;
        true
    }
    fn invalidate(&mut self) {
        self.owner = None;
        self.held = None;
    }

    fn publish(&mut self, order: u64, material: Option<(Ownership, [Surface; 3])>) {
        self.invalidate();
        if !self.advance(order) {
            return;
        }
        if let Some((owner, held)) = material {
            self.owner = Some(owner);
            self.held = Some(held);
        }
    }

    /// Include all executed clears/discards, regardless of frame generation.
    pub fn submitted_event(&mut self, order: u64, event: GuideEvent) {
        if self.advance(order) && self.owner.is_some_and(|o| o.affected(event)) {
            self.invalidate();
        }
    }

    fn wet(
        &mut self,
        list: &HostList,
        viewport: u32,
        render_id: u64,
        depth: usize,
        size: [u32; 2],
        actual: [Option<Surface>; 3],
        readable_contract: bool,
    ) -> Option<(Surface, Surface, DXGI_FORMAT, [u32; 2])> {
        let owner = self.owner.take()?;
        let held = self.held.take()?;
        if depth != owner.ids[0]
            || !held.iter().zip(actual).all(|(s, live)| {
                live.is_some_and(|a| a.alias == s.alias && Arc::ptr_eq(&a.host, &s.host))
            })
        {
            return None;
        }
        let writes = held
            .each_ref()
            .map(|s| list.alias_write_epoch(&s.host, &s.host).1);
        if !owner.unchanged(list.id(), writes) {
            return None;
        }
        let aliases = held.each_ref().map(|s| s.alias);
        let contract = readable_contract.then_some(barriers::LAYOUT_SHADER_RESOURCE);
        let layouts = [
            plane_layout(list, &held[1], 0, contract),
            plane_layout(list, &held[2], 1, contract),
        ];
        if !owner.accepts(viewport, render_id, aliases, layouts) {
            return None;
        }
        let [l0, l1] = owner.layouts;
        validate_wet_surfaces(size, held, [l0, l1])
    }
}

/// Ordered callbacks are drained from each DIRECT list in submission order.
/// Dropping a recorded list drops its callback without publishing a token.
#[derive(Default, Clone)]
pub struct GuideStream(
    Arc<Mutex<PerRenderGuideToken>>,
    Arc<Mutex<Option<DispatchStart>>>,
);

struct DispatchStart {
    list: u64,
    writes: [u64; 3],
    surfaces: [Surface; 3],
    ran: bool,
}

static WET_CAPTURES: AtomicU64 = AtomicU64::new(0);
static WET_CAPTURES_PT_OFF: AtomicU64 = AtomicU64::new(0);
static WET_PIXELS: AtomicU64 = AtomicU64::new(0);
static WET_REFUSED: AtomicU64 = AtomicU64::new(0);
static WET_REFUSED_WRITEBACK: AtomicU64 = AtomicU64::new(0);
static WET_REFUSED_DECODE: AtomicU64 = AtomicU64::new(0);
static WET_REFUSED_SUBMIT: AtomicU64 = AtomicU64::new(0);
static WET_REFUSED_COAT_EPOCH: AtomicU64 = AtomicU64::new(0);
static WET_REFUSED_FLAGS_EPOCH: AtomicU64 = AtomicU64::new(0);
static WET_REFUSED_UNPAIRED: AtomicU64 = AtomicU64::new(0);

struct Publication {
    viewport: u32,
    render_id: u64,
    epoch: u64,
    keys: [usize; 2],
    writes: [u64; 2],
}
struct Permission {
    viewport: u32,
    render_id: u64,
    epoch: u64,
    keys: [usize; 2],
    counter: crate::pt::WetCounter,
    approved: AtomicBool,
    submitted: AtomicBool,
}
impl Drop for Permission {
    fn drop(&mut self) {
        if self.submitted.load(Ordering::Acquire) && self.approved.load(Ordering::Acquire) {
            WET_PIXELS.fetch_add(self.counter.pixels() as u64, Relaxed);
        }
    }
}
#[derive(Default)]
pub(crate) struct WetOrder {
    producer: Option<Arc<Publication>>,
    consumer: Option<Arc<Permission>>,
}

#[derive(Default)]
struct PrefixState {
    active: Option<Arc<Publication>>,
    invalidated: Option<(u32, u64, [usize; 2])>,
    invalidated_epoch: [bool; 2],
}

static PREFIX: Mutex<PrefixState> = Mutex::new(PrefixState {
    active: None,
    invalidated: None,
    invalidated_epoch: [false; 2],
});

pub(crate) fn submit_wet(
    queue: usize,
    order: Option<&WetOrder>,
    write: impl Fn(usize) -> u64,
) {
    let mut prefix = PREFIX.lock().unwrap_or_else(|e| e.into_inner());
    let direct = queue == crate::queues::GRAPHICS;
    let producing = order.and_then(|o| o.producer.as_ref());
    if let Some(p) = producing {
        if direct {
            prefix.active = Some(p.clone());
            prefix.invalidated = None;
            prefix.invalidated_epoch = [false; 2];
        } else {
            prefix.active = None;
            prefix.invalidated = Some((p.viewport, p.render_id, p.keys));
            prefix.invalidated_epoch = [false; 2];
        }
    }
    if let Some(c) = order.and_then(|o| o.consumer.as_ref()) {
        let matched = prefix.active.as_ref().filter(|p| {
            p.viewport == c.viewport && p.render_id == c.render_id && p.keys == c.keys
        });
        if let Some(p) = matched {
            if direct && p.epoch == c.epoch && c.epoch == crate::pt::current_epoch() {
                c.counter.allow();
                c.approved.store(true, Ordering::Release);
            } else {
                WET_REFUSED.fetch_add(1, Relaxed);
                WET_REFUSED_SUBMIT.fetch_add(1, Relaxed);
            }
        } else {
            WET_REFUSED.fetch_add(1, Relaxed);
            if prefix.invalidated == Some((c.viewport, c.render_id, c.keys)) {
                WET_REFUSED_SUBMIT.fetch_add(1, Relaxed);
                if prefix.invalidated_epoch[0] {
                    WET_REFUSED_COAT_EPOCH.fetch_add(1, Relaxed);
                }
                if prefix.invalidated_epoch[1] {
                    WET_REFUSED_FLAGS_EPOCH.fetch_add(1, Relaxed);
                }
            } else if prefix
                .active
                .as_ref()
                .is_some_and(|p| p.viewport == c.viewport && p.render_id == c.render_id)
            {
                WET_REFUSED_SUBMIT.fetch_add(1, Relaxed);
            } else {
                WET_REFUSED_UNPAIRED.fetch_add(1, Relaxed);
            }
        }
        prefix.active = None;
        prefix.invalidated = None;
        prefix.invalidated_epoch = [false; 2];
    }
    let invalidated = prefix.active.as_ref().and_then(|p| {
        let expected = if producing.is_some() { p.writes } else { [0; 2] };
        let changed = [
            write(p.keys[0]) != expected[0],
            write(p.keys[1]) != expected[1],
        ];
        (changed[0] || changed[1]).then_some(((p.viewport, p.render_id, p.keys), changed))
    });
    if let Some((tag, changed)) = invalidated {
        prefix.active = None;
        prefix.invalidated = Some(tag);
        prefix.invalidated_epoch = changed;
    }
}

fn validate_wet_surfaces(
    size: [u32; 2],
    held: [Surface; 3],
    layouts: [u32; 2],
) -> Option<(Surface, Surface, DXGI_FORMAT, [u32; 2])> {
    let [depth, coat, flags] = held;
    if depth.host.pooled()
        || coat.host.pooled()
        || flags.host.pooled()
        || depth.texture() == coat.texture()
        || depth.texture() == flags.texture()
        || coat.texture() == flags.texture()
        || !layouts.iter().all(|&l| readable_layout(l))
        || [coat.desc(), flags.desc()]
            .iter()
            .any(|d| d.Width != size[0] as u64 || d.Height != size[1] || d.MipLevels != 1)
        || !coat.usable(size, false)
        || !flags.usable(size, false)
        || !matches!(
            coat.desc().Format,
            DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_TYPELESS
        )
    {
        return None;
    }
    let fmt = stencil_format(flags.desc().Format)?;
    let device = &crate::host::host()?.device;
    if !shader_load(device, fmt) || !shader_load(device, DXGI_FORMAT_B8G8R8A8_UNORM) {
        return None;
    }
    Some((coat, flags, fmt, layouts))
}

impl GuideStream {
    /// # Safety
    /// The title owns the open DIRECT list and the three live views.
    pub unsafe fn before_dispatch(&self, command: usize, ids: [usize; 3]) {
        let start = self.1.clone();
        unsafe {
            HostList::defer_foreign_pass(command as This, &ids.map(|i| i as This), move |back| {
                crate::list::with_state(back, |list, _| {
                    let [Some(d), Some(c), Some(f)] = Surface::get_many(ids) else {
                        return;
                    };
                    let surfaces = [d, c, f];
                    let writes = surfaces
                        .each_ref()
                        .map(|s| list.alias_write_epoch(&s.host, &s.host).1);
                    *start.lock().unwrap_or_else(|e| e.into_inner()) = Some(DispatchStart {
                        list: list.id(),
                        writes,
                        surfaces,
                        ran: false,
                    });
                });
            });
        }
    }

    /// # Safety
    /// Called immediately after flushing the mask dispatch, before any
    /// subsequent title pass can produce a misleading new write.
    pub unsafe fn after_dispatch(&self, command: usize) {
        let start = self.1.clone();
        unsafe {
            HostList::defer_foreign_pass(command as This, &[], move |back| {
                crate::list::with_state(back, |list, _| {
                    let mut entry = start.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(p) = entry.as_mut()
                        && p.list == list.id()
                    {
                        let now = p
                            .surfaces
                            .each_ref()
                            .map(|s| list.alias_write_epoch(&s.host, &s.host).1);
                        p.ran = now[1] > p.writes[1] && now[2] > p.writes[2];
                        p.writes = now;
                    }
                });
            });
        }
    }

    /// # Safety
    /// Open title list at the material producer immediately after twin_out.
    /// ids = scene depth, coat, stencil owner. No title changes until return.
    pub unsafe fn after_writeback(&self, command: usize, viewport: u32, render_id: u64, ids: [usize; 3]) {
        if command == 0 || render_id == 0 || viewport > 1 {
            return;
        }
        let stream = self.clone();
        unsafe {
            HostList::defer_foreign_pass(command as This, &ids.map(|id| id as This), move |back| {
                crate::list::with_state(back, |list, _| {
                    let material = (|| {
                        let [Some(depth), Some(coat), Some(flags)] = Surface::get_many(ids) else {
                            return None;
                        };
                        let start = stream.1.lock().unwrap_or_else(|e| e.into_inner()).take()?;
                        let current = [&depth, &coat, &flags];
                        let writes = current.map(|s| list.alias_write_epoch(&s.host, &s.host).1);
                        if !start.ran
                            || start.list != list.id()
                            || writes[1] != start.writes[1]
                            || writes[2] <= start.writes[2]
                            || list.stencil_copy_epoch(&flags.host)? != writes[2]
                            || current.iter().zip(&start.surfaces).any(|(a, b)| {
                                a.id != b.id || a.alias.is_some() || !Arc::ptr_eq(&a.host, &b.host)
                            })
                            || depth.texture() == flags.texture()
                            || coat.texture() == flags.texture()
                            || depth.texture() == coat.texture()
                            || depth.host.pooled()
                            || coat.host.pooled()
                            || flags.host.pooled()
                        {
                            return None;
                        }
                        let layouts = [
                            plane_layout(list, &coat, 0, None)?,
                            plane_layout(list, &flags, 1, None)?,
                        ];
                        if !layouts
                            .iter()
                            .all(|&l| barriers::holds(l, barriers::ACCESS_SHADER_RESOURCE))
                        {
                            return None;
                        }
                        let held = [depth, coat, flags];
                        let aliases = held.each_ref().map(|s| s.alias);
                        Some((
                            Ownership {
                                viewport,
                                render_id,
                                ids,
                                aliases,
                                layouts,
                                list: list.id(),
                                writes,
                            },
                            held,
                        ))
                    })();
                    let Some((owner, held)) = material else {
                        WET_REFUSED.fetch_add(1, Relaxed);
                        WET_REFUSED_WRITEBACK.fetch_add(1, Relaxed);
                        return;
                    };
                    let publication = Arc::new(Publication {
                        viewport,
                        render_id,
                        epoch: crate::pt::current_epoch(),
                        keys: [
                            Arc::as_ptr(&held[1].host) as usize,
                            Arc::as_ptr(&held[2].host) as usize,
                        ],
                        writes: [
                            list.content_epoch(&held[1].host),
                            list.content_epoch(&held[2].host),
                        ],
                    });
                    list.advance_uses_changed();
                    list.wet_order(|order| {
                        if order.consumer.take().is_some() {
                            WET_REFUSED.fetch_add(1, Relaxed);
                            WET_REFUSED_SUBMIT.fetch_add(1, Relaxed);
                        }
                        order.producer = Some(publication);
                    });
                    let mut token = stream.0.lock().unwrap_or_else(|e| e.into_inner());
                    let next = token.order.saturating_add(1);
                    token.publish(next, Some((owner, held)));
                });
            });
        }
    }

    /// # Safety
    /// Open title list, after a successful clear, discard or alias change.
    /// Call outside list::with_state. The event takes effect at submission.
    pub unsafe fn record_event(&self, command: usize, event: GuideEvent) {
        if command == 0 {
            return;
        }
        let stream = self.clone();
        unsafe {
            HostList::defer_foreign_pass(command as This, &[], move |back| {
                crate::list::with_state(back, |list, _| {
                    list.after_signal(move |_| {
                        let mut token = stream.0.lock().unwrap_or_else(|e| e.into_inner());
                        let next = token.order.saturating_add(1);
                        token.submitted_event(next, event);
                    });
                });
            });
        }
    }
}

fn stencil_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match format {
        DXGI_FORMAT_R32G8X24_TYPELESS => Some(DXGI_FORMAT_X32_TYPELESS_G8X24_UINT),
        DXGI_FORMAT_R24G8_TYPELESS => Some(DXGI_FORMAT_X24_TYPELESS_G8_UINT),
        _ => None,
    }
}

fn shader_load(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
    static FORMATS: [OnceLock<bool>; 128] = [const { OnceLock::new() }; 128];
    let Some(entry) = FORMATS.get(format.0 as usize) else {
        return false;
    };
    *entry.get_or_init(|| {
        let mut data = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: format,
            ..Default::default()
        };
        unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut data).cast(),
                size_of_val(&data) as u32,
            )
        }
        .is_ok()
            && data.Support1.contains(D3D12_FORMAT_SUPPORT1_SHADER_LOAD)
    })
}

fn plane_layout(list: &HostList, s: &Surface, plane: u32, prefix: Option<u32>) -> Option<u32> {
    let [mips, slices, planes] = s.host.shape();
    if plane >= planes || slices != 1 {
        return None;
    }
    let initial = prefix.unwrap_or(barriers::LAYOUT_KEEP);
    list.layout_from(&s.host, plane * mips * slices, Some(initial))
        .filter(|&l| readable_layout(l))
}

const DEPTH_SLOT: usize = 3;
const AMBIGUOUS_LAYOUT: [&str; 4] = [
    "ambiguous plane-0 layout (diffuse albedo)",
    "ambiguous plane-0 layout (normal)",
    "ambiguous plane-0 layout (specular F0)",
    "ambiguous plane-0 layout (depth)",
];

fn guide_layout(list: &HostList, s: &Surface, slot: usize, contract: Option<u32>) -> ResultOf<u32> {
    let own_memory = !s.host.pooled();
    let tail = crate::list::tail_layout0(&s.host).filter(|_| own_memory);
    let contract = contract.filter(|_| slot == DEPTH_SLOT || own_memory && s.alias.is_none());
    plane_layout(list, s, 0, tail.or(contract)).ok_or_else(|| {
        note_ambiguous_layout(list, s, slot, tail, contract);
        Retry(AMBIGUOUS_LAYOUT[slot])
    })
}

fn note_ambiguous_layout(list: &HostList, s: &Surface, slot: usize, tail: Option<u32>, contract: Option<u32>) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let seen = SEEN.fetch_add(1, Relaxed) + 1;
    if seen > 8 && !seen.is_power_of_two() {
        return;
    }
    tracing::warn!(
        slot,
        reason = AMBIGUOUS_LAYOUT[slot],
        ?tail,
        ?contract,
        in_list = ?list.layout_from(&s.host, 0, Some(barriers::LAYOUT_KEEP)),
        submitted = ?s.host.layout_of(0),
        format = s.desc().Format.0,
        shape = ?s.host.shape(),
        pooled = s.host.pooled(),
        aliased = s.alias.is_some(),
        frame = crate::frame::current(),
        seen,
        "DLSS Ray Reconstruction: no known layout for a guide input"
    );
}

fn bracket(s: &Surface, plane: u32, layout: u32) -> [barriers::Texture; 2] {
    barriers::around(
        s.texture(),
        [0, 1, 0, 1, plane, 1],
        layout,
        barriers::ACCESS_SHADER_RESOURCE,
    )
}

/// Optional owned PT guide. A producer supplies a resolved READ-state
/// primary-to-first-specular-hit length with the same render identity.
pub struct PtGuideOverrides {
    pub render: u64,
    pub hit_metres: ID3D12Resource,
}

pub struct GuideRequest {
    /// Wet/PT attribution only. The opaque capture is paired by DIRECT order.
    pub material_id: u64,
    pub(crate) continuation: Option<crate::pt::Continuation>,
    pub(crate) ticket: Option<crate::pt::Ticket>,
    pub size: [u32; 2],
    pub depth: usize,
    pub planes: [f32; 2],
    pub inverted: bool,
    pub camera: [[[f32; 4]; 4]; 2],
    /// Ordered DIRECT prefix, in albedo/normal/F0/depth order. With None,
    /// require an explicit local barrier. Never consult recorded_layout0.
    pub prefix: [Option<u32>; 4],
    pub wet: Option<GuideStream>,
    pub pt: Option<PtGuideOverrides>,
    pub reflection_rays: bool,
    pub reset_or_carried: bool,
}

fn pt_hit(pt: &PtGuideOverrides, render: u64, size: [u32; 2]) -> Option<HitInput> {
    let d = unsafe { pt.hit_metres.GetDesc() };
    (pt.render == render
        && d.Width == size[0] as u64
        && d.Height == size[1]
        && d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.DepthOrArraySize == 1
        && d.SampleDesc.Count == 1
        && !d.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
        && matches!(d.Format, DXGI_FORMAT_R16_FLOAT | DXGI_FORMAT_R32_FLOAT))
    .then(|| HitInput {
        texture: pt.hit_metres.clone(),
        format: d.Format,
        size,
    })
}

/// Queue the whole native guide consumer. On a thin front this is the
/// evaluation tail, after all earlier submitted producers. The callback
/// receives a non-thin list outside recorder scope and can record Streamline
/// there. Do not touch title TLS or borrowed title params in the callback.
/// # Safety
/// Caller owns an open DIRECT list and keeps all named resources live
/// through enqueue. Any additional callback inputs must be owned.
pub unsafe fn evaluate_guides(
    command: usize,
    request: GuideRequest,
    consume: impl FnOnce(usize, ResultOf<(Arc<Outputs>, bool, Option<ID3D12Resource>)>) + Send + 'static,
) -> ResultOf<()> {
    if command == 0 {
        return Err(failed_pass(Retry("missing guide command list")));
    }
    let this = command as This;
    // SAFETY: the caller owns the live title list. Legacy RR also accepts compute.
    if unsafe { HostList::title_pass_refused(this, crate::queues::FALLBACK_RR_PASS) } {
        return Err(failed_pass(Retry("not a DIRECT guide list")));
    }
    if let Some(refresh) = REFRESH.get()
        && !unsafe { refresh() }
    {
        return Err(failed_pass(Retry("G-buffer unavailable at evaluate")));
    }
    let ids = crate::gbuffer::front_door_guides()
        .ok_or_else(|| failed_pass(Retry("no native guides")))?;
    let resources = [ids[0], ids[1], ids[2], request.depth].map(|r| r as This);
    let run = move |back: This| {
        let mut result = Err(Retry("missing guide back list"));
        crate::list::with_state(back, |list, state| {
            result = decode(list, request, ids);
            state.after_foreign(list);
        });
        consume(back as usize, result.map_err(failed_pass));
    };
    if crate::list::is_deferred_front(this) {
        if !crate::list::defer_rr_evaluate(this, &resources, run) {
            return Err(failed_pass(Retry("closed guide front")));
        }
    } else if !unsafe { HostList::defer_foreign_pass(this, &resources, run) } {
        return Err(failed_pass(Retry("not a DIRECT guide list")));
    }
    Ok(())
}

#[derive(Default)]
struct Brackets {
    // Initialized entries are copied into two stack slices at emission.
    pairs: [Option<[barriers::Texture; 2]>; 6],
    count: usize,
}
impl Brackets {
    fn add(&mut self, s: &Surface, plane: u32, layout: u32) {
        if barriers::holds(layout, barriers::ACCESS_SHADER_RESOURCE) {
            return;
        }
        self.pairs[self.count] = Some(bracket(s, plane, layout));
        self.count += 1;
    }

    fn emit(&self, list: &HostList, direction: usize) {
        if self.count == 0 {
            return;
        }
        let mut group = [self.pairs[0].unwrap()[direction]; 6];
        for (dst, pair) in group.iter_mut().zip(&self.pairs[..self.count]) {
            *dst = pair.unwrap()[direction];
        }
        barriers::record_textures7_q(list.list7(), &group[..self.count], list.is_compute());
    }
}

fn decode(
    list: &HostList,
    mut req: GuideRequest,
    ids: [usize; 3],
) -> ResultOf<(Arc<Outputs>, bool, Option<ID3D12Resource>)> {
    let size = req.size;
    if size.contains(&0) {
        return Err(Retry("invalid guide extent"));
    }
    let camera = camera_constants(&req.camera).map(f32::from_bits);
    if !camera.iter().all(|x| x.is_finite()) || camera[3].abs() < 1e-6 || camera[7].abs() < 1e-6 {
        return Err(Retry("invalid guide projection"));
    }
    let ticket = req.ticket.take();
    let pt_active = crate::pt::active();
    let mut claimed = false;
    if let Some(work) = ticket.clone().and_then(crate::pt::claim) {
        req.material_id = work.serial;
        req.wet = work.wet.clone();
        req.continuation = Some(work);
        claimed = true;
    } else if pt_active
        && let Some(t) = &ticket
        && t.epoch == crate::pt::current_epoch()
        && let Some(scene) = crate::pt::resolve_guide_scene(t.viewport, t.render_id, t.fallback_scene.clone())
    {
        req.continuation = crate::pt::fallback_continuation(t, scene);
    }
    let speculative = (!claimed && !req.reset_or_carried)
        .then(|| {
            let t = ticket.as_ref()?;
            if t.epoch != crate::pt::current_epoch() {
                return None;
            }
            let m = t.readable?;
            (m.viewport == t.viewport
                && t.viewport <= 1
                && m.ids[0] == req.depth
                && m.size == size
                && m.ids[1] != 0
                && m.ids[2] != 0)
                .then_some((t.viewport, t.render_id, m))
        })
        .flatten();
    let mut token = req
        .wet
        .as_ref()
        .map(|stream| stream.0.lock().unwrap_or_else(|e| e.into_inner()));
    let token_pair = token
        .as_ref()
        .and_then(|t| t.owner)
        .map(|o| (o.viewport, o.render_id));
    let wet_ids = token
        .as_ref()
        .and_then(|t| t.owner)
        .map(|o| o.ids)
        .or_else(|| speculative.map(|(_, _, m)| m.ids))
        .unwrap_or([0; 3]);
    let [Some(a), Some(n), Some(s), Some(depth), wd, wc, wf] = Surface::get_many([
        ids[0], ids[1], ids[2], req.depth, wet_ids[0], wet_ids[1], wet_ids[2],
    ]) else {
        return Err(Retry("released guide or scene depth"));
    };
    let inputs = [&a, &n, &s, &depth];
    let mut pairs = Brackets::default();
    for (i, input) in inputs.into_iter().enumerate() {
        let fmt = input.desc().Format;
        let format_ok = match i {
            0 => matches!(
                fmt,
                DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
                    | DXGI_FORMAT_R8G8B8A8_TYPELESS
                    | DXGI_FORMAT_R8G8B8A8_UNORM
            ),
            1 | 2 => matches!(
                fmt,
                DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_TYPELESS
            ),
            _ => {
                depth_view_format(fmt).is_some()
                    && !matches!(
                        fmt,
                        DXGI_FORMAT_D32_FLOAT_S8X24_UINT | DXGI_FORMAT_D24_UNORM_S8_UINT
                    )
            }
        };
        if !format_ok
            || !input.usable(size, false)
            || inputs[..i]
                .iter()
                .any(|prev| prev.texture() == input.texture())
        {
            return Err(Retry("invalid guide shape, format or alias"));
        }
        if let Some(plane) = depth_view_format(fmt).filter(|_| i == 3)
            && !shader_load(
                &crate::host::host().ok_or(Retry("no device"))?.device,
                plane,
            )
        {
            return Err(Retry("unsupported depth plane"));
        }
        pairs.add(input, 0, guide_layout(list, input, i, req.prefix[i])?);
    }
    let wet = if let Some(token) = token.as_mut() {
        if req.reset_or_carried {
            token.invalidate();
            None
        } else {
            let (vp, rid) = token_pair.unwrap_or((0, req.material_id));
            token.wet(
                list,
                vp,
                rid,
                req.depth,
                size,
                [wd, wc, wf],
                req.continuation.as_ref().is_some_and(|c| c.readable),
            )
        }
    } else if speculative.is_some() {
        match [wd, wc, wf] {
            [Some(d), Some(c), Some(f)]
                if d.alias.is_none()
                    && c.alias.is_none()
                    && f.alias.is_none()
                    && list.content_epoch(&c.host) == 0
                    && list.content_epoch(&f.host) == 0 => {
                let contract = Some(barriers::LAYOUT_SHADER_RESOURCE);
                match (
                    plane_layout(list, &c, 0, contract),
                    plane_layout(list, &f, 1, contract),
                ) {
                    (Some(l0), Some(l1)) => validate_wet_surfaces(size, [d, c, f], [l0, l1]),
                    _ => None,
                }
            }
            _ => None,
        }
    } else {
        None
    };
    drop(token);
    let (perm_vp, perm_render_id) = speculative
        .map(|(vp, rid, _)| (vp, rid))
        .or(token_pair)
        .unwrap_or((0, req.material_id));
    let wet = wet.and_then(|w| {
        let keys = [
            Arc::as_ptr(&w.0.host) as usize,
            Arc::as_ptr(&w.1.host) as usize,
        ];
        let counter = crate::pt::WetCounter::take()?;
        wet_pass()?;
        Some((
            w,
            Arc::new(Permission {
                viewport: perm_vp,
                render_id: perm_render_id,
                epoch: crate::pt::current_epoch(),
                keys,
                counter,
                approved: AtomicBool::new(false),
                submitted: AtomicBool::new(false),
            }),
        ))
    });
    if wet.is_none() && (req.wet.is_some() || speculative.is_some()) {
        WET_REFUSED.fetch_add(1, Relaxed);
        WET_REFUSED_DECODE.fetch_add(1, Relaxed);
    }
    if let Some(((coat, flags, _, layouts), _)) = &wet {
        pairs.add(coat, 0, layouts[0]);
        pairs.add(flags, 1, layouts[1]);
        coat.use_on(list, false);
        flags.use_on(list, false);
    }
    for input in inputs {
        input.use_on(list, false);
    }
    let device = &crate::host::host().ok_or(Retry("no device"))?.device;
    let pt = req
        .pt
        .as_ref()
        .filter(|_| !req.reset_or_carried)
        .and_then(|pt| pt_hit(pt, req.material_id, size));
    let capture = (pt.is_some() || req.reflection_rays && crate::rrhit::reflection_cut_runs())
        .then(|| capture_target(device, size))
        .transpose()?;
    let extras = Extras {
        wet: wet
            .as_ref()
            .map(|((c, f, fmt, _), p)| (&c.host, &f.host, *fmt, &p.counter)),
        hosts: Some(inputs.map(|s| &s.host)),
        pt: pt.is_some(),
        hit: pt.or_else(|| {
            capture.as_ref().map(|capture| HitInput {
                texture: capture.texture.clone(),
                size,
                format: DXGI_FORMAT_R32_FLOAT,
            })
        }),
        capture,
    };
    barriers::flush(list);
    list.mark_work();
    list.foreign(|| {
        pairs.emit(list, 0);
        if let Some((_, p)) = &wet {
            p.counter.lend(list);
        }
        let result = record_inner(
            list,
            [a.texture(), n.texture(), s.texture()],
            true,
            size,
            Some(depth.texture()),
            req.planes,
            req.inverted,
            &req.camera,
            extras,
        );
        if result.is_ok()
            && let Some((_, p)) = &wet
        {
            let p = p.clone();
            list.hold(Box::new(p.clone()));
            list.wet_order(|order| order.consumer = Some(p.clone()));
            list.after_signal(move |f| {
                if p.approved.load(Ordering::Acquire)
                    && f.queue == crate::queues::GRAPHICS
                    && !matches!(f.value, 0 | u64::MAX)
                {
                    p.submitted.store(true, Ordering::Release);
                    WET_CAPTURES.fetch_add(1, Relaxed);
                    if !pt_active {
                        WET_CAPTURES_PT_OFF.fetch_add(1, Relaxed);
                    }
                }
            });
        }
        let result = result.map(|(out, stock)| {
            let override_hit = req
                .continuation
                .as_ref()
                .filter(|_| {
                    pt_active && req.pt.is_none()
                        && !req.reset_or_carried
                        && req.reflection_rays
                        && crate::rrhit::hit_distance_enabled()
                })
                .and_then(|work| crate::pt::record(list, work, &req, depth.texture(), &out, stock))
                .and_then(|hit_metres| {
                    pt_hit(
                        &PtGuideOverrides {
                            render: req.material_id,
                            hit_metres,
                        },
                        req.material_id,
                        size,
                    )
                })
                .map(|hit| hit.texture);
            (out, stock || override_hit.is_some(), override_hit)
        });
        pairs.emit(list, 1);
        result
    })
}

const RESOLVE: &str = r#"
#define RS "CBV(b0), DescriptorTable(SRV(t0,numDescriptors=9), UAV(u0,numDescriptors=3))"
cbuffer Dimensions : register(b0) {
    uint2 size; uint2 grid;
    uint stride; uint options; float depth_bias; float depth_scale;
    float3 ray_x; float pad_x;
    float3 ray_y; float pad_y;
    float3 ray_z; float pad_z;
};
Texture2D<float3> radiance : register(t0);
Texture2D<float> distance_in : register(t1);
Texture2D<uint> owners : register(t2);
Texture2D<uint> vectors : register(t3);
Texture2D<float> exposure : register(t4);
Texture2D<float> scene_depth : register(t5);
Texture2D<float4> scene_normal : register(t6);
Texture2D<uint2> scene_stencil : register(t7);
Texture2D<uint> previous : register(t8);
RWTexture2D<float4> mirror : register(u0);
RWTexture2D<uint> current : register(u1);
RWTexture2D<uint> metres : register(u2);

// Shared exponent and round-to-nearest-even mantissas as in the temporal store.
uint pack_rgb(float3 c) {
    c = min(c, 65408.0);
    float peak = max(asfloat(0x37800000u), max(c.r, max(c.g, c.b)));
    uint b = (asuint(peak) + 0x07804000u) & 0x7f800000u;
    precise float3 biased = c + asfloat(b);
    uint3 m = asuint(biased) & 511u;
    return m.x | (m.y << 9u) | (m.z << 18u) | ((b << 4u) + 0x10000000u);
}

// Spatial store GBA is a hit vector, with each sign in its mantissa LSB.
float3 signed_vector(uint word) {
    uint3 m = uint3(word, word >> 9u, word >> 18u);
    float3 signs = 1.0 - 2.0 * float3(m & 1u);
    return signs * float3(m & 510u) * exp2(float(word >> 27u) - 24.0);
}

float3 knee(float3 c, float e) {
    float peak = max(c.r, max(c.g, c.b)) * e;
    if (!isfinite(peak)) return 0.0;
    if (peak <= 1.0) return c;
    float excess = peak - 1.0;
    return c * ((1.0 + excess / (excess + 1.0)) / peak);
}

static const float DEPTH_TOLERANCE = 0.025;
static const float STEEPEST = 0.1;
static const float NORMAL_TOLERANCE = 0.85;
static const float ROUGHNESS_TOLERANCE = 0.15;
static const float MISS_METRES = 65504.0;
static const float3 LUMINANCE = float3(0.2125, 0.7154, 0.0721);

float3 decode_direction(uint bits) {
    float2 oct = float2(bits & 0xfffu, (bits >> 12u) & 0xfffu) * (2.0 / 4095.0) - 1.0;
    float3 n = float3(oct, 1.0 - abs(oct.x) - abs(oct.y));
    float fold = saturate(-n.z);
    n.x += n.x >= 0.0 ? -fold : fold;
    n.y += n.y >= 0.0 ? -fold : fold;
    return normalize(n);
}

float3 world_normal(float3 encoded) {
    uint3 bytes = uint3(255.0 * encoded + 0.5);
    return decode_direction(bytes.x | (bytes.y << 8u) | (bytes.z << 16u));
}

float3 unit(float3 v) {
    return v * rsqrt(max(dot(v, v), 1e-18));
}

float3 surface_position(int2 p, float inverse) {
    float2 ndc = ((float2(p) + 0.5) / float2(size) * 2.0 - 1.0) * float2(1.0, -1.0);
    return (ray_x * ndc.x + ray_y * ndc.y + ray_z) * (depth_scale / inverse);
}

float inverse_distance(int2 p) {
    return scene_depth[p] + depth_bias;
}

float inverse_slope(float centre, int2 p, int2 axis) {
    float back = centre - inverse_distance(p - axis);
    float fore = inverse_distance(p + axis) - centre;
    if (any(p - axis < 0)) back = fore;
    if (any(p + axis >= int2(size))) fore = back;
    if (fore * back <= 0.0) return 0.0;
    bool straight = abs(fore - back) <= DEPTH_TOLERANCE * centre;
    float slope = abs(fore) < abs(back) ? fore : back;
    return abs(slope) <= (straight ? STEEPEST : DEPTH_TOLERANCE) * centre ? slope : 0.0;
}

bool on_surface(float raw) {
    return isfinite(raw) && raw > 0.0;
}

struct Site {
    bool solid;
    float inverse;
    float2 slope;
    float3 normal;
    float roughness;
};

Site site_at(int2 p) {
    float raw = scene_depth[p];
    float4 texel = scene_normal[p];
    Site site;
    site.solid = on_surface(raw);
    site.inverse = raw + depth_bias;
    site.slope = float2(
        inverse_slope(site.inverse, p, int2(1,0)),
        inverse_slope(site.inverse, p, int2(0,1)));
    site.normal = world_normal(texel.yzw);
    site.roughness = 1.0 - texel.x;
    return site;
}

Site neighbor_at(int2 p) {
    float raw = scene_depth[p];
    float4 texel = scene_normal[p];
    Site there = (Site)0;
    there.solid = on_surface(raw);
    there.inverse = raw + depth_bias;
    there.normal = world_normal(texel.yzw);
    there.roughness = 1.0 - texel.x;
    return there;
}

bool same_surface(Site here, Site there, int2 step) {
    float expected = here.inverse + dot(here.slope, float2(step));
    return there.solid
        && abs(expected - there.inverse) <= DEPTH_TOLERANCE * max(here.inverse, there.inverse)
        && dot(here.normal, there.normal) >= NORMAL_TOLERANCE
        && abs(here.roughness - there.roughness) <= ROUGHNESS_TOLERANCE;
}

struct Ray {
    bool usable;
    int2 owner;
    float3 rgb;
    float metres;
    uint direction_word;
};

Ray ray_at(int2 q) {
    uint word = owners[q];
    float raw = distance_in[q];
    float3 rgb = radiance[q];
    int2 offset = int2(uint2(word >> 24u, word >> 25u) & 1u);
    Ray ray;
    ray.direction_word = word;
    ray.owner = q * int(stride) + (stride == 2u ? offset : int2(0,0));
    ray.usable = all(q >= 0) && all(q < int2(grid)) && all(ray.owner < int2(size))
        && word != 0xffffffffu && (word & 0x20000000u) == 0u
        && isfinite(raw) && raw != 0.0 && all(isfinite(rgb));
    ray.rgb = ray.usable ? max(0.0, rgb) : 0.0;
    ray.metres = !ray.usable ? 0.0 : (raw < 0.0 || raw >= 10000.0 ? MISS_METRES : raw);
    return ray;
}

static const int2 CELLS[9] = {
    int2(0,0), int2(-1,0), int2(1,0), int2(0,-1), int2(0,1),
    int2(-1,-1), int2(1,-1), int2(-1,1), int2(1,1)
};

bool ray_traced(int2 p) {
    uint flags = scene_stencil[p].y;
    return flags != 0u && (flags & 4u) == 0u;
}

float3 tone(float3 c, float e) {
    return c / (1.0 + e * max(dot(c, LUMINANCE), 0.0));
}

float3 untone(float3 c, float e) {
    return c / max(1.0 - e * max(dot(c, LUMINANCE), 0.0), 1e-4);
}

static const int2 RING[8] = {
    int2(-2,0), int2(2,0), int2(0,-2), int2(0,2),
    int2(-2,-2), int2(2,-2), int2(-2,2), int2(2,2)
};

float lobe(Site site, float3 view, float3 to_hit) {
    float nh = saturate(dot(site.normal, unit(view + to_hit)));
    float alpha = max(site.roughness * site.roughness, 1e-3);
    float a2 = alpha * alpha;
    float d = nh * nh * (a2 - 1.0) + 1.0;
    return a2 / max(d * d, 1e-12);
}

float reuse(Site here, Site there, float3 here_pos, float3 here_view, Ray ray) {
    float3 there_pos = surface_position(ray.owner, there.inverse);
    // The prepass owner packs an octahedral world-space ray direction.
    float3 there_dir = decode_direction(ray.direction_word);
    float3 here_dir = there_dir;
    if (ray.metres != MISS_METRES)
        here_dir = unit(there_pos + there_dir * ray.metres - here_pos);
    if (!(dot(here.normal, here_dir) > 0.0)) return 0.0;
    float mine = lobe(here, here_view, here_dir);
    float theirs = lobe(there, unit(-there_pos), there_dir);
    return saturate(mine / max(theirs, 1e-12));
}

static const float ORDINARY_LEVEL = 1.0 / 9.0;
static const float ALIKE = 1.25;

static const int2 AROUND[24] = {
    int2(-1,0), int2(1,0), int2(0,-1), int2(0,1),
    int2(-1,-1), int2(1,-1), int2(-1,1), int2(1,1),
    int2(-2,0), int2(2,0), int2(0,-2), int2(0,2),
    int2(-2,-1), int2(2,-1), int2(-2,1), int2(2,1),
    int2(-1,-2), int2(1,-2), int2(-1,2), int2(1,2),
    int2(-2,-2), int2(2,-2), int2(-2,2), int2(2,2)
};

float level_of(float3 c, float e) {
    return e * dot(tone(c, e), LUMINANCE);
}

bool lobe_fits_in_a_pixel(Site site) {
    return site.roughness * site.roughness <= 2.0 * length(ray_y) / float(size.y);
}

float3 with_ranked(float3 brightest, float seen) {
    return max(brightest, float3(seen, min(brightest.xy, seen)));
}

float3 bounded_own_ray(int2 p, int2 q, Site here, float e, Ray own) {
    float level = level_of(own.rgb, e);
    if (level <= ORDINARY_LEVEL || lobe_fits_in_a_pixel(here)) return own.rgb;
    float3 here_pos = surface_position(p, here.inverse);
    float3 here_view = unit(-here_pos);
    float3 brightest = 0.0;
    float sum = level;
    float weight = 1.0;
    [loop] for (uint i = 0u; i < 24u && ALIKE * brightest.z < level; ++i) {
        Ray ray = ray_at(q + AROUND[i]);
        if (!ray.usable || !ray_traced(ray.owner)) continue;
        Site there = neighbor_at(ray.owner);
        if (!same_surface(here, there, ray.owner - p)) continue;
        float w = reuse(here, there, here_pos, here_view, ray);
        float seen = w * level_of(ray.rgb, e);
        brightest = with_ranked(brightest, seen);
        sum += seen;
        weight += w;
    }
    float ceiling = max(ORDINARY_LEVEL, max(ALIKE * brightest.z, sum / weight));
    return level <= ceiling ? own.rgb : untone(tone(own.rgb, e) * (ceiling / level), e);
}

bool reconstruct(int2 p, int2 q, Site here, bool guided, bool outer, float e,
                 inout Ray result, inout bool matched) {
    float3 here_pos = guided ? surface_position(p, here.inverse) : 0.0;
    float3 here_view = unit(-here_pos);
    float3 sum = 0.0;
    float weight = 0.0;
    float3 brightest = 0.0;
    float highest = 0.0;
    float highest_weight = 1.0;
    float runner_up = 0.0;
    uint nearest = 0xffffffffu;
    float3 one_ray = 0.0;
    uint accepted = 0u;
    [loop] for (uint i = 0u; i < (outer ? 8u : 9u); ++i) {
        int2 cell = q + (outer ? RING[min(i, 7u)] : CELLS[i]);
        Ray ray = ray_at(cell);
        if (!ray.usable || !ray_traced(ray.owner)) continue;
        int2 step = ray.owner - p;
        uint away = uint(step.x * step.x + step.y * step.y);
        float w = 1.0;
        if (guided) {
            Site there = neighbor_at(ray.owner);
            if (away != 0u && !same_surface(here, there, step)) continue;
            matched = true;
            if (away != 0u) w = reuse(here, there, here_pos, here_view, ray);
        }
        if (!(w > 0.0)) continue;
        if (away < nearest) {
            nearest = away;
            result = ray;
        }
        if (!guided) continue;
        one_ray = ray.rgb;
        accepted += 1u;
        float3 light = w * tone(ray.rgb, e);
        float seen = e * dot(light, LUMINANCE);
        if (seen > highest) {
            runner_up = highest;
            highest = seen;
            highest_weight = w;
            brightest = light;
        } else {
            runner_up = max(runner_up, seen);
        }
        sum += light;
        weight += w;
    }
    if (!guided) return nearest != 0xffffffffu;
    if (accepted == 0u) return false;
    float level = highest / highest_weight;
    float ceiling = max(ORDINARY_LEVEL, max(runner_up, e * dot(sum, LUMINANCE) / weight));
    if (level > ceiling) sum -= brightest * (1.0 - ceiling / level);
    result.rgb = accepted == 1u ? one_ray : untone(sum / weight, e);
    return true;
}

[RootSignature(RS)]
[numthreads(8,8,1)]
void resolve(uint3 id : SV_DispatchThreadID) {
    uint2 p = id.xy;
    if (any(p >= size)) return;
    uint2 q = p / stride;
    if (any(q >= grid)) return;
    bool guided = (options & 1u) != 0u;
    bool traced = ray_traced(int2(p));
    Ray direct = ray_at(int2(q));
    bool owned = direct.usable && all(direct.owner == int2(p));
    Ray ray = direct;
    // GI and sky keep both histories. The capture row and mirror are
    // independent of ownership, even at an untraced dispatch origin.
    [branch] if (traced) {
        float e = exposure[uint2(0,0)];
        bool found = false;
        [branch] if (isfinite(e) && e > 0.0) {
            Site site = (Site)0;
            [branch] if (guided) site = site_at(int2(p));
            bool same = guided && site.solid;
            bool matched = false;
            found = owned;
            if (same && owned) ray.rgb = bounded_own_ray(int2(p), int2(q), site, e, direct);
            if (!found) found = reconstruct(int2(p), int2(q), site, same, false, e, ray, matched);
            if (!found) found = reconstruct(int2(p), int2(q), site, same, true, e, ray, matched);
            if (!found && same && !matched) {
                found = reconstruct(int2(p), int2(q), site, false, false, e, ray, matched);
                if (!found) found = reconstruct(int2(p), int2(q), site, false, true, e, ray, matched);
            }
        }
        [branch] if (found) {
            current[p] = pack_rgb((options & 2u) != 0u ? ray.rgb : knee(ray.rgb, e));
        } else {
            current[p] = previous[p];
            ray = (Ray)0;
            // The third private texel accumulates only history fallbacks.
            if (size.x > 2u) InterlockedAdd(metres[uint2(2, size.y)], 1u);
        }
    }
    metres[p] = asuint(traced && (guided || owned) ? ray.metres : 0.0);
    if (all(p == 0u)) {
        metres[uint2(0, size.y)] = asuint(guided ? 1.0 : float(stride));
        if (size.x > 1u) metres[uint2(1, size.y)] = asuint(exposure[uint2(0,0)]);
    }
    // Exactly one writer per texel in the top-left active ray rectangle.
    // The spatial shader negates distance when it has positive sample weight.
    if (all(p == q * stride)) {
        bool miss = direct.metres == MISS_METRES;
        float d = !direct.usable ? 10000.0 : (miss ? -10000.0 : -direct.metres);
        mirror[q] = float4(d, direct.usable && !miss ? signed_vector(vectors[q]) : 0.0);
    }
}
"#;

const RESET: &str = r#"
#define RS "RootConstants(num32BitConstants=3,b0), DescriptorTable(SRV(t0,numDescriptors=1), UAV(u0,numDescriptors=4))"
cbuffer Dimensions : register(b0) { uint2 size; uint has_stats; };
Texture2D<uint2> scene_stencil : register(t0);
RWTexture2D<uint> a : register(u0);
RWTexture2D<uint> b : register(u1);
RWTexture2D<uint> stats0 : register(u2);
RWTexture2D<uint> stats1 : register(u3);
[RootSignature(RS)]
[numthreads(8,8,1)]
void reset(uint3 id : SV_DispatchThreadID) {
    if (all(id.xy < size)) {
        uint flags = scene_stencil[id.xy].y;
        if (flags != 0u && (flags & 4u) == 0u) {
            a[id.xy] = 0; b[id.xy] = 0;
        }
        if (has_stats != 0u) { stats0[id.xy] = 0; stats1[id.xy] = 0; }
    }
}
"#;

const PANE_RESOLVE: &str = r#"
#define RS "RootConstants(num32BitConstants=3,b0), DescriptorTable(SRV(t0,numDescriptors=4), UAV(u0,numDescriptors=3)), UAV(u3), SRV(t4)"
cbuffer Dimensions : register(b0) { uint2 size; uint has_history; };
Texture2D<float3> radiance : register(t0);
Texture2D<float> distance_in : register(t1);
Texture2D<uint> owners : register(t2);
Texture2D<float> exposure : register(t3);
RWTexture2D<float3> spatial : register(u0);
RWTexture2D<float4> mirror : register(u1);
RWTexture2D<uint> history : register(u2);
RWByteAddressBuffer counters : register(u3);

uint pack_rgb(float3 c) {
    c = min(c, 65408.0);
    float peak = max(asfloat(0x37800000u), max(c.r, max(c.g, c.b)));
    uint b = (asuint(peak) + 0x07804000u) & 0x7f800000u;
    precise float3 biased = c + asfloat(b);
    uint3 m = asuint(biased) & 511u;
    return m.x | (m.y << 9u) | (m.z << 18u) | ((b << 4u) + 0x10000000u);
}

float channel(float c) {
    return isfinite(c) && c >= 0.0 ? c : 0.0;
}

float3 guard_layer(float3 c, float e) {
    c = float3(channel(c.r), channel(c.g), channel(c.b));
    float peak = max(c.r, max(c.g, c.b)) * e;
    if (peak > 48.0) {
        uint prior;
        counters.InterlockedAdd(0, 1, prior);
        c *= 48.0 / peak;
    }
    return c;
}

[RootSignature(RS)]
[numthreads(8,8,1)]
void resolve_pane(uint3 id : SV_DispatchThreadID) {
    uint2 p = id.xy;
    if (any(p >= size)) return;
    uint owner = owners[p];
    bool owned = owner != 0xffffffffu && (owner & 0x20000000u) == 0u;
    float e = exposure.Load(int3(0, 0, 0));
    float3 c = 0.0;
    float d = 10000.0;
    if (owned && isfinite(e) && e > 0.0) {
        c = guard_layer(radiance[p], e);
        float hit = distance_in[p];
        if (isfinite(hit) && hit != 0.0) d = hit < 0.0 || hit >= 10000.0 ? -10000.0 : -hit;
    }
    spatial[p] = c;
    mirror[p] = float4(d, 0.0, 0.0, 0.0);
    if (has_history != 0u) history[p] = pack_rgb(c);
}
"#;

const PANE_RESET: &str = r#"
#define RS "RootConstants(num32BitConstants=2,b0), DescriptorTable(UAV(u0,numDescriptors=2))"
cbuffer Dimensions : register(b0) { uint2 size; };
RWTexture2D<uint> a : register(u0);
RWTexture2D<uint> b : register(u1);
[RootSignature(RS)]
[numthreads(8,8,1)]
void reset_pane(uint3 id : SV_DispatchThreadID) {
    if (all(id.xy < size)) {
        a[id.xy] = 0;
        b[id.xy] = 0;
    }
}
"#;

const RESOLVE_READS: usize = 9;
const DEPTH_READ: usize = 5;
const NORMAL_READ: usize = 6;
const STENCIL_READ: usize = 7;
const OPTIONS_WORD: usize = 5;
const GUIDED: u32 = 1;
const SKIP_KNEE: u32 = 2;
const CAPTURE_VIEW: usize = RESOLVE_READS + 2;

const _: () = assert!(CAPTURE_VIEW + 1 == MARKER && MARKER < HEAP_SIZE);

/// The frame's scene depth, normals and stencil, shader-readable on the recording list.
#[derive(Clone, Copy, Debug)]
pub struct SceneGeometry {
    pub depth: usize,
    pub normal: usize,
    pub stencil: usize,
    pub camera: crate::dlssfg::Camera,
}

static GEOMETRY: OnceLock<unsafe fn(usize) -> Option<SceneGeometry>> = OnceLock::new();
static NULL_STENCIL: AtomicU64 = AtomicU64::new(0);
static RESETS_WITHOUT_LAYOUT: AtomicU64 = AtomicU64::new(0);
static FILLS_GUIDED: AtomicU64 = AtomicU64::new(0);
static FILLS_UNGUIDED: AtomicU64 = AtomicU64::new(0);
static HISTORY_FALLBACK_PIXELS: AtomicU64 = AtomicU64::new(0);
static LAST_RETIRED_EXPOSURE: AtomicU32 = AtomicU32::new(f32::NAN.to_bits());

/// # Safety
/// `read` is called on the title thread that records the given DIRECT list, and leaves the
/// surfaces it names in a shader-readable title state on that list.
pub unsafe fn install_scene_geometry(read: unsafe fn(usize) -> Option<SceneGeometry>) {
    let _ = GEOMETRY.set(read);
}

fn depth_bias([near, far]: [f32; 2]) -> f32 {
    let bias = near / (far - near);
    if near > 0.0 && far > near && bias.is_finite() { bias } else { 0.0 }
}

fn geometry_reads(command: usize, size: [u32; 2]) -> Option<([(Option<Surface>, DXGI_FORMAT); 3], [u32; 14])> {
    let read = GEOMETRY.get()?;
    let found = unsafe { read(command) }?;
    let [Some(depth), Some(normal), Some(stencil)] =
        Surface::get_many([found.depth, found.normal, found.stencil])
    else {
        return None;
    };
    let plane = depth_view_format(depth.desc().Format)?;
    let desc = stencil.desc();
    let flags = stencil_format(desc.Format)?;
    if desc.Width != u64::from(size[0]) || desc.Height != size[1]
        || stencil.host.shape()[2] != 2 || !shader_load(&crate::host::host()?.device, flags)
    {
        return None;
    }
    let readable = [&depth, &normal, &stencil]
        .iter()
        .all(|s| s.alias.is_none() && s.usable(size, false));
    let normals = matches!(
        normal.desc().Format,
        DXGI_FORMAT_R8G8B8A8_TYPELESS | DXGI_FORMAT_R8G8B8A8_UNORM
    );
    let camera = found.camera;
    let planes = [camera.near, camera.far];
    let view = crate::dlssfg::View::of_parts(&camera, planes, camera.fov_degrees.to_radians(), true)?;
    let [bias, depth_scale] = [depth_bias([view.near, view.far]), view.to_clip[3][2] as f32];
    let rays = [
        view.to_world[0].map(|v| (v / view.to_clip[0][0]) as f32),
        view.to_world[1].map(|v| (v / view.to_clip[1][1]) as f32),
        view.to_world[2].map(|v| v as f32),
    ];
    (readable && normals).then(|| {
        let views = [
            (Some(depth), plane),
            (Some(normal), DXGI_FORMAT_R8G8B8A8_UNORM),
            (Some(stencil), flags),
        ];
        let mut camera_words = [0; 14];
        camera_words[..2].copy_from_slice(&[bias.to_bits(), depth_scale.to_bits()]);
        for (words, ray) in camera_words[2..].chunks_exact_mut(4).zip(rays) {
            words.copy_from_slice(&ray.map(f32::to_bits));
        }
        (views, camera_words)
    })
}

pub(crate) const LIVE_SHADERS: [(&str, windows::core::PCSTR); 4] = [
    ("rr_resolve", s!("resolve")),
    ("rr_reset", s!("reset")),
    ("rr_pane_resolve", s!("resolve_pane")),
    ("rr_pane_reset", s!("reset_pane")),
];

pub(crate) fn compile_live_pass(device: &ID3D12Device, source: &str, entry: windows::core::PCSTR) -> Result<Pass, String> {
    crate::host::compile(source, entry, s!("cs_5_1"))
        .map_err(|error| error.to_string())
        .and_then(|code| build_compute(device, &code))
}

static PIPELINES: OnceLock<[Result<Pass, String>; 2]> = OnceLock::new();

/// Whether the installed opaque producer can take over from the title's denoiser.
pub fn opaque_cut_active() -> bool {
    GEOMETRY.get().is_some()
        && crate::dlss::rr_denoising()
        && crate::rrhit::reflection_cut_runs()
        && PIPELINES.get().is_some_and(|passes| passes.iter().all(Result::is_ok))
}


/// Called by the RR startup worker. Publish both pipelines together so a
/// frame cannot bypass stock before the history reset is available.
pub(crate) fn prewarm_pipelines(device: &ID3D12Device) {
    PIPELINES.get_or_init(|| {
        [(RESOLVE, s!("resolve")), (RESET, s!("reset"))].map(|(source, entry)| {
            compile_live_pass(device, source, entry)
                .inspect_err(
                    |error| tracing::warn!(%error, "RR reflection pipeline warm-up failed"),
                )
        })
    });
}

fn pipeline(reset: bool) -> ResultOf<&'static Pass> {
    let passes = PIPELINES
        .get()
        .ok_or(Retry("reflection pipelines still warming"))?;
    passes[usize::from(reset)]
        .as_ref()
        .map_err(|_| RecordError::Permanent("native reflection pipeline failed"))
}

fn selected_pipeline(reset: bool) -> ResultOf<Selected<'static, Pass>> {
    let name = LIVE_SHADERS[usize::from(reset)].0;
    if let Some(pass) = live_shaders::active().and_then(|live| live.rr(name)) {
        return Ok(pass);
    }
    pipeline(reset).map(Selected::Builtin)
}


// One persistent, DIRECT-ordered surface. Both recording directions obtain
// the same object. The extra row is private (never tagged to Streamline).
// Texel (0,height) starts at zero on committed heaps. Resolve sets it, then
// decode reads and clears it, so a skipped producer cannot replay old rays.
pub(super) struct Capture {
    size: [u32; 2],
    texture: ID3D12Resource,
    _cpu_heap: ID3D12DescriptorHeap,
    cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    exposure: ExposureRing,
    token: Mutex<PerRenderGuideToken>,
}

#[derive(Clone, Copy)]
enum HitOp {
    Produce,
    Decode,
    Pt,
}

impl PerRenderGuideToken {
    // Diagnostic mirror only. GPU validity is encoded in the capture, never
    // selected by when the CPU happens to run a signal callback.
    fn submitted_hit(&mut self, op: HitOp) -> Option<bool> {
        match op {
            HitOp::Produce => {
                self.hit_ready = true;
                None
            }
            HitOp::Decode => Some(std::mem::take(&mut self.hit_ready)),
            HitOp::Pt => {
                self.hit_ready = false;
                None
            }
        }
    }
}

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
static HITS: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static PT: AtomicU64 = AtomicU64::new(0);
static REASONS: [(OnceLock<&'static str>, AtomicU64); 64] =
    [const { (OnceLock::new(), AtomicU64::new(0)) }; 64];

fn fallback(reason: &'static str) {
    FALLBACKS.fetch_add(1, Relaxed);
    for (key, count) in &REASONS {
        if *key.get_or_init(|| reason) == reason {
            count.fetch_add(1, Relaxed);
            return;
        }
    }
    tracing::warn!(reason, "RR guide fallback");
}

fn failed_pass(error: RecordError) -> RecordError {
    let (RecordError::Transient(reason) | RecordError::Permanent(reason)) = error;
    fallback(reason);
    error
}

#[cfg(test)]
impl WetOrder {
    pub(crate) fn consumer_word0(&self) -> Option<u32> {
        self.consumer.as_ref().map(|c| c.counter.word0())
    }
    pub(crate) fn consumer_approved(&self) -> Option<bool> {
        self.consumer.as_ref().map(|c| c.approved.load(Ordering::Acquire))
    }
    pub(crate) fn consumer_pixels(&self) -> Option<u32> {
        self.consumer.as_ref().map(|c| c.counter.pixels())
    }
}

static OPAQUE_DIAGNOSTICS: AtomicBool = AtomicBool::new(false);
static OPAQUE_GPU_RESOLVES: AtomicU64 = AtomicU64::new(0);
static OPAQUE_SAMPLES: Mutex<Vec<(QueueFence, u64)>> = Mutex::new(Vec::new());

pub(crate) fn retire_counter_samples() {
    retire_pane_samples();
    let epoch = crate::diag_counters::epoch();
    OPAQUE_SAMPLES.lock().unwrap_or_else(|error| error.into_inner()).retain(|(fence, sample_epoch)| {
        if *sample_epoch != epoch {
            false
        } else if fence.is_complete() {
            OPAQUE_GPU_RESOLVES.fetch_add(1, Relaxed);
            false
        } else {
            true
        }
    });
}

pub(crate) fn counter_snapshot(reset: bool) -> serde_json::Value {
    use serde_json::json;
    OPAQUE_DIAGNOSTICS.store(true, Relaxed);
    retire_counter_samples();
    let count = |value| crate::diag_counters::count(value, reset);
    let hashed = crate::rrhit::hashed_fallback_window(reset);
    let resolves = [&OPAQUE_GPU_RESOLVES, &PANE_GPU_RESOLVES[0], &PANE_GPU_RESOLVES[1]].map(count);
    let pixels = [0, count(&GUARDED_PIXELS[0]), count(&GUARDED_PIXELS[1])];
    let layers = std::array::from_fn::<_, 3, _>(|layer| json!({
        "gpu_resolves": resolves[layer],
        "guarded_pixels": pixels[layer],
        "hashed_prepass_fallbacks": hashed[layer]
    }));
    let mut reasons = REASONS.iter().filter_map(|(key, value)| {
        let n = count(value);
        (n != 0).then(|| (*key.get().unwrap(), n))
    }).collect::<Vec<_>>();
    reasons.sort_by_key(|&(reason, n)| (std::cmp::Reverse(n), reason));
    reasons.truncate(8);
    json!({
        "layers": layers,
        "hits": count(&HITS),
        "fallbacks": count(&FALLBACKS),
        "pt": count(&PT),
        "top_refusals": reasons,
        "history_fallback_pixels": count(&HISTORY_FALLBACK_PIXELS),
        "guided_fills": count(&FILLS_GUIDED),
        "unguided_fills": count(&FILLS_UNGUIDED),
    })
}

pub fn report_exit() {
    retire_pane_samples();
    crate::poolheap::report_exempt();
    for (pane, total) in GUARDED_PIXELS.iter().enumerate() {
        tracing::info!(
            layer = pane + 1,
            guarded_pixels = total.load(Relaxed),
            gpu_resolves = PANE_GPU_RESOLVES[pane].load(Relaxed),
            hashed_prepass_fallbacks = crate::rrhit::pane_hashed_fallback_count(pane),
            "RR pane radiance guard"
        );
    }
    tracing::info!(
        "wet_captures={} wet_captures_pt_off={} wet_pixels={} wet_refused={} wet_refused_writeback={} wet_refused_decode={} wet_refused_submit={} wet_refused_coat_epoch={} wet_refused_flags_epoch={} wet_refused_unpaired={}",
        WET_CAPTURES.load(Relaxed),
        WET_CAPTURES_PT_OFF.load(Relaxed),
        WET_PIXELS.load(Relaxed),
        WET_REFUSED.load(Relaxed),
        WET_REFUSED_WRITEBACK.load(Relaxed),
        WET_REFUSED_DECODE.load(Relaxed),
        WET_REFUSED_SUBMIT.load(Relaxed),
        WET_REFUSED_COAT_EPOCH.load(Relaxed),
        WET_REFUSED_FLAGS_EPOCH.load(Relaxed),
        WET_REFUSED_UNPAIRED.load(Relaxed),
    );
    tracing::info!(
        "RR front door hits={} fallbacks={} pt={}",
        HITS.load(Relaxed),
        FALLBACKS.load(Relaxed),
        PT.load(Relaxed)
    );
    tracing::info!(
        "RR front door hole fills guided={} unguided={}",
        FILLS_GUIDED.load(Relaxed),
        FILLS_UNGUIDED.load(Relaxed)
    );
    tracing::info!(
        "RR front door null_stencil={}",
        NULL_STENCIL.load(Relaxed)
    );
    if let Some(capture) = CAPTURES.lock().unwrap_or_else(|e| e.into_inner()).active.as_ref() {
        capture.exposure.retire(QueueFence::is_complete);
    }
    tracing::info!(
        "RR front door history_fallback_pixels={}",
        HISTORY_FALLBACK_PIXELS.load(Relaxed)
    );
    tracing::info!("RR front door last sampled exposure={}", last_exposure());
    tracing::info!(
        "RR front door previous_history_not_made={}",
        UNMADE_PREVIOUS_HISTORIES.load(Relaxed)
    );
    tracing::info!(
        "RR front door hashed_prepass_fallbacks={}",
        crate::rrhit::RR_HASHED_FALLBACK.load(Relaxed)
    );
    for (key, count) in &REASONS {
        if let Some(reason) = key.get() {
            tracing::info!(
                "RR front door fallback={} count={}",
                reason,
                count.load(Relaxed)
            );
        }
    }
}

/// The scene exposure of the newest reflection resolve known to have finished on the GPU, NaN
/// before the first one.
pub fn last_exposure() -> f32 {
    f32::from_bits(LAST_RETIRED_EXPOSURE.load(Relaxed))
}

const EXPOSURE_SLOTS: usize = 8;
const EXPOSURE_SLOT_BYTES: usize = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as usize;

struct ExposureSlot {
    offset: usize,
    signal: OnceLock<QueueFence>,
    reads_fallback: std::sync::atomic::AtomicBool,
}

impl ExposureSlot {
    fn submitted(&self, signal: QueueFence) {
        if signal.value != 0 {
            let _ = self.signal.set(signal);
        }
    }
}

struct ExposureSlots {
    slots: [Arc<ExposureSlot>; EXPOSURE_SLOTS],
    newest: u64,
    fallbacks: u32,
}

struct ExposureRing {
    buffer: ID3D12Resource,
    mapped: usize,
    ring: Mutex<ExposureSlots>,
}

impl ExposureRing {
    fn new(device: &ID3D12Device) -> ResultOf<Self> {
        const REFUSED: RecordError = Retry("exposure readback unavailable");
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: (EXPOSURE_SLOTS * EXPOSURE_SLOT_BYTES) as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let written = D3D12_RESOURCE_STATE_COPY_DEST;
        let mut made: Option<ID3D12Resource> = None;
        let mut mapped = std::ptr::null_mut();
        let buffer = unsafe {
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, written, None, &mut made)
                .map_err(|_| REFUSED)?;
            let buffer = made.ok_or(REFUSED)?;
            buffer.Map(0, None, Some(&mut mapped)).map_err(|_| REFUSED)?;
            buffer
        };
        let slots = std::array::from_fn(|i| {
            Arc::new(ExposureSlot {
                offset: i * EXPOSURE_SLOT_BYTES,
                signal: OnceLock::new(),
                reads_fallback: Default::default(),
            })
        });
        let ring = Mutex::new(ExposureSlots { slots, newest: 0, fallbacks: 0 });
        Ok(Self { buffer, mapped: mapped as usize, ring })
    }

    fn retire(&self, finished: impl Fn(QueueFence) -> bool) -> Option<f32> {
        let mut ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        let ExposureSlots { slots, newest, fallbacks } = &mut *ring;
        let mut sample = None;
        let mut count = None;
        for slot in slots.iter_mut().filter_map(Arc::get_mut) {
            let Some(signal) = slot.signal.get().copied().filter(|&signal| finished(signal)) else {
                continue;
            };
            slot.signal.take();
            if signal.value > *newest {
                *newest = signal.value;
                let ptr = (self.mapped + slot.offset) as *const u32;
                sample = Some(f32::from_bits(unsafe { ptr.read_volatile() }));
                count = slot.reads_fallback.load(Relaxed)
                    .then(|| unsafe { ptr.add(1).read_volatile() });
            }
        }
        if let Some(count) = count {
            HISTORY_FALLBACK_PIXELS.fetch_add(u64::from(count.wrapping_sub(*fallbacks)), Relaxed);
            *fallbacks = count;
        }
        if let Some(sample) = sample {
            LAST_RETIRED_EXPOSURE.store(sample.to_bits(), Relaxed);
        }
        sample
    }

    fn claim(&self, finished: impl Fn(QueueFence) -> bool) -> Option<Arc<ExposureSlot>> {
        self.retire(finished);
        let mut ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        ring.slots
            .iter_mut()
            .find_map(|slot| Arc::get_mut(slot)?.signal.get().is_none().then(|| slot.clone()))
    }

    fn record(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        texture: &ID3D12Resource,
        size: [u32; 2],
        slot: &ExposureSlot,
    ) {
        let [width, row] = size;
        let count = if width > 2 { 2 } else { 1 };
        slot.reads_fallback.store(count == 2, Relaxed);
        let source = D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let target = D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(&self.buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: slot.offset as u64,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R32_UINT,
                        Width: count,
                        Height: 1,
                        Depth: 1,
                        RowPitch: D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
                    },
                },
            },
        };
        let texel = D3D12_BOX { left: 1, top: row, front: 0, right: 1 + count, bottom: row + 1, back: 1 };
        unsafe { cmd.CopyTextureRegion(&target, 0, 0, 0, &source, Some(&texel)) };
    }
}

impl Capture {
    fn new(device: &ID3D12Device, size: [u32; 2]) -> ResultOf<Self> {
        if size.contains(&0) || size[0] > 16384 || size[1] >= 16384 {
            return Err(Retry("invalid capture extent"));
        }
        let texture =
            output_as(device, [size[0], size[1] + 1], DXGI_FORMAT_R32_TYPELESS).map_err(Retry)?;
        let cpu_heap: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                ..Default::default()
            })
        }
        .map_err(|_| Retry("capture marker descriptor unavailable"))?;
        let cpu = unsafe { cpu_heap.GetCPUDescriptorHandleForHeapStart() };
        let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_FLOAT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        unsafe { device.CreateUnorderedAccessView(&texture, None::<&ID3D12Resource>, Some(&view), cpu) };
        Ok(Self {
            size,
            texture,
            _cpu_heap: cpu_heap,
            cpu,
            exposure: ExposureRing::new(device)?,
            token: Mutex::default(),
        })
    }

    pub(super) fn bind_marker(self: &Arc<Self>, device: &ID3D12Device, slot: &mut PrivateHeap) {
        slot.bind(
            device,
            MARKER,
            Some(&self.texture),
            DXGI_FORMAT_R32_FLOAT,
            [self.size[0] as u64, self.size[1] as u64 + 1],
            0,
            true,
            Some(identity(self)),
        );
    }

    fn claim_exposure(&self) -> Option<Arc<ExposureSlot>> {
        if self.size[0] < 2 {
            return None;
        }
        self.exposure.claim(QueueFence::is_complete)
    }

    fn observe(self: &Arc<Self>, list: &HostList, op: HitOp) {
        let capture = self.clone();
        let sample = (matches!(op, HitOp::Produce) && OPAQUE_DIAGNOSTICS.load(Relaxed))
            .then(crate::diag_counters::epoch);
        list.after_signal(move |fence| {
            if fence.queue != crate::queues::GRAPHICS || fence.value == 0 {
                fallback("non-DIRECT or unsignalled capture");
                return;
            }
            if let Some(epoch) = sample.filter(|_| fence.value != u64::MAX) {
                let mut samples = OPAQUE_SAMPLES.lock().unwrap_or_else(|error| error.into_inner());
                let current = crate::diag_counters::epoch();
                samples.retain(|(previous, sample_epoch)| {
                    if *sample_epoch != current {
                        false
                    } else if previous.is_complete() {
                        OPAQUE_GPU_RESOLVES.fetch_add(1, Relaxed);
                        false
                    } else {
                        true
                    }
                });
                if epoch == current {
                    samples.push((fence, epoch));
                }
            }
            let mut order = capture.token.lock().unwrap_or_else(|e| e.into_inner());
            match order.submitted_hit(op) {
                Some(true) => {
                    HITS.fetch_add(1, Relaxed);
                }
                Some(false) => fallback("no matching DIRECT producer"),
                None if matches!(op, HitOp::Pt) => {
                    PT.fetch_add(1, Relaxed);
                }
                None => {}
            }
        });
    }

    fn clear_marker(&self, cmd: &ID3D12GraphicsCommandList, slot: &PrivateHeap) {
        let y = self.size[1] as i32;
        let rect = windows::Win32::Foundation::RECT {
            left: 0,
            top: y,
            right: 1,
            bottom: y + 1,
        };
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: slot.gpu.ptr + (MARKER * slot.step) as u64,
        };
        // SAFETY: both matching UAVs outlive the clear. Only the marker
        // texel is cleared, never the render rectangle.
        unsafe {
            cmd.ResourceBarrier(&[crate::host::transition(&self.texture, READ, uav)]);
            cmd.ClearUnorderedAccessViewFloat(gpu, self.cpu, &self.texture, &[0.0; 4], &[rect]);
            cmd.ResourceBarrier(&[crate::host::transition(&self.texture, uav, READ)]);
        }
    }

    pub(super) fn consume(self: &Arc<Self>, list: &HostList, slot: &PrivateHeap, pt: bool) {
        self.clear_marker(list.list(), slot);
        self.observe(list, if pt { HitOp::Pt } else { HitOp::Decode });
    }
}

// Retain the active size. During resize a queued list may be the only
// strong holder of an old extent. A weak entry lets its peer find it.
#[derive(Default)]
struct Captures {
    active: Option<Arc<Capture>>,
    previous: Vec<std::sync::Weak<Capture>>,
}
static CAPTURES: Mutex<Captures> = Mutex::new(Captures {
    active: None,
    previous: Vec::new(),
});

fn capture_target(device: &ID3D12Device, size: [u32; 2]) -> ResultOf<Arc<Capture>> {
    let mut cache = CAPTURES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = &cache.active
        && s.size == size
    {
        return Ok(s.clone());
    }
    cache.previous.retain(|p| p.strong_count() != 0);
    let found = cache
        .previous
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .find(|s| s.size == size);
    let slot = match found {
        Some(old) => old,
        None => {
            let slot = Arc::new(Capture::new(device, size)?);
            cache.previous.push(Arc::downgrade(&slot));
            slot
        }
    };
    cache.active = Some(slot.clone());
    Ok(slot)
}

pub fn clear_captures() {
    crate::pt::clear_work();
    let mut captures = CAPTURES.lock().unwrap_or_else(|e| e.into_inner());
    for capture in captures.previous.iter().filter_map(std::sync::Weak::upgrade) {
        capture.exposure.retire(QueueFence::is_complete);
    }
    *captures = Captures::default();
}

pub struct OpaqueResolve {
    pub size: [u32; 2],
    pub grid: [u32; 2],
    /// Raw radiance, distance, owner, signed vector, exposure, history 1-j.
    pub reads: [usize; 6],
    /// Spatial hit/vector and history j.
    pub writes: [usize; 2],
}

fn stride(size: [u32; 2], grid: [u32; 2]) -> Option<u32> {
    if size.contains(&0) || size.iter().any(|&n| n > 16384) {
        return None;
    }
    if grid == size {
        Some(1)
    } else if grid == size.map(|n| n.div_ceil(2)) {
        Some(2)
    } else {
        None
    }
}

fn grid_changed(size: [u32; 2], rate: u32) -> bool {
    static GRID: AtomicU64 = AtomicU64::new(0);
    let seen = u64::from(size[0]) << 32 | u64::from(size[1]) << 8 | u64::from(rate);
    GRID.load(Relaxed) != seen && GRID.swap(seen, Relaxed) != seen
}

/// Why a history reset was not recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetRefusal {
    Extent,
    Stencil,
    Surface,
    Alias,
    Heap,
    Pipeline,
    List,
}

#[derive(Debug)]
struct Refused {
    kind: ResetRefusal,
    error: RecordError,
}

impl Refused {
    fn retry(kind: ResetRefusal, reason: &'static str) -> Self {
        Self { kind, error: Retry(reason) }
    }

    fn of(kind: ResetRefusal) -> impl Fn(RecordError) -> Self {
        move |error| Self { kind, error }
    }
}

impl From<Refused> for RecordError {
    fn from(refused: Refused) -> Self {
        refused.error
    }
}

fn surface(
    s: Option<Surface>,
    extent: [u32; 2],
    format: DXGI_FORMAT,
    write: bool,
) -> Result<Surface, Refused> {
    let refuse = |reason| Refused::retry(ResetRefusal::Surface, reason);
    let s = s.ok_or_else(|| refuse(if write {
        "unavailable phase UAV"
    } else {
        "unavailable phase SRV"
    }))?;
    let actual = s.desc().Format;
    let cast = actual == DXGI_FORMAT_R32_TYPELESS
        && matches!(format, DXGI_FORMAT_R32_FLOAT | DXGI_FORMAT_R32_UINT)
        || actual == DXGI_FORMAT_R16_TYPELESS && format == DXGI_FORMAT_R16_UINT;
    if actual != format && !cast {
        return Err(refuse("unexpected phase format"));
    }
    if write && s.alias.is_some() {
        return Err(Refused::retry(ResetRefusal::Alias, "aliased phase UAV"));
    }
    if !s.usable(extent, write) {
        return Err(refuse("incompatible phase shape or access"));
    }
    Ok(s)
}

pub(crate) fn exposure_format(format: DXGI_FORMAT) -> bool {
    matches!(
        format,
        DXGI_FORMAT_R32_FLOAT
            | DXGI_FORMAT_R16_FLOAT
            | DXGI_FORMAT_R16G16_FLOAT
            | DXGI_FORMAT_R32G32_FLOAT
            | DXGI_FORMAT_R16G16B16A16_FLOAT
            | DXGI_FORMAT_R32G32B32A32_FLOAT
    )
}

fn exposure(s: Surface) -> Option<Surface> {
    (s.usable([1, 1], false) && exposure_format(s.desc().Format)).then_some(s)
}

fn encode(
    cmd: &ID3D12GraphicsCommandList,
    pass: &Pass,
    slot: &PrivateHeap,
    words: &[u32],
    capture: Option<&Capture>,
    exposure: Option<&ExposureSlot>,
) {
    // SAFETY: all descriptor storage and resources are leased through retirement.
    unsafe {
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        if let Some(hit) = capture {
            cmd.ResourceBarrier(&[crate::host::transition(&hit.texture, READ, uav)]);
        }
        cmd.SetDescriptorHeaps(&[Some(slot.heap.clone())]);
        cmd.SetComputeRootSignature(&pass.root);
        cmd.SetPipelineState(&pass.pso);
        if let Some(upload) = &slot.resolve_constants {
            cmd.SetComputeRootConstantBufferView(0, upload.write(words));
        } else {
            cmd.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        }
        cmd.SetComputeRootDescriptorTable(1, slot.gpu);
        cmd.Dispatch(words[0].div_ceil(GROUP), words[1].div_ceil(GROUP), 1);
        if let Some(hit) = capture {
            let mut written = uav;
            if let Some(slot) = exposure {
                written = D3D12_RESOURCE_STATE_COPY_SOURCE;
                cmd.ResourceBarrier(&[crate::host::transition(&hit.texture, uav, written)]);
                hit.exposure.record(cmd, &hit.texture, hit.size, slot);
            }
            cmd.ResourceBarrier(&[crate::host::transition(&hit.texture, written, READ)]);
        }
    }
}

// Preflight everything that can fail before allowing the title to skip
// stock work. Only recording is deferred. Front::retain protects each
// title identity until the inline command has run on the translator.
fn enqueue<const N: usize, const R: usize, const W: usize>(
    command: usize,
    mut words: [u32; N],
    mut reads: [(Option<Surface>, DXGI_FORMAT); R],
    mut writes: [(Option<Surface>, DXGI_FORMAT); W],
    capture: Option<Arc<Capture>>,
) -> Result<(), Refused> {
    let no_device = || Refused::retry(ResetRefusal::Pipeline, "no host device");
    let device = &crate::host::host().ok_or_else(no_device)?.device;
    let pass = selected_pipeline(capture.is_none()).map_err(Refused::of(ResetRefusal::Pipeline))?;
    // Only reset writes both histories. Their order does not matter there.
    if capture.is_none() && writes[0].0.as_ref().map(|s| s.id) > writes[1].0.as_ref().map(|s| s.id) {
        writes.swap(0, 1);
    }
    for (i, (o, _)) in writes.iter().enumerate() {
        let Some(output) = o else { continue };
        if writes[..i]
            .iter()
            .chain(&reads)
            .any(|(s, _)| s.as_ref().is_some_and(|r| r.texture() == output.texture()))
        {
            return Err(Refused::retry(ResetRefusal::Alias, "aliased reflection outputs"));
        }
    }
    let table = if capture.is_some() {
        Table::Resolve(reads[4].0.as_ref().map_or(0, |s| s.id))
    } else {
        Table::Reset
    };
    let mut lease = private_heap(device, table).map_err(Refused::of(ResetRefusal::Heap))?;
    lease.capture = capture;
    let mut ids = [std::ptr::null(); VIEWS as usize];
    let mut count = 0;
    for (entry, _) in reads.iter().chain(&writes) {
        if let Some(s) = entry {
            ids[count] = s.alias.unwrap_or(s.id) as This;
            count += 1;
        }
    }
    let run = move |back| {
        crate::list::with_state(back, |list, state| {
            let resolving = lease.capture.is_some();
            let stencil_index = if resolving { STENCIL_READ } else { 0 };
            let mut pairs = Brackets::default();
            if resolving {
                let layouts = [DEPTH_READ, NORMAL_READ].map(|i| {
                    let surface = reads[i].0.as_ref()?;
                    Some((i, plane_layout(list, surface, 0, Some(barriers::LAYOUT_SHADER_RESOURCE))?))
                });
                if let [Some(depth), Some(normal)] = layouts {
                    for (i, layout) in [depth, normal] {
                        pairs.add(reads[i].0.as_ref().unwrap(), 0, layout);
                    }
                    words[OPTIONS_WORD] |= GUIDED;
                    FILLS_GUIDED.fetch_add(1, Relaxed);
                } else {
                    reads[DEPTH_READ].0 = None;
                    reads[NORMAL_READ].0 = None;
                    FILLS_UNGUIDED.fetch_add(1, Relaxed);
                }
            }
            // An unreadable stencil plane leaves history intact.
            let stencil = &mut reads[stencil_index].0;
            if let Some(s) = stencil.as_ref()
                && let Some(layout) = plane_layout(list, s, 1, Some(barriers::LAYOUT_SHADER_RESOURCE))
            {
                pairs.add(s, 1, layout);
            } else {
                *stencil = None;
                NULL_STENCIL.fetch_add(1, Relaxed);
                if !resolving {
                    RESETS_WITHOUT_LAYOUT.fetch_add(1, Relaxed);
                }
            }
            for (i, (surface, fmt)) in reads.iter().chain(&writes).enumerate() {
                let uav = i >= R;
                if let Some(s) = surface {
                    s.use_on(list, uav);
                }
                let dims = surface
                    .as_ref()
                    .map_or([0; 2], |s| [s.desc().Width, s.desc().Height as u64]);
                lease.get().bind(
                    device,
                    i,
                    surface.as_ref().map(Surface::texture),
                    *fmt,
                    dims,
                    u32::from(i == stencil_index),
                    uav,
                    surface.as_ref().map(|s| identity(&s.host)),
                );
            }
            if let Some(c) = lease.capture.as_ref() {
                lease.slot.as_mut().unwrap().bind(
                    device,
                    CAPTURE_VIEW,
                    Some(&c.texture),
                    DXGI_FORMAT_R32_UINT,
                    [c.size[0] as u64, c.size[1] as u64 + 1],
                    0,
                    true,
                    Some(identity(c)),
                );
            }
            barriers::flush(list);
            list.mark_work();
            list.keep(&pass.root);
            list.keep(&pass.pso);
            let exposure = lease.capture.as_ref().and_then(|c| c.claim_exposure());
            list.foreign(|| {
                pairs.emit(list, 0);
                encode(
                    list.list(),
                    &pass,
                    lease.slot.as_ref().unwrap(),
                    &words,
                    lease.capture.as_deref(),
                    exposure.as_deref(),
                );
                pairs.emit(list, 1);
            });
            state.after_foreign(list);
            if let Some(c) = &lease.capture {
                c.observe(list, HitOp::Produce);
            }
            if let Some(slot) = exposure.clone() {
                list.after_signal(move |signal| slot.submitted(signal));
            }
            list.hold(Box::new((lease, exposure)));
        });
    };
    if !unsafe { HostList::defer_foreign_pass(command as This, &ids[..count], run) } {
        return Err(Refused::retry(ResetRefusal::List, "missing or closed DIRECT list"));
    }
    Ok(())
}

/// # Safety
/// The caller owns the title DIRECT list and the live inputs and outputs,
/// and has flushed their SGA transitions before enqueuing this operation.
pub unsafe fn resolve_opaque(command: usize, r: OpaqueResolve) -> ResultOf<()> {
    resolve(command, r).map_err(failed_pass)
}

const PREVIOUS_HISTORY_NOT_MADE: RecordError = Retry("previous reflection history has no host copy yet");
static UNMADE_PREVIOUS_HISTORIES: AtomicU64 = AtomicU64::new(0);

fn resolve(command: usize, r: OpaqueResolve) -> ResultOf<()> {
    let device = &crate::host::host().ok_or(Retry("no device"))?.device;
    pipeline(true)?;
    let rate = stride(r.size, r.grid).ok_or(Retry("unknown reflection rectangle"))?;
    if grid_changed(r.size, rate) {
        tracing::info!(size = ?r.size, grid = ?r.grid, rate, "RR front door: opaque reflection grid");
    }
    let [rgb, distance, owner, vector, exp, previous] = Surface::get_many(r.reads);
    if previous.is_none() {
        UNMADE_PREVIOUS_HISTORIES.fetch_add(1, Relaxed);
        return Err(PREVIOUS_HISTORY_NOT_MADE);
    }
    let [mirror, current] = Surface::make_many(r.writes);
    let uint = DXGI_FORMAT_R32_UINT;
    let half4 = DXGI_FORMAT_R16G16B16A16_FLOAT;
    let read = |s, fmt| surface(s, r.grid, fmt, false).map(|s| (Some(s), fmt));
    let write = |s, extent, fmt| surface(s, extent, fmt, true).map(|s| (Some(s), fmt));
    let exp = exp.and_then(exposure).ok_or(Retry("missing reflection exposure texture"))?;
    let exp_format = exp.desc().Format;
    let ([depth, normal, stencil], camera_words) =
        geometry_reads(command, r.size).ok_or(Retry("no scene surfaces for the reflections"))?;
    let reads = [
        read(rgb, DXGI_FORMAT_R11G11B10_FLOAT)?,
        read(distance, DXGI_FORMAT_R32_FLOAT)?,
        read(owner, uint)?,
        read(vector, uint)?,
        (Some(exp), exp_format),
        depth,
        normal,
        stencil,
        (Some(surface(previous, r.size, uint, false)?), uint),
    ];
    let writes = [
        write(mirror, r.grid, half4)?,
        write(current, r.size, uint)?,
    ];
    let mut words = [0; 20];
    let options = resolve_options(false, exposure_knee_enabled());
    words[..6].copy_from_slice(&[r.size[0], r.size[1], r.grid[0], r.grid[1], rate, options]);
    words[6..].copy_from_slice(&camera_words);
    enqueue(
        command,
        words,
        reads,
        writes,
        Some(capture_target(device, r.size)?),
    )?;
    Ok(())
}

/// # Safety
/// Histories and optional stats are live UAVs and stencil is shader-readable.
pub unsafe fn reset_history(
    command: usize, size: [u32; 2], stencil: usize, resources: [usize; 4],
) -> Result<(), ResetRefusal> {
    reset(command, size, stencil, resources).map_err(|Refused { kind, error }| {
        failed_pass(error);
        kind
    })
}

/// Resets recorded without a readable stencil layout, which leave the history as it was.
pub fn resets_without_layout() -> u64 {
    RESETS_WITHOUT_LAYOUT.load(Relaxed)
}

fn reset(command: usize, size: [u32; 2], stencil: usize, resources: [usize; 4]) -> Result<(), Refused> {
    use ResetRefusal::{Extent, Pipeline, Stencil};
    stride(size, size).ok_or_else(|| Refused::retry(Extent, "invalid history extent"))?;
    let [a, b, c, d] = resources;
    let [stencil] = Surface::get_many([stencil]);
    let [a, b, c, d] = Surface::make_many([a, b, c, d]);
    let device = &crate::host::host().ok_or_else(|| Refused::retry(Pipeline, "no device"))?.device;
    let stencil = stencil
        .filter(|s| s.alias.is_none() && s.usable(size, false) && s.host.shape()[2] == 2)
        .ok_or_else(|| Refused::retry(Stencil, "unavailable reset stencil"))?;
    let flags = stencil_format(stencil.desc().Format)
        .filter(|&fmt| shader_load(device, fmt))
        .ok_or_else(|| Refused::retry(Stencil, "unexpected reset stencil format"))?;
    let stats = resources[2..] != [0, 0];
    let rgb = DXGI_FORMAT_R32_UINT;
    let stat = DXGI_FORMAT_R16_UINT;
    let write = |s, fmt| surface(s, size, fmt, true).map(|s| (Some(s), fmt));
    let writes = [
        write(a, rgb)?,
        write(b, rgb)?,
        if stats { write(c, stat)? } else { (None, stat) },
        if stats { write(d, stat)? } else { (None, stat) },
    ];
    enqueue(
        command,
        [size[0], size[1], stats as u32],
        [(Some(stencil), flags)],
        writes,
        None,
    )?;
    clear_captures();
    Ok(())
}

#[derive(Clone, Copy)]
pub struct PaneResolve {
    pub layer: usize,
    pub size: [u32; 2],
    pub grid: [u32; 2],
    pub reads: [usize; 4],
    pub writes: [usize; 3],
}

static PANE_PIPELINES: OnceLock<[Result<Pass, String>; 2]> = OnceLock::new();
static PANE_GPU_RESOLVES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static GUARDED_PIXELS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

type PaneSample = (QueueFence, usize, Arc<crate::pt::WetCounter>, u64);
static PANE_SAMPLES: Mutex<Vec<PaneSample>> = Mutex::new(Vec::new());

fn retire_pane_samples() {
    PANE_SAMPLES.lock().unwrap_or_else(|e| e.into_inner()).retain(|(fence, pane, counter, epoch)| {
        if *epoch != crate::diag_counters::epoch() {
            false
        } else if fence.is_complete() {
            PANE_GPU_RESOLVES[*pane].fetch_add(1, Relaxed);
            GUARDED_PIXELS[*pane].fetch_add(u64::from(counter.pixels()), Relaxed);
            false
        } else {
            true
        }
    });
}

fn pane_pipeline(device: &ID3D12Device, reset: bool) -> ResultOf<Selected<'static, Pass>> {
    let name = LIVE_SHADERS[2 + usize::from(reset)].0;
    if let Some(pass) = live_shaders::active().and_then(|live| live.rr(name)) {
        return Ok(pass);
    }
    let passes = PANE_PIPELINES.get_or_init(|| {
        [(PANE_RESOLVE, s!("resolve_pane")), (PANE_RESET, s!("reset_pane"))].map(|(source, entry)| {
            compile_live_pass(device, source, entry)
                .inspect_err(|error| tracing::warn!(%error, "RR pane pipeline warm-up failed"))
        })
    });
    passes[usize::from(reset)]
        .as_ref()
        .map(Selected::Builtin)
        .map_err(|_| RecordError::Permanent("native pane pipeline failed"))
}

fn pane_dispatch(
    list: &HostList,
    pass: &Pass,
    slot: &PrivateHeap,
    words: &[u32],
    counter: Option<&crate::pt::WetCounter>,
) {
    list.keep(&pass.root);
    list.keep(&pass.pso);
    let cmd = list.list();
    unsafe {
        cmd.SetDescriptorHeaps(&[Some(slot.heap.clone())]);
        cmd.SetComputeRootSignature(&pass.root);
        cmd.SetPipelineState(&pass.pso);
        cmd.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        cmd.SetComputeRootDescriptorTable(1, slot.gpu);
        if let Some(counter) = counter {
            counter.begin(cmd);
        }
        cmd.Dispatch(words[0].div_ceil(GROUP), words[1].div_ceil(GROUP), 1);
        if let Some(counter) = counter {
            counter.end(cmd);
        }
    }
}

type PaneOutput = (Option<Surface>, DXGI_FORMAT);

fn private_outputs(writes: &[PaneOutput]) -> Result<(), Refused> {
    if writes.iter().any(|(s, _)| s.as_ref().is_some_and(|s| s.host.pooled())) {
        return Err(Refused::retry(ResetRefusal::Alias, "pane output is in the shared alias pool"));
    }
    Ok(())
}

fn distinct_outputs(reads: &[(Surface, DXGI_FORMAT)], writes: &[PaneOutput]) -> Result<(), Refused> {
    if writes.iter().enumerate().any(|(i, (output, _))| {
        output.as_ref().is_some_and(|out| {
            reads.iter().any(|(s, _)| s.texture() == out.texture())
                || writes[..i].iter().any(|(s, _)| s.as_ref().is_some_and(|s| s.texture() == out.texture()))
        })
    }) {
        return Err(Refused::retry(ResetRefusal::Alias, "aliased pane outputs"));
    }
    Ok(())
}

fn enqueue_pane<const N: usize, const R: usize, const W: usize>(
    command: usize,
    words: [u32; N],
    reads: [(Surface, DXGI_FORMAT); R],
    writes: [(Option<Surface>, DXGI_FORMAT); W],
    pane: Option<usize>,
    prepass: Option<Arc<crate::rrhit::PaneNoise>>,
) -> Result<(), Refused> {
    let device = &crate::host::host().ok_or_else(|| Refused::retry(ResetRefusal::Pipeline, "no host device"))?.device;
    let pass = pane_pipeline(device, pane.is_none()).map_err(Refused::of(ResetRefusal::Pipeline))?;
    private_outputs(&writes)?;
    distinct_outputs(&reads, &writes)?;
    let counter = match pane {
        None => None,
        Some(_) => {
            retire_pane_samples();
            Some(Arc::new(crate::pt::WetCounter::take().ok_or_else(|| {
                Refused::retry(ResetRefusal::Heap, "no pane guard counter")
            })?))
        }
    };
    let epoch = pane.map(|_| crate::diag_counters::epoch());
    let mut lease = private_heap(device, Table::Reset).map_err(Refused::of(ResetRefusal::Heap))?;
    let mut ids = [std::ptr::null(); 7];
    let surfaces = || reads.iter().map(|(s, fmt)| (Some(s), *fmt))
        .chain(writes.iter().map(|(s, fmt)| (s.as_ref(), *fmt)));
    let mut count = 0;
    for (s, _) in surfaces() {
        if let Some(s) = s {
            ids[count] = s.alias.unwrap_or(s.id) as This;
            count += 1;
        }
    }
    let added = unsafe {
        HostList::defer_foreign_pass(command as This, &ids[..count], move |back| {
            crate::list::with_state(back, |list, state| {
                if prepass.as_ref().is_some_and(|noise| noise.ended_without_hashed_rays()) {
                    return;
                }
                let surfaces = reads.iter().map(|(s, fmt)| (Some(s), *fmt))
                    .chain(writes.iter().map(|(s, fmt)| (s.as_ref(), *fmt)));
                for (i, (s, fmt)) in surfaces.enumerate() {
                    let write = i >= R;
                    if let Some(s) = s {
                        s.use_on(list, write);
                    }
                    lease.get().bind(
                        device,
                        i,
                        s.map(Surface::texture),
                        fmt,
                        s.map_or([0; 2], |s| [s.desc().Width, u64::from(s.desc().Height)]),
                        0,
                        write,
                        s.map(|s| identity(&s.host)),
                    );
                }
                barriers::flush(list);
                list.mark_work();
                list.foreign(|| pane_dispatch(list, &pass, lease.slot.as_ref().unwrap(), &words, counter.as_deref()));
                state.after_foreign(list);
                if let (Some(layer), Some(counter), Some(epoch)) = (pane, counter, epoch) {
                    counter.lend(list);
                    list.after_signal(move |fence| {
                        if fence.value != 0 {
                            PANE_SAMPLES.lock().unwrap_or_else(|e| e.into_inner()).push((fence, layer, counter, epoch));
                        }
                    });
                }
                list.hold(Box::new(lease));
            });
        })
    };
    if !added {
        return Err(Refused::retry(ResetRefusal::List, "missing or closed DIRECT list"));
    }
    Ok(())
}

struct PaneSurfaces {
    reads: [Result<(Surface, DXGI_FORMAT), Refused>; 4],
    writes: [Result<PaneOutput, Refused>; 3],
}

impl PaneSurfaces {
    fn of(r: &PaneResolve) -> Self {
        let [rgb, distance, owner, exp] = Surface::get_many(r.reads);
        let [spatial, mirror, history] = Surface::make_many(r.writes);
        let rgb_format = DXGI_FORMAT_R11G11B10_FLOAT;
        let uint = DXGI_FORMAT_R32_UINT;
        let read = |s, format| surface(s, r.size, format, false).map(|s| (s, format));
        let write = |s, format| surface(s, r.size, format, true).map(|s| (Some(s), format));
        Self {
            reads: [
                read(rgb, rgb_format),
                read(distance, DXGI_FORMAT_R32_FLOAT),
                read(owner, uint),
                exp.and_then(exposure)
                    .ok_or_else(|| Refused::retry(ResetRefusal::Surface, "no pane exposure"))
                    .map(|exp| {
                        let format = exp.desc().Format;
                        (exp, format)
                    }),
            ],
            writes: [
                write(spatial, rgb_format),
                write(mirror, DXGI_FORMAT_R16G16B16A16_FLOAT),
                if r.writes[2] == 0 { Ok((None, uint)) } else { write(history, uint) },
            ],
        }
    }

    fn all(self) -> Result<([(Surface, DXGI_FORMAT); 4], [PaneOutput; 3]), Refused> {
        let ([a, b, c, d], [e, f, g]) = (self.reads, self.writes);
        Ok(([a?, b?, c?, d?], [e?, f?, g?]))
    }
}

fn pane_shape(r: &PaneResolve) -> Result<(), Refused> {
    if stride(r.size, r.grid) != Some(1) || !matches!(r.layer, 1 | 2) {
        return Err(Refused::retry(ResetRefusal::Extent, "pane is not at full ray rate"));
    }
    Ok(())
}

pub fn pane_passes_ready() -> bool {
    crate::host::host().is_some_and(|host| [false, true].into_iter().all(|reset| pane_pipeline(&host.device, reset).is_ok()))
}

pub type PaneCheck = (&'static str, Result<(), &'static str>);

pub fn inspect_pane(r: &PaneResolve) -> Vec<PaneCheck> {
    fn why<T>(checked: &Result<T, Refused>) -> Result<(), &'static str> {
        checked.as_ref().map(|_| ()).map_err(|refused| {
            let (RecordError::Transient(reason) | RecordError::Permanent(reason)) = &refused.error;
            *reason
        })
    }
    let surfaces = PaneSurfaces::of(r);
    let mut checks = vec![
        ("pass shape", why(&pane_shape(r))),
        ("pass pipelines", pane_passes_ready().then_some(()).ok_or("native pane pipeline failed")),
    ];
    checks.extend(["raw surface", "distance surface", "owner surface", "exposure surface"].into_iter()
        .zip(surfaces.reads.iter().map(why)));
    checks.extend(["spatial surface", "consumer surface", "history surface"].into_iter()
        .zip(surfaces.writes.iter().map(why)));
    let all = surfaces.all();
    let outputs = |check: fn(&[(Surface, DXGI_FORMAT)], &[PaneOutput]) -> Result<(), Refused>| {
        all.as_ref().map_err(|_| "a surface is missing").and_then(|(reads, writes)| why(&check(reads, writes)))
    };
    checks.push(("private outputs", outputs(|_, writes| private_outputs(writes))));
    checks.push(("distinct outputs", outputs(distinct_outputs)));
    checks
}

pub unsafe fn resolve_pane(command: usize, r: PaneResolve, prepass: Arc<crate::rrhit::PaneNoise>) -> ResultOf<()> {
    let queue_resolve = || -> Result<(), Refused> {
        pane_shape(&r)?;
        let (reads, writes) = PaneSurfaces::of(&r).all()?;
        let words = [r.size[0], r.size[1], u32::from(writes[2].0.is_some())];
        enqueue_pane(command, words, reads, writes, Some(r.layer - 1), Some(prepass))
    };
    queue_resolve().map_err(|why| failed_pass(why.error))
}

pub unsafe fn reset_pane_history(command: usize, size: [u32; 2], resources: [usize; 2]) -> Result<(), ResetRefusal> {
    let reset = || -> Result<(), Refused> {
        stride(size, size).ok_or_else(|| Refused::retry(ResetRefusal::Extent, "invalid pane history extent"))?;
        let [a, b] = Surface::make_many(resources);
        let format = DXGI_FORMAT_R32_UINT;
        let writes = [(Some(surface(a, size, format, true)?), format), (Some(surface(b, size, format, true)?), format)];
        enqueue_pane(command, size, [], writes, None, None)
    };
    reset().map_err(|why| {
        failed_pass(why.error);
        why.kind
    })
}

fn validate_light_surfaces(
    command: This,
    ids: [usize; 4],
    size: [u32; 2],
    stock_format: DXGI_FORMAT,
    output_format: DXGI_FORMAT,
) -> Result<[Surface; 4], crate::pt::Refusal> {
    use crate::pt::Refusal;
    if command.is_null()
        || crate::list::is_deferred_front(command)
        || unsafe { HostList::title_pass_refused(command, crate::queues::FALLBACK_PT_PASS) }
    {
        return Err(Refusal::NoContext);
    }
    let [Some(d), Some(n), Some(stock), Some(output)] = Surface::get_many(ids) else {
        return Err(Refusal::Surface);
    };
    let surfaces = [&d, &n, &stock, &output];
    for (i, s) in surfaces.iter().enumerate() {
        if s.alias.is_some()
            || s.host.pooled()
            || !s.usable(size, false)
            || s.desc().Width != size[0] as u64
            || s.desc().Height != size[1]
            || s.desc().MipLevels != 1
            || surfaces[..i]
                .iter()
                .any(|other| other.texture() == s.texture())
        {
            return Err(Refusal::Surface);
        }
    }
    if d.desc().Format != DXGI_FORMAT_R32G8X24_TYPELESS
        || !matches!(
            n.desc().Format,
            DXGI_FORMAT_R8G8B8A8_TYPELESS | DXGI_FORMAT_R8G8B8A8_UNORM
        )
        || !(stock.desc().Format == stock_format
            || stock.host.casts().contains(&(stock_format.0 as u32))
            || matches!(
                (stock.desc().Format, stock_format),
                (DXGI_FORMAT_R8_TYPELESS, DXGI_FORMAT_R8_UNORM)
                    | (
                        DXGI_FORMAT_R16G16B16A16_TYPELESS,
                        DXGI_FORMAT_R16G16B16A16_FLOAT
                    )
            ))
        || !(output.desc().Format == output_format
            || matches!(
                (output.desc().Format, output_format),
                (DXGI_FORMAT_R8_TYPELESS, DXGI_FORMAT_R8_UNORM)
                    | (
                        DXGI_FORMAT_R16G16B16A16_TYPELESS,
                        DXGI_FORMAT_R16G16B16A16_FLOAT
                    )
            ))
    {
        return Err(Refusal::Format);
    }
    Ok([d, n, stock, output])
}

struct DirectOutputSlot {
    resource: *const ID3D12Resource,
    format: DXGI_FORMAT,
    to_uav: barriers::Texture,
    back: barriers::Texture,
    used: bool,
}

thread_local! {
    static DIRECT_LIGHT_OUTPUT: std::cell::Cell<Option<*mut DirectOutputSlot>> =
        const { std::cell::Cell::new(None) };
}

struct DirectOutputScope {
    prev: Option<*mut DirectOutputSlot>,
}

impl DirectOutputScope {
    fn push(slot: Option<*mut DirectOutputSlot>) -> Self {
        let prev = DIRECT_LIGHT_OUTPUT.replace(slot);
        Self { prev }
    }
}

impl Drop for DirectOutputScope {
    fn drop(&mut self) {
        DIRECT_LIGHT_OUTPUT.set(self.prev);
    }
}

struct DirectUavRestore<'a> {
    list: &'a HostList,
    back: barriers::Texture,
}

impl Drop for DirectUavRestore<'_> {
    fn drop(&mut self) {
        barriers::record_textures7_q(self.list.list7(), &[self.back], self.list.is_compute());
    }
}

pub(crate) fn direct_light_output<R>(
    list: &HostList,
    run: impl FnOnce(&ID3D12Resource, DXGI_FORMAT) -> R,
) -> Option<R> {
    let slot_ptr = DIRECT_LIGHT_OUTPUT.get()?;
    let (resource, format, to_uav, back) = unsafe {
        let slot = &mut *slot_ptr;
        if slot.used {
            return None;
        }
        slot.used = true;
        (&*slot.resource, slot.format, slot.to_uav, slot.back)
    };
    barriers::record_textures7_q(list.list7(), &[to_uav], list.is_compute());
    let _restore = DirectUavRestore { list, back };
    Some(run(resource, format))
}

pub(crate) fn light_pass_detailed(
    command: This,
    ids: [usize; 4],
    size: [u32; 2],
    stock_format: DXGI_FORMAT,
    output_format: DXGI_FORMAT,
    run: impl FnOnce(&HostList, [&ID3D12Resource; 3]) -> Result<ID3D12Resource, crate::pt::Refusal>,
) -> Result<(), crate::pt::Refusal> {
    use crate::pt::Refusal;
    let [d, n, stock, output] =
        validate_light_surfaces(command, ids, size, stock_format, output_format)?;
    assert_ne!(stock.texture(), output.texture());
    let mut outcome = Err(Refusal::NoContext);
    crate::list::with_state(command, |list, state| {
        let mut pairs = Brackets::default();
        for s in [&d, &n, &stock] {
            let Some(layout) = plane_layout(list, s, 0, Some(barriers::LAYOUT_SHADER_RESOURCE))
            else {
                outcome = Err(Refusal::Layout);
                return;
            };
            pairs.add(s, 0, layout);
            s.use_on(list, false);
        }
        let Some(layout) = plane_layout(list, &output, 0, Some(barriers::LAYOUT_SHADER_RESOURCE))
        else {
            outcome = Err(Refusal::Layout);
            return;
        };
        let [to_copy, back] = barriers::around(
            output.texture(),
            [0, 1, 0, 1, 0, 1],
            layout,
            barriers::ACCESS_COPY_DEST,
        );
        let [mut to_uav, mut back_uav] = barriers::around(
            output.texture(),
            [0, 1, 0, 1, 0, 1],
            layout,
            barriers::ACCESS_SHADER_RESOURCE,
        );
        to_uav.sync[1] = barriers::SYNC_COMPUTE_SHADING;
        to_uav.access[1] = barriers::ACCESS_UNORDERED_ACCESS;
        to_uav.layout[1] = barriers::LAYOUT_UNORDERED_ACCESS;
        back_uav.sync[0] = barriers::SYNC_COMPUTE_SHADING;
        back_uav.access[0] = barriers::ACCESS_UNORDERED_ACCESS;
        back_uav.layout[0] = barriers::LAYOUT_UNORDERED_ACCESS;
        let can_uav = output
            .desc()
            .Flags
            .contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let mut direct_slot = DirectOutputSlot {
            resource: output.texture() as *const ID3D12Resource,
            format: output_format,
            to_uav,
            back: back_uav,
            used: false,
        };
        list.uses(output.id as This, &output.host, 0x400);
        barriers::flush(list);
        list.mark_work();
        list.foreign(|| {
            pairs.emit(list, 0);
            let result = {
                let _scope = DirectOutputScope::push(
                    can_uav.then_some(&raw mut direct_slot),
                );
                run(list, [d.texture(), n.texture(), stock.texture()])
            };
            match result {
                Ok(_) if direct_slot.used => {
                    outcome = Ok(());
                }
                Ok(result) => {
                    let src = D3D12_RESOURCE_STATE_COPY_SOURCE;
                    barriers::record_textures7_q(list.list7(), &[to_copy], list.is_compute());
                    unsafe {
                        list.list()
                            .ResourceBarrier(&[crate::host::transition(&result, READ, src)]);
                        list.list().CopyResource(output.texture(), &result);
                        list.list()
                            .ResourceBarrier(&[crate::host::transition(&result, src, READ)]);
                    }
                    barriers::record_textures7_q(list.list7(), &[back], list.is_compute());
                    outcome = Ok(());
                }
                Err(why) => {
                    outcome = Err(why);
                }
            }
            pairs.emit(list, 1);
        });
        state.after_foreign(list);
    });
    outcome
}

pub(crate) fn light_pass_fallback(
    command: This,
    ids: [usize; 4],
    size: [u32; 2],
    stock_format: DXGI_FORMAT,
    output_format: DXGI_FORMAT,
    direct_copy: bool,
    run_passthrough: impl FnOnce(&HostList, [&ID3D12Resource; 3]) -> Result<ID3D12Resource, crate::pt::Refusal>,
) -> Result<(), crate::pt::Refusal> {
    use crate::pt::Refusal;
    let [d, n, stock, output] =
        validate_light_surfaces(command, ids, size, stock_format, output_format)?;
    let mut outcome = Err(Refusal::NoContext);
    crate::list::with_state(command, |list, state| {
        if direct_copy {
            let Some(src_layout) =
                plane_layout(list, &stock, 0, Some(barriers::LAYOUT_SHADER_RESOURCE))
            else {
                outcome = Err(Refusal::Layout);
                return;
            };
            let Some(dst_layout) =
                plane_layout(list, &output, 0, Some(barriers::LAYOUT_SHADER_RESOURCE))
            else {
                outcome = Err(Refusal::Layout);
                return;
            };
            let [src_to_copy, src_back] = barriers::around(
                stock.texture(),
                [0, 1, 0, 1, 0, 1],
                src_layout,
                barriers::ACCESS_COPY_SOURCE,
            );
            let [dst_to_copy, dst_back] = barriers::around(
                output.texture(),
                [0, 1, 0, 1, 0, 1],
                dst_layout,
                barriers::ACCESS_COPY_DEST,
            );
            stock.use_on(list, false);
            list.uses(output.id as This, &output.host, 0x400);
            barriers::flush(list);
            list.mark_work();
            list.foreign(|| {
                barriers::record_textures7_q(list.list7(), &[src_to_copy, dst_to_copy], list.is_compute());
                unsafe {
                    list.list().CopyResource(output.texture(), stock.texture());
                }
                barriers::record_textures7_q(list.list7(), &[src_back, dst_back], list.is_compute());
                outcome = Ok(());
            });
            state.after_foreign(list);
            return;
        }
        let mut pairs = Brackets::default();
        for s in [&d, &n, &stock] {
            let Some(layout) = plane_layout(list, s, 0, Some(barriers::LAYOUT_SHADER_RESOURCE))
            else {
                outcome = Err(Refusal::Layout);
                return;
            };
            pairs.add(s, 0, layout);
            s.use_on(list, false);
        }
        let Some(layout) = plane_layout(list, &output, 0, Some(barriers::LAYOUT_SHADER_RESOURCE))
        else {
            outcome = Err(Refusal::Layout);
            return;
        };
        let [to_copy, back] = barriers::around(
            output.texture(),
            [0, 1, 0, 1, 0, 1],
            layout,
            barriers::ACCESS_COPY_DEST,
        );
        list.uses(output.id as This, &output.host, 0x400);
        barriers::flush(list);
        list.mark_work();
        list.foreign(|| {
            pairs.emit(list, 0);
            match run_passthrough(list, [d.texture(), n.texture(), stock.texture()]) {
                Ok(result) => {
                    let src = D3D12_RESOURCE_STATE_COPY_SOURCE;
                    barriers::record_textures7_q(list.list7(), &[to_copy], list.is_compute());
                    unsafe {
                        list.list()
                            .ResourceBarrier(&[crate::host::transition(&result, READ, src)]);
                        list.list().CopyResource(output.texture(), &result);
                        list.list()
                            .ResourceBarrier(&[crate::host::transition(&result, src, READ)]);
                    }
                    barriers::record_textures7_q(list.list7(), &[back], list.is_compute());
                    outcome = Ok(());
                }
                Err(why) => {
                    outcome = Err(why);
                }
            }
            pairs.emit(list, 1);
        });
        state.after_foreign(list);
    });
    outcome
}

pub(crate) struct ProbeStep1Resources<'a> {
    pub(crate) depth: &'a ID3D12Resource,
    pub(crate) normal: &'a ID3D12Resource,
    pub(crate) stencil: &'a ID3D12Resource,
    pub(crate) stencil_format: DXGI_FORMAT,
    pub(crate) tile_reject: Option<&'a ID3D12Resource>,
    pub(crate) albedo: Option<&'a ID3D12Resource>,
    pub(crate) signed_depth: &'a ID3D12Resource,
    pub(crate) meta: &'a ID3D12Resource,
    pub(crate) oct_normals: Option<&'a ID3D12Resource>,
    pub(crate) spec_hist: &'a ID3D12Resource,
    pub(crate) spec_spatial: &'a ID3D12Resource,
    pub(crate) translucent: &'a ID3D12Resource,
    pub(crate) diffuse: &'a ID3D12Resource,
    pub(crate) half_res: Option<&'a ID3D12Resource>,
    pub(crate) write_identities: [usize; 8],
}

fn step1_format_ok(actual: DXGI_FORMAT, want: DXGI_FORMAT) -> bool {
    actual == want
        || matches!(
            (actual, want),
            (DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R32_FLOAT)
                | (DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R16_FLOAT | DXGI_FORMAT_R16_UINT)
                | (DXGI_FORMAT_R8_TYPELESS, DXGI_FORMAT_R8_UINT)
                | (DXGI_FORMAT_R8G8_TYPELESS, DXGI_FORMAT_R8G8_UNORM)
                | (
                    DXGI_FORMAT_R8G8B8A8_TYPELESS | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
                    DXGI_FORMAT_R8G8B8A8_UNORM
                )
        )
}

fn step1_surface(
    s: Option<Surface>,
    extent: [u32; 2],
    want: DXGI_FORMAT,
    write: bool,
) -> Result<Surface, crate::pt::probe_step1::Step1Error> {
    use crate::pt::probe_step1::Step1Error;
    let s = s.ok_or(Step1Error::Surface)?;
    if s.alias.is_some()
        || s.host.pooled()
        || !s.usable(extent, write)
        || s.desc().Width != u64::from(extent[0])
        || s.desc().Height != extent[1]
        || s.desc().MipLevels != 1
    {
        return Err(Step1Error::Surface);
    }
    if !step1_format_ok(s.desc().Format, want) {
        return Err(Step1Error::Format);
    }
    Ok(s)
}

pub(crate) fn probe_step1_pass<T>(
    command: This,
    size: [u32; 2],
    half_size: Option<[u32; 2]>,
    read_ids: [usize; 5],
    write_ids: [usize; 8],
    preflight: impl FnOnce(
        &HostList,
        &ProbeStep1Resources<'_>,
    ) -> Result<T, crate::pt::probe_step1::Step1Error>,
    encode: impl FnOnce(&HostList, T) -> Result<(), crate::pt::probe_step1::Step1Error>,
) -> Result<(), crate::pt::probe_step1::Step1Error> {
    use crate::pt::probe_step1::Step1Error;
    if command.is_null()
        || crate::list::is_deferred_front(command)
        || unsafe { HostList::title_pass_refused(command, crate::queues::FALLBACK_PT_PASS) }
        || size.contains(&0)
    {
        return Err(Step1Error::NoContext);
    }
    let device = &crate::host::host().ok_or(Step1Error::Pipeline)?.device;
    let [depth, normal, stencil, tile_reject, albedo] = Surface::get_many(read_ids);
    let depth = depth
        .filter(|s| {
            s.alias.is_none()
                && !s.host.pooled()
                && s.usable(size, false)
                && s.desc().Width == u64::from(size[0])
                && s.desc().Height == size[1]
                && s.desc().MipLevels == 1
                && s.desc().Format == DXGI_FORMAT_R32G8X24_TYPELESS
        })
        .ok_or(Step1Error::Surface)?;
    let normal = step1_surface(normal, size, DXGI_FORMAT_R8G8B8A8_UNORM, false)?;
    let stencil = stencil
        .filter(|s| {
            s.alias.is_none()
                && !s.host.pooled()
                && s.usable(size, false)
                && s.desc().Width == u64::from(size[0])
                && s.desc().Height == size[1]
                && s.desc().MipLevels == 1
                && s.host.shape()[2] == 2
        })
        .ok_or(Step1Error::Surface)?;
    let stencil_fmt = stencil_format(stencil.desc().Format)
        .filter(|&fmt| shader_load(device, fmt))
        .ok_or(Step1Error::Format)?;
    let tile_extent = size.map(|a| a.div_ceil(16));
    let tile_reject = if read_ids[3] != 0 {
        Some(
            tile_reject
                .filter(|s| {
                    s.alias.is_none()
                        && !s.host.pooled()
                        && s.usable(tile_extent, false)
                        && s.desc().MipLevels == 1
                        && step1_format_ok(s.desc().Format, DXGI_FORMAT_R8_UINT)
                })
                .ok_or(Step1Error::Surface)?,
        )
    } else {
        None
    };
    let albedo = if read_ids[4] != 0 {
        Some(step1_surface(albedo, size, DXGI_FORMAT_R8G8B8A8_UNORM, false)?)
    } else {
        None
    };

    let [signed_depth, meta, oct_normals, spec_hist, spec_spatial, translucent, diffuse, half_res] =
        Surface::make_many(write_ids);
    let signed_depth = step1_surface(signed_depth, size, DXGI_FORMAT_R16_FLOAT, true)?;
    let meta = step1_surface(meta, size, DXGI_FORMAT_R8_UINT, true)?;
    let oct_normals = if write_ids[2] != 0 {
        Some(step1_surface(oct_normals, size, DXGI_FORMAT_R8G8_UNORM, true)?)
    } else {
        None
    };
    let spec_hist = step1_surface(spec_hist, size, DXGI_FORMAT_R32_UINT, true)?;
    let spec_spatial = step1_surface(spec_spatial, size, DXGI_FORMAT_R11G11B10_FLOAT, true)?;
    let translucent = step1_surface(translucent, size, DXGI_FORMAT_R32_UINT, true)?;
    let diffuse = step1_surface(diffuse, size, DXGI_FORMAT_R32_UINT, true)?;
    let half_res = if write_ids[7] != 0 {
        let hs = half_size.filter(|s| !s.contains(&0)).ok_or(Step1Error::Surface)?;
        Some(step1_surface(half_res, hs, DXGI_FORMAT_R16_UINT, true)?)
    } else {
        None
    };

    let read_list: [Option<&Surface>; 5] = [
        Some(&depth),
        Some(&normal),
        Some(&stencil),
        tile_reject.as_ref(),
        albedo.as_ref(),
    ];
    let write_list: [Option<&Surface>; 8] = [
        Some(&signed_depth),
        Some(&meta),
        oct_normals.as_ref(),
        Some(&spec_hist),
        Some(&spec_spatial),
        Some(&translucent),
        Some(&diffuse),
        half_res.as_ref(),
    ];
    for (i, w) in write_list.iter().enumerate() {
        let Some(out) = w else { continue };
        if write_list[..i]
            .iter()
            .chain(&read_list)
            .any(|other| other.is_some_and(|r| r.texture() == out.texture()))
        {
            return Err(Step1Error::Surface);
        }
    }

    let write_identities = write_list.map(|w| w.map_or(0, |s| Arc::as_ptr(&s.host) as usize));
    let mut outcome = Err(Step1Error::NoContext);
    let mut preflight = Some(preflight);
    let mut encode = Some(encode);
    crate::list::with_state(command, |list, state| {
        let mut pairs = Brackets::default();
        let Some(depth_layout) = plane_layout(list, &depth, 0, Some(barriers::LAYOUT_SHADER_RESOURCE)) else {
            outcome = Err(Step1Error::Layout);
            return;
        };
        pairs.add(&depth, 0, depth_layout);
        let Some(normal_layout) = plane_layout(list, &normal, 0, Some(barriers::LAYOUT_SHADER_RESOURCE)) else {
            outcome = Err(Step1Error::Layout);
            return;
        };
        pairs.add(&normal, 0, normal_layout);
        let Some(stencil_layout) = plane_layout(list, &stencil, 1, Some(barriers::LAYOUT_SHADER_RESOURCE)) else {
            outcome = Err(Step1Error::Layout);
            return;
        };
        pairs.add(&stencil, 1, stencil_layout);
        if let Some(ref tr) = tile_reject {
            let Some(l) = plane_layout(list, tr, 0, Some(barriers::LAYOUT_SHADER_RESOURCE)) else {
                outcome = Err(Step1Error::Layout);
                return;
            };
            pairs.add(tr, 0, l);
        }
        if let Some(ref alb) = albedo {
            let Some(l) = plane_layout(list, alb, 0, Some(barriers::LAYOUT_SHADER_RESOURCE)) else {
                outcome = Err(Step1Error::Layout);
                return;
            };
            pairs.add(alb, 0, l);
        }

        let resources = ProbeStep1Resources {
            depth: depth.texture(),
            normal: normal.texture(),
            stencil: stencil.texture(),
            stencil_format: stencil_fmt,
            tile_reject: tile_reject.as_ref().map(Surface::texture),
            albedo: albedo.as_ref().map(Surface::texture),
            signed_depth: signed_depth.texture(),
            meta: meta.texture(),
            oct_normals: oct_normals.as_ref().map(Surface::texture),
            spec_hist: spec_hist.texture(),
            spec_spatial: spec_spatial.texture(),
            translucent: translucent.texture(),
            diffuse: diffuse.texture(),
            half_res: half_res.as_ref().map(Surface::texture),
            write_identities,
        };
        let prepared = match (preflight.take().unwrap())(list, &resources) {
            Ok(p) => p,
            Err(why) => {
                outcome = Err(why);
                return;
            }
        };

        for r in read_list.into_iter().flatten() {
            r.use_on(list, false);
        }
        for w in write_list.into_iter().flatten() {
            w.use_on(list, true);
        }
        barriers::flush(list);
        list.mark_work();
        list.foreign(|| {
            pairs.emit(list, 0);
            outcome = (encode.take().unwrap())(list, prepared);
            barriers::compute_stores_before_all(list);
            pairs.emit(list, 1);
        });
        state.after_foreign(list);
    });
    outcome
}

const STEP1_CLEAR_SHADER: &str = r#"
#define RS "RootConstants(num32BitConstants=6,b0), DescriptorTable(UAV(u0,numDescriptors=6))"
cbuffer ClearDims : register(b0) {
    uint2 size;
    uint2 half_size;
    float clear_depth;
    uint  mask;
};
RWTexture2D<float>  signed_depth : register(u0);
RWTexture2D<uint>   meta         : register(u1);
RWTexture2D<float2> oct_normals  : register(u2);
RWTexture2D<uint>   translucent  : register(u3);
RWTexture2D<uint>   diffuse      : register(u4);
RWTexture2D<uint>   half_res     : register(u5);
[RootSignature(RS)]
[numthreads(8,8,1)]
void clear_step1(uint3 id : SV_DispatchThreadID) {
    uint2 p = id.xy;
    if (all(p < size)) {
        if ((mask & 1u) != 0u) signed_depth[p] = clear_depth;
        if ((mask & 2u) != 0u) meta[p] = 0u;
        if ((mask & 4u) != 0u) oct_normals[p] = float2(0.0, 0.0);
        if ((mask & 8u) != 0u) translucent[p] = 0u;
        if ((mask & 16u) != 0u) diffuse[p] = 0u;
    }
    if ((mask & 32u) != 0u && all(p < half_size)) {
        half_res[p] = 0u;
    }
}
"#;

static STEP1_CLEAR_PIPELINE: OnceLock<Result<Pass, String>> = OnceLock::new();

fn step1_clear_pipeline(device: &ID3D12Device) -> ResultOf<&'static Pass> {
    STEP1_CLEAR_PIPELINE
        .get_or_init(|| {
            crate::host::compile(STEP1_CLEAR_SHADER, s!("clear_step1"), s!("cs_5_1"))
                .map_err(|e| e.to_string())
                .and_then(|code| build_compute(device, &code))
        })
        .as_ref()
        .map_err(|_| RecordError::Permanent("step1 history clear pipeline failed"))
}

pub(crate) fn clear_probe_step1_histories(
    command: This,
    size: [u32; 2],
    half_size: Option<[u32; 2]>,
    clear_depth: f32,
    ids: [usize; 6],
) -> bool {
    if command.is_null()
        || crate::list::is_deferred_front(command)
        || unsafe { HostList::title_pass_refused(command, crate::queues::FALLBACK_PT_PASS) }
        || size.contains(&0)
    {
        return false;
    }
    let Some(host) = crate::host::host() else {
        return false;
    };
    let device = &host.device;
    let Ok(pass) = step1_clear_pipeline(device) else {
        return false;
    };
    let formats = [
        DXGI_FORMAT_R16_FLOAT,
        DXGI_FORMAT_R8_UINT,
        DXGI_FORMAT_R8G8_UNORM,
        DXGI_FORMAT_R32_UINT,
        DXGI_FORMAT_R32_UINT,
        DXGI_FORMAT_R16_UINT,
    ];
    let made = Surface::make_many(ids);
    let mut surfaces: [Option<Surface>; 6] = [const { None }; 6];
    let mut mask = 0u32;
    let hs = half_size.unwrap_or([0, 0]);
    for i in 0..6 {
        if ids[i] == 0 {
            continue;
        }
        let extent = if i == 5 { hs } else { size };
        if extent.contains(&0) {
            continue;
        }
        if let Ok(s) = step1_surface(made[i].clone(), extent, formats[i], true) {
            surfaces[i] = Some(s);
            mask |= 1u32 << i;
        }
    }
    if mask == 0 {
        return false;
    }
    let Ok(mut lease) = private_heap(device, Table::Reset) else {
        return false;
    };
    let mut done = false;
    crate::list::with_state(command, |list, state| {
        for (i, s) in surfaces.iter().enumerate() {
            if let Some(surf) = s {
                surf.use_on(list, true);
            }
            let dims = s.as_ref().map_or([0; 2], |x| [x.desc().Width, u64::from(x.desc().Height)]);
            lease.get().bind(
                device,
                i,
                s.as_ref().map(Surface::texture),
                formats[i],
                dims,
                0,
                true,
                s.as_ref().map(|x| identity(&x.host)),
            );
        }
        barriers::flush(list);
        list.mark_work();
        let words = [
            size[0],
            size[1],
            hs[0],
            hs[1],
            clear_depth.to_bits(),
            mask,
        ];
        let slot = lease.slot.as_ref().unwrap();
        list.foreign(|| {
            let cmd = list.list();
            unsafe {
                cmd.SetDescriptorHeaps(&[Some(slot.heap.clone())]);
                cmd.SetComputeRootSignature(&pass.root);
                cmd.SetPipelineState(&pass.pso);
                cmd.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
                cmd.SetComputeRootDescriptorTable(1, slot.gpu);
                cmd.Dispatch(size[0].div_ceil(GROUP), size[1].div_ceil(GROUP), 1);
            }
            barriers::compute_stores_before_all(list);
        });
        state.after_foreign(list);
        list.hold(Box::new(lease));
        done = true;
    });
    done
}

#[cfg(test)]
#[path = "rr_wet_tests.rs"]
mod wet_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn owner() -> Ownership {
        Ownership {
            viewport: 0,
            render_id: 9,
            ids: [11, 12, 13],
            aliases: [Some(21), None, Some(23)],
            layouts: [6, 1],
            list: 1,
            writes: [0;3],
        }
    }

    #[test]
    fn wet_reader_requires_own_plane_evidence_and_generation() {
        let h = crate::host::host().unwrap();
        for (a,b) in [(1,3),(1,20),(3,20),(20,3)] {
            let s=made(DXGI_FORMAT_R24G8_TYPELESS,D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,false);
            let later=h.new_list().unwrap();
            let first=h.new_list().unwrap();
            state(&first,&s,1,a);
            state(&first,&s,1,b);
            assert_eq!(plane_layout(&later,&s,1,None),None);
            state(&later,&s,0,6);
            assert_eq!(plane_layout(&later,&s,1,None),None);
            state(&later,&s,1,6);
            assert_eq!(plane_layout(&later,&s,1,None),Some(6));
            first.close();
            later.close();
        }
        let owned=Ownership{writes:[7,8,9],..owner()};
        assert!(owned.unchanged(1,[7,8,9]));
        assert!(!owned.unchanged(1,[8,8,9]));
        assert!(owned.unchanged(2,[0;3]));
        assert!(!owned.unchanged(2,[0,0,1]));
    }

    #[test]
    fn refuse_a_buffered_predecessors_ambiguous_uav_switch() {
        let o = owner();
        assert!(o.accepts(0, 9, o.aliases, [Some(6), Some(1)]));
        // B recorded first against 1. A submitted before B can end on
        // either 3 or 20. No inferred stencil layout is usable.
        for layout in [
            None,
            Some(3),
            Some(20),
            Some(barriers::LAYOUT_KEEP),
            Some(barriers::LAYOUT_UNDEFINED),
        ] {
            assert!(!o.accepts(0, 9, o.aliases, [Some(6), layout]));
        }
        assert!(!o.accepts(1, 9, o.aliases, [Some(6), Some(1)]));
        assert!(!o.accepts(0, 10, o.aliases, [Some(6), Some(1)]));
        assert!(!o.accepts(0, 9, [None; 3], [Some(6), Some(1)]));
    }

    #[test]
    fn earlier_recorded_clear_submitted_after_wet_invalidates_reused_depth() {
        for event in [
            GuideEvent::DepthClear(11),
            GuideEvent::DepthClear(21),
            GuideEvent::Discard(13),
            GuideEvent::Alias(23),
            GuideEvent::Discard(12),
        ] {
            let mut token = PerRenderGuideToken {
                order: 20,
                hit_ready: false,
                owner: Some(owner()),
                held: None,
            };
            token.submitted_event(21, GuideEvent::DepthClear(100));
            assert!(token.owner.is_some());
            token.submitted_event(22, event);
            assert!(token.owner.is_none());
        }
        let mut token = PerRenderGuideToken {
            order: 20,
            hit_ready: false,
            owner: Some(owner()),
            held: None,
        };
        token.submitted_event(19, GuideEvent::Discard(100));
        assert!(token.owner.is_none());
    }

    fn made(format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS, pooled: bool) -> Surface {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 4,
            Height: 4,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: flags,
            ..Default::default()
        };
        let texture = crate::dlssfg::texture(&desc, D3D12_RESOURCE_STATE_COMMON).unwrap();
        let wrap = if pooled { HostTexture::new_pooled_for_test } else { HostTexture::new_for_test };
        Surface { id: 1, alias: None, host: Arc::new(wrap(texture, barriers::LAYOUT_COMMON)) }
    }

    fn state(list: &HostList, s: &Surface, plane: u32, after: u32) {
        let [mut entry, _] = bracket(s, plane, barriers::LAYOUT_RENDER_TARGET);
        entry.layout[1] = after;
        list.stated_all(std::slice::from_ref(&s.host), &[entry], &[(0, false)], false);
    }

    fn refusal(found: ResultOf<u32>) -> &'static str {
        match found {
            Err(Retry(why)) => why,
            other => panic!("{other:?}"),
        }
    }

    const SAMPLED: u32 = barriers::LAYOUT_SHADER_RESOURCE;

    #[test]
    fn a_guide_without_a_known_layout_is_refused_by_name_and_taken_on_the_title_s_contract() {
        let host = crate::host::host().unwrap();
        let list = host.new_list().unwrap();
        for (slot, name) in ["diffuse albedo", "normal", "specular F0", "depth"].into_iter().enumerate() {
            let own = made(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, false);
            let why = refusal(guide_layout(&list, &own, slot, None));
            assert_eq!(why, format!("ambiguous plane-0 layout ({name})"));
            assert_eq!(guide_layout(&list, &own, slot, Some(SAMPLED)).unwrap(), SAMPLED);
            state(&list, &own, 0, barriers::LAYOUT_RENDER_TARGET);
            assert_eq!(guide_layout(&list, &own, slot, Some(SAMPLED)).unwrap(), barriers::LAYOUT_RENDER_TARGET);

            let shared = made(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, true);
            let aliased = Surface { alias: Some(2), ..made(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, false) };
            for borrowed in [shared, aliased] {
                let found = guide_layout(&list, &borrowed, slot, Some(SAMPLED));
                if slot == DEPTH_SLOT {
                    assert_eq!(found.unwrap(), SAMPLED);
                } else {
                    assert_eq!(refusal(found), why);
                }
            }
        }
        list.close();
    }

    #[test]
    fn depth_and_stencil_planes_keep_layouts_of_their_own() {
        const WRITTEN: u32 = 4;
        let host = crate::host::host().unwrap();
        let list = host.new_list().unwrap();
        let depth = made(DXGI_FORMAT_R32G8X24_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, false);
        assert_eq!(depth.host.shape(), [1, 1, 2]);
        state(&list, &depth, 1, WRITTEN);
        assert_eq!(plane_layout(&list, &depth, 1, None), Some(WRITTEN));
        assert_eq!(plane_layout(&list, &depth, 0, None), None);
        assert_eq!(refusal(guide_layout(&list, &depth, DEPTH_SLOT, None)), AMBIGUOUS_LAYOUT[DEPTH_SLOT]);
        assert_eq!(guide_layout(&list, &depth, DEPTH_SLOT, Some(SAMPLED)).unwrap(), SAMPLED);
        state(&list, &depth, 0, SAMPLED);
        assert_eq!(guide_layout(&list, &depth, DEPTH_SLOT, None).unwrap(), SAMPLED);
        assert_eq!(plane_layout(&list, &depth, 1, None), Some(WRITTEN));
        list.close();
    }

    #[test]
    fn guides_decode_without_a_hit_distance_while_the_title_denoises_its_reflections() {
        use windows::core::Interface;
        let host = crate::host::host().unwrap();
        prepare();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while pass().is_none() {
            assert!(!failed() && std::time::Instant::now() < deadline, "the guide decode pass is not made");
            std::thread::yield_now();
        }
        let target = |format| barriers::title_texture(format, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let guides = [DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM].map(target);
        let depth = barriers::title_texture(DXGI_FORMAT_R32_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        let identity: [[f32; 4]; 4] = std::array::from_fn(|row| std::array::from_fn(|column| f32::from(row == column)));
        let list = host.new_list().unwrap();
        for reflection_rays in [false, true, false] {
            let request = GuideRequest {
                material_id: 1,
                continuation: None,
                ticket: None,
                size: [64, 64],
                depth: depth.0.as_raw() as usize,
                planes: [0.1, 5000.0],
                inverted: true,
                camera: [identity; 2],
                prefix: [Some(barriers::LAYOUT_COMMON); 4],
                wet: None,
                pt: None,
                reflection_rays,
                reset_or_carried: false,
            };
            let (_, hit, _) = decode(&list, request, guides.each_ref().map(|guide| guide.0.as_raw() as usize)).unwrap();
            assert_eq!(hit, reflection_rays);
        }
        list.close();
        host.execute(&[&list]);
        unsafe { host.device.GetDeviceRemovedReason() }.expect("device removed");
    }

    #[test]
    fn stencil_is_plane_one_in_the_right_family() {
        for (base, d, s) in [(19, 21, 22), (44, 46, 47)] {
            assert_eq!(depth_view_format(DXGI_FORMAT(base)), Some(DXGI_FORMAT(d)));
            assert_eq!(stencil_format(DXGI_FORMAT(base)), Some(DXGI_FORMAT(s)));
        }
        for bad in [20, 40, 45, 62, 87] {
            assert!(stencil_format(DXGI_FORMAT(bad)).is_none());
        }
        assert!(SOURCE.contains("stencil_in.Load(int3(p, 0)).y"));
    }

    #[test]
    fn the_opaque_grid_is_named_once_until_its_size_or_rate_changes() {
        let named = [([2560, 1440], 2), ([2560, 1440], 2), ([2560, 1440], 1), ([1920, 1080], 1), ([1920, 1080], 1)]
            .map(|(size, rate)| grid_changed(size, rate));
        assert_eq!(named, [true, false, true, true, false]);
    }

    #[test]
    fn reflection_and_reset_shaders_compile() {
        for (src, entry) in [(RESOLVE, s!("resolve")), (RESET, s!("reset"))] {
            crate::host::compile(src, entry, s!("cs_5_1")).unwrap();
        }
    }

    #[test]
    fn pane_peak_guard_preserves_hue_and_counts_only_clamped_pixels_on_d3d12() {
        let test = r#"
[RootSignature("UAV(u3), UAV(u4)")]
[numthreads(1,1,1)]
void test_guard() {
    counters.Store(0, 0);
    DeviceMemoryBarrier();
    test_output.Store3(0, asuint(guard_layer(float3(6.25, 3.5, 1.125), 2.0)));
    test_output.Store3(12, asuint(guard_layer(float3(24.0, 12.0, 6.0), 2.0)));
    test_output.Store3(24, asuint(guard_layer(float3(96.0, 48.0, 24.0), 2.0)));
    test_output.Store3(36, asuint(guard_layer(float3(asfloat(0x7fc00000u), -1.0, 2.0), 1.0)));
    test_output.Store3(48, asuint(guard_layer(float3(asfloat(0x7f800000u), 0.0, 1.0), 1.0)));
}
"#;
        let override_source = std::env::var_os("LARP_TEST_PANE_RESOLVE")
            .map(|path| std::fs::read_to_string(path).expect("test pane resolve shader"));
        let shader = override_source.as_deref().unwrap_or(PANE_RESOLVE);
        let code = crate::host::compile(
            &format!("{shader}\nRWByteAddressBuffer test_output : register(u4);\n{test}"),
            s!("test_guard"),
            s!("cs_5_1"),
        ).unwrap();
        let device = crate::host::test_device();
        let pass = build_compute(&device, &code).unwrap();
        unsafe {
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            let create = |kind, state, flags| {
                let mut made: Option<ID3D12Resource> = None;
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 64,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: flags,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut made,
                ).unwrap();
                made.unwrap()
            };
            let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            let src = D3D12_RESOURCE_STATE_COPY_SOURCE;
            let counter = create(D3D12_HEAP_TYPE_DEFAULT, uav, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            let output = create(D3D12_HEAP_TYPE_DEFAULT, uav, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            let read = create(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
            list.SetComputeRootSignature(&pass.root);
            list.SetPipelineState(&pass.pso);
            list.SetComputeRootUnorderedAccessView(0, counter.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(&[crate::host::transition(&counter, uav, src), crate::host::transition(&output, uav, src)]);
            list.CopyBufferRegion(&read, 0, &output, 0, 60);
            list.CopyBufferRegion(&read, 60, &counter, 0, 4);
            list.Close().unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            queue.Signal(&fence, 1).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while fence.GetCompletedValue() == 0 {
                assert!(std::time::Instant::now() < deadline);
                std::thread::yield_now();
            }
            device.GetDeviceRemovedReason().unwrap();
            let mut mapped = std::ptr::null_mut();
            read.Map(0, None, Some(&mut mapped)).unwrap();
            let result = mapped.cast::<[u32; 16]>().read();
            read.Unmap(0, None);
            let expected: [f32; 15] = [6.25, 3.5, 1.125, 24., 12., 6., 24., 12., 6., 0., 0., 2., 0., 0., 1.];
            assert_eq!(result[..15], expected.map(f32::to_bits));
            assert_eq!(result[15], 1);
        }
    }

    fn pack(rgb: [f32; 3]) -> u32 {
        let rgb = rgb.map(|v| v.clamp(0., 65408.));
        let peak = rgb.into_iter().fold(f32::from_bits(0x37800000), f32::max);
        let bias = (peak.to_bits() + 0x07804000) & 0x7f800000;
        let [r, g, b] = rgb.map(|v| (v + f32::from_bits(bias)).to_bits() & 511);
        r | (g << 9) | (b << 18) | (bias << 4).wrapping_add(0x10000000)
    }

    #[test]
    fn rgb9e5_roundtrip_including_exponent_rollover() {
        assert_eq!(pack([1.; 3]), 0x84020100);
        assert_eq!(pack([65408.; 3]), u32::MAX);
        for i in 0..4096 {
            let x = 2f32.powf(i as f32 / 100. - 24.);
            let rgb = [x, x * 0.43, x * 0.125];
            let packed = pack(rgb);
            let quantum = 2f32.powi((packed >> 27) as i32 - 24);
            for (k, v) in rgb.into_iter().enumerate() {
                let restored = ((packed >> (9 * k)) & 511) as f32 * quantum;
                assert!((restored - v.min(65408.)).abs() <= 0.501 * quantum);
            }
        }
    }

    fn knee(rgb: [f32; 3], exposure: f32) -> [f32; 3] {
        let peak = rgb.into_iter().fold(0f32, f32::max) * exposure;
        if peak <= 1. {
            return rgb;
        }
        let excess = peak - 1.;
        rgb.map(|v| v * ((1. + excess / (excess + 1.)) / peak))
    }

    const HUES: [[f32; 3]; 6] = [
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 1.],
        [1., 0., 1.],
        [1., 0.5, 0.25],
        [1., 1., 1.],
    ];

    #[test]
    fn exposure_knee_preserves_chroma_and_asymptotes_to_two() {
        for exposure in [0.02f32, 1., 20.] {
            for hue in HUES {
                for level in [0.0f32, 0.8, 1., 2., 25., 10000.] {
                    let raw = hue.map(|v| v * level / exposure);
                    let out = knee(raw, exposure).map(|v| v * exposure);
                    let peak = out.into_iter().fold(0f32, f32::max);
                    assert!(peak <= 2. && peak <= level * 1.00001, "{hue:?} {level} {out:?}");
                    for (got, share) in out.into_iter().zip(hue) {
                        assert!((got - peak * share).abs() < 1e-5, "{hue:?} {level} {out:?}");
                    }
                    if level <= 1. {
                        assert_eq!(knee(raw, exposure), raw);
                    }
                    if level == 2. {
                        assert!((peak - 1.5).abs() < 1e-5);
                    }
                }
            }
        }
    }

    #[test]
    fn depth_bias_makes_reversed_depth_proportional_to_inverse_distance() {
        for [near, far] in [[0.1f32, 1000.], [0.05, 20000.], [0.5, 300.]] {
            let bias = depth_bias([near, far]);
            let depth = |z: f32| near * (far - z) / (z * (far - near));
            let unit = (depth(1.) + bias) * 1.;
            for z in [2.0f32, 40., 250.] {
                assert!(((depth(z) + bias) * z / unit - 1.).abs() < 1e-3, "{near} {far} {z}");
            }
        }
        for planes in [[0.1, f32::INFINITY], [0.1, 0.1], [0., 10.], [5., 1.], [f32::NAN, 1.]] {
            assert_eq!(depth_bias(planes), 0., "{planes:?}");
        }
    }

    #[derive(Clone, Copy)]
    struct Cell {
        radiance: [f32; 3],
        traced: bool,
        metres: f32,
        normal: [u8; 4],
    }

    const NEAR: f32 = 0.1;
    const UP: [u8; 4] = [0, 0, 8, 128];
    const SIDEWAYS: [u8; 4] = [0, 255, 15, 128];
    const POLISHED: [u8; 4] = [255, 0, 8, 128];
    const HALF_POLISHED: [u8; 4] = [128, 0, 8, 128];

    #[derive(Clone, Copy)]
    struct Shot {
        radiance: [f32; 3],
        metres: f32,
        owner: u32,
    }

    const SENTINELS: [u32; 2] = [0x1234_5678, 0x8765_4321];

    struct Resolved<const W: usize, const H: usize> {
        rgb: [[u32; W]; H],
        previous: [[u32; W]; H],
        mirror_origin: f32,
        metres: [[f32; W]; H],
        marker: f32,
        exposure: f32,
        fallbacks: u32,
    }

    fn small_float(v: f32, mantissa: u32) -> u32 {
        if v < 2f32.powi(-14) {
            return 0;
        }
        let bits = v.to_bits();
        (((bits >> 23) - 112) << mantissa) | ((bits >> (23 - mantissa)) & ((1 << mantissa) - 1))
    }

    fn resolve_on_d3d12<const W: usize, const H: usize>(
        cells: [[Cell; W]; H],
        exposure: f32,
        geometry: bool,
    ) -> [[u32; W]; H] {
        let shot = |[x, y]: [usize; 2]| {
            let cell = cells[y][x];
            cell.traced.then_some(Shot { radiance: cell.radiance, metres: 3., owner: 0x8000_0000 })
        };
        resolve_rays(cells, 1, shot, exposure, geometry).rgb
    }

    fn resolve_rays<const W: usize, const H: usize>(
        cells: [[Cell; W]; H],
        rate: u32,
        shot: impl Fn([usize; 2]) -> Option<Shot>,
        exposure: f32,
        geometry: bool,
    ) -> Resolved<W, H> {
        resolve_with_stencil(cells, rate, shot, exposure, geometry, Some([[1; W]; H]))
    }

    fn resolve_with_stencil<const W: usize, const H: usize>(
        cells: [[Cell; W]; H],
        rate: u32,
        shot: impl Fn([usize; 2]) -> Option<Shot>,
        exposure: f32,
        geometry: bool,
        flags: Option<[[u8; W]; H]>,
    ) -> Resolved<W, H> {
        let fine_surface = cells.iter().flatten().all(|cell| cell.normal[0] > 230);
        let tangent = if fine_surface { 0.8 } else { 0.001 };
        resolve_seen(cells, rate, shot, exposure, resolve_options(geometry, true), flags, tangent)
    }

    fn resolve_seen<const W: usize, const H: usize>(
        cells: [[Cell; W]; H],
        rate: u32,
        shot: impl Fn([usize; 2]) -> Option<Shot>,
        exposure: f32,
        options: u32,
        flags: Option<[[u8; W]; H]>,
        tangent: f32,
    ) -> Resolved<W, H> {
        const PITCH: usize = 256;
        const PLANE: usize = 4096;
        assert!(W * 8 <= PITCH && (H + 1) * PITCH <= PLANE);
        unsafe {
            let device = crate::host::test_device();
            let source = std::env::var_os("LARP_TEST_RR_RESOLVE")
                .map(|path| std::fs::read_to_string(path).expect("test resolve shader"));
            let code = crate::host::compile(source.as_deref().unwrap_or(RESOLVE), s!("resolve"), s!("cs_5_1")).unwrap();
            let pass = build_compute(&device, &code).unwrap();
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
                .unwrap();
            let allocator: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .unwrap();
            let buffer = |heap, state| {
                let mut out: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: ((RESOLVE_READS + 2) * PLANE) as u64,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut out,
                    )
                    .unwrap();
                out.unwrap()
            };
            let upload = buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let read = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let texture_at = |tex: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(tex),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let buffer_at = |buffer: &ID3D12Resource, plane: usize, format, extent: [u32; 2]| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: (plane * PLANE) as u64,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: format,
                            Width: extent[0],
                            Height: extent[1],
                            Depth: 1,
                            RowPitch: PITCH as u32,
                        },
                    },
                },
            };
            let size = [W as u32, H as u32];
            let grid = size.map(|n| n.div_ceil(rate));
            let extents = [grid, grid, grid, grid, size, size, size, size, size];
            let wide = |extent: [u32; 2]| extent.map(u64::from);
            let float = DXGI_FORMAT_R32_FLOAT;
            let uint = DXGI_FORMAT_R32_UINT;
            let half = DXGI_FORMAT_R16G16B16A16_FLOAT;
            let formats = [DXGI_FORMAT_R11G11B10_FLOAT, float, uint, uint, float, float, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8_UINT, uint];
            let word = |plane: usize, [x, y]: [usize; 2]| match plane {
                0 => {
                    let [r, g, b] = shot([x, y]).map_or([0.; 3], |s| s.radiance);
                    small_float(r, 6) | (small_float(g, 6) << 11) | (small_float(b, 5) << 22)
                }
                1 => shot([x, y]).map_or(0, |s| s.metres.to_bits()),
                2 => shot([x, y]).map_or(u32::MAX, |s| {
                    let offset = if rate == 2 { [(s.owner >> 24) & 1, (s.owner >> 25) & 1] } else { [0; 2] };
                    let [sx, sy] = [x * rate as usize + offset[0] as usize, y * rate as usize + offset[1] as usize];
                    let dx = tangent * (2.0 * (sx as f32 + 0.5) / W as f32 - 1.0);
                    let dy = tangent * (1.0 - 2.0 * (sy as f32 + 0.5) / H as f32);
                    let (dx, dy) = if cells[sy.min(H - 1)][sx.min(W - 1)].normal == SIDEWAYS {
                        (1.0, 0.0)
                    } else {
                        let norm = 1.0 + dx.abs() + dy.abs();
                        (dx / norm, dy / norm)
                    };
                    let oct = |v: f32| ((1.0 + v) * 2047.5) as u32;
                    (s.owner & 0xff00_0000) | oct(dx) | (oct(dy) << 12)
                }),
                3 => 0,
                4 => exposure.to_bits(),
                5 => (NEAR / cells[y][x].metres).to_bits(),
                6 => u32::from_le_bytes(cells[y][x].normal),
                _ => SENTINELS[1],
            };
            let mut lease = private_heap(&device, Table::Resolve(0)).unwrap();
            let slot = lease.get();
            let mut mapped = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut mapped)).unwrap();
            let inputs: [_; RESOLVE_READS] =
                std::array::from_fn(|plane| output_as(&device, extents[plane], formats[plane]).unwrap());
            for (plane, (texture, format)) in inputs.iter().zip(formats).enumerate() {
                let extent = extents[plane];
                if plane == STENCIL_READ && flags.is_none() {
                    slot.bind(&device, plane, None, DXGI_FORMAT_X24_TYPELESS_G8_UINT, [0; 2], 1, false, None);
                    continue;
                }
                for y in 0..extent[1] as usize {
                    for x in 0..extent[0] as usize {
                        let row = mapped.cast::<u8>().add(plane * PLANE + y * PITCH);
                        if plane == STENCIL_READ {
                            row.cast::<[u8; 2]>().add(x).write([1, flags.as_ref().unwrap()[y][x]]);
                        } else {
                            row.cast::<u32>().add(x).write(word(plane, [x, y]));
                        }
                    }
                }
                let written = D3D12_RESOURCE_STATE_COPY_DEST;
                list.ResourceBarrier(&[crate::host::transition(texture, READ, written)]);
                list.CopyTextureRegion(&texture_at(texture), 0, 0, 0, &buffer_at(&upload, plane, format, extent), None);
                list.ResourceBarrier(&[crate::host::transition(texture, written, READ)]);
                slot.bind(&device, plane, Some(texture), format, wide(extent), 0, false, None);
            }
            let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            let outputs = [half, uint].map(|format| output_as(&device, size, format).unwrap());
            for (i, (texture, format)) in outputs.iter().zip([half, uint]).enumerate() {
                let mut before = READ;
                if i > 0 {
                    let plane = RESOLVE_READS + i - 1;
                    for y in 0..H {
                        let row = mapped.cast::<u8>().add(plane * PLANE + y * PITCH);
                        row.cast::<[u32; W]>().write([SENTINELS[i - 1]; W]);
                    }
                    before = D3D12_RESOURCE_STATE_COPY_DEST;
                    list.ResourceBarrier(&[crate::host::transition(texture, READ, before)]);
                    list.CopyTextureRegion(&texture_at(texture), 0, 0, 0, &buffer_at(&upload, plane, uint, size), None);
                }
                list.ResourceBarrier(&[crate::host::transition(texture, before, uav)]);
                slot.bind(&device, RESOLVE_READS + i, Some(texture), format, wide(size), 0, true, None);
            }
            upload.Unmap(0, None);
            let capture = Capture::new(&device, size).unwrap();
            let captured = [size[0], size[1] + 1];
            slot.bind(&device, CAPTURE_VIEW, Some(&capture.texture), uint, wide(captured), 0, true, None);
            let mut words = [0; 20];
            words[..6].copy_from_slice(&[size[0], size[1], grid[0], grid[1], rate, options]);
            words[7] = NEAR.to_bits();
            words[8] = tangent.to_bits();
            words[13] = tangent.to_bits();
            words[18] = (-1.0f32).to_bits();
            let copied = capture.exposure.claim(|_| false).unwrap();
            encode(&list, &pass, slot, &words, Some(&capture), Some(&*copied));
            let source = D3D12_RESOURCE_STATE_COPY_SOURCE;
            list.ResourceBarrier(&[
                crate::host::transition(&outputs[0], uav, source),
                crate::host::transition(&outputs[1], uav, source),
                crate::host::transition(&inputs[8], READ, source),
                crate::host::transition(&capture.texture, READ, source),
            ]);
            list.CopyTextureRegion(&buffer_at(&read, 0, uint, size), 0, 0, 0, &texture_at(&outputs[1]), None);
            list.CopyTextureRegion(&buffer_at(&read, 2, uint, size), 0, 0, 0, &texture_at(&inputs[8]), None);
            list.CopyTextureRegion(&buffer_at(&read, 3, half, size), 0, 0, 0, &texture_at(&outputs[0]), None);
            list.CopyTextureRegion(&buffer_at(&read, 1, float, captured), 0, 0, 0, &texture_at(&capture.texture), None);
            list.Close().unwrap();
            let [gate, fence]: [ID3D12Fence; 2] =
                std::array::from_fn(|_| device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap());
            let finished = |signal: QueueFence| signal.reached(|_| fence.GetCompletedValue());
            queue.Wait(&gate, 1).unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            queue.Signal(&fence, 1).unwrap();
            copied.submitted(QueueFence { queue: crate::queues::GRAPHICS, value: 1 });
            drop(copied);
            let unfinished = capture.exposure.retire(finished);
            gate.Signal(1).unwrap();
            let end = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while fence.GetCompletedValue() == 0 {
                assert!(std::time::Instant::now() < end);
                std::thread::yield_now();
            }
            device.GetDeviceRemovedReason().unwrap();
            assert_eq!(unfinished, None, "read before the GPU wrote it");
            read.Map(0, None, Some(&mut mapped)).unwrap();
            let word_at = |plane: usize, x: usize, y: usize| {
                mapped.cast::<u8>().add(plane * PLANE + y * PITCH + x * 4).cast::<u32>().read()
            };
            let got = Resolved {
                rgb: std::array::from_fn(|y| std::array::from_fn(|x| word_at(0, x, y))),
                previous: std::array::from_fn(|y| std::array::from_fn(|x| word_at(2, x, y))),
                mirror_origin: super::super::tests::f16_to_f32(word_at(3, 0, 0) as u16),
                metres: std::array::from_fn(|y| std::array::from_fn(|x| f32::from_bits(word_at(1, x, y)))),
                marker: f32::from_bits(word_at(1, 0, H)),
                exposure: capture.exposure.retire(finished).expect("a finished sample"),
                fallbacks: if W > 2 { word_at(1, 2, H) } else { 0 },
            };
            read.Unmap(0, None);
            got
        }
    }

    fn unpack(word: u32) -> [f32; 3] {
        let quantum = 2f32.powi((word >> 27) as i32 - 24);
        std::array::from_fn(|k| ((word >> (9 * k)) & 511) as f32 * quantum)
    }

    fn luminance([r, g, b]: [f32; 3]) -> f32 {
        0.2125 * r + 0.7154 * g + 0.0721 * b
    }

    const OWNER_OFFSETS: [[usize; 2]; 4] = [[0, 0], [1, 0], [0, 1], [1, 1]];

    fn owner_word([x, y]: [usize; 2]) -> u32 {
        0x8000_0000 | (x as u32) << 24 | (y as u32) << 25
    }

    const LONE_AT: [usize; 2] = [3, 2];

    fn lone_ray(normal: [u8; 4], lone: [f32; 3], around: f32, exposure: f32) -> [[u32; 7]; 5] {
        let cells = std::array::from_fn(|y| {
            std::array::from_fn(|x| Cell {
                radiance: if [x, y] == LONE_AT { lone } else { [around; 3] },
                traced: true,
                metres: 10.,
                normal,
            })
        });
        resolve_on_d3d12(cells, exposure, true)
    }

    const ROUGH: Cell = Cell { radiance: [1.; 3], traced: true, metres: 10., normal: UP };

    fn ownership(flags: Option<[[u8; 3]; 3]>) -> Resolved<3, 3> {
        let shot = |[x, y]: [usize; 2]| Some(Shot {
            radiance: if [x, y] == [1, 1] { [9.; 3] } else { [1.; 3] },
            metres: 3.,
            owner: owner_word([0, 0]),
        });
        resolve_with_stencil([[ROUGH; 3]; 3], 1, shot, 0.025, true, flags)
    }

    fn assert_preserved(got: &Resolved<3, 3>, x: usize, y: usize) {
        assert_eq!([got.rgb[y][x], got.previous[y][x]], SENTINELS, "history at ({x},{y})");
        assert_eq!(got.metres[y][x], 0., "metres at ({x},{y})");
    }

    #[test]
    fn history_fallback_preserves_previous_and_reports_missing_rays_on_d3d12() {
        // x=0 sees the ray only in the widened ring, x=1 reaches it only
        // through the unguided retry, and x=5 must keep last frame's word.
        let mut cells = [[ROUGH; 6]];
        cells[0][0].normal = SIDEWAYS;
        cells[0][1].normal = SIDEWAYS;
        let shot = |at| (at == [2, 0]).then_some(Shot {
            radiance: [2.; 3],
            metres: -1.,
            owner: owner_word([0, 0]),
        });
        let got = resolve_rays(cells, 1, shot, 0.002, true);
        assert_eq!(got.rgb, [[pack([2.; 3]), pack([2.; 3]), pack([2.; 3]), pack([2.; 3]), pack([2.; 3]), SENTINELS[1]]]);
        assert_eq!(got.previous, [[SENTINELS[1]; 6]]);
        assert_eq!(got.metres, [[65504., 65504., 65504., 65504., 65504., 0.]]);
        assert_eq!(got.fallbacks, 1);
    }

    #[test]
    fn a_refused_history_reset_says_what_refused_it() {
        const R32G8X24_TYPELESS: u32 = 19;
        const R32_UINT: u32 = 42;
        const R16_UINT: u32 = 57;
        const DEPTH: u32 = 2;
        const UNORDERED: u32 = 4;
        const SIZE: [u32; 2] = [64, 32];
        let memory = crate::resource::Memory::zeroed(6 << 16, 1 << 16).unwrap();
        let mut page = 0;
        let mut texture = |format, flags| {
            page += 1;
            let at = memory.address() + ((page - 1) << 16);
            let made = crate::resource::texture_at_address_for_test(at, format, flags, SIZE);
            assert!(resource::host_copy(made).is_some());
            made as usize
        };
        let stencil = texture(R32G8X24_TYPELESS, DEPTH);
        let [a, b] = [(); 2].map(|()| texture(R32_UINT, UNORDERED));
        let [c, d] = [(); 2].map(|()| texture(R16_UINT, UNORDERED));
        let read_only = texture(R32_UINT, 0);
        const NO_LIST: usize = 0;
        let refused = |size, stencil, histories| unsafe { reset_history(NO_LIST, size, stencil, histories) }.unwrap_err();
        prewarm_pipelines(&crate::host::host().unwrap().device);
        assert_eq!(refused([0, 32], stencil, [a, b, 0, 0]), ResetRefusal::Extent);
        assert_eq!(refused(SIZE, 0, [a, b, 0, 0]), ResetRefusal::Stencil);
        assert_eq!(refused(SIZE, a, [a, b, 0, 0]), ResetRefusal::Stencil);
        assert_eq!(refused(SIZE, stencil, [0, b, 0, 0]), ResetRefusal::Surface);
        assert_eq!(refused(SIZE, stencil, [a, read_only, 0, 0]), ResetRefusal::Surface);
        assert_eq!(refused(SIZE, stencil, [a, b, c, 0]), ResetRefusal::Surface);
        assert_eq!(refused(SIZE, stencil, [a, a, 0, 0]), ResetRefusal::Alias);
        assert_eq!(refused(SIZE, stencil, [a, b, c, c]), ResetRefusal::Alias);
        assert_eq!(refused(SIZE, stencil, [a, b, c, d]), ResetRefusal::List);
        for texture in [stencil, a, b, c, d, read_only] {
            crate::resource::release_paging_test_texture(texture as This);
        }
    }

    #[test]
    fn a_history_recreated_since_its_last_use_is_made_for_the_reset_instead_of_refusing_it() {
        const SIZE: [u32; 2] = [64, 32];
        let memory = crate::resource::Memory::zeroed(5 << 16, 1 << 16).unwrap();
        let mut page = 0;
        let mut texture = |format: DXGI_FORMAT, flags| {
            page += 1;
            let at = memory.address() + ((page - 1) << 16);
            crate::resource::texture_at_address_for_test(at, format.0 as u32, flags, SIZE)
        };
        let stencil = texture(DXGI_FORMAT_R32G8X24_TYPELESS, 2);
        assert!(resource::host_copy(stencil).is_some());
        let histories = [DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R16_UINT]
            .map(|format| texture(format, 4));
        let ids = histories.map(|history| history as usize);
        assert!(Surface::get_many(ids).iter().all(Option::is_none), "no list has used them yet");
        prewarm_pipelines(&crate::host::host().unwrap().device);
        const NO_LIST: usize = 0;
        let refused = unsafe { reset_history(NO_LIST, SIZE, stencil as usize, ids) }.unwrap_err();
        assert_eq!(refused, ResetRefusal::List, "only the missing list is left to refuse it");
        assert!(Surface::get_many(ids).iter().all(Option::is_some));
        for texture in histories.into_iter().chain([stencil]) {
            crate::resource::release_paging_test_texture(texture);
        }
        assert!(Surface::make_many(ids).iter().all(Option::is_none), "a released texture is never made again");
    }

    #[test]
    fn a_resolve_refuses_a_recreated_previous_history_until_something_has_made_it() {
        const SIZE: [u32; 2] = [64, 32];
        const NO_LIST: usize = 0;
        let memory = crate::resource::Memory::zeroed(4 << 16, 1 << 16).unwrap();
        let mut page = 0;
        let mut texture = |format: DXGI_FORMAT, flags| {
            page += 1;
            let at = memory.address() + ((page - 1) << 16);
            crate::resource::texture_at_address_for_test(at, format.0 as u32, flags, SIZE)
        };
        let stencil = texture(DXGI_FORMAT_R32G8X24_TYPELESS, 2);
        let mirror = texture(DXGI_FORMAT_R16G16B16A16_FLOAT, 4);
        let [current, previous] = [(); 2].map(|()| texture(DXGI_FORMAT_R32_UINT, 4));
        assert!(resource::host_copy(stencil).is_some());
        prewarm_pipelines(&crate::host::host().unwrap().device);
        let textures = [mirror, current, previous].map(|texture| texture as usize);
        let made = || Surface::get_many(textures).map(|surface| surface.is_some());
        let refused = || {
            let before = UNMADE_PREVIOUS_HISTORIES.load(Relaxed);
            let writes = [mirror as usize, current as usize];
            let reads = [0, 0, 0, 0, 0, previous as usize];
            let error = resolve(NO_LIST, OpaqueResolve { size: SIZE, grid: SIZE, reads, writes }).unwrap_err();
            (error, UNMADE_PREVIOUS_HISTORIES.load(Relaxed) - before)
        };

        assert_eq!(refused(), (PREVIOUS_HISTORY_NOT_MADE, 1));
        assert_eq!(made(), [false; 3], "a refused resolve makes no copy to be read as history next");

        let histories = [current as usize, previous as usize, 0, 0];
        let reset = unsafe { reset_history(NO_LIST, SIZE, stencil as usize, histories) }.unwrap_err();
        assert_eq!(reset, ResetRefusal::List, "only the missing list is left to refuse the reset");
        assert_eq!(made(), [false, true, true]);

        assert_eq!(refused(), (Retry("missing reflection exposure texture"), 0));
        assert_eq!(made(), [true; 3], "the written surfaces are still made here");
        for texture in [stencil, mirror, current, previous] {
            crate::resource::release_paging_test_texture(texture);
        }
    }

    #[test]
    fn reset_preserves_unowned_history_and_clears_all_stats_on_d3d12() {
        use crate::test_images::{filled, read};
        let host = crate::host::host().unwrap();
        let device = &host.device;
        let pass = build_compute(device, &crate::host::compile(RESET, s!("reset"), s!("cs_5_1")).unwrap()).unwrap();
        let list = host.new_list().unwrap();
        let size = [4, 1];
        let flags = filled(host, &list, DXGI_FORMAT_R8G8_UINT, size, D3D12_RESOURCE_FLAG_NONE, READ,
            |x, _| [0, [0, 1, 4, 5][x as usize]]);
        let formats = [DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R16_UINT];
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let resource_flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let [a, b] = SENTINELS.map(|value| filled(host, &list, formats[0], size, resource_flags, uav, |_, _| value.to_le_bytes()));
        let [s0, s1] = [11u16, 99].map(|value| filled(host, &list, formats[2], size, resource_flags, uav, |_, _| value.to_le_bytes()));
        let mut lease = private_heap(device, Table::Reset).unwrap();
        let slot = lease.get();
        slot.bind(device, 0, Some(&flags), DXGI_FORMAT_R8G8_UINT, size.map(u64::from), 0, false, None);
        let outputs = [a, b, s0, s1];
        for (i, (texture, fmt)) in outputs.iter().zip(formats).enumerate() {
            slot.bind(device, i + 1, Some(texture), fmt, size.map(u64::from), 0, true, None);
        }
        encode(list.list(), &pass, slot, &[4, 1, 1], None, None);
        let images = outputs.each_ref().map(|texture| read(host, &list, texture, uav));
        list.close();
        host.execute(&[&list]);
        for (image, sentinel) in images[..2].iter().zip(SENTINELS) {
            let row = &image.texels::<4>()[0];
            assert_eq!(row.iter().copied().map(u32::from_le_bytes).collect::<Vec<_>>(), [sentinel, 0, sentinel, sentinel]);
        }
        for image in &images[2..] {
            assert_eq!(image.texels::<2>()[0], [[0; 2]; 4]);
        }
    }

    #[test]
    fn stencil_ownership_keeps_both_gi_histories_on_d3d12() {
        let got = ownership(Some([[1, 1, 1], [4, 5, 4], [1, 1, 1]]));
        for x in 0..3 {
            assert_preserved(&got, x, 1);
            assert_eq!(got.rgb[0][x], pack([1.; 3]), "borrowed GI light");
        }
    }

    #[test]
    fn stencil_ownership_keeps_sky_out_of_both_histories_and_neighbours_on_d3d12() {
        let got = ownership(Some([[1, 1, 1], [1, 0, 1], [1, 1, 1]]));
        assert_preserved(&got, 1, 1);
        assert_eq!(got.rgb[1][0], pack([1.; 3]));
    }

    #[test]
    fn stencil_ownership_accepts_ray_flags_and_excludes_untraced_neighbours_on_d3d12() {
        for flags in [1, 3] {
            let got = ownership(Some([[4, 0, 5], [0, flags, 4], [4, 0, 4]]));
            assert_eq!([got.rgb[1][1], got.previous[1][1]], [pack([9.; 3]), SENTINELS[1]]);
            assert_eq!(got.metres[1][1], 3.);
        }
    }

    #[test]
    fn stencil_ownership_gi_origin_still_writes_marker_mirror_and_exposure_on_d3d12() {
        let got = ownership(Some([[4; 3]; 3]));
        assert_preserved(&got, 0, 0);
        assert_eq!(got.marker, 1.);
        assert_eq!(got.mirror_origin, -3.);
        assert_eq!(got.exposure, 0.025);
    }

    #[test]
    fn stencil_ownership_null_srv_preserves_every_pixel_on_d3d12() {
        let got = ownership(None);
        for y in 0..3 {
            for x in 0..3 {
                assert_preserved(&got, x, y);
            }
        }
    }

    #[test]
    fn stencil_ownership_reuses_only_traced_pixels_on_d3d12() {
        let got = ownership(Some([[4, 1, 1], [1, 3, 1], [1, 1, 0]]));
        assert_preserved(&got, 0, 0);
        assert_preserved(&got, 2, 2);
        let centre = luminance(unpack(got.rgb[1][1]));
        assert!((centre - 5.0).abs() < 0.05, "one-eighth in exposed light is 5 here: {centre}");
        assert_eq!(got.previous[1][1], SENTINELS[1]);
    }

    #[test]
    fn half_rate_holes_check_the_full_resolution_ray_owner_on_d3d12() {
        let shot = |[x, _]: [usize; 2]| Some(Shot {
            radiance: if x == 0 { [16.; 3] } else { [1.; 3] },
            metres: if x == 0 { 5. } else { 9. },
            owner: owner_word([1, 1]),
        });
        let flags = Some([[1, 1, 1, 1], [1, 4, 1, 3]]);
        let got = resolve_with_stencil([[ROUGH; 4]; 2], 2, shot, 0.002, true, flags);
        assert_eq!(got.rgb[0], [pack([1.; 3]); 4]);
        assert_eq!(got.metres[0], [9.; 4]);
        assert_eq!(got.rgb[1][1], SENTINELS[0]);
        assert_eq!(got.metres[1][1], 0.);
    }

    #[test]
    fn a_half_rate_ray_prefers_the_same_surface_before_the_unguided_retry_on_d3d12() {
        const POLE: usize = 3;
        let wall = Cell { radiance: [0.; 3], traced: false, metres: 10., normal: UP };
        let poles = [
            ("nearer", Cell { metres: 5., ..wall }),
            ("turned", Cell { normal: SIDEWAYS, ..wall }),
            ("smoother", Cell { normal: HALF_POLISHED, ..wall }),
        ];
        let (bright, dim) = ([100f32; 3], [0.5f32; 3]);
        for (name, pole) in poles {
            let cells: [[Cell; 8]; 6] =
                std::array::from_fn(|_| std::array::from_fn(|x| if x == POLE { pole } else { wall }));
            for offset in OWNER_OFFSETS {
                let shot = |[x, _]: [usize; 2]| {
                    let on_pole = 2 * x + offset[0] == POLE;
                    Some(Shot {
                        radiance: if on_pole { dim } else { bright },
                        metres: if on_pole { 7. } else { 12. },
                        owner: owner_word(offset),
                    })
                };
                let got = resolve_rays(cells, 2, shot, 0.002, true);
                let pole_lit = if offset[0] == 1 { (pack(dim), 7.) } else { (pack(bright), 12.) };
                for y in 0..6 {
                    for x in 0..8 {
                        let (light, metres) = if x == POLE { pole_lit } else { (pack(bright), 12.) };
                        assert_eq!(got.rgb[y][x], light, "{name} pole, owner {offset:?}, light at ({x},{y})");
                        assert_eq!(got.metres[y][x], metres, "{name} pole, owner {offset:?}, metres at ({x},{y})");
                    }
                }
                assert_eq!(got.marker, 1., "every metre already belongs to its light");
            }
        }
    }

    #[test]
    fn a_lacquered_half_rate_hole_blends_a_hit_and_a_miss_on_d3d12() {
        let cell = Cell { normal: [230, 0, 8, 128], ..ROUGH };
        let rays = [([1f32, 1., 0.5], -1f32), ([0.5, 1., 1.], 5.)];
        let shot = |[x, _]: [usize; 2]| {
            let (radiance, metres) = rays[x % 2];
            Some(Shot { radiance, metres, owner: owner_word([0, 0]) })
        };
        let got = resolve_rays([[cell; 7]; 5], 2, shot, 0.002, true);
        let [r, g, b] = unpack(got.rgb[2][1]);
        assert!((0.5..1.0).contains(&r) && (0.5..1.0).contains(&b) && g == 1.0, "{r}, {g}, {b}");
        assert!([5.0, 65504.0].contains(&got.metres[2][1]));
    }

    #[test]
    fn a_floor_running_away_from_the_eye_keeps_its_half_rate_light_on_d3d12() {
        let light = [0.75f32, 0.5, 0.25];
        let cells: [[Cell; 8]; 8] = std::array::from_fn(|y| {
            [Cell { radiance: [0.; 3], traced: false, metres: 10. / (1. + 0.08 * y as f32), normal: UP }; 8]
        });
        for offset in OWNER_OFFSETS {
            let shot = |_: [usize; 2]| Some(Shot { radiance: light, metres: 6., owner: owner_word(offset) });
            let got = resolve_rays(cells, 2, shot, 0.002, true);
            assert_eq!(got.rgb, [[pack(light); 8]; 8], "owner {offset:?}");
            assert_eq!(got.metres, [[6.; 8]; 8], "owner {offset:?}");
        }
    }

    #[test]
    fn a_lone_bright_ray_is_bounded_in_place_and_never_lights_its_neighbours_on_d3d12() {
        let around = [0.0625; 3];
        for exposure in [0.002f32, 0.02, 1., 20.] {
            for lone in [[0f32, 80., 80.], [80.; 3]] {
                let level = |c: [f32; 3]| 1. - 1. / (1. + exposure * luminance(c));
                let ceiling = ((level(lone) + 24. * level(around)) / 25.).max(1.25 * level(around)).max(1. / 9.);
                let share = if level(lone) > ceiling {
                    ceiling / (1. - ceiling) / (exposure * luminance(lone))
                } else {
                    1.
                };
                let got = lone_ray(UP, lone, around[0], exposure);
                for (y, row) in got.into_iter().enumerate() {
                    for (x, word) in row.into_iter().enumerate() {
                        let light = if [x, y] == LONE_AT { lone.map(|v| v * share) } else { around };
                        let quantum = 2f32.powi((word >> 27) as i32 - 24);
                        for (v, want) in unpack(word).into_iter().zip(knee(light, exposure)) {
                            let near = (v - want).abs() <= 0.51 * quantum + 0.002 * want;
                            assert!(near, "({x},{y}) at {exposure}: {v} for {want}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_glint_beside_a_dark_metal_logo_never_blooms_into_a_square_on_d3d12() {
        const LOGO: Cell = Cell { radiance: [0.015625; 3], traced: true, metres: 10., normal: HALF_POLISHED };
        for glint in [[1000f32; 3], [4000., 3000., 2000.]] {
            let mut cells = [[LOGO; 7]; 5];
            cells[LONE_AT[1]][LONE_AT[0]].radiance = glint;
            let got = resolve_on_d3d12(cells, 1., true);
            let dark = pack(LOGO.radiance);
            for (y, row) in got.into_iter().enumerate() {
                for (x, word) in row.into_iter().enumerate() {
                    if [x, y] == LONE_AT {
                        let light = luminance(unpack(word));
                        assert!((0.12..=0.15).contains(&light), "glint {light}");
                    } else {
                        assert_eq!(word, dark, "the glint reached ({x},{y})");
                    }
                }
            }
        }
    }

    #[test]
    fn a_half_rate_hole_never_spreads_a_lone_glint_on_d3d12() {
        let shot = |cell: [usize; 2]| Some(Shot {
            radiance: if cell == [2, 2] { [1000.; 3] } else { [0.; 3] },
            metres: 5.,
            owner: owner_word([0, 0]),
        });
        let got = resolve_rays([[ROUGH; 10]; 10], 2, shot, 1., true);
        for (y, row) in got.rgb.into_iter().enumerate() {
            for (x, word) in row.into_iter().enumerate() {
                let light = luminance(unpack(word));
                let most = if [x, y] == [4, 4] { 0.126 } else { 0.02 };
                assert!(light <= most, "{light} at ({x},{y})");
            }
        }
    }

    #[test]
    fn an_untraced_neighbour_never_vouches_for_a_bright_ray_on_d3d12() {
        let shot = |[x, y]: [usize; 2]| Some(Shot {
            radiance: if y == 1 || [x, y] == [0, 0] { [1000.; 3] } else { [0.; 3] },
            metres: 3.,
            owner: owner_word([0, 0]),
        });
        let lit = |beside: u8| {
            let flags = Some([[1, 1, 1], [beside, 1, 1], [1, 1, 1]]);
            luminance(unpack(resolve_with_stencil([[ROUGH; 3]; 3], 1, shot, 1., true, flags).rgb[1][1]))
        };
        assert!(lit(4) < 0.65, "{}", lit(4));
        assert!(lit(1) > 1.9, "{}", lit(1));
    }

    #[test]
    fn a_lone_rough_hit_keeps_its_energy_at_low_exposure_on_d3d12() {
        let mut want = [[pack([0.; 3]); 7]; 5];
        want[LONE_AT[1]][LONE_AT[0]] = pack([9.; 3]);
        assert_eq!(lone_ray(UP, [9.; 3], 0., 0.0001), want);
    }

    #[test]
    fn a_rough_firefly_stays_below_one_eighth_in_exposed_light_on_d3d12() {
        let got = lone_ray(UP, [1000.; 3], 0., 1.);
        let peak = got.into_iter().flatten().map(|v| luminance(unpack(v))).fold(0., f32::max);
        assert!((0.12..=0.13).contains(&peak), "{peak}");
    }

    #[test]
    fn a_lacquered_floor_bounds_a_single_lamp_ray_by_its_dim_neighbors_on_d3d12() {
        let lacquer = [230, 0, 8, 128];
        let mut got = lone_ray(lacquer, [1000.; 3], 0.0, 1.0);
        let lamp = std::mem::replace(&mut got[LONE_AT[1]][LONE_AT[0]], pack([0.; 3]));
        let lamp = luminance(unpack(lamp));
        assert!((0.12..=0.14).contains(&lamp), "{lamp}");
        assert_eq!(got, [[pack([0.; 3]); 7]; 5]);
    }

    #[test]
    fn invalid_exposure_keeps_reflection_history_on_d3d12() {
        let size = [[ROUGH; 3]; 3];
        for exposure in [0.0, f32::NAN] {
            let got = resolve_on_d3d12(size, exposure, true);
            assert_eq!(got, [[SENTINELS[1]; 3]; 3]);
        }
    }

    #[test]
    fn a_bright_ray_needs_three_like_rays_beside_it_on_d3d12() {
        let [x, y] = LONE_AT;
        let peers = [
            [[x + 1, y], [x + 2, y], [x - 1, y]],
            [[x, y + 1], [x, y + 2], [x, y - 1]],
            [[x + 1, y + 1], [x + 2, y + 2], [x - 1, y - 1]],
            [[x + 1, y], [x, y + 1], [x + 1, y + 1]],
        ];
        for peers in peers {
            for beside in 0..=3 {
                let cells: [[Cell; 7]; 5] = std::array::from_fn(|y| {
                    std::array::from_fn(|x| Cell {
                        radiance: if [x, y] == LONE_AT || peers[..beside].contains(&[x, y]) { [64.; 3] } else { [0.; 3] },
                        traced: true,
                        metres: 10.,
                        normal: UP,
                    })
                });
                let light = luminance(unpack(resolve_on_d3d12(cells, 0.01, true)[y][x]));
                if beside == 3 {
                    assert!((light - 64.).abs() < 0.5, "{light} beside {peers:?}");
                } else {
                    assert!((12.0..=13.0).contains(&light), "{light} beside {:?}", &peers[..beside]);
                }
            }
        }
    }

    const SHOP: f32 = 0.02;
    const FLOOR_LIGHT: [f32; 3] = [0.5; 3];
    const LAMP_LIGHT: [f32; 3] = [1248.; 3];

    fn shop_floor(lamp: impl Fn([usize; 2]) -> bool) -> [[Cell; 32]; 15] {
        std::array::from_fn(|y| {
            std::array::from_fn(|x| Cell {
                radiance: if lamp([x, y]) { LAMP_LIGHT } else { FLOOR_LIGHT },
                traced: true,
                metres: 10.,
                normal: [230, 0, 8, 128],
            })
        })
    }

    fn exposed(word: u32) -> f32 {
        SHOP * luminance(unpack(word))
    }

    #[test]
    fn lone_and_paired_lamp_hits_on_a_shop_floor_are_dimmed_in_place_on_d3d12() {
        const PARTNERS: [[isize; 2]; 10] =
            [[0, 0], [1, 0], [0, 1], [1, 1], [-1, 1], [2, 0], [0, 2], [2, 1], [1, 2], [2, 2]];
        let hits: Vec<[usize; 2]> = (0..15)
            .flat_map(|i| {
                let first = [3 + 6 * (i % 5), 2 + 5 * (i / 5)];
                let partner = PARTNERS[i % PARTNERS.len()];
                [first, std::array::from_fn(|axis| first[axis].strict_add_signed(partner[axis]))]
            })
            .collect();
        let got = resolve_on_d3d12(shop_floor(|at| hits.contains(&at)), SHOP, true);
        let mut specks = 0;
        for (y, row) in got.into_iter().enumerate() {
            for (x, word) in row.into_iter().enumerate() {
                if hits.contains(&[x, y]) {
                    specks += usize::from(exposed(word) > 0.15);
                } else {
                    assert_eq!(word, pack(FLOOR_LIGHT), "a lamp hit reached ({x},{y})");
                }
            }
        }
        println!("specks {specks} of {}", hits.iter().collect::<std::collections::HashSet<_>>().len());
        assert_eq!(specks, 0);
    }

    #[test]
    fn scattered_lamp_hits_on_a_shop_floor_rarely_stay_bright_on_d3d12() {
        let mut counted = Vec::new();
        for (percent, most) in [(1, 0.01), (2, 0.03), (4, 0.12)] {
            let (mut hits, mut specks, mut light) = (0, 0, 0.);
            for frame in 0..8u32 {
                let lamp = |[x, y]: [usize; 2]| {
                    let mut h = (x as u32 + 32 * y as u32 + 480 * frame + 1).wrapping_mul(0x9E37_79B1);
                    h = (h ^ h >> 15).wrapping_mul(0x85EB_CA77);
                    h = (h ^ h >> 13).wrapping_mul(0xC2B2_AE3D);
                    (h ^ h >> 16) % 100 < percent
                };
                let got = resolve_on_d3d12(shop_floor(lamp), SHOP, true);
                for (y, row) in got.into_iter().enumerate() {
                    for (x, word) in row.into_iter().enumerate() {
                        light += exposed(word) / 3840.;
                        if lamp([x, y]) {
                            hits += 1;
                            specks += usize::from(exposed(word) > 0.5);
                        } else {
                            assert_eq!(word, pack(FLOOR_LIGHT), "a lamp hit reached ({x},{y})");
                        }
                    }
                }
            }
            println!("{percent}%: {specks} specks of {hits} lamp hits, mean exposed light {light:.4}");
            counted.push((percent, specks, hits, specks as f32 <= most * hits as f32));
        }
        assert!(counted.iter().all(|&(.., few)| few), "{counted:?}");
    }

    #[test]
    fn a_sharp_reflection_on_a_shop_floor_keeps_every_pixel_on_d3d12() {
        const SHAPES: [&str; 15] = [
            "................................",
            "..#########....##...........####",
            "..#.......#....##..........#####",
            "..#.......#...............######",
            "..#.......#..............#######",
            "..#.......#...##........########",
            "..#.......#..####......#########",
            "..#########.######....##########",
            "...........########..###########",
            "................................",
            "................................",
            "################################",
            "################################",
            "................................",
            "................................",
        ];
        let lamp = |[x, y]: [usize; 2]| SHAPES[y].as_bytes()[x] == b'#';
        let got = resolve_on_d3d12(shop_floor(lamp), SHOP, true);
        let bright = pack(knee(LAMP_LIGHT, SHOP));
        let mut changed = Vec::new();
        for (y, row) in got.into_iter().enumerate() {
            for (x, word) in row.into_iter().enumerate() {
                if word != if lamp([x, y]) { bright } else { pack(FLOOR_LIGHT) } {
                    changed.push(([x, y], exposed(word)));
                }
            }
        }
        assert!(changed.is_empty(), "{changed:?}");
    }

    #[test]
    fn a_rough_pixel_alone_on_its_surface_keeps_its_light_before_a_black_background_on_d3d12() {
        let wall = Cell { radiance: [0.; 3], traced: true, metres: 10., normal: UP };
        let lit = Cell { radiance: [64f32, 48., 32.], ..wall };
        for (name, wire) in [("nearer", Cell { metres: 5., ..lit }), ("turned", Cell { normal: SIDEWAYS, ..lit })] {
            for exposure in [0.002f32, 1.] {
                let mut cells = [[wall; 7]; 5];
                cells[LONE_AT[1]][LONE_AT[0]] = wire;
                let mut want = cells.map(|row| row.map(|cell| pack(cell.radiance)));
                want[LONE_AT[1]][LONE_AT[0]] = pack(knee(wire.radiance, exposure));
                assert_eq!(resolve_on_d3d12(cells, exposure, true), want, "{name} at {exposure}");
            }
        }
    }

    #[test]
    fn a_lone_highlight_stays_whole_on_a_mirror_on_d3d12() {
        let lone = [0f32, 80., 80.];
        let nearly = [236, 0, 8, 128];
        for exposure in [0.002f32, 20.] {
            for normal in [POLISHED, nearly] {
                let [r, g, b] = unpack(lone_ray(normal, lone, 0.0625, exposure)[LONE_AT[1]][LONE_AT[0]]);
                let want = knee(lone, exposure);
                for (got, want) in [r, g, b].into_iter().zip(want) {
                    assert!((got - want).abs() <= 0.01 * want, "{got} for {want} at {exposure}");
                }
            }
        }
    }

    #[test]
    fn a_mirror_highlight_stays_crisp_through_a_narrow_view_on_d3d12() {
        let cells: [[Cell; 7]; 5] = std::array::from_fn(|y| {
            std::array::from_fn(|x| Cell {
                radiance: if [x, y] == LONE_AT { [80.; 3] } else { [0.0625; 3] },
                traced: true,
                metres: 10.,
                normal: POLISHED,
            })
        });
        let shot = |[x, y]: [usize; 2]| {
            Some(Shot { radiance: cells[y][x].radiance, metres: -1., owner: owner_word([0, 0]) })
        };
        let got = resolve_seen(cells, 1, shot, 1., resolve_options(true, true), Some([[1; 7]; 5]), 0.001);
        assert_eq!(got.rgb, cells.map(|row| row.map(|cell| pack(knee(cell.radiance, 1.)))));
    }

    #[test]
    fn a_uniform_rough_patch_keeps_its_light_and_its_edge_on_d3d12() {
        let bright = [64f32, 48., 32.];
        let cells: [[Cell; 6]; 5] = std::array::from_fn(|y| {
            std::array::from_fn(|x| Cell {
                radiance: if (2..5).contains(&x) && (1..4).contains(&y) { bright } else { [0.0625; 3] },
                traced: true,
                metres: 10.,
                normal: UP,
            })
        });
        let got = resolve_on_d3d12(cells, 0.002, true);
        assert_eq!(got, cells.map(|row| row.map(|cell| pack(cell.radiance))));
    }

    #[test]
    fn unguided_half_rate_uses_one_ray_and_only_marks_owners_on_d3d12() {
        const AROUND: f32 = 0.0625;
        let cell = Cell { radiance: [0.; 3], traced: false, metres: 10., normal: UP };
        let lone = [64f32; 3];
        for offset in OWNER_OFFSETS {
            let shot = |at: [usize; 2]| {
                let radiance = if at == [1, 1] { lone } else { [AROUND; 3] };
                Some(Shot { radiance, metres: 9., owner: owner_word(offset) })
            };
            let got = resolve_rays([[cell; 8]; 6], 2, shot, 0.002, false);
            assert_eq!(got.marker, 2.);
            for y in 0..6 {
                for x in 0..8 {
                    let owned = [x % 2, y % 2] == offset;
                    assert_eq!(got.metres[y][x], if owned { 9. } else { 0. }, "owner {offset:?} at ({x},{y})");
                    let at = [2 + offset[0], 2 + offset[1]];
                    let distance = |a: usize, b: usize| a.abs_diff(x).pow(2) + b.abs_diff(y).pow(2);
                    let closest = (0..4).flat_map(|i| (0..3).map(move |j| {
                        distance(2 * i + offset[0], 2 * j + offset[1])
                    })).min().unwrap();
                    let light = got.rgb[y][x];
                    if [x, y] == at {
                        assert_eq!(light, pack(lone));
                    } else if distance(at[0], at[1]) == closest {
                        assert!([pack(lone), pack([AROUND; 3])].contains(&light));
                    } else {
                        assert_eq!(light, pack([AROUND; 3]));
                    }
                }
            }
        }
    }

    #[test]
    fn the_exposure_a_resolve_read_comes_back_for_the_exit_report_on_d3d12() {
        let cell = Cell { radiance: [1.; 3], traced: true, metres: 10., normal: UP };
        let shot = |_: [usize; 2]| Some(Shot { radiance: [1.; 3], metres: 3., owner: 0x8000_0000 });
        for exposure in [0.002f32, 20.] {
            let got = resolve_rays([[cell; 2]; 2], 1, shot, exposure, true);
            assert_eq!(got.exposure, exposure);
        }
    }

    #[test]
    fn an_exposure_is_read_only_after_its_own_signal_completes_and_its_list_lets_go() {
        let ring = ExposureRing::new(&crate::host::test_device()).unwrap();
        let write = |slot: &ExposureSlot, value: f32| unsafe {
            ((ring.mapped + slot.offset) as *mut f32).write_volatile(value)
        };
        let done = |completed: u64| move |signal: QueueFence| signal.reached(|_| completed);
        let signal = |value| QueueFence { queue: crate::queues::GRAPHICS, value };

        let first = ring.claim(done(0)).unwrap();
        let second = ring.claim(done(0)).unwrap();
        assert_ne!(first.offset, second.offset);
        write(&first, 1.5);
        write(&second, 2.5);
        first.submitted(signal(1));
        second.submitted(signal(2));
        assert_eq!(ring.retire(done(2)), None, "their lists still hold both");
        let first_at = first.offset;
        drop((first, second));
        assert_eq!(ring.retire(done(0)), None, "neither has finished");
        assert_eq!(ring.retire(done(u64::MAX)), None, "a lost device finishes nothing");
        assert_eq!(ring.retire(done(1)), Some(1.5), "only the first has finished");
        assert_eq!(ring.retire(done(1)), None, "a sample is told once");

        let held: Vec<_> = std::iter::from_fn(|| ring.claim(done(1))).collect();
        assert_eq!(held.len(), EXPOSURE_SLOTS - 1, "the second is still being written");
        assert!(held.iter().any(|slot| slot.offset == first_at));
        assert_ne!(last_exposure(), 2.5, "the exit report would name an unfinished sample");
        drop(ring.claim(done(2)).unwrap());
        assert_eq!(last_exposure(), 2.5);

        let mut held = held.into_iter();
        let [late, unsent, unsignalled] = std::array::from_fn(|_| held.next().unwrap());
        write(&late, 3.5);
        write(&unsent, 4.5);
        write(&unsignalled, 5.5);
        late.submitted(signal(1));
        unsignalled.submitted(signal(0));
        drop((late, unsent, unsignalled));
        assert_eq!(ring.retire(done(2)), None, "older, never sent and never signalled samples stay untold");
        let free: Vec<_> = std::iter::from_fn(|| ring.claim(done(2))).collect();
        assert_eq!(free.len(), 4);
        assert_eq!(last_exposure(), 2.5);
    }

    #[test]
    fn saturated_reflections_keep_their_hue_below_twice_the_exposure_on_d3d12() {
        for exposure in [0.5f32, 1., 4.] {
            let cells = [32f32, 0.5].map(|level| {
                HUES.map(|hue| Cell {
                    radiance: hue.map(|v| v * level / exposure),
                    traced: true,
                    metres: 10.,
                    normal: POLISHED,
                })
            });
            let got = resolve_on_d3d12(cells, exposure, true);
            for (row, level) in got.into_iter().zip([32f32, 0.5]) {
                for (word, hue) in row.into_iter().zip(HUES) {
                    let want = knee(hue.map(|v| v * level / exposure), exposure);
                    let quantum = 2f32.powi((word >> 27) as i32 - 24);
                    for (k, want) in want.into_iter().enumerate() {
                        let channel = ((word >> (9 * k)) & 511) as f32 * quantum;
                        assert!(channel * exposure <= 2., "{hue:?} at {level}: {channel}");
                        assert!((channel - want).abs() <= 0.51 * quantum, "{hue:?} at {level}: {channel} for {want}");
                    }
                }
            }
        }
    }

    #[test]
    fn exposure_knee_off_preserves_exposed_peaks_and_hue_on_d3d12() {
        let peaks = [0.5f32, 1., 2., 16., 48., 1000.];
        let hue = [1., 0.5, 0.25];
        for exposure in [0.125f32, 1., 4.] {
            let cells = [peaks.map(|peak| Cell {
                radiance: hue.map(|share| share * peak / exposure),
                traced: true,
                metres: 3.,
                normal: POLISHED,
            })];
            let shot = |[x, y]: [usize; 2]| Some(Shot {
                radiance: cells[y][x].radiance,
                metres: 3.,
                owner: 0x8000_0000,
            });
            let options = resolve_options(false, false);
            let got = resolve_seen(cells, 1, shot, exposure, options, Some([[1; 6]]), 0.001);
            for (word, expected) in got.rgb[0].into_iter().zip(peaks) {
                let quantum = 2f32.powi((word >> 27) as i32 - 24) * exposure;
                let channels = unpack(word).map(|channel| channel * exposure);
                for (channel, share) in channels.into_iter().zip(hue) {
                    assert!((channel - expected * share).abs() <= quantum, "{channels:?} for peak {expected} at {exposure}");
                    assert!((channel - channels[0] * share).abs() <= quantum, "{channels:?} changed hue");
                }
            }
        }
    }

    #[test]
    fn a_bright_neighbour_fills_an_edge_hole_when_no_matching_ray_exists_on_d3d12() {
        let wall = Cell { radiance: [1., 0.5, 0.25], traced: true, metres: 10., normal: UP };
        let wall_hole = Cell { radiance: [0.; 3], traced: false, ..wall };
        let sign_hole = Cell { metres: 5., ..wall_hole };
        let turned_hole = Cell { normal: SIDEWAYS, ..wall_hole };
        let nearly_level_hole = Cell { metres: 10.2, ..wall_hole };
        let cells = [
            [wall, wall_hole, sign_hole, wall],
            [wall, turned_hole, nearly_level_hole, wall_hole],
        ];
        let lit = pack(wall.radiance);
        let guided = resolve_on_d3d12(cells, 1., true);
        assert_eq!(guided, [[lit; 4]; 2]);
    }

    #[test]
    fn owner_offsets_sky_and_untraced_are_distinct() {
        assert_eq!(stride([17, 15], [9, 8]), Some(2));
        assert_eq!(stride([17, 15], [17, 15]), Some(1));
        assert_eq!(stride([17, 15], [8, 8]), None);
        let metres = |word: u32, p: u32, d: f32| {
            if word == u32::MAX
                || word & 0x20000000 != 0
                || (word >> 24) & 3 != p
                || !d.is_finite()
                || d == 0.
            {
                0.
            } else if d < 0. || d >= 10000. {
                65504.
            } else {
                d
            }
        };
        for offset in 0..4 {
            let word = 0x80000000 | (offset << 24);
            assert_eq!(metres(word, offset, -1.), 65504.);
            assert_eq!(metres(word, offset, 10000.), 65504.);
            assert_eq!(metres(word, offset, 5.), 5.);
            assert_eq!(metres(word, offset ^ 1, 5.), 0.);
            assert_eq!(metres(word, offset, f32::NAN), 0.);
            assert_eq!(metres(word | 0x20000000, offset, -1.), 0.);
        }
    }
    #[test]
    fn direct_order_pairs_evaluate_recorded_first_and_reconstructs_fill_on_d3d12() {
        use std::time::{Duration, Instant};
        // Two independent lists. The consumer is closed before recording
        // any uploads or producer dispatches. Only queue order connects them.
        unsafe {
            let device = crate::host::test_device();
            prewarm_pipelines(&device);
            let reset = pipeline(true).unwrap();
            let raw = pipeline(false).unwrap();
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
                .unwrap();
            let make = || {
                let a: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .unwrap();
                let l: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, None)
                    .unwrap();
                (a, l)
            };
            let (_ea, eval) = make();
            let (_pa, producer) = make();
            let buffer = |heap, state| {
                let mut out: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: heap,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: 8192,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: DXGI_SAMPLE_DESC {
                                Count: 1,
                                Quality: 0,
                            },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut out,
                    )
                    .unwrap();
                out.unwrap()
            };
            let upload = buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let read = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let loc = |tex: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(tex),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            let buf = |buffer: &ID3D12Resource, offset: u64, tex: &ID3D12Resource| {
                let d = tex.GetDesc();
                D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(buffer),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: offset,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: if d.Format == DXGI_FORMAT_R32_TYPELESS { DXGI_FORMAT_R32_UINT } else { d.Format },
                                Width: d.Width as u32,
                                Height: d.Height,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                }
            };
            let size = [8, 4];
            let ray = [4, 2];
            let f = DXGI_FORMAT_R32_FLOAT;
            let u = DXGI_FORMAT_R32_UINT;
            let h = DXGI_FORMAT_R16G16B16A16_FLOAT;
            let r = DXGI_FORMAT_R11G11B10_FLOAT;
            let tex = |dims, fmt| output_as(&device, dims, fmt).unwrap();
            let inputs = [
                tex(ray, r),
                tex(ray, f),
                tex(ray, u),
                tex(ray, u),
                tex(size, f),
                tex(size, DXGI_FORMAT_R8G8_UINT),
            ];
            let outputs = [tex(size, h), tex(size, u), tex(size, u)];
            let decoded = tex(size, DXGI_FORMAT_R16_FLOAT);
            let capture = capture_target(&device, size).unwrap();
            let mut eval_lease = private_heap(
                &device,
                Table::Decode {
                    wet: false,
                    output: 1,
                },
            )
            .unwrap();
            let es = eval_lease.get();
            for i in 0..3 {
                es.bind(&device, i, None, h, [0; 2], 0, false, None);
                es.bind(&device, 7 + i, None, h, [0; 2], 0, true, None);
            }
            es.bind(
                &device,
                3,
                Some(&capture.texture),
                f,
                [8, 5],
                0,
                false,
                Some(identity(&capture)),
            );
            es.bind(&device, 4, Some(&inputs[4]), f, [8, 4], 0, false, None);
            es.bind(
                &device,
                10,
                Some(&decoded),
                DXGI_FORMAT_R16_FLOAT,
                [8, 4],
                0,
                true,
                None,
            );
            capture.bind_marker(&device, es);
            let decode = build_pass_for_device(&device, 0.).unwrap();
            let mut words = [0u32; 20];
            words[..3].copy_from_slice(&[8, 4, 1 | 2 | 4 | 64 | 256]);
            for at in [8, 11, 13, 15, 18] {
                words[at] = 1.0f32.to_bits();
            }
            let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            let transition = crate::host::transition;
            eval.ResourceBarrier(&[transition(&decoded, READ, uav)]);
            encode(&eval, &decode, es, &words, None, None);
            capture.clear_marker(&eval, es);
            let copy = |tex: &ID3D12Resource, state, offset| {
                eval.ResourceBarrier(&[transition(tex, state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                eval.CopyTextureRegion(&buf(&read, offset, tex), 0, 0, 0, &loc(tex), None);
                eval.ResourceBarrier(&[transition(tex, D3D12_RESOURCE_STATE_COPY_SOURCE, state)]);
            };
            copy(&decoded, uav, 0);
            for (i, t) in outputs.iter().enumerate() {
                copy(t, if i == 2 { READ } else { uav }, 1024 + i as u64 * 1024);
            }
            copy(&capture.texture, READ, 4096);
            let mut reset_lease = private_heap(&device, Table::Reset).unwrap();
            reset_lease.get().bind(&device, 0, Some(&inputs[5]), DXGI_FORMAT_R8G8_UINT, [8, 4], 0, false, None);
            eval.ResourceBarrier(&[transition(&outputs[2], READ, uav)]);
            for i in 0..4 {
                let fmt = if i < 2 { u } else { DXGI_FORMAT_R16_UINT };
                reset_lease
                    .get()
                    .bind(&device, i + 1, outputs.get(i + 1), fmt, [8, 4], 0, true, None);
            }
            encode(&eval, reset, reset_lease.get(), &[8, 4, 0], None, None);
            copy(&outputs[1], uav, 5632);
            copy(&outputs[2], uav, 6656);
            eval.Close().unwrap();

            let hit = capture_target(&device, size).unwrap();
            assert!(Arc::ptr_eq(&hit, &capture));
            let mut lease = private_heap(&device, Table::Resolve(0)).unwrap();
            let slot = lease.get();
            slot.bind(&device, DEPTH_READ, None, f, [0; 2], 0, false, None);
            slot.bind(&device, NORMAL_READ, None, DXGI_FORMAT_R8G8B8A8_UNORM, [0; 2], 0, false, None);
            let mut ptr = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut ptr)).unwrap();
            let one = 0x3c0 | (0x3c0 << 11) | (0x1e0 << 22);
            let vector = (16u32 << 27) | 257 | (128 << 9) | (65 << 18);
            let owners = [
                0x80000000u32,
                0x81000000,
                0x82000000,
                0x83000000,
                0xa0000000,
                u32::MAX,
                0,
                0x80000000,
            ];
            for (i, t) in inputs.iter().enumerate() {
                let fmt = [r, f, u, u, f, DXGI_FORMAT_R8G8_UINT][i];
                let [w, height] = if i >= 4 { size } else { ray };
                for y in 0..height as usize {
                    for x in 0..w as usize {
                        let k = y * w as usize + x;
                        let word = match i {
                            0 => {
                                if k == 4 || k == 5 {
                                    0
                                } else {
                                    one
                                }
                            }
                            1 => {
                                if k == 7 {
                                    (-1f32).to_bits()
                                } else {
                                    (2. + k as f32).to_bits()
                                }
                            }
                            2 => owners[k],
                            3 => vector,
                            4 => 1f32.to_bits(),
                            _ => 0x0100_0100, // two R8G8_UINT stencil texels
                        };
                        ptr.cast::<u32>().add(i * 256 + y * 64 + x).write(word);
                    }
                }
                producer.ResourceBarrier(&[transition(t, READ, D3D12_RESOURCE_STATE_COPY_DEST)]);
                producer.CopyTextureRegion(
                    &loc(t),
                    0,
                    0,
                    0,
                    &buf(&upload, 1024 * i as u64, t),
                    None,
                );
                producer.ResourceBarrier(&[transition(t, D3D12_RESOURCE_STATE_COPY_DEST, READ)]);
                slot.bind(
                    &device,
                    if i == 5 { STENCIL_READ } else { i },
                    Some(t),
                    fmt,
                    [w as u64, height as u64],
                    0,
                    false,
                    None,
                );
            }
            upload.Unmap(0, None);
            for (i, t) in outputs[..2].iter().enumerate() {
                producer.ResourceBarrier(&[transition(t, READ, uav)]);
                slot.bind(&device, RESOLVE_READS + i, Some(t), [h, u][i], [8, 4], 0, true, None);
            }
            slot.bind(&device, 8, Some(&outputs[2]), u, [8, 4], 0, false, None);
            slot.bind(
                &device,
                CAPTURE_VIEW,
                Some(&hit.texture),
                u,
                [8, 5],
                0,
                true,
                Some(identity(&hit)),
            );
            let count = slot.creations;
            for (i, t) in inputs.iter().enumerate() {
                let dims = if i >= 4 { [8, 4] } else { [4, 2] };
                slot.bind(
                    &device,
                    if i == 5 { STENCIL_READ } else { i },
                    Some(t),
                    [r, f, u, u, f, DXGI_FORMAT_R8G8_UINT][i],
                    dims,
                    0,
                    false,
                    None,
                );
            }
            for (i, t) in outputs[..2].iter().enumerate() {
                slot.bind(&device, RESOLVE_READS + i, Some(t), [h, u][i], [8, 4], 0, true, None);
            }
            slot.bind(
                &device,
                CAPTURE_VIEW,
                Some(&hit.texture),
                u,
                [8, 5],
                0,
                true,
                Some(identity(&hit)),
            );
            assert_eq!(slot.creations, count, "stable pass recreated views");
            encode(&producer, raw, slot, &[8, 4, 4, 2, 2, 0, 0], Some(&hit), None);
            producer.Close().unwrap();
            queue
                .ExecuteCommandLists(&[Some(producer.cast().unwrap()), Some(eval.cast().unwrap())]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            let end = Instant::now() + Duration::from_secs(5);
            while fence.GetCompletedValue() == 0 {
                assert!(Instant::now() < end);
                std::thread::yield_now();
            }
            device.GetDeviceRemovedReason().unwrap();
            read.Map(0, None, Some(&mut ptr)).unwrap();
            let word = |offset: usize, x: usize, y: usize| {
                ptr.cast::<u8>()
                    .add(offset + y * 256 + x * 4)
                    .cast::<u32>()
                    .read()
            };
            let half = |offset: usize, x: usize, y: usize| {
                ptr.cast::<u8>()
                    .add(offset + y * 256 + x * 2)
                    .cast::<u16>()
                    .read()
            };
            for y in 0..4 {
                for x in 0..8 {
                    assert_eq!(
                        word(2048, x, y),
                        pack([1.; 3]),
                        "packed or fill at ({x},{y})"
                    );
                    assert_eq!(word(3072, x, y), 0, "previous was read-only");
                    assert_eq!(word(5632, x, y) | word(6656, x, y), 0, "reset");
                    let expected = match (x, y) {
                        (0, 0) => 2.,
                        (3, 0) => 3.,
                        (4, 1) => 4.,
                        (7, 1) => 5.,
                        (4, 2) => 8.,
                        (6, 2) => 65504.,
                        _ => 0.,
                    };
                    assert_eq!(
                        f32::from_bits(word(4096, x, y)),
                        expected,
                        "capture ({x},{y})"
                    );
                    assert_eq!(
                        super::super::tests::f16_to_f32(half(0, x, y)),
                        expected,
                        "decode ({x},{y})"
                    );
                }
            }
            assert_eq!(word(4096, 0, 4), 0, "validity marker consumed");
            // -2 metres, signed vector (-1,+0.5,-0.25).
            assert_eq!(
                [0, 1, 2, 3].map(|x| half(1024, x, 0)),
                [0xc000, 0xbc00, 0x3800, 0xb400]
            );
            read.Unmap(0, None);
            clear_captures();
        }
    }

    #[test]
    fn lease_reuses_only_live_views_and_distinguishes_subresources() {
        let owner = Arc::new(42u32);
        let key = ViewKey {
            resource: 1,
            format: DXGI_FORMAT_R32_FLOAT,
            extent: [32, 17],
            plane: 0,
            uav: false,
        };
        let cached = CachedView {
            key,
            owner: Some(identity(&owner)),
            _bare: None,
        };
        assert!(cached.matches(key));
        for changed in [
            ViewKey { resource: 2, ..key },
            ViewKey {
                format: DXGI_FORMAT_R32_UINT,
                ..key
            },
            ViewKey {
                extent: [32, 18],
                ..key
            },
            ViewKey {
                extent: [31, 17],
                ..key
            },
            ViewKey { plane: 1, ..key },
            ViewKey { uav: true, ..key },
        ] {
            assert!(!cached.matches(changed));
        }
        drop(owner);
        assert!(
            !cached.matches(key),
            "a recycled COM address must invalidate the view"
        );
    }

    #[test]
    fn direct_token_only_consumes_a_submitted_producer() {
        let mut t = PerRenderGuideToken::default();
        let eval = |t: &mut PerRenderGuideToken| t.submitted_hit(HitOp::Decode);
        let produce = |t: &mut PerRenderGuideToken| t.submitted_hit(HitOp::Produce);
        assert_eq!(produce(&mut t), None);
        assert_eq!(eval(&mut t), Some(true));
        assert_eq!(eval(&mut t), Some(false));
        produce(&mut t);
        t.submitted_hit(HitOp::Pt);
        assert_eq!(eval(&mut t), Some(false));
    }
}
