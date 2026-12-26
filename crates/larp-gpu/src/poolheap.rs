//! The title's alias pool on the host: its resources' host copies share
//! memory where the title has them share physical pages.
//!
//! The title's render targets, the other textures its passes write and its
//! pass-lifetime buffers lie in one reservation, the alias pool, whose
//! address pages show few physical pages: resources whose passes do not
//! overlap are given the same pages.
//! A drive as a Series S had 1,739 MiB of addresses over 360 MiB of pages.
//! A host copy of memory of its own for each resource holds what the
//! addresses come to, not what the pages do: 1,072 MiB for the 530
//! resources used in one run, 1,645 for all 644.
//!
//! Here the pool's resources are placed in one heap, and two of them
//! overlap in it only if the title has them share a physical page. That
//! restriction is what makes the title's own records enough: the title
//! takes a resource into use by a barrier from the undefined layout, with
//! the discard flag or a clear behind it for a texture, and at that barrier
//! puts every resource that shares a page with it back to undefined
//! (`crate::barriers` passes them unchanged), which is what D3D12 asks of
//! resources that share memory. Two resources the title does not have
//! share get no such barriers between them, however far apart their passes
//! are, so they never overlap here. The title's pages cannot be followed
//! page by page: it gives a resource pages that are not next to each
//! other, and a placed resource is one range of its heap. So the layer
//! packs them itself under the restriction, which came to 387 MiB for
//! those 530 resources and 476 for the 644.
//!
//! **The members** are the title's objects at addresses in the pool
//! ([`member`], at `crate::resource` `create_at_address`; [`gone`] at their
//! end). The title places the pool and creates every object of it before
//! any is used, at start-up and again at a frame reset, where it frees the
//! reservation and takes a new one.
//!
//! **The layout** of a reservation is made at the first host copy asked
//! for in it ([`texture`], [`buffer`]): each member's size and alignment
//! from the device, the physical pages under it from `larp_hle`
//! (`crate::regions::pool_pages`), the members packed largest first at the
//! lowest offset where everything they would overlap shares a page with
//! them, and a heap of what that comes to. A host whose heaps hold one kind
//! of resource gets a heap for targets, one for other textures and one for
//! buffers. A member made after the layout, or whose description is not
//! the one laid out, gets memory of its own as before (counted).
//!
//! A placed resource holds its heap (private data), so the heap of a layout
//! the title has replaced goes with the last resource in it. The title
//! releases its members before it places the pool again, but a view slot
//! keeps what it shows until something looks at the slot, and the title need
//! not write it again: so a replaced layout is kept here ([`Replaced`]) while
//! a submission has the slots that still show a resource in its heaps made
//! again from their records (`crate::host` `let_replaced_pools_go`), and
//! until nothing is placed in them.
//!
//! Sharing is for a card that has no room for a host copy each
//! (`crate::cardmem::share_pool`); with room, nothing here is used.
//!
//! The memory of a texture taken into use holds what the member before it
//! left: `crate::barriers` gives it zeros where the title's shaders may read
//! it unwritten.
//!
//! Lock order: [`STATE`] is taken under a texture's own lock
//! (`crate::resource` `hosted`); a buffer's copy asks for its place with no
//! lock of `crate::shadow`'s held. Under it only the reservations' lock
//! (`crate::regions`) is taken, and `larp_hle`'s table of pages is
//! asked without waiting for it. A place is fixed per member and nothing
//! is reserved by asking: a copy made and let go unused (another thread's
//! was stored first) leaves nothing behind.
//! A submission takes it for its look at the replaced layouts with only its
//! own lock held, and never while it looks at or makes slots.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst},
};
use std::sync::{Arc, Mutex, Weak};

use windows::core::{GUID, HRESULT, IUnknown, IUnknown_Vtbl, Interface};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_HEAP_TIER_2,
    D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, D3D12_TILE_MAPPING_FLAG_NONE, D3D12_TILE_REGION_SIZE,
    D3D12_TILED_RESOURCE_COORDINATE, D3D12_TILED_RESOURCES_TIER_2, D3D12_TILED_RESOURCES_TIER_3, ID3D12Heap, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_TYPELESS, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8G8B8A8_TYPELESS,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R11G11B10_FLOAT,
    DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_R32G32B32A32_FLOAT,
};

const PAGE: usize = 64 << 10;

/// A title object at an address of the pool.
struct Member {
    /// The title object that owns this registration until its final release.
    object: usize,
    /// The end of its title memory.
    end: usize,
    /// Its host copy's description (a buffer's: its bytes on 64 KiB), and
    /// the formats a texture's host copy is made castable to
    /// (`crate::formatviews::casts_for`).
    desc: D3D12_RESOURCE_DESC,
    casts: Box<[u32]>,
    reflection_target: bool,
}

/// Where a member's host copy lies.
struct Place {
    object: usize,
    heap: usize,
    offset: u64,
    desc: D3D12_RESOURCE_DESC,
    tiles: Option<TileMap>,
    seat: usize,
}

#[derive(Clone)]
pub(crate) struct TileMap {
    tiles: Arc<[u32]>,
    exact: bool,
}

impl TileMap {
    fn takes(&self, count: u32) -> bool {
        let laid = self.tiles.len();
        count != 0 && if self.exact { count as usize == laid } else { count as usize <= laid }
    }
}

pub(crate) enum Where {
    Placed(ID3D12Heap, u64),
    Tiled(ID3D12Heap, TileMap),
}

/// A reservation's layout.
struct Layout {
    range: (usize, usize),
    /// Which placement of the pool it is of
    /// (`crate::regions::pool_placements`).
    placement: u64,
    heaps: Vec<ID3D12Heap>,
    places: HashMap<usize, Place>,
    heap_bytes: u64,
    own_bytes: u64,
    lifetimes: Vec<HeapLifetime>,
    tenants: Arc<Tenants>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Tenure {
    Own,
    Foreign,
    Unknown,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Unused,
    Own,
    Lost,
}

impl From<Part> for Tenure {
    fn from(part: Part) -> Self {
        match part {
            Part::Unused => Self::Unknown,
            Part::Own => Self::Own,
            Part::Lost => Self::Foreign,
        }
    }
}

impl Tenure {
    fn of_all(parts: impl Iterator<Item = Self>) -> Self {
        parts.reduce(|a, b| if a == b { a } else { Self::Unknown }).unwrap_or(Self::Unknown)
    }
}

struct Claim {
    turn: u64,
    list: u64,
    alive: Weak<()>,
    sub: [u32; 6],
    layout: u32,
    judged: Tenure,
}

#[derive(Default)]
struct Occupancy {
    parts: Vec<Part>,
    claims: Vec<Claim>,
}

struct Seat {
    rivals: Box<[usize]>,
    beside_buffer: bool,
    waiting: AtomicU32,
    settled: AtomicBool,
    evicted: AtomicBool,
    doubted: AtomicBool,
    occupancy: Mutex<Occupancy>,
}

impl Seat {
    fn occupancy(&self) -> std::sync::MutexGuard<'_, Occupancy> {
        self.occupancy.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn live_claims(&self) -> std::sync::MutexGuard<'_, Occupancy> {
        let mut occupancy = self.occupancy();
        occupancy.claims.retain(|claim| claim.alive.strong_count() != 0);
        self.waiting.store(occupancy.claims.len() as u32, SeqCst);
        occupancy
    }

    fn evict(&self) {
        if self.evicted.load(Acquire) {
            return;
        }
        let mut occupancy = self.occupancy();
        occupancy.parts.fill(Part::Lost);
        self.evicted.store(true, Release);
        self.settled.store(false, Release);
    }
}

pub(crate) struct Tenants {
    seats: Box<[Seat]>,
    turn: AtomicU64,
}

impl Tenants {
    fn new(rivals: Vec<Vec<usize>>, is_buffer: impl Fn(usize) -> bool) -> Self {
        let seat = |rivals: Vec<usize>| Seat {
            beside_buffer: rivals.iter().any(|&rival| is_buffer(rival)),
            rivals: rivals.into(),
            waiting: AtomicU32::new(0),
            settled: AtomicBool::new(false),
            evicted: AtomicBool::new(false),
            doubted: AtomicBool::new(false),
            occupancy: Mutex::default(),
        };
        Self { seats: rivals.into_iter().map(seat).collect(), turn: AtomicU64::new(0) }
    }
}

pub(crate) struct Tenancy {
    tenants: Arc<Tenants>,
    seat: usize,
    shape: [u32; 3],
}

static MISJUDGED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn tenures_misjudged() -> u64 {
    MISJUDGED.load(Relaxed)
}

impl Tenancy {
    fn new(tenants: Arc<Tenants>, seat: usize, shape: [u32; 3]) -> Self {
        {
            let own = &tenants.seats[seat];
            let mut occupancy = own.occupancy();
            let part = if own.evicted.load(Acquire) { Part::Lost } else { Part::Unused };
            occupancy.parts = vec![part; shape.iter().product::<u32>() as usize];
            own.settled.store(false, Release);
        }
        Self { tenants, seat, shape }
    }

    fn covered(&self, sub: [u32; 6]) -> impl Iterator<Item = usize> + use<> {
        let shape = self.shape;
        (0..shape.iter().product::<u32>())
            .filter(move |&part| crate::barriers::subresource_in_range(shape, sub, part))
            .map(|part| part as usize)
    }

    pub(crate) fn enter(&self, list: u64, alive: &Weak<()>, sub: [u32; 6], layout: u32) -> Tenure {
        let own = &self.tenants.seats[self.seat];
        let turn = self.tenants.turn.fetch_add(1, SeqCst);
        {
            let mut occupancy = own.live_claims();
            own.settled.store(false, Release);
            occupancy.claims.push(Claim { turn, list, alive: alive.clone(), sub, layout, judged: Tenure::Unknown });
            own.waiting.store(occupancy.claims.len() as u32, SeqCst);
        }
        let mut other_lists = false;
        let mut rival_entered = None;
        for rival in own.rivals.iter().map(|&rival| &self.tenants.seats[rival]) {
            if rival.waiting.load(SeqCst) == 0 {
                continue;
            }
            for claim in &rival.live_claims().claims {
                if claim.list == list {
                    rival_entered = rival_entered.max(Some(claim.turn));
                } else {
                    other_lists = true;
                }
            }
        }
        let mut occupancy = own.occupancy();
        other_lists |= occupancy.claims.iter().any(|claim| claim.list != list);
        let part_tenure = |part: usize| {
            let covers = |claim: &&Claim| {
                claim.list == list
                    && claim.turn != turn
                    && crate::barriers::subresource_in_range(self.shape, claim.sub, part as u32)
            };
            let entered = occupancy.claims.iter().filter(covers).map(|claim| claim.turn).max();
            if rival_entered > entered {
                Tenure::Foreign
            } else if entered.is_some() {
                Tenure::Own
            } else if other_lists {
                Tenure::Unknown
            } else {
                occupancy.parts[part].into()
            }
        };
        let judged = if own.beside_buffer || own.doubted.load(Acquire) {
            Tenure::Unknown
        } else {
            Tenure::of_all(self.covered(sub).map(part_tenure))
        };
        if let Some(claim) = occupancy.claims.iter_mut().find(|claim| claim.turn == turn) {
            claim.judged = judged;
        }
        judged
    }

    pub(crate) fn settle(&self, sub: [u32; 6], layout: u32) {
        let own = &self.tenants.seats[self.seat];
        if matches!(layout, crate::barriers::LAYOUT_UNDEFINED | crate::barriers::LAYOUT_KEEP) || own.settled.load(Acquire) {
            return;
        }
        let (claimed, moved_in) = {
            let mut occupancy = own.live_claims();
            let found = Tenure::of_all(self.covered(sub).map(|part| occupancy.parts[part].into()));
            let claim = occupancy.claims.iter().find(|claim| claim.sub == sub && claim.layout == layout);
            if claim.is_some_and(|claim| claim.judged != Tenure::Unknown && claim.judged != found) {
                own.doubted.store(true, Release);
                MISJUDGED.fetch_add(1, Relaxed);
            }
            let claimed = claim.map(|claim| claim.turn);
            for part in self.covered(sub) {
                occupancy.parts[part] = Part::Own;
            }
            own.evicted.store(false, Release);
            (claimed, found != Tenure::Own)
        };
        if moved_in {
            own.rivals.iter().for_each(|&rival| self.tenants.seats[rival].evict());
        }
        let mut occupancy = own.occupancy();
        occupancy.claims.retain(|claim| Some(claim.turn) != claimed);
        own.waiting.store(occupancy.claims.len() as u32, SeqCst);
        let whole = occupancy.parts.iter().all(|&part| part == Part::Own);
        own.settled.store(whole && occupancy.claims.is_empty(), Release);
    }
}

pub(crate) fn tenancy(object: usize, address: usize, shape: [u32; 3]) -> Option<Tenancy> {
    let g = state();
    let taken = |layout: &Layout| {
        let place = layout.places.get(&address).filter(|place| place.object == object)?;
        Some((layout.tenants.clone(), place.seat))
    };
    let (tenants, seat) = g.as_ref()?.layouts.iter().rev().find_map(taken)?;
    Some(Tenancy::new(tenants, seat, shape))
}

fn rivals_of(tiles: &[(usize, Vec<u32>)]) -> Vec<Vec<usize>> {
    let mut there: HashMap<(usize, u32), Vec<usize>> = HashMap::new();
    for (member, (heap, its)) in tiles.iter().enumerate() {
        for &tile in its {
            there.entry((*heap, tile)).or_default().push(member);
        }
    }
    let mut rivals = vec![Vec::new(); tiles.len()];
    for members in there.values() {
        for &member in members {
            rivals[member].extend(members.iter().copied().filter(|&other| other != member));
        }
    }
    for its in &mut rivals {
        its.sort_unstable();
        its.dedup();
    }
    rivals
}

/// A layout the title replaced: it placed the pool again, or freed the
/// reservation. Nothing is placed in its heaps any more.
struct Replaced {
    placement: u64,
    /// Held here so that a resource placed in one is known by it
    /// ([`heap_of`]): no other heap has its address meanwhile.
    heaps: Vec<ID3D12Heap>,
    /// The view slots that let go of a resource in them, the looks made
    /// for such slots, and when the next is due (`crate::host::now_ms`).
    slots: usize,
    looks: u64,
    due: u64,
    heap_bytes: u64,
    lifetimes: Vec<HeapLifetime>,
}

/// A replaced layout's end here ([`State::ended`], [`State::looked`]).
struct Ended {
    layout: Replaced,
    /// How many resources are still placed in its heaps.
    left: usize,
}

/// Backoff delays (ms) between looks for view slots still holding a replaced
/// alias pool layout. Starts aggressively (100 ms -> 2 s across the first five
/// retries) so resolution/upscaler mode switches reclaim old 600+ MB pools
/// quickly instead of overlapping in VRAM for 15+ s, while preserving the same
/// 45 s total span before giving up.
const LOOK_DELAYS_MS: &[u64] = &[100, 150, 250, 500, 1_000, 2_000, 3_000, 5_000, 8_000, 10_000, 15_000];
const LOOKS: u64 = LOOK_DELAYS_MS.len() as u64 + 1;

fn look_delay_ms(looks: u64) -> u64 {
    let idx = looks.saturating_sub(1) as usize;
    LOOK_DELAYS_MS.get(idx).copied().unwrap_or(15_000)
}
const CHECK_LINGERING_MS: u64 = 10_000;

#[derive(Default)]
struct State {
    /// Registrations remain live until their respective object reaches gone.
    members: BTreeMap<usize, Vec<Member>>,
    layouts: Vec<Layout>,
    replaced: Vec<Replaced>,
    lingering: Vec<Lingering>,
    lingering_due: u64,
    /// Reservations not tried again during this placement, either by policy
    /// or because heap creation failed.
    refused: Vec<RefusedRange>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for State {}

struct RefusedRange {
    range: (usize, usize),
    placement: u64,
    heap_failed: bool,
}

impl State {
    fn register(&mut self, address: usize, member: Member) {
        self.members.entry(address).or_default().push(member);
    }

    fn unregister(&mut self, address: usize, object: usize) {
        if let std::collections::btree_map::Entry::Occupied(mut entry) = self.members.entry(address) {
            entry.get_mut().retain(|m| m.object != object);
            if entry.get().is_empty() {
                entry.remove();
            }
        }
        // A new title object can also reuse the previous object's pointer.
        // Invalidate that slot before the original object's storage is freed.
        for layout in &mut self.layouts {
            if layout.places.get(&address).is_some_and(|p| p.object == object) {
                layout.places.remove(&address);
            }
        }
    }

    fn member_at(&self, address: usize, object: Option<usize>) -> Option<&Member> {
        let at = self.members.get(&address)?.as_slice();
        match object {
            Some(object) => at.iter().find(|m| m.object == object),
            None => match at {
                [member] => Some(member),
                _ => None,
            },
        }
    }

    fn shared_bytes(&self) -> u64 {
        self.layouts.iter().map(|l| l.heap_bytes).sum::<u64>()
            + self.replaced.iter().map(|r| r.heap_bytes).sum::<u64>()
            + self.lingering.iter().flat_map(|l| &l.heaps).filter(|h| h.alive()).map(|h| h.bytes).sum::<u64>()
    }

    /// The layouts of placements before `placement`, and of reservations
    /// not in `live`, are replaced.
    fn replace(&mut self, placement: u64, live: &[(usize, usize)]) {
        for l in self.layouts.extract_if(.., |l| l.placement < placement || !live.contains(&l.range)) {
            self.replaced.push(Replaced {
                placement: l.placement, heaps: l.heaps, slots: 0, looks: 0, due: 0, heap_bytes: l.heap_bytes, lifetimes: l.lifetimes,
            });
        }
    }

    /// Takes the replaced layouts with nothing placed in their heaps
    /// (`left`: how many resources are).
    fn ended(&mut self, left: impl Fn(&Replaced) -> usize) -> Vec<Ended> {
        self.replaced.extract_if(.., |r| left(r) == 0).map(|layout| Ended { layout, left: 0 }).collect()
    }

    /// The slots of replaced layouts were looked for at time `now`, and
    /// `slots` of them let go of resources in a layout's heaps (`None`: that
    /// layout was not looked for). Takes the ones with nothing placed in
    /// their heaps now, and those looked for [`LOOKS`] times.
    fn looked(
        &mut self,
        now: u64,
        slots: impl Fn(&Replaced) -> Option<usize>,
        left: impl Fn(&Replaced) -> usize,
    ) -> Vec<Ended> {
        for r in &mut self.replaced {
            if let Some(slots) = slots(r) {
                r.slots += slots;
                r.looks += 1;
                r.due = now + look_delay_ms(r.looks);
            }
        }
        let mut ended = self.ended(&left);
        for mut layout in self.replaced.extract_if(.., |r| r.looks >= LOOKS) {
            let left = left(&layout);
            if left != 0 && !layout.lifetimes.is_empty() {
                self.lingering.push(Lingering { placement: layout.placement, heaps: std::mem::take(&mut layout.lifetimes) });
                if self.lingering_due == 0 {
                    self.lingering_due = now + CHECK_LINGERING_MS;
                }
            }
            ended.push(Ended { left, layout });
        }
        ended
    }

    fn check_lingering(&mut self, now: u64) {
        if self.lingering_due == 0 || now < self.lingering_due {
            return;
        }
        self.lingering.retain(|l| {
            let alive = l.heaps.iter().any(HeapLifetime::alive);
            if !alive {
                tracing::info!(placement = l.placement, "alias pool: retired generation released after slot rescans");
            }
            alive
        });
        self.lingering_due = if self.lingering.is_empty() { 0 } else { now + CHECK_LINGERING_MS };
    }

    fn due_times(&self) -> (u64, u64) {
        let scan = self.replaced.iter().map(|r| r.due).min().unwrap_or(u64::MAX);
        let linger = if self.lingering_due == 0 { u64::MAX } else { self.lingering_due };
        (scan, scan.min(linger))
    }

    /// Tells [`replaced_due`] and [`has_replaced`] what there is to look at.
    fn publish(&self) {
        OLDEST.store(self.layouts.iter().map(|l| l.placement).min().unwrap_or(u64::MAX), Relaxed);
        let (scan, due) = self.due_times();
        SCAN_DUE.store(scan, Relaxed);
        DUE.store(due, Relaxed);
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// The earliest placement a layout stands for, and when the next look for
/// the slots of a replaced one is due (`u64::MAX`: none): what
/// [`replaced_due`] goes by without the lock. `SCAN_DUE` excludes lingering
/// generations so long-lived lingering heaps do not suppress VRAM pressure
/// handling after active slot rescans finish.
static OLDEST: AtomicU64 = AtomicU64::new(u64::MAX);
static DUE: AtomicU64 = AtomicU64::new(u64::MAX);
static SCAN_DUE: AtomicU64 = AtomicU64::new(u64::MAX);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

// Since the start.
const LAID_OUT: usize = 0;
const PLACED_TEXTURES: usize = 1;
const PLACED_BUFFERS: usize = 2;
/// A host copy asked for at a pool address that the layout does not have
/// (made after it), and one whose description is not the one laid out.
const LATE: usize = 3;
const UNLIKE: usize = 4;
/// The pages could not be asked without waiting; a heap was refused; a
/// placement was refused (the caller then makes the copy on its own).
const BUSY: usize = 5;
const NO_HEAP: usize = 6;
const REFUSED: usize = 7;
const MORE_TILES: usize = 8;
/// Later requests for a range whose heap creation failed.
const REFUSED_RANGE: usize = 9;
const COUNTS: usize = 10;
static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
/// Of the layout made last: members, the bytes of a host copy each, the
/// heaps' bytes.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

thread_local! {
    static REFLECTION_ALLOCATION: Cell<bool> = const { Cell::new(false) };
}

/// Mark the pool members created by a verified reflection texture factory.
pub fn reflection_allocation<T>(allocate: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            REFLECTION_ALLOCATION.set(self.0);
        }
    }

    let _restore = Restore(REFLECTION_ALLOCATION.replace(true));
    allocate()
}

impl Member {
    fn new(object: usize, end: usize, desc: D3D12_RESOURCE_DESC, casts: Box<[u32]>) -> Self {
        let reflection_target = desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && REFLECTION_ALLOCATION.get();
        Self { object, end, desc, casts, reflection_target }
    }

    fn exemption(&self, desc: &D3D12_RESOURCE_DESC, rr_enabled: bool) -> Option<Exempt> {
        if rr_enabled && self.reflection_target {
            return Some(Exempt::Reflection);
        }
        exempt_from_pool(self.object, desc, rr_enabled)
    }
}

/// The title made `object`, of host description `desc`, at `[address,
/// end)` (a buffer's: its bytes on 64 KiB): a member, if the address is in
/// the pool.
/// `casts`: the formats a texture's host copy is made castable to.
pub(crate) fn member(object: usize, address: usize, end: usize, desc: D3D12_RESOURCE_DESC, casts: Box<[u32]>) {
    if crate::regions::pool_range_of(address).is_none() {
        return;
    }
    state().get_or_insert_with(State::default).register(address, Member::new(object, end, desc, casts));
}

/// `object` at `address` ended.
pub(crate) fn gone(object: usize, address: usize) {
    forget_rr_pt_target(object);
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    s.unregister(address, object);
}

/// Where the host copy of the texture at `address`, of host description
/// `desc`, is placed: the heap and the offset. `None`: it is made with
/// memory of its own.
pub(crate) fn texture(
    object: usize, address: usize, desc: &D3D12_RESOURCE_DESC,
) -> Option<Where> {
    let found = place(address, Some(object), desc);
    if found.is_some() {
        COUNT[PLACED_TEXTURES].fetch_add(1, Relaxed);
    }
    found
}

/// As [`texture`], for the host copy of the buffer at `address` of `size`
/// bytes (on 64 KiB).
pub(crate) fn buffer(address: usize, size: u64) -> Option<(ID3D12Heap, u64)> {
    let found = match place(address, None, &buffer_desc(size))? {
        Where::Placed(heap, offset) => Some((heap, offset)),
        Where::Tiled(..) => None,
    };
    if found.is_some() {
        COUNT[PLACED_BUFFERS].fetch_add(1, Relaxed);
    }
    found
}

/// A placement the host refused: the caller made the copy on its own.
pub(crate) fn refused() {
    COUNT[REFUSED].fetch_add(1, Relaxed);
}

/// The private data under which a placed resource holds its heap ([`hold`]).
// {8E0B2F64-6C1D-4E57-9A33-51D0C7A4E2B9}
const KEY: windows::core::GUID = windows::core::GUID::from_u128(0x8e0b2f64_6c1d_4e57_9a33_51d0c7a4e2b9);

/// Whether host resource `resource` was placed in a pool's heap ([`hold`]):
/// its memory is other members' too, so what it held before the title took
/// it into use again is not what it was left with.
pub(crate) fn pooled(resource: &ID3D12Resource) -> bool {
    let mut size = 0u32;
    // SAFETY: a plain query on a live object; no data is asked for, only its size.
    let asked = unsafe { resource.GetPrivateData(&KEY, &mut size, None) };
    held(&asked, size)
}

/// The address of the heap `resource` was made to hold ([`hold`]), if any:
/// to compare with heaps held meanwhile ([`replaced_due`]).
pub(crate) fn heap_of(resource: &ID3D12Resource) -> Option<usize> {
    let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
    let mut size = size_of_val(&raw) as u32;
    // SAFETY: a plain query on a live object, into a place of the size given
    // for the one pointer `hold` keeps there.
    unsafe { resource.GetPrivateData(&KEY, &mut size, Some((&raw mut raw).cast())) }.ok()?;
    if raw.is_null() {
        return None;
    }
    // SAFETY: the host took a reference for the caller with the pointer it
    // gave; it ends here.
    drop(unsafe { <ID3D12Heap as windows::core::Interface>::from_raw(raw) });
    Some(raw as usize)
}

/// The heaps, by address, of the layouts the title has replaced whose slots
/// are to be looked for at time `now` ([`Replaced`]); `None`, at the cost of
/// three loads, while there are none. They stay until [`replaced_looked`]:
/// both are called under the submission lock alone.
pub(crate) fn replaced_due(now: u64) -> Option<Vec<usize>> {
    // A placement of the pool is seen here before anything is placed in it:
    // the old heaps can go before the new ones are made.
    let placement = crate::regions::pool_placements();
    if OLDEST.load(Relaxed) >= placement && DUE.load(Relaxed) > now {
        return None;
    }
    let (ended, heaps) = {
        let mut g = state();
        let s = g.as_mut()?;
        s.replace(placement, &crate::regions::pool_ranges());
        let ended = s.ended(left);
        s.check_lingering(now);
        s.publish();
        (ended, s.replaced.iter().filter(|r| r.due <= now).flat_map(|r| r.heaps.iter().map(raw)).collect::<Vec<_>>())
    };
    ended.into_iter().for_each(Ended::say);
    (!heaps.is_empty()).then_some(heaps)
}

/// Whether at least one replaced alias pool layout is actively rescanning for
/// reclaim (or a newer pool placement has not yet been swept by [`replaced_due`]).
/// Lingering generations whose bounded rescan window has ended are excluded.
pub(crate) fn has_replaced() -> bool {
    SCAN_DUE.load(Relaxed) != u64::MAX || OLDEST.load(Relaxed) < crate::regions::pool_placements()
}

/// The slots that showed resources in `heaps` ([`replaced_due`]'s at `now`)
/// were looked for, and as many as `slots` has for each let go of them. A
/// layout's heaps are let go here with the last resource in them, or after
/// [`LOOKS`] looks: what is placed in them then holds them, as before.
pub(crate) fn replaced_looked(now: u64, heaps: &[usize], slots: &[usize]) {
    let of = |r: &Replaced| {
        let theirs = |heap: usize| r.heaps.iter().any(|own| raw(own) == heap);
        heaps.iter().zip(slots).filter(|&(&heap, _)| theirs(heap)).map(|(_, &n)| n).reduce(|a, b| a + b)
    };
    let ended = {
        let mut g = state();
        let Some(s) = g.as_mut() else { return };
        let ended = s.looked(now, of, left);
        s.publish();
        ended
    };
    ended.into_iter().for_each(Ended::say);
}

fn raw(heap: &ID3D12Heap) -> usize {
    windows::core::Interface::as_raw(heap) as usize
}

/// How many resources are placed in the heaps of `layout`: each holds its
/// heap once ([`hold`]), beside the reference the layout has. (A heap
/// [`place`] gave for a resource not made yet counts as one too.)
fn left(layout: &Replaced) -> usize {
    layout.heaps.iter().map(|heap| crate::host::references(heap).saturating_sub(1) as usize).sum()
}

impl Ended {
    /// Lets the layout's heaps go and says so: the line that tells whether
    /// view slots were what kept them.
    fn say(self) {
        let Replaced { placement, heaps, slots, looks, .. } = self.layout;
        let bytes = self.layout.heap_bytes;
        drop(heaps);
        tracing::info!(
            "alias pool: the title replaced its placement {placement}, {} MB shared: {slots} view slots let go of what they \
             showed there in {looks} look(s), {} resources are still placed in it: {}",
            bytes >> 20,
            self.left,
            if self.left == 0 { "freed" } else { "slot rescans ended with live holders" },
        );
    }
}

/// Whether a size query of private data ([`pooled`]) found some: the runtime
/// answers it with S_OK and the size; an answer of DXGI_ERROR_MORE_DATA (the
/// contract of a buffer too small) with a size is taken as found too, so the
/// answer does not hang on which of the two a runtime gives.
fn held(asked: &windows::core::Result<()>, size: u32) -> bool {
    use windows::Win32::Graphics::Dxgi::DXGI_ERROR_MORE_DATA;
    size != 0 && asked.as_ref().map_or_else(|e| e.code() == DXGI_ERROR_MORE_DATA, |()| true)
}

#[cfg(test)]
mod held_tests {
    use super::held;
    use windows::Win32::Graphics::Dxgi::{DXGI_ERROR_MORE_DATA, DXGI_ERROR_NOT_FOUND};

    /// A size query that found data says so by either answer, with a size; none
    /// found (DXGI_ERROR_NOT_FOUND, or no size) is not held.
    #[test]
    fn found_by_either_answer_with_a_size() {
        assert!(held(&Ok(()), 8));
        assert!(held(&Err(DXGI_ERROR_MORE_DATA.into()), 8));
        assert!(!held(&Ok(()), 0));
        assert!(!held(&Err(DXGI_ERROR_MORE_DATA.into()), 0));
        assert!(!held(&Err(DXGI_ERROR_NOT_FOUND.into()), 0));
        assert!(!held(&Err(DXGI_ERROR_NOT_FOUND.into()), 8));
    }
}

#[cfg(test)]
mod replaced_tests {
    use super::*;

    const POOL: (usize, usize) = (0x1000_0000, 0x2000_0000);
    const ELSEWHERE: (usize, usize) = (0x5000_0000, 0x6000_0000);

    /// A state with a layout per (range, placement); no heaps.
    fn laid_out(layouts: &[((usize, usize), u64)]) -> State {
        let layout = |&(range, placement): &_| Layout {
            range, placement, heaps: Vec::new(), places: HashMap::new(), heap_bytes: 0, own_bytes: 0, lifetimes: Vec::new(),
            tenants: Arc::new(Tenants::new(Vec::new(), |_| false)),
        };
        State { layouts: layouts.iter().map(layout).collect(), ..Default::default() }
    }

    fn placements(s: &State) -> (Vec<u64>, Vec<u64>) {
        (s.layouts.iter().map(|l| l.placement).collect(), s.replaced.iter().map(|r| r.placement).collect())
    }

    /// The same range placed again replaces the layout it had; a thread
    /// that comes late with the placement before does not replace the new one.
    #[test]
    fn a_placement_of_the_same_range_replaces_the_layout_before_it() {
        let mut s = laid_out(&[(POOL, 1)]);
        s.replace(1, &[POOL]);
        assert_eq!(placements(&s), (vec![1], vec![]));
        s.replace(2, &[POOL]);
        assert_eq!(placements(&s), (vec![], vec![1]));

        let mut s = laid_out(&[(POOL, 2)]);
        s.replace(1, &[POOL]);
        assert_eq!(placements(&s), (vec![2], vec![]));
        // A reservation the title freed.
        s.replace(2, &[ELSEWHERE]);
        assert_eq!(placements(&s), (vec![], vec![2]));
    }

    #[test]
    fn recycled_address_keeps_its_live_registration_and_invalidates_stale_places() {
        let mut s = laid_out(&[(POOL, 1)]);
        let at = POOL.0;
        let desc = buffer_desc(PAGE as u64);
        let member = |object| Member::new(object, at + PAGE, desc, Box::default());
        s.register(at, member(1));
        s.layouts[0].places.insert(at, Place { object: 1, heap: 0, offset: 0, desc, tiles: None, seat: 0 });
        assert_eq!(s.member_at(at, Some(1)).unwrap().object, 1);

        s.register(at, member(2));
        assert_eq!(s.layouts[0].places[&at].object, 1);
        assert_eq!(s.member_at(at, Some(1)).unwrap().object, 1);
        assert_eq!(s.member_at(at, Some(2)).unwrap().object, 2);
        assert!(s.member_at(at, None).is_none(), "buffer lookup cannot choose between two live registrations");

        // The next placement selects the newest object while the old object
        // keeps its own earlier placement. Losing the old object must not
        // invalidate a place reserved for the new one.
        s.replace(2, &[POOL]);
        let mut new = laid_out(&[(POOL, 2)]).layouts.pop().unwrap();
        let object = s.members[&at].last().unwrap().object;
        assert_eq!(object, 2);
        new.places.insert(at, Place { object, heap: 0, offset: 0, desc, tiles: None, seat: 0 });
        s.layouts.push(new);
        s.unregister(at, 1);
        assert_eq!(s.member_at(at, Some(2)).unwrap().object, 2);
        assert_eq!(s.layouts[0].places[&at].object, 2);
        s.unregister(at, 2);
        assert!(!s.layouts[0].places.contains_key(&at));
        assert!(s.member_at(at, None).is_none());
    }

    #[test]
    fn generations_are_counted_weakly_after_the_last_slot_scan() {
        let mut s = laid_out(&[(POOL, 1)]);
        let token = Arc::new(());
        s.layouts[0].lifetimes.push(HeapLifetime { token: Arc::downgrade(&token), bytes: 64 << 20 });
        s.replace(2, &[POOL]);
        let mut now = 0;
        for look in 1..=LOOKS {
            s.looked(now, |_| Some(0), |_| 1);
            now += look_delay_ms(look);
        }
        assert!(s.replaced.is_empty());
        assert_eq!(s.lingering.len(), 1);
        assert_eq!(s.due_times(), (u64::MAX, s.lingering_due));
        assert_eq!(s.shared_bytes(), 64 << 20);
        assert_eq!(Arc::strong_count(&token), 1);
        let due = s.lingering_due;
        s.check_lingering(due);
        assert_eq!(s.lingering.len(), 1);
        drop(token);
        assert_eq!(s.shared_bytes(), 0);
        s.check_lingering(due + CHECK_LINGERING_MS);
        assert!(s.lingering.is_empty());
        assert_eq!(s.lingering_due, 0);
        assert_eq!(s.due_times(), (u64::MAX, u64::MAX));
    }

    /// A replaced layout stays until nothing is placed in its heaps,
    /// whatever becomes of another.
    #[test]
    fn a_replaced_layout_stays_until_nothing_is_placed_in_it() {
        let mut s = laid_out(&[(POOL, 1), (POOL, 2)]);
        s.replace(3, &[POOL]);
        let held = |r: &Replaced| if r.placement == 1 { 3 } else { 0 };
        let ended = s.ended(held);
        assert_eq!(ended.iter().map(|e| (e.layout.placement, e.left)).collect::<Vec<_>>(), [(2, 0)]);
        assert_eq!(placements(&s).1, [1]);

        // Its slots let go of two resources; the third is still there.
        assert!(s.looked(500, |_| Some(2), |_| 1).is_empty());
        assert_eq!((s.replaced[0].slots, s.replaced[0].looks, s.replaced[0].due), (2, 1, 500 + look_delay_ms(1)));
        let ended = s.looked(500 + look_delay_ms(1), |_| Some(1), |_| 0);
        assert_eq!(ended.iter().map(|e| (e.left, e.layout.slots, e.layout.looks)).collect::<Vec<_>>(), [(0, 3, 2)]);
        assert!(placements(&s).1.is_empty());
    }

    /// What goes on holding a heap is looked for a number of times, ever
    /// further apart, and the layout is then let go with it; a look for
    /// another layout's slots does not count.
    #[test]
    fn looks_for_a_layout_still_in_use_end() {
        let mut s = laid_out(&[(POOL, 1), (POOL, 2)]);
        s.replace(3, &[POOL]);
        let of_first = |r: &Replaced| (r.placement == 1).then_some(0);
        let mut now = 0;
        for look in 1..LOOKS {
            assert!(s.looked(now, of_first, |_| 1).is_empty(), "look {look}");
            assert_eq!(s.replaced[0].due, now + look_delay_ms(look));
            now = s.replaced[0].due;
        }
        assert_eq!(now, 45_000);
        let ended = s.looked(now, of_first, |_| 1);
        assert_eq!(ended.iter().map(|e| (e.layout.placement, e.layout.looks, e.left)).collect::<Vec<_>>(), [(1, LOOKS, 1)]);
        assert_eq!(placements(&s).1, [2]);
        assert_eq!((s.replaced[0].looks, s.replaced[0].due), (0, 0));
    }

    #[test]
    fn first_looks_retry_quickly_within_two_seconds() {
        let mut s = laid_out(&[(POOL, 1)]);
        s.replace(2, &[POOL]);
        let mut now = 0;
        for _ in 0..5 {
            assert!(s.looked(now, |_| Some(0), |_| 1).is_empty());
            now = s.replaced[0].due;
        }
        assert_eq!(now, 2_000);
    }
}

/// The heap owns the only strong lifetime token through COM private data.
struct HeapLifetime {
    token: Weak<()>,
    bytes: u64,
}

impl HeapLifetime {
    fn alive(&self) -> bool {
        self.token.strong_count() != 0
    }
}

struct Lingering {
    placement: u64,
    heaps: Vec<HeapLifetime>,
}

#[repr(C)]
struct HeapTag {
    vtable: &'static IUnknown_Vtbl,
    refs: AtomicU32,
    _token: Arc<()>,
}

impl HeapTag {
    const KEY: GUID = GUID::from_u128(0x3c66db0c_6215_43cf_b94a_2585517fb3c7);
    const VTABLE: IUnknown_Vtbl = IUnknown_Vtbl {
        QueryInterface: Self::query,
        AddRef: Self::add_ref,
        Release: Self::release,
    };

    fn attach(heap: &ID3D12Heap, bytes: u64) -> Option<HeapLifetime> {
        let token = Arc::new(());
        let lifetime = HeapLifetime { token: Arc::downgrade(&token), bytes };
        let tag = Box::new(Self { vtable: &Self::VTABLE, refs: AtomicU32::new(1), _token: token });
        // SAFETY: first field is the IUnknown vtable; the wrapper takes our reference.
        let unknown = unsafe { IUnknown::from_raw(Box::into_raw(tag).cast()) };
        // SAFETY: a live heap takes its own reference on success.
        match unsafe { heap.SetPrivateDataInterface(&Self::KEY, &unknown) } {
            Ok(()) => Some(lifetime),
            Err(error) => {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::warn!(%error, "alias pool: heap would not accept a lifetime tag"));
                None
            }
        }
    }

    unsafe extern "system" fn query(
        this: *mut std::ffi::c_void, iid: *const GUID, out: *mut *mut std::ffi::c_void,
    ) -> HRESULT {
        use windows::Win32::Foundation::{E_NOINTERFACE, E_POINTER, S_OK};
        if out.is_null() {
            return E_POINTER;
        }
        // SAFETY: COM passes an initialized interface ID and a writable out parameter.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Self::add_ref(this);
                out.write(this);
                S_OK
            } else {
                out.write(std::ptr::null_mut());
                E_NOINTERFACE
            }
        }
    }

    unsafe extern "system" fn add_ref(this: *mut std::ffi::c_void) -> u32 {
        // SAFETY: a caller holds a reference while invoking IUnknown.
        unsafe { &*this.cast::<Self>() }.refs.fetch_add(1, Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut std::ffi::c_void) -> u32 {
        // SAFETY: a caller returns a reference, with final release owning the allocation.
        let refs = unsafe { &*this.cast::<Self>() }.refs.fetch_sub(1, std::sync::atomic::Ordering::AcqRel) - 1;
        if refs == 0 {
            drop(unsafe { Box::from_raw(this.cast::<Self>()) });
        }
        refs
    }
}

/// `resource`, placed in `heap`, holds it until the host destroys it.
/// `false` where it cannot be made to (said once): the caller lets the
/// resource go and makes the copy on its own.
pub(crate) fn hold(resource: &ID3D12Resource, heap: &ID3D12Heap) -> bool {
    // SAFETY: a plain call on a live object; the host takes a reference of
    // its own to the heap and releases it when it destroys the resource.
    match unsafe { resource.SetPrivateDataInterface(&KEY, heap) } {
        Ok(()) => true,
        Err(e) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(error = %e, "alias pool: a resource placed in its heap could not be made to hold the heap: made on its own (said once)"));
            false
        }
    }
}

/// The description of a host buffer of `size` bytes, as
/// `Host::uav_buffer_from` makes it.
pub(crate) fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

fn same(a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC) -> bool {
    (a.Dimension, a.Width, a.Height, a.DepthOrArraySize, a.MipLevels, a.Format, a.SampleDesc.Count, a.SampleDesc.Quality, a.Flags)
        == (b.Dimension, b.Width, b.Height, b.DepthOrArraySize, b.MipLevels, b.Format, b.SampleDesc.Count, b.SampleDesc.Quality, b.Flags)
}

fn is_coat_format(format: DXGI_FORMAT) -> bool {
    matches!(format, DXGI_FORMAT_B8G8R8A8_TYPELESS | DXGI_FORMAT_B8G8R8A8_UNORM)
}

fn exempt_by_shape(desc: &D3D12_RESOURCE_DESC) -> Option<Exempt> {
    let full_size = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.MipLevels <= 1
        && desc.DepthOrArraySize == 1
        && desc.SampleDesc.Count <= 1
        && desc.Width >= 512
        && desc.Height >= 288;
    if !full_size {
        return None;
    }
    if desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) {
        return (desc.Format == DXGI_FORMAT_R32G8X24_TYPELESS).then_some(Exempt::DepthStencil);
    }
    if !desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) {
        return None;
    }
    match desc.Format {
        DXGI_FORMAT_R8G8B8A8_TYPELESS | DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => {
            Some(Exempt::GuideShaped)
        }
        format if is_coat_format(format) => Some(Exempt::WetCoat),
        _ => None,
    }
}

pub const RR_PT_TARGETS: usize = 32;

struct RrPtTargets {
    slots: [AtomicUsize; RR_PT_TARGETS],
    looks: AtomicU32,
    resets: AtomicU32,
}

const LOOKS_AFTER_A_CHANGE: u32 = 2;
const RESETS_IN_A_ROW: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Follow {
    Settled,
    Reset,
    GaveUp,
}

impl RrPtTargets {
    const fn new() -> Self {
        Self {
            slots: [const { AtomicUsize::new(0) }; RR_PT_TARGETS],
            looks: AtomicU32::new(0),
            resets: AtomicU32::new(0),
        }
    }

    fn set(&self, ids: &[usize]) {
        debug_assert!(ids.len() <= RR_PT_TARGETS);
        let mut changed = false;
        for (slot, id) in self.slots.iter().zip(ids.iter().copied().chain(std::iter::repeat(0))) {
            if slot.load(Acquire) != id {
                slot.store(id, Release);
                changed |= id != 0;
            }
        }
        if changed {
            self.looks.store(LOOKS_AFTER_A_CHANGE, Release);
        }
    }

    fn holds(&self, object: usize) -> bool {
        object != 0 && self.slots.iter().any(|slot| slot.load(Acquire) == object)
    }

    fn forget(&self, object: usize) {
        if self.holds(object) {
            for slot in &self.slots {
                let _ = slot.compare_exchange(object, 0, AcqRel, Relaxed);
            }
        }
    }

    fn follow(&self, needed: bool, pooled: impl FnOnce([usize; RR_PT_TARGETS]) -> u64) -> Follow {
        let looks = self.looks.load(Acquire);
        if looks == 0 || !needed {
            return Follow::Settled;
        }
        let late = pooled(self.slots.each_ref().map(|slot| slot.load(Acquire)));
        if late == 0 {
            self.looks.store(looks - 1, Release);
            if looks == 1 {
                self.resets.store(0, Release);
            }
            return Follow::Settled;
        }
        RR_PT_LATE.fetch_add(late, Relaxed);
        self.looks.store(0, Release);
        if self.resets.fetch_add(1, AcqRel) < RESETS_IN_A_ROW { Follow::Reset } else { Follow::GaveUp }
    }
}

static PROTECTED_RR_PT_TARGETS: RrPtTargets = RrPtTargets::new();
static RR_PT_LATE: AtomicU64 = AtomicU64::new(0);
static RR_PT_RESETS: AtomicU64 = AtomicU64::new(0);

pub fn register_rr_pt_targets(ids: &[usize]) {
    PROTECTED_RR_PT_TARGETS.set(ids);
}

fn is_rr_pt_target(object: usize) -> bool {
    PROTECTED_RR_PT_TARGETS.holds(object)
}

fn forget_rr_pt_target(object: usize) {
    PROTECTED_RR_PT_TARGETS.forget(object);
}

pub(crate) fn unpool_rr_pt_targets(needed: bool) {
    match PROTECTED_RR_PT_TARGETS.follow(needed, |ids| crate::resource::pooled_copies(&ids)) {
        Follow::Settled => {}
        Follow::Reset => {
            RR_PT_RESETS.fetch_add(1, Relaxed);
            tracing::info!("alias pool: ray reconstruction or path tracing targets share memory: placed again at a frame reset");
            crate::upscaler::control::request_pt_reset();
        }
        Follow::GaveUp => {
            tracing::warn!("alias pool: ray reconstruction or path tracing targets still share memory after a frame reset");
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Exempt {
    Guide,
    GuideShaped,
    DepthStencil,
    WetCoat,
    Reflection,
    PtStep1,
}

pub(crate) const EXEMPT_REASONS: [&str; Exempt::PtStep1 as usize + 1] =
    ["guide", "guide_shaped", "depth_stencil", "wet_coat", "reflection", "pt_step1"];

static EXEMPT: [[AtomicU64; 2]; EXEMPT_REASONS.len()] = [const { [const { AtomicU64::new(0) }; 2] }; EXEMPT_REASONS.len()];

fn count_exempt(why: Exempt, desc: &D3D12_RESOURCE_DESC) {
    let bytes = crate::host::host().map_or(0, |host| {
        let info = unsafe { host.device.GetResourceAllocationInfo(0, &[*desc]) };
        if info.SizeInBytes == u64::MAX { 0 } else { info.SizeInBytes }
    });
    let [copies, held] = &EXEMPT[why as usize];
    copies.fetch_add(1, Relaxed);
    held.fetch_add(bytes, Relaxed);
}

fn exempt_figures() -> [[u64; 2]; EXEMPT_REASONS.len()] {
    EXEMPT.each_ref().map(|figures| figures.each_ref().map(|figure| figure.load(Relaxed)))
}

pub(crate) fn report_exempt() {
    for (reason, [copies, bytes]) in EXEMPT_REASONS.into_iter().zip(exempt_figures()) {
        tracing::info!(reason, copies, made_mib = bytes >> 20, "alias pool: host copies kept out of the shared heaps");
    }
    tracing::info!(
        shared = RR_PT_LATE.load(Relaxed),
        resets = RR_PT_RESETS.load(Relaxed),
        "alias pool: ray reconstruction and path tracing targets found in the shared heaps"
    );
}

fn exempt_from_pool(object: usize, desc: &D3D12_RESOURCE_DESC, rr_enabled: bool) -> Option<Exempt> {
    let registered = is_rr_pt_target(object);
    if !registered && !rr_enabled {
        return None;
    }
    if crate::gbuffer::guide_slot(object).is_some() {
        Some(Exempt::Guide)
    } else if !registered {
        exempt_by_shape(desc)
    } else if desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) {
        Some(Exempt::DepthStencil)
    } else if is_coat_format(desc.Format) {
        Some(Exempt::WetCoat)
    } else {
        Some(Exempt::PtStep1)
    }
}

fn place(
    address: usize, object: Option<usize>, desc: &D3D12_RESOURCE_DESC,
) -> Option<Where> {
    let placement = crate::regions::pool_placements();
    let range = crate::regions::pool_range_of(address)?;
    if !crate::cardmem::share_pool() && !crate::cardmem::may_share_by_need() {
        return None;
    }
    let rr_enabled = crate::dlss::rr_capable();
    let mut g = state();
    let s = g.as_mut()?;
    if placement != crate::regions::pool_placements() {
        return None;
    }
    let member = s.member_at(address, object)?;
    if let Some(why) = member.exemption(desc, rr_enabled) {
        drop(g);
        count_exempt(why, desc);
        return None;
    }
    let object = member.object;
    if !s.layouts.iter().any(|l| l.range == range && l.placement == placement) {
        // The layouts of placements before this one, and of reservations the
        // title freed, are replaced: a submission has their heaps let go.
        let live = crate::regions::pool_ranges();
        s.replace(placement, &live);
        s.publish();
        s.refused.retain(|r| r.placement == placement && live.contains(&r.range));
        if let Some(refused) = s.refused.iter().find(|r| r.range == range && r.placement == placement) {
            if refused.heap_failed {
                COUNT[REFUSED_RANGE].fetch_add(1, Relaxed);
            }
            return None;
        }
        match lay_out(&s.members, range, placement, s.shared_bytes()) {
            Ok(layout) => {
                if placement != crate::regions::pool_placements() {
                    return None;
                }
                s.layouts.push(layout);
                s.publish();
            }
            Err(Why::Busy) => {
                COUNT[BUSY].fetch_add(1, Relaxed);
                return None;
            }
            Err(why @ (Why::NoHeap | Why::Room)) => {
                let heap_failed = matches!(why, Why::NoHeap);
                COUNT[NO_HEAP].fetch_add(u64::from(heap_failed), Relaxed);
                s.refused.push(RefusedRange { range, placement, heap_failed });
                return None;
            }
        }
    }
    let layout = s.layouts.iter().find(|l| l.range == range && l.placement == placement)?;
    let Some(place) = layout.places.get(&address) else {
        COUNT[LATE].fetch_add(1, Relaxed);
        return None;
    };
    if place.object != object || !same(&place.desc, desc) {
        COUNT[UNLIKE].fetch_add(1, Relaxed);
        return None;
    }
    if placement != crate::regions::pool_placements() {
        return None;
    }
    let heap = layout.heaps[place.heap].clone();
    let backing = match &place.tiles {
        Some(tiles) => Where::Tiled(heap, tiles.clone()),
        None => Where::Placed(heap, place.offset),
    };
    Some(backing)
}

fn tiled_size(host: &crate::host::Host, desc: &D3D12_RESOURCE_DESC) -> Option<u64> {
    let desc = reserved_desc(desc);
    let info = unsafe { host.device.GetResourceAllocationInfo(0, &[desc]) };
    (info.SizeInBytes != u64::MAX && info.Alignment != 0).then_some(info.SizeInBytes)
}

pub(crate) fn reserved_desc(desc: &D3D12_RESOURCE_DESC) -> D3D12_RESOURCE_DESC {
    let mut desc = *desc;
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        desc.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
    }
    desc.Alignment = 0;
    desc
}

struct Mapping {
    resource: ID3D12Resource,
    heap: ID3D12Heap,
    tiles: Arc<[u32]>,
    count: u32,
}
unsafe impl Send for Mapping {}

static MAPPINGS: Mutex<Vec<Mapping>> = Mutex::new(Vec::new());
static MAPPINGS_DUE: AtomicBool = AtomicBool::new(false);

#[derive(Default)]
struct TileRanges {
    starts: Vec<u32>,
    counts: Vec<u32>,
}

impl TileRanges {
    fn fill(&mut self, tiles: &[u32]) {
        self.starts.clear();
        self.counts.clear();
        for run in tiles.chunk_by(|a, b| a.checked_add(1) == Some(*b)) {
            self.starts.push(run[0]);
            self.counts.push(run.len() as u32);
        }
    }
}

#[cfg(test)]
fn ranges(tiles: &[u32]) -> TileRanges {
    let mut out = TileRanges::default();
    out.fill(tiles);
    out
}

pub(crate) fn map(resource: &ID3D12Resource, heap: &ID3D12Heap, tiles: &TileMap) -> bool {
    let Some(host) = crate::host::host() else { return false };
    let mut count = 0u32;
    unsafe { host.device.GetResourceTiling(resource, Some(&mut count), None, None, None, 0, std::ptr::null_mut()) };
    if !tiles.takes(count) || !hold(resource, heap) {
        COUNT[MORE_TILES].fetch_add(1, Relaxed);
        return false;
    }
    let mapping = Mapping { resource: resource.clone(), heap: heap.clone(), tiles: tiles.tiles.clone(), count };
    MAPPINGS.lock().unwrap_or_else(|e| e.into_inner()).push(mapping);
    MAPPINGS_DUE.store(true, Release);
    true
}

pub(crate) fn send(host: &crate::host::Host) {
    if !MAPPINGS_DUE.swap(false, Acquire) {
        return;
    }
    let mappings = std::mem::take(&mut *MAPPINGS.lock().unwrap_or_else(|e| e.into_inner()));
    if mappings.is_empty() {
        return;
    }
    host.tiles_send(false, |queue| {
        let mut batch = TileRanges::default();
        for m in &mappings {
            batch.fill(&m.tiles[..m.count as usize]);
            let first = [D3D12_TILED_RESOURCE_COORDINATE::default()];
            let size = [D3D12_TILE_REGION_SIZE { NumTiles: m.count, UseBox: false.into(), ..Default::default() }];
            unsafe {
                queue.UpdateTileMappings(
                    &m.resource,
                    1,
                    Some(first.as_ptr()),
                    Some(size.as_ptr()),
                    &m.heap,
                    batch.starts.len() as u32,
                    None,
                    Some(batch.starts.as_ptr()),
                    Some(batch.counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
        }
    });
    host.geometry_tiles_sent();
    crate::host::retire(mappings);
}

// This runs only after the first layout has decided to share (including by need).
fn shared_backing(why: Option<&'static str>, tiled: impl FnOnce() -> bool) -> Option<(&'static str, bool)> {
    Some((why?, tiled()))
}

fn tiled_gate(one_heap: bool, tier: i32, nvidia: bool, wine: bool) -> bool {
    one_heap && tier >= D3D12_TILED_RESOURCES_TIER_2.0 && nvidia && !wine
}

fn whole_in_tiles(desc: &D3D12_RESOURCE_DESC, tier: i32) -> bool {
    desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER
        || (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL).0 != 0
        || (desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D && tier < D3D12_TILED_RESOURCES_TIER_3.0)
}

fn isolate(
    descs: &[D3D12_RESOURCE_DESC],
    sizes: &[u64],
    pages_of: &[Vec<[usize; 2]>],
    covered: &[Vec<bool>],
    shares: &mut [Vec<bool>],
) -> usize {
    let cover = |i: usize| Cover { pages: &pages_of[i], covered: &covered[i], host: sizes[i] };
    keep_apart(descs, sizes, shares, |i, j| !fully_overlapping(&cover(i), &cover(j)))
}

fn keep_apart(
    descs: &[D3D12_RESOURCE_DESC],
    sizes: &[u64],
    shares: &mut [Vec<bool>],
    partial: impl Fn(usize, usize) -> bool,
) -> usize {
    let n = descs.len();
    let mut apart = vec![false; n];
    for i in 0..n {
        for j in (i + 1)..n {
            if shares[i][j] && cross_format_hdr(&descs[i], &descs[j]) && partial(i, j) {
                apart[if sizes[i] <= sizes[j] { i } else { j }] = true;
            }
        }
    }
    for i in (0..n).filter(|&i| apart[i]) {
        for j in 0..n {
            shares[i][j] = false;
            shares[j][i] = false;
        }
    }
    apart.iter().filter(|&&a| a).count()
}

fn cross_format_hdr(a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC) -> bool {
    let rw = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let hdr_rw = |d: &D3D12_RESOURCE_DESC| {
        d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
            && (d.Flags & rw).0 != 0
            && matches!(d.Format, DXGI_FORMAT_R11G11B10_FLOAT | DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R32G32B32A32_FLOAT)
    };
    a.Format != b.Format && hdr_rw(a) && hdr_rw(b)
}

struct Cover<'a> {
    pages: &'a [[usize; 2]],
    covered: &'a [bool],
    host: u64,
}

fn fully_overlapping(a: &Cover, b: &Cover) -> bool {
    let whole = |c: &Cover| {
        c.covered.len() == c.pages.len() && c.covered.iter().all(|&on| on) && c.host == c.pages.len() as u64 * PAGE as u64
    };
    a.pages == b.pages && whole(a) && whole(b)
}

fn partly_shared(a: &[u32], b: &[u32]) -> bool {
    a != b && a.iter().any(|t| b.contains(t))
}

fn partly_placed((heap_a, at_a, size_a): (usize, u64, u64), (heap_b, at_b, size_b): (usize, u64, u64)) -> bool {
    heap_a == heap_b && (at_a, size_a) != (at_b, size_b) && at_a < at_b + size_b && at_b < at_a + size_a
}

type Span = ([usize; 2], usize, usize);

fn covered_pages(pages: &[[usize; 2]], spans: &[Span]) -> Vec<bool> {
    pages.iter().map(|&page| spans.iter().any(|&(p, lo, hi)| p == page && lo == 0 && hi == PAGE)).collect()
}

fn common_bytes(spans: &[&[Span]]) -> Vec<Vec<u64>> {
    let n = spans.len();
    let mut on_page: HashMap<[usize; 2], Vec<(usize, usize, usize)>> = HashMap::new();
    for (i, its) in spans.iter().enumerate() {
        for &(page, lo, hi) in its.iter() {
            on_page.entry(page).or_default().push((i, lo, hi));
        }
    }
    let mut common = vec![vec![0u64; n]; n];
    for there in on_page.values() {
        for &(i, a0, a1) in there {
            for &(j, b0, b1) in there {
                if i != j && a1.min(b1) > a0.max(b0) {
                    common[i][j] += (a1.min(b1) - a0.max(b0)) as u64;
                }
            }
        }
    }
    common
}

struct Tiles<'a> {
    whole: &'a [bool],
    pages_of: &'a [Vec<[usize; 2]>],
    covered: &'a [Vec<bool>],
    shares: &'a [Vec<bool>],
    budget: &'a [Vec<u32>],
}

struct TileHeap {
    on: Vec<Vec<usize>>,
    keyed: HashMap<[usize; 2], Vec<usize>>,
    used: Vec<Vec<u32>>,
}

impl TileHeap {
    fn joins(&self, t: usize, i: usize, rules: &Tiles, more: &HashMap<usize, u32>) -> bool {
        self.on[t].iter().all(|&j| {
            j != i && rules.shares[i][j] && self.used[i][j] + more.get(&j).copied().unwrap_or(0) < rules.budget[i][j]
        })
    }

    fn join(&mut self, t: usize, i: usize) {
        for k in 0..self.on[t].len() {
            let j = self.on[t][k];
            self.used[i][j] += 1;
            self.used[j][i] += 1;
        }
        self.on[t].push(i);
    }

    fn fresh(&mut self, i: usize, page: Option<[usize; 2]>) -> usize {
        self.on.push(vec![i]);
        let t = self.on.len() - 1;
        if let Some(page) = page {
            self.keyed.entry(page).or_default().push(t);
        }
        t
    }
}

fn tile_layout(sizes: &[(u64, u64)], rules: &Tiles) -> (Vec<u64>, Vec<Option<Vec<u32>>>, u64) {
    let tile = PAGE as u64;
    let n = sizes.len();
    let tiles_of = |i: usize| sizes[i].0.div_ceil(tile) as usize;
    let shared_page = |i: usize, k: usize| rules.pages_of[i].get(k).copied().filter(|_| rules.covered[i].get(k) == Some(&true));
    let mut heap = TileHeap { on: Vec::new(), keyed: HashMap::new(), used: vec![vec![0; n]; n] };
    let mut offsets = vec![0u64; n];
    let mut wholes: Vec<usize> = (0..n).filter(|&i| rules.whole[i]).collect();
    wholes.sort_by_key(|&i| (std::cmp::Reverse(sizes[i].0), i));
    for i in wholes {
        let (count, step) = (tiles_of(i), (sizes[i].1 / tile).max(1) as usize);
        let takes = |heap: &TileHeap, at: usize| {
            let mut more: HashMap<usize, u32> = HashMap::new();
            (0..count).all(|k| {
                let t = at + k;
                if heap.on.get(t).is_none_or(Vec::is_empty) {
                    return true;
                }
                let joins = shared_page(i, k).is_some_and(|p| heap.keyed.get(&p).is_some_and(|ts| ts.contains(&t)))
                    && heap.joins(t, i, rules, &more);
                if joins {
                    for &j in &heap.on[t] {
                        *more.entry(j).or_default() += 1;
                    }
                }
                joins
            })
        };
        let mut at = 0;
        while !takes(&heap, at) {
            at += step;
        }
        if heap.on.len() < at + count {
            heap.on.resize(at + count, Vec::new());
        }
        for k in 0..count {
            let t = at + k;
            if heap.on[t].is_empty() {
                heap.on[t].push(i);
                if let Some(page) = shared_page(i, k) {
                    heap.keyed.entry(page).or_default().push(t);
                }
            } else {
                heap.join(t, i);
            }
        }
        offsets[i] = at as u64 * tile;
    }
    let mut maps: Vec<Option<Vec<u32>>> = vec![None; n];
    let none = HashMap::new();
    for i in (0..n).filter(|&i| !rules.whole[i]) {
        let mut map = Vec::with_capacity(tiles_of(i));
        for k in 0..tiles_of(i) {
            let page = shared_page(i, k);
            let found = page.and_then(|p| heap.keyed.get(&p)?.iter().copied().find(|&t| heap.joins(t, i, rules, &none)));
            let t = match found {
                Some(t) => {
                    heap.join(t, i);
                    t
                }
                None => heap.fresh(i, page),
            };
            map.push(t as u32);
        }
        maps[i] = Some(map);
    }
    (offsets, maps, heap.on.len() as u64)
}

enum Why {
    Busy,
    NoHeap,
    /// The card has room for a host copy each.
    Room,
}

/// Which heap a resource of `desc` goes in on a host whose heaps hold one
/// kind: targets, other textures, buffers.
fn kind(desc: &D3D12_RESOURCE_DESC) -> usize {
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        2
    } else if (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)).0 != 0 {
        0
    } else {
        1
    }
}

/// The layout of reservation `range`, the pool's `placement`th, for
/// `members` (module comment).
fn lay_out(
    members: &BTreeMap<usize, Vec<Member>>, range: (usize, usize), placement: u64, already_shared: u64,
) -> Result<Layout, Why> {
    let host = crate::host::host().ok_or(Why::NoHeap)?;
    let pages = crate::regions::pool_pages(range.0, range.1).ok_or(Why::Busy)?;
    // (The pages come in address order.)
    let under = |from: usize, to: usize| {
        let first = pages.partition_point(|p| p.0 < from & !(PAGE - 1));
        pages[first..].iter().take_while(move |p| p.0 < to).map(|p| p.1)
    };
    struct One<'a> {
        address: usize,
        member: &'a Member,
        desc: D3D12_RESOURCE_DESC,
        size: u64,
        alignment: u64,
        heap: usize,
        /// Console byte span and per-page sub-ranges.
        bytes: u64,
        spans: Vec<Span>,
    }
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query into a structure of the size given.
    let one_heap = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&raw mut options).cast(),
            size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() as u32,
        )
    }
    .is_ok()
        && options.ResourceHeapTier.0 >= D3D12_RESOURCE_HEAP_TIER_2.0;
    let tier = options.TiledResourcesTier.0;
    let rr_enabled = crate::dlss::rr_capable();
    let mut ones = Vec::new();
    let mut by_page: HashMap<[usize; 2], Vec<usize>> = HashMap::new();
    let mut pages_of: Vec<Vec<[usize; 2]>> = Vec::new();
    for (&address, at) in members.range(range.0..range.1) {
        // Use the newest registration. Earlier layouts are still tied to
        // their original objects by Place::object.
        let Some(m) = at.last() else { continue };
        if m.exemption(&m.desc, rr_enabled).is_some() {
            continue;
        }
        // One the title gave no pages has no memory of the pool's.
        let mut its: Vec<[usize; 2]> = Vec::new();
        for page in under(address, m.end) {
            if !its.contains(&page) {
                its.push(page);
            }
        }
        if its.is_empty() {
            continue;
        }
        let (size, alignment) = if m.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            (m.desc.Width.next_multiple_of(PAGE as u64), PAGE as u64)
        } else {
            // SAFETY: a plain query on a live device.
            let info = unsafe { host.device.GetResourceAllocationInfo(0, &[m.desc]) };
            if info.SizeInBytes == u64::MAX || info.Alignment == 0 {
                continue;
            }
            // What it takes made castable, where the host says: no less
            // than that.
            let castable = castable_info(host, &m.desc, &m.casts);
            (
                info.SizeInBytes.max(castable.map_or(0, |c| c.0)),
                info.Alignment.max(castable.map_or(0, |c| c.1)).max(PAGE as u64),
            )
        };
        for &page in &its {
            by_page.entry(page).or_default().push(ones.len());
        }
        pages_of.push(its);
        let first = pages.partition_point(|p| p.0 < address & !(PAGE - 1));
        let spans = pages[first..]
            .iter()
            .take_while(|p| p.0 < m.end)
            .map(|p| (p.1, address.max(p.0) - p.0, m.end.min(p.0 + PAGE) - p.0))
            .collect();
        ones.push(One {
            address,
            member: m,
            desc: m.desc,
            size,
            alignment,
            heap: if one_heap { 0 } else { kind(&m.desc) },
            bytes: (m.end - address) as u64,
            spans,
        });
    }
    let own: u64 = ones.iter().map(|o| o.size).sum();
    let figures = crate::cardmem::figures();
    let non_alias_local = figures.map_or(0, |f| f.used.saturating_sub(already_shared));
    let sharing = crate::cardmem::share_pool_of(own, figures, non_alias_local);
    let Some((why, tiled)) = shared_backing(sharing, || tiled_gate(one_heap, tier, host.is_discrete_nvidia(), crate::host::on_wine())) else {
        if crate::hostmem::telemetry_enabled() {
            tracing::info!(target: "vram_telemetry", own_bytes = own, "alias_pool_layout: own backing");
        }
        return Err(Why::Room);
    };
    for one in &mut ones {
        if tiled && !whole_in_tiles(&one.desc, tier) && let Some(size) = tiled_size(host, &one.desc) {
            one.size = one.size.max(size);
        }
    }
    let mut shares: Vec<Vec<bool>> = vec![vec![false; ones.len()]; ones.len()];
    for there in by_page.values() {
        for &i in there {
            for &j in there {
                shares[i][j] = i != j;
            }
        }
    }
    let descs: Vec<D3D12_RESOURCE_DESC> = ones.iter().map(|o| o.desc).collect();
    let sizes: Vec<u64> = ones.iter().map(|o| o.size).collect();
    let covered: Vec<Vec<bool>> = ones.iter().zip(&pages_of).map(|(o, pages)| covered_pages(pages, &o.spans)).collect();
    let mut isolated = isolate(&descs, &sizes, &pages_of, &covered, &mut shares);
    // Alias-pool overlap guard: two alias-pool members
    // that share a console physical page usually overlap on only part of their bytes,
    // and the title reads retained bytes from the non-overlapping part even across an
    // UNDEFINED barrier. Allowing arbitrary host overlap overwrote those bytes and
    // produced bright red/blue/purple outlines along water edges and silhouettes over
    // water. Limit host overlap to each pair's common console bytes scaled to host size.
    let max_overlap: Option<Vec<Vec<u64>>> = alias_overlap_limit().then(|| {
        let spans: Vec<&[Span]> = ones.iter().map(|o| o.spans.as_slice()).collect();
        let common = common_bytes(&spans);
        let mut allowed = vec![vec![0u64; ones.len()]; ones.len()];
        for i in 0..ones.len() {
            for j in 0..ones.len() {
                if shares[i][j] {
                    allowed[i][j] = allowed_overlap(common[i][j], ones[i].bytes, ones[i].size, ones[j].bytes, ones[j].size);
                }
            }
        }
        allowed
    });
    let heaps_n = if one_heap { 1 } else { 3 };
    let (offsets, placed, baseline_held, maps) = loop {
        let laid = if tiled {
            let whole: Vec<bool> = ones.iter().map(|o| whole_in_tiles(&o.desc, tier)).collect();
            let sized: Vec<(u64, u64)> = ones.iter().map(|o| (o.size, o.alignment)).collect();
            let budget: Vec<Vec<u32>> = match &max_overlap {
                Some(allowed) => allowed
                    .iter()
                    .map(|row| row.iter().map(|&b| u32::try_from(b / PAGE as u64).unwrap_or(u32::MAX)).collect())
                    .collect(),
                None => vec![vec![u32::MAX; ones.len()]; ones.len()],
            };
            let rules = Tiles { whole: &whole, pages_of: &pages_of, covered: &covered, shares: &shares, budget: &budget };
            let (offsets, maps, top) = tile_layout(&sized, &rules);
            let mut placed: Vec<(u64, u64, usize)> =
                (0..ones.len()).filter(|&i| whole[i]).map(|i| (offsets[i], offsets[i] + ones[i].size, i)).collect();
            placed.push((0, top * PAGE as u64, usize::MAX));
            (offsets, vec![placed], own, maps)
        } else {
            let items: Vec<(u64, u64, usize, usize)> = ones.iter().map(|o| (o.size, o.alignment, o.heap, o.address)).collect();
            let (offsets, placed, held) = pack_alias_heaps(&items, &shares, max_overlap.as_deref(), heaps_n);
            (offsets, placed, held, vec![None; ones.len()])
        };
        let (offsets, maps) = (&laid.0, &laid.3);
        let more = keep_apart(&descs, &sizes, &mut shares, |i, j| match (&maps[i], &maps[j]) {
            (Some(a), Some(b)) => partly_shared(a, b),
            (None, None) => partly_placed((ones[i].heap, offsets[i], sizes[i]), (ones[j].heap, offsets[j], sizes[j])),
            _ => false,
        });
        if more == 0 {
            break laid;
        }
        isolated += more;
    };
    if isolated != 0 {
        tracing::info!(isolated, tiled, "alias pool: kept partially overlapping cross-format HDR textures apart");
    }
    let tile_maps: Vec<Option<TileMap>> = maps
        .into_iter()
        .enumerate()
        .map(|(i, map)| {
            let exact = (0..ones.len()).any(|j| shares[i][j] && cross_format_hdr(&descs[i], &descs[j]));
            map.map(|tiles| TileMap { tiles: tiles.into(), exact })
        })
        .collect();
    let flags: [D3D12_HEAP_FLAGS; 3] = if one_heap {
        [D3D12_HEAP_FLAG_NONE; 3]
    } else {
        [D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS]
    };
    let mut heaps: Vec<ID3D12Heap> = Vec::new();
    let mut lifetimes = Vec::new();
    let mut held = 0u64;
    for (n, there) in placed.iter().enumerate() {
        let top = there.iter().map(|p| p.1).max().unwrap_or(0).max(PAGE as u64).next_multiple_of(PAGE as u64);
        let alignment = there.iter().map(|p| ones.get(p.2).map_or(PAGE as u64, |o| o.alignment)).max().unwrap_or(PAGE as u64);
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: top.next_multiple_of(alignment),
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: alignment,
            Flags: flags[n],
        };
        let made = crate::cardmem::commit::retry_d3d12_oom("alias pool heap", desc.SizeInBytes, || {
            let mut heap: Option<ID3D12Heap> = None;
            // SAFETY: plain creation.
            unsafe { host.device.CreateHeap(&desc, &mut heap) }?;
            heap.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_OUTOFMEMORY))
        });
        let Ok(heap) = made else {
            tracing::warn!(
                error = ?made.err(),
                bytes = desc.SizeInBytes,
                "alias pool: no heap for its host copies: each gets memory of its own"
            );
            return Err(Why::NoHeap);
        };
        lifetimes.extend(HeapTag::attach(&heap, desc.SizeInBytes));
        crate::hostmem::heap(crate::hostmem::Pool::AliasPool, &heap);
        crate::residency::set_heap(&host.device, &heap, crate::residency::Priority::Critical);
        crate::host::name(&heap, || format!("the alias pool {:#x}+{:#x}, heap {n}", range.0, range.1 - range.0));
        held += desc.SizeInBytes;
        heaps.push(heap);
    }
    COUNT[LAID_OUT].fetch_add(1, Relaxed);
    LAST[0].store(ones.len() as u64, Relaxed);
    LAST[1].store(own, Relaxed);
    LAST[2].store(held, Relaxed);
    let saved_mb = baseline_held.saturating_sub(held) >> 20;
    if crate::hostmem::telemetry_enabled() {
        tracing::info!(
            target: "vram_telemetry",
            own_bytes = own,
            shared_bytes = held,
            heaps = heaps.len(),
            tiled,
            saved_mib = saved_mb,
            members = ones.len(),
            baseline_bytes = baseline_held,
            reason = why,
            "alias_pool_layout: shared backing"
        );
    }
    let occupied: Vec<(usize, Vec<u32>)> = ones
        .iter()
        .enumerate()
        .map(|(i, one)| {
            let tile = PAGE as u64;
            let own = || (offsets[i] / tile) as u32..(offsets[i] + one.size).div_ceil(tile) as u32;
            (one.heap, tile_maps[i].as_ref().map_or_else(|| own().collect(), |map| map.tiles.to_vec()))
        })
        .collect();
    let is_buffer = |i: usize| ones[i].desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
    let tenants = Arc::new(Tenants::new(rivals_of(&occupied), is_buffer));
    let places = ones
        .iter()
        .zip(tile_maps)
        .enumerate()
        .map(|(i, (o, tiles))| (o.address, Place {
            object: o.member.object, heap: o.heap, offset: offsets[i],
            desc: o.member.desc, tiles, seat: i,
        }))
        .collect();
    Ok(Layout { range, placement, heaps, places, heap_bytes: held, own_bytes: own, lifetimes, tenants })
}

/// Evaluates one deterministic placement `(order, max_overlap_fit)` for
/// `items = [(size, alignment, heap, tie_key)]` under the strict overlap rule
/// (`i` and `j` may overlap iff `shares[i][j]` and the overlap does not exceed
/// `max_overlap[i][j]` when bounded), returning `(offsets, placed, total_heap_bytes)`.
fn pack_one_order(
    items: &[(u64, u64, usize, usize)],
    shares: &[Vec<bool>],
    max_overlap: Option<&[Vec<u64>]>,
    heaps_n: usize,
    order: &[usize],
    max_overlap_fit: bool,
) -> (Vec<u64>, Vec<Vec<(u64, u64, usize)>>, u64) {
    let mut placed: Vec<Vec<(u64, u64, usize)>> = vec![Vec::new(); heaps_n];
    let mut ends: Vec<Vec<u64>> = vec![vec![0]; heaps_n];
    let mut heap_top: Vec<u64> = vec![0; heaps_n];
    let mut offsets = vec![0u64; items.len()];
    for &i in order {
        let (size, alignment, heap, _) = items[i];
        let there = &mut placed[heap];
        let cur_top = heap_top[heap];
        let at = if !max_overlap_fit {
            ends[heap]
                .iter()
                .map(|&end| end.next_multiple_of(alignment))
                .find(|&at| {
                    there.iter().all(|&(from, to, j)| {
                        if to <= at || from >= at + size {
                            return true;
                        }
                        if !shares[i][j] {
                            return false;
                        }
                        match max_overlap {
                            Some(lim) => to.min(at + size) - from.max(at) <= lim[i][j],
                            None => true,
                        }
                    })
                })
                .unwrap_or(0)
        } else {
            let mut best: Option<(u64, u64, u64)> = None;
            let mut last_at = u64::MAX;
            for &end in &ends[heap] {
                let at = end.next_multiple_of(alignment);
                if at == last_at {
                    continue;
                }
                last_at = at;
                let end_at = at + size;
                let mut valid = true;
                let mut overlap = 0u64;
                for &(from, to, j) in there.iter() {
                    if to <= at || from >= end_at {
                        continue;
                    }
                    if !shares[i][j] {
                        valid = false;
                        break;
                    }
                    let ov = to.min(end_at) - from.max(at);
                    if let Some(lim) = max_overlap
                        && ov > lim[i][j]
                    {
                        valid = false;
                        break;
                    }
                    overlap += ov;
                }
                if !valid {
                    continue;
                }
                let new_top = cur_top.max(end_at);
                let better = match best {
                    None => true,
                    Some((b_top, b_ov, b_at)) => {
                        new_top < b_top
                            || (new_top == b_top && (overlap > b_ov || (overlap == b_ov && at < b_at)))
                    }
                };
                if better {
                    best = Some((new_top, overlap, at));
                }
            }
            best.map_or(0, |(_, _, at)| at)
        };
        offsets[i] = at;
        let end = at + size;
        there.push((at, end, i));
        heap_top[heap] = heap_top[heap].max(end);
        let ends = &mut ends[heap];
        if let Err(spot) = ends.binary_search(&end) {
            ends.insert(spot, end);
        }
    }
    let total_bytes: u64 = placed
        .iter()
        .map(|there| {
            let top = there
                .iter()
                .map(|p| p.1)
                .max()
                .unwrap_or(0)
                .max(PAGE as u64)
                .next_multiple_of(PAGE as u64);
            let align = there
                .iter()
                .map(|p| items[p.2].1)
                .max()
                .unwrap_or(PAGE as u64);
            top.next_multiple_of(align)
        })
        .sum();
    (offsets, placed, total_bytes)
}

/// Packs alias-pool members across several fast deterministic orderings and
/// overlap-fit heuristics, returning the smallest valid layout alongside the
/// original greedy baseline's total byte size.
fn pack_alias_heaps(
    items: &[(u64, u64, usize, usize)],
    shares: &[Vec<bool>],
    max_overlap: Option<&[Vec<u64>]>,
    heaps_n: usize,
) -> (Vec<u64>, Vec<Vec<(u64, u64, usize)>>, u64) {
    let n = items.len();
    let mut size_order: Vec<usize> = (0..n).collect();
    size_order.sort_by_key(|&i| (std::cmp::Reverse(items[i].0), items[i].3));

    let baseline = pack_one_order(items, shares, max_overlap, heaps_n, &size_order, false);
    let baseline_bytes = baseline.2;
    if n <= 2 {
        return (baseline.0, baseline.1, baseline_bytes);
    }

    let mut conflict_weight = vec![0u64; n];
    let mut conflict_degree = vec![0u64; n];
    let mut sharing_degree = vec![0usize; n];
    for i in 0..n {
        let mut cw = 0u64;
        let mut cd = 0u64;
        let mut sd = 0usize;
        for j in 0..n {
            if i == j || items[i].2 != items[j].2 {
                continue;
            }
            let can_overlap = shares[i][j] && max_overlap.is_none_or(|lim| lim[i][j] > 0);
            if can_overlap {
                sd += 1;
            } else {
                cw = cw.saturating_add(items[j].0);
                cd += 1;
            }
        }
        conflict_weight[i] = cw;
        conflict_degree[i] = cd;
        sharing_degree[i] = sd;
    }

    let mut cw_order: Vec<usize> = (0..n).collect();
    cw_order.sort_by_key(|&i| (std::cmp::Reverse(conflict_weight[i]), std::cmp::Reverse(items[i].0), items[i].3));

    let mut pinned_order: Vec<usize> = (0..n).collect();
    pinned_order.sort_by_key(|&i| (sharing_degree[i], std::cmp::Reverse(items[i].0), items[i].3));

    let mut prod_order: Vec<usize> = (0..n).collect();
    prod_order.sort_by_key(|&i| (std::cmp::Reverse(items[i].0.saturating_mul(conflict_degree[i] + 1)), items[i].3));

    let mut best = baseline;
    for (order, max_ov) in [
        (&size_order, true),
        (&cw_order, false),
        (&cw_order, true),
        (&pinned_order, false),
        (&pinned_order, true),
        (&prod_order, true),
    ] {
        let cand = pack_one_order(items, shares, max_overlap, heaps_n, order, max_ov);
        if cand.2 < best.2 {
            best = cand;
        }
    }
    (best.0, best.1, baseline_bytes)
}

/// Whether alias-pool host overlaps are bounded to each pair's common console bytes
/// (`LARP_ALIAS_OVERLAP_LIMIT`: unset or anything but `0` is on).
fn alias_overlap_limit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("LARP_ALIAS_OVERLAP_LIMIT")
            .is_none_or(|v| v.to_str().map(str::trim) != Some("0"));
        tracing::info!(on, "alias pool: common-byte overlap limit (LARP_ALIAS_OVERLAP_LIMIT)");
        on
    })
}

/// Maximum host byte overlap allowed between two alias-pool members that share `common`
/// console bytes, scaled to the smaller of each member's host size fraction.
fn allowed_overlap(common: u64, bytes_a: u64, size_a: u64, bytes_b: u64, size_b: u64) -> u64 {
    let scaled = |bytes: u64, size: u64| {
        (common.min(bytes) as u128 * size as u128 / bytes.max(1) as u128) as u64
    };
    scaled(bytes_a, size_a).min(scaled(bytes_b, size_b))
}

/// The size and alignment of a texture of `desc` made castable to `casts`,
/// where there are any and the host has the call that says.
fn castable_info(host: &crate::host::Host, desc: &D3D12_RESOURCE_DESC, casts: &[u32]) -> Option<(u64, u64)> {
    use windows::Win32::Graphics::Direct3D12::{D3D12_MIP_REGION, D3D12_RESOURCE_DESC1, ID3D12Device12};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    use windows::core::Interface;
    if casts.is_empty() {
        return None;
    }
    let device: ID3D12Device12 = host.device.cast().ok()?;
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: desc.Dimension,
        Alignment: desc.Alignment,
        Width: desc.Width,
        Height: desc.Height,
        DepthOrArraySize: desc.DepthOrArraySize,
        MipLevels: desc.MipLevels,
        Format: desc.Format,
        SampleDesc: desc.SampleDesc,
        Layout: desc.Layout,
        Flags: desc.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    let formats: Vec<DXGI_FORMAT> = casts.iter().map(|&f| DXGI_FORMAT(f as i32)).collect();
    let (count, list) = (formats.len() as u32, formats.as_ptr());
    // SAFETY: one description, its one list of `count` formats.
    let info = unsafe { device.GetResourceAllocationInfo3(0, 1, &desc1, Some(&count), Some(&list), None) };
    (info.SizeInBytes != u64::MAX && info.Alignment != 0).then_some((info.SizeInBytes, info.Alignment))
}

#[derive(Default)]
pub(crate) struct VramSnapshot {
    pub(crate) active_heaps: usize,
    pub(crate) active_bytes: u64,
    pub(crate) replaced_heaps: usize,
    pub(crate) replaced_bytes: u64,
    pub(crate) own_bytes: u64,
    pub(crate) tiled: usize,
    pub(crate) placed: usize,
    pub(crate) own_fallbacks: u64,
    pub(crate) exempt: [[u64; 2]; EXEMPT_REASONS.len()],
    pub(crate) rr_pt_shared: u64,
    pub(crate) rr_pt_resets: u64,
}

/// Atomic counters only. A dump need not lock or walk the layouts.
pub(crate) fn counter_snapshot() -> VramSnapshot {
    VramSnapshot {
        // A tiled placement failure also reaches REFUSED at its caller.
        own_fallbacks: [LATE, UNLIKE, REFUSED, BUSY, NO_HEAP, REFUSED_RANGE]
            .iter().map(|&i| COUNT[i].load(Relaxed)).sum(),
        exempt: exempt_figures(),
        rr_pt_shared: RR_PT_LATE.load(Relaxed),
        rr_pt_resets: RR_PT_RESETS.load(Relaxed),
        ..VramSnapshot::default()
    }
}

pub(crate) fn vram_snapshot() -> VramSnapshot {
    let guard = state();
    let mut snapshot = counter_snapshot();
    let Some(state) = guard.as_ref() else { return snapshot };
    for layout in &state.layouts {
        snapshot.active_heaps += layout.heaps.len();
        snapshot.active_bytes += layout.heap_bytes;
        snapshot.own_bytes += layout.own_bytes;
        for place in layout.places.values() {
            snapshot.tiled += usize::from(place.tiles.is_some());
            snapshot.placed += usize::from(place.tiles.is_none());
        }
    }
    for replaced in &state.replaced {
        snapshot.replaced_heaps += replaced.heaps.len();
        snapshot.replaced_bytes += replaced.heap_bytes;
    }
    for heap in state.lingering.iter().flat_map(|l| &l.heaps).filter(|h| h.alive()) {
        snapshot.replaced_heaps += 1;
        snapshot.replaced_bytes += heap.bytes;
    }
    snapshot
}

#[cfg(test)]
pub(crate) fn same_tiles_for_test(first: usize, second: usize) -> bool {
    state().as_ref().is_some_and(|s| s.layouts.iter().any(|l| {
        let tiles = |at| l.places.get(&at)?.tiles.as_ref().map(|m| m.tiles.as_ref());
        matches!((tiles(first), tiles(second)), (Some(a), Some(b)) if !a.is_empty() && a == b)
    }))
}

/// The diagnostics report's line.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].load(Relaxed));
    let members = state().as_ref().map_or(0, |s| s.members.len());
    tracing::debug!(
        "memory of the alias pool, shared on the host (on: {}): {members} title objects in it now; layouts made {}, the last \
         of {} members, {} MB with memory of its own each, {} MB in its heaps; host copies placed in a heap since the start: \
         {} textures, {} buffers; made with memory of their own: {} not in the layout (made after it), {} of another \
         description than laid out, {} whose placement the host refused (each expected 0); layouts put off because the \
         pages' table was busy {}, heaps refused {}, reserved copies with more tiles than laid out {}",
        u8::from(crate::cardmem::share_pool()),
        c[LAID_OUT],
        LAST[0].load(Relaxed),
        LAST[1].load(Relaxed) >> 20,
        LAST[2].load(Relaxed) >> 20,
        c[PLACED_TEXTURES],
        c[PLACED_BUFFERS],
        c[LATE],
        c[UNLIKE],
        c[REFUSED],
        c[BUSY],
        c[NO_HEAP],
        c[MORE_TILES],
    );
    report_exempt();
}

#[cfg(test)]
mod tenancy_tests {
    use super::*;
    use crate::barriers::{LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, WHOLE};

    const UAV: u32 = LAYOUT_UNORDERED_ACCESS;
    const MIP: fn(u32) -> [u32; 6] = |mip| [mip, 0, 0, 0, 0, 0];

    fn sharing(shapes: &[[u32; 3]]) -> Vec<Tenancy> {
        let n = shapes.len();
        let rivals = (0..n).map(|i| (0..n).filter(|&j| j != i).collect()).collect();
        seated(Tenants::new(rivals, |_| false), shapes)
    }

    fn seated(tenants: Tenants, shapes: &[[u32; 3]]) -> Vec<Tenancy> {
        let tenants = Arc::new(tenants);
        shapes.iter().enumerate().map(|(i, &shape)| Tenancy::new(tenants.clone(), i, shape)).collect()
    }

    struct List(u64, Arc<()>);

    impl List {
        fn new(id: u64) -> Self {
            Self(id, Arc::new(()))
        }

        fn enter(&self, member: &Tenancy) -> Tenure {
            member.enter(self.0, &Arc::downgrade(&self.1), WHOLE, UAV)
        }
    }

    #[test]
    fn a_member_keeps_its_pages_until_another_is_submitted_over_them() {
        let [a, b] = &sharing(&[[1, 1, 1]; 2])[..] else { unreachable!() };
        let first = List::new(1);
        assert_eq!(first.enter(a), Tenure::Unknown);
        a.settle(WHOLE, UAV);
        a.settle(WHOLE, LAYOUT_SHADER_RESOURCE);
        a.settle(WHOLE, LAYOUT_UNDEFINED);
        assert_eq!(List::new(2).enter(a), Tenure::Own);
        a.settle(WHOLE, UAV);
        let third = List::new(3);
        assert_eq!(third.enter(b), Tenure::Foreign);
        b.settle(WHOLE, UAV);
        assert_eq!(List::new(4).enter(a), Tenure::Foreign);
    }

    #[test]
    fn one_list_orders_its_own_members() {
        let [a, b] = &sharing(&[[1, 1, 1]; 2])[..] else { unreachable!() };
        let list = List::new(1);
        let _elsewhere = (List::new(2), List::new(3));
        assert_eq!(_elsewhere.0.enter(b), Tenure::Unknown);
        assert_eq!(list.enter(a), Tenure::Unknown);
        assert_eq!(list.enter(a), Tenure::Own);
        assert_eq!(list.enter(b), Tenure::Foreign);
        assert_eq!(list.enter(a), Tenure::Foreign);
        assert_eq!(list.enter(a), Tenure::Own);
    }

    #[test]
    fn a_list_not_submitted_yet_leaves_the_owner_unknown_and_a_dropped_one_does_not() {
        let [a, b] = &sharing(&[[1, 1, 1]; 2])[..] else { unreachable!() };
        a.settle(WHOLE, UAV);
        let open = List::new(1);
        assert_eq!(open.enter(b), Tenure::Foreign);
        assert_eq!(List::new(2).enter(a), Tenure::Unknown);
        drop(open);
        assert_eq!(List::new(3).enter(a), Tenure::Own);
    }

    #[test]
    fn a_list_submitted_out_of_the_order_it_was_judged_in_is_not_believed_again() {
        let [a, b] = &sharing(&[[1, 1, 1]; 2])[..] else { unreachable!() };
        a.settle(WHOLE, UAV);
        let (early, late) = (List::new(1), List::new(2));
        assert_eq!(early.enter(a), Tenure::Own);
        assert_eq!(late.enter(b), Tenure::Unknown);
        let before = tenures_misjudged();
        b.settle(WHOLE, UAV);
        a.settle(WHOLE, UAV);
        assert_eq!(tenures_misjudged() - before, 1);
        assert_eq!(List::new(3).enter(a), Tenure::Unknown);
    }

    #[test]
    fn each_mip_is_judged_by_its_own_last_owner() {
        let [a, b] = &sharing(&[[2, 1, 1], [1, 1, 1]])[..] else { unreachable!() };
        a.settle(WHOLE, UAV);
        b.settle(WHOLE, UAV);
        a.settle(MIP(0), UAV);
        let enter = |sub| {
            let list = List::new(9);
            a.enter(9, &Arc::downgrade(&list.1), sub, UAV)
        };
        assert_eq!([MIP(0), MIP(1), WHOLE].map(enter), [Tenure::Own, Tenure::Foreign, Tenure::Unknown]);
    }

    #[test]
    fn a_member_beside_a_buffer_is_never_judged() {
        let rivals = vec![vec![1], vec![0], vec![]];
        let members = seated(Tenants::new(rivals, |i| i == 1), &[[1, 1, 1]; 3]);
        members[0].settle(WHOLE, UAV);
        members[2].settle(WHOLE, UAV);
        assert_eq!(List::new(1).enter(&members[0]), Tenure::Unknown);
        assert_eq!(List::new(2).enter(&members[2]), Tenure::Own);
    }

    #[test]
    fn rivals_are_the_members_on_a_common_tile_of_one_heap() {
        let tiles = [(0, vec![0, 1, 2]), (0, vec![2, 3]), (0, vec![4]), (1, vec![2]), (0, vec![9, 1, 3])];
        assert_eq!(rivals_of(&tiles), [vec![1, 4], vec![0, 4], vec![], vec![], vec![0, 1]]);
    }
}

#[cfg(test)]
mod tests {
    use super::{PAGE, allowed_overlap, pack_alias_heaps};

    #[test]
    fn allowed_overlap_scales_common_console_bytes_to_host_size() {
        assert_eq!(allowed_overlap(1 << 20, 4 << 20, 4 << 20, 2 << 20, 3 << 20), 1 << 20);
        assert_eq!(allowed_overlap(0, 4 << 20, 4 << 20, 2 << 20, 2 << 20), 0);
        assert_eq!(allowed_overlap(2 << 20, 4 << 20, 4 << 20, 2 << 20, 2 << 20), 2 << 20);
    }

    #[test]
    fn multi_order_packer_respects_sharing_alignment_and_beats_or_matches_greedy() {
        let m = PAGE as u64;
        let items = vec![
            (4 * m, m, 0, 0x1000),
            (3 * m, m, 0, 0x2000),
            (3 * m, m, 0, 0x3000),
            (3 * m, m, 0, 0x4000),
            (3 * m, m, 0, 0x5000),
        ];
        let mut shares = vec![vec![false; 5]; 5];
        for (a, b) in [(0, 1), (0, 2), (1, 3), (2, 4), (3, 4)] {
            shares[a][b] = true;
            shares[b][a] = true;
        }
        let (offsets, placed, baseline) = pack_alias_heaps(&items, &shares, None, 1);
        let packed_top = placed[0].iter().map(|p| p.1).max().unwrap_or(0);
        assert!(packed_top <= baseline, "packed {packed_top} exceeded baseline {baseline}");
        for &(a_from, a_to, i) in &placed[0] {
            assert_eq!(offsets[i], a_from);
            assert_eq!(a_from % items[i].1, 0);
            for &(b_from, b_to, j) in &placed[0] {
                if i != j && a_from < b_to && b_from < a_to {
                    assert!(shares[i][j], "non-sharing items {i} and {j} overlapped");
                }
            }
        }
    }
}

#[cfg(test)]
mod tiled_tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_FLAG_NONE, D3D12_TILED_RESOURCES_TIER_1};
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT};

    const T: u64 = PAGE as u64;

    fn xorshift(seed: u64) -> impl FnMut(u64) -> u64 {
        let mut seed = seed;
        move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        }
    }

    fn tiles_of_layout(sizes: &[(u64, u64)], whole: &[bool], offsets: &[u64], maps: &[Option<Vec<u32>>], top: u64) -> Vec<Vec<usize>> {
        let mut on: Vec<Vec<usize>> = vec![Vec::new(); top as usize];
        for i in 0..sizes.len() {
            if whole[i] {
                for t in offsets[i] / T..(offsets[i] + sizes[i].0).div_ceil(T) {
                    on[t as usize].push(i);
                }
            } else {
                for &t in maps[i].as_ref().expect("a tiled member's map") {
                    on[t as usize].push(i);
                }
            }
        }
        on
    }

    fn assert_tiles_shared_only_by_sharers(on: &[Vec<usize>], shares: &[Vec<bool>]) {
        for there in on {
            for &i in there {
                for &j in there {
                    assert!(i == j || shares[i][j], "members {i} and {j} share nothing yet lie on one tile");
                }
            }
        }
    }

    fn shares_of(pages_of: &[Vec<[usize; 2]>]) -> Vec<Vec<bool>> {
        let n = pages_of.len();
        (0..n).map(|i| (0..n).map(|j| i != j && pages_of[i].iter().any(|p| pages_of[j].contains(p))).collect()).collect()
    }

    fn covered_all(pages_of: &[Vec<[usize; 2]>]) -> Vec<Vec<bool>> {
        pages_of.iter().map(|pages| vec![true; pages.len()]).collect()
    }

    fn unbounded(n: usize) -> Vec<Vec<u32>> {
        vec![vec![u32::MAX; n]; n]
    }

    fn layout(
        sizes: &[(u64, u64)],
        whole: &[bool],
        pages_of: &[Vec<[usize; 2]>],
        shares: &[Vec<bool>],
    ) -> (Vec<u64>, Vec<Option<Vec<u32>>>, u64) {
        let (covered, budget) = (covered_all(pages_of), unbounded(sizes.len()));
        tile_layout(sizes, &Tiles { whole, pages_of, covered: &covered, shares, budget: &budget })
    }

    fn assert_shared_tiles_hold_a_page_all_cover(
        on: &[Vec<usize>],
        pages_of: &[Vec<[usize; 2]>],
        covered: &[Vec<bool>],
    ) {
        let covers = |m: usize, p: &[usize; 2]| pages_of[m].iter().zip(&covered[m]).any(|(q, &full)| full && q == p);
        for there in on.iter().filter(|there| there.len() > 1) {
            assert!(
                pages_of[there[0]].iter().any(|p| there.iter().all(|&m| covers(m, p))),
                "a shared tile holds members with no fully covered common page: {there:?}"
            );
        }
    }

    fn pair_tiles(on: &[Vec<usize>], i: usize, j: usize) -> u32 {
        on.iter().filter(|there| there.contains(&i) && there.contains(&j)).count() as u32
    }

    #[test]
    fn tiled_gate_on_first_by_need_layout_requires_nvidia_and_tier_two() {
        let tier2 = D3D12_TILED_RESOURCES_TIER_2.0;
        let tier3 = D3D12_TILED_RESOURCES_TIER_3.0;
        let tier1 = D3D12_TILED_RESOURCES_TIER_1.0;
        for (budget, own) in [(14500, 4277), (11229, 2774)] {
            let why = crate::cardmem::shares_by_need(true, budget << 20, own << 20, 0, true)
                .map(crate::cardmem::ShareNeed::why);
            let first = |vendor, tier| shared_backing(why, || tiled_gate(true, tier, vendor == 0x10de, false));
            assert_eq!(first(0x10de, tier2).map(|(_, tiled)| tiled), Some(true));
            assert_eq!(first(0x10de, tier3).map(|(_, tiled)| tiled), Some(true));
            assert_eq!(first(0x1002, tier2).map(|(_, tiled)| tiled), Some(false));
            assert_eq!(first(0x8086, tier2).map(|(_, tiled)| tiled), Some(false));
        }
        let flagship = crate::cardmem::shares_by_need(true, 31419 << 20, 8000 << 20, 0, true)
            .map(crate::cardmem::ShareNeed::why);
        assert_eq!(shared_backing(flagship, || panic!("an unshared layout cannot tile")), None);
        assert!(!tiled_gate(false, tier2, true, false));
        assert!(!tiled_gate(true, tier1, true, false));
        assert!(!tiled_gate(true, tier2, true, true));
    }

    #[test]
    fn a_resources_tiles_go_to_the_heap_in_runs() {
        let short = ranges(&[4, 5, 6, 0, 1, 9]);
        assert_eq!(short.starts, [4, 0, 9]);
        assert_eq!(short.counts, [3, 2, 1]);
        for tiles in [&[][..], &[7, 7], &[9, 3, 4, 3, 0, 6, 8, 9, 10], &[u32::MAX, 0]] {
            let runs = ranges(tiles);
            assert_eq!(runs.starts.len(), runs.counts.len());
            let mapped: Vec<u32> =
                runs.starts.iter().zip(&runs.counts).flat_map(|(&start, &count)| (0..count).map(move |k| start + k)).collect();
            assert_eq!(mapped, tiles);
        }
    }

    #[test]
    fn tile_batch_reuses_storage_without_carrying_mapped_ranges_into_unmaps() {
        let mut batch = TileRanges::default();
        batch.fill(&[0, 1, 2, 7, 8, 20, 30, 31, 40, 41, 42, 43]);
        assert_eq!(batch.starts, [0, 7, 20, 30, 40]);
        assert_eq!(batch.counts, [3, 2, 1, 2, 4]);
        let (starts, counts) = (batch.starts.as_ptr(), batch.counts.as_ptr());
        batch.fill(&[17, 18]);
        assert_eq!((batch.starts.as_ptr(), batch.counts.as_ptr()), (starts, counts));
        assert_eq!(batch.starts, [17]);
        assert_eq!(batch.counts, [2]);
        batch.fill(&[]);
        assert!(batch.starts.is_empty() && batch.counts.is_empty());
    }

    #[test]
    fn a_reserved_texture_is_made_in_tiles_and_a_buffer_as_it_is() {
        let texture = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Alignment: 65536, ..Default::default() };
        assert_eq!(reserved_desc(&texture).Layout, D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE);
        assert_eq!(reserved_desc(&texture).Alignment, 0);
        let buffer = buffer_desc(1 << 16);
        assert_eq!(reserved_desc(&buffer).Layout, buffer.Layout);
    }

    #[test]
    fn buffers_depth_and_low_tier_volumes_are_placed_whole_in_the_tile_heap() {
        let tier2 = D3D12_TILED_RESOURCES_TIER_2.0;
        let tier3 = D3D12_TILED_RESOURCES_TIER_3.0;
        let color = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let depth = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, ..color };
        let volume = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D, ..color };
        assert!(!whole_in_tiles(&color, tier2));
        assert!(whole_in_tiles(&buffer_desc(1 << 20), tier3));
        assert!(whole_in_tiles(&depth, tier3));
        assert!(whole_in_tiles(&volume, tier2));
        assert!(!whole_in_tiles(&volume, tier3));
    }

    #[test]
    fn a_heap_tile_holds_only_members_that_share_a_page() {
        let page = |n: usize| [1, n];
        let sizes = [(2 * T, T), (3 * T, T), (T, T)];
        let whole = [true, false, false];
        let pages_of = vec![vec![page(1), page(2)], vec![page(1)], vec![page(3)]];
        let mut shares = vec![vec![false; 3]; 3];
        shares[0][1] = true;
        shares[1][0] = true;
        let (offsets, maps, top) = layout(&sizes, &whole, &pages_of, &shares);
        assert_eq!(offsets[0], 0);
        assert!(maps[0].is_none());
        assert_eq!(maps[1].as_deref(), Some(&[0, 2, 3][..]));
        assert_eq!(maps[2].as_deref(), Some(&[4][..]));
        assert_eq!(top, 5);
        assert_tiles_shared_only_by_sharers(&tiles_of_layout(&sizes, &whole, &offsets, &maps, top), &shares);
    }

    #[test]
    fn random_pools_never_put_members_that_share_nothing_on_one_tile() {
        let mut rnd = xorshift(0x2545_f491_4f6c_dd1d);
        for _ in 0..200 {
            let n = 2 + rnd(30) as usize;
            let pool = 4 + rnd(60) as usize;
            let mut sizes = Vec::new();
            let mut whole = Vec::new();
            let mut pages_of: Vec<Vec<[usize; 2]>> = Vec::new();
            for _ in 0..n {
                let mut its: Vec<[usize; 2]> = Vec::new();
                for _ in 0..1 + rnd(8) {
                    let page = [0, rnd(pool as u64) as usize];
                    if !its.contains(&page) {
                        its.push(page);
                    }
                }
                let tiles = (its.len() as u64 + rnd(4)).saturating_sub(1).max(1);
                sizes.push((tiles * T, T << rnd(2)));
                whole.push(rnd(4) == 0);
                pages_of.push(its);
            }
            let shares = shares_of(&pages_of);
            let covered: Vec<Vec<bool>> = pages_of.iter().map(|pages| pages.iter().map(|_| rnd(3) != 0).collect()).collect();
            let budget: Vec<Vec<u32>> = (0..n).map(|_| (0..n).map(|_| rnd(4) as u32).collect()).collect();
            let budget: Vec<Vec<u32>> = (0..n).map(|i| (0..n).map(|j| budget[i.min(j)][i.max(j)]).collect()).collect();
            let rules = Tiles { whole: &whole, pages_of: &pages_of, covered: &covered, shares: &shares, budget: &budget };
            let (offsets, maps, top) = tile_layout(&sizes, &rules);
            for i in 0..n {
                if whole[i] {
                    assert!(maps[i].is_none());
                    assert_eq!(offsets[i] % sizes[i].1, 0);
                } else {
                    let map = maps[i].as_ref().expect("a tiled member's map");
                    assert_eq!(map.len() as u64, sizes[i].0 / T);
                    let mut seen = map.clone();
                    seen.sort_unstable();
                    seen.dedup();
                    assert_eq!(seen.len(), map.len());
                }
            }
            let on = tiles_of_layout(&sizes, &whole, &offsets, &maps, top);
            assert_tiles_shared_only_by_sharers(&on, &shares);
            assert_shared_tiles_hold_a_page_all_cover(&on, &pages_of, &covered);
            for i in 0..n {
                for j in (i + 1)..n {
                    assert!(pair_tiles(&on, i, j) <= budget[i][j], "members {i} and {j} share more tiles than their bytes allow");
                }
            }
        }
    }

    #[test]
    fn overflow_tiles_never_alias_and_a_whole_member_joins_only_its_own_page() {
        let page = |n: usize| [1, n];
        let sizes = [(2 * T, T), (3 * T, T), (T, T), (2 * T, T)];
        let whole = [true, false, false, true];
        let pages_of = vec![vec![page(1), page(2)], vec![page(1)], vec![page(3)], vec![page(2), page(1)]];
        let shares = shares_of(&pages_of);
        let (offsets, maps, top) = layout(&sizes, &whole, &pages_of, &shares);
        assert_eq!(offsets[0], 0);
        assert_eq!(offsets[3], T, "a whole member lands only where its own pages are");
        let m1 = maps[1].as_ref().expect("member 1's map");
        assert_eq!(m1[0], 0);
        assert!(m1[1..].iter().all(|&t| t >= 3), "overflow tiles are fresh: {m1:?}");
        let on = tiles_of_layout(&sizes, &whole, &offsets, &maps, top);
        assert_eq!(on[1], [0, 3]);
        assert_eq!(on[2], [3]);
        assert_shared_tiles_hold_a_page_all_cover(&on, &pages_of, &covered_all(&pages_of));
        assert_eq!(top, 6);
    }

    #[test]
    fn members_on_disjoint_bytes_of_one_page_never_share_its_tile() {
        let p = [4, 9];
        let half = PAGE / 2;
        let spans: [Vec<Span>; 2] = [vec![(p, 0, half)], vec![(p, half, PAGE)]];
        let pages_of = vec![vec![p], vec![p]];
        let shares = shares_of(&pages_of);
        assert!(shares[0][1], "both lie on one page");
        let covered: Vec<Vec<bool>> = pages_of.iter().zip(&spans).map(|(pages, its)| covered_pages(pages, its)).collect();
        assert_eq!(covered, [[false], [false]]);
        let common = common_bytes(&[&spans[0], &spans[1]]);
        assert_eq!(common[0][1], 0);
        let allowed = allowed_overlap(common[0][1], half as u64, T, half as u64, T);
        let budget = vec![vec![0, (allowed / T) as u32], vec![(allowed / T) as u32, 0]];
        let sizes = [(T, T), (T, T)];
        for (covered, budget) in [(covered.clone(), budget.clone()), (covered_all(&pages_of), budget), (covered, unbounded(2))] {
            let rules = Tiles { whole: &[false, false], pages_of: &pages_of, covered: &covered, shares: &shares, budget: &budget };
            let (_, maps, top) = tile_layout(&sizes, &rules);
            assert_ne!(maps[0], maps[1], "disjoint bytes of one page got one host tile");
            assert_eq!(top, 2);
        }
        let full: [Vec<Span>; 2] = [vec![(p, 0, PAGE)], vec![(p, 0, PAGE)]];
        let covered: Vec<Vec<bool>> = pages_of.iter().zip(&full).map(|(pages, its)| covered_pages(pages, its)).collect();
        let common = common_bytes(&[&full[0], &full[1]]);
        let both = (allowed_overlap(common[0][1], T, T, T, T) / T) as u32;
        let budget = vec![vec![0, both], vec![both, 0]];
        let rules = Tiles { whole: &[false, false], pages_of: &pages_of, covered: &covered, shares: &shares, budget: &budget };
        let (_, maps, top) = tile_layout(&sizes, &rules);
        assert_eq!((maps[0].as_deref(), maps[1].as_deref(), top), (Some(&[0][..]), Some(&[0][..]), 1));
    }

    #[test]
    fn detached_tiled_partner_gets_disjoint_tiles_when_shares_cleared() {
        let sizes = [(4 * T, T), (2 * T, T)];
        let whole = [false, false];
        let pages_of = vec![vec![[0, 0], [0, 1], [0, 2], [0, 3]], Vec::new()];
        let shares = vec![vec![false; 2]; 2];
        let (_, maps, top) = layout(&sizes, &whole, &pages_of, &shares);
        let a = maps[0].as_ref().expect("a's map");
        let b = maps[1].as_ref().expect("b's map");
        assert_eq!((a.len(), b.len()), (4, 2));
        assert!(b.iter().all(|t| !a.contains(t)), "incompatible pair must not share tiles: {a:?} vs {b:?}");
        assert_eq!(top, 6);
    }

    fn texture(format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, flags: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Format: format, Flags: flags, ..Default::default() }
    }

    #[test]
    fn only_cross_format_writable_hdr_2d_pairs_are_kept_from_partial_overlap() {
        let storage = texture(DXGI_FORMAT_R32G32B32A32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let target = texture(DXGI_FORMAT_R11G11B10_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let hdr16 = texture(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        assert!(cross_format_hdr(&storage, &target) && cross_format_hdr(&target, &storage));
        assert!(cross_format_hdr(&hdr16, &target));
        assert!(!cross_format_hdr(&hdr16, &hdr16));
        let volume = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D, ..target };
        let r8 = D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R8_UNORM, ..target };
        let sampled = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..target };
        for other in [r8, sampled, volume] {
            assert!(!cross_format_hdr(&hdr16, &other) && !cross_format_hdr(&other, &hdr16));
        }
    }

    #[test]
    fn a_full_overlap_is_the_same_whole_pages_in_the_same_order_over_as_many_host_tiles() {
        let cover = |pages: &'static [[usize; 2]], covered: &'static [bool], host: u64| Cover { pages, covered, host };
        let both = cover(&[[0, 0], [0, 1]], &[true, true], 2 * T);
        assert!(fully_overlapping(&both, &cover(&[[0, 0], [0, 1]], &[true, true], 2 * T)));
        assert!(!fully_overlapping(&both, &cover(&[[0, 1], [0, 0]], &[true, true], 2 * T)), "another page order");
        assert!(!fully_overlapping(&both, &cover(&[[0, 0], [0, 1]], &[true, false], 2 * T)), "a half page");
        assert!(!fully_overlapping(&cover(&[[0, 0], [0, 1]], &[true, false], 2 * T), &both));
        assert!(!fully_overlapping(&both, &cover(&[[0, 0], [0, 1]], &[true, true], 3 * T)), "a host tile past the pages");
        assert!(!fully_overlapping(&cover(&[[0, 0], [0, 1]], &[true, true], 3 * T), &cover(&[[0, 0], [0, 1]], &[true, true], 3 * T)));
        assert!(!fully_overlapping(&both, &cover(&[[0, 0]], &[true], T)));
    }

    #[test]
    fn a_half_page_each_way_keeps_cross_format_hdr_members_from_every_tile() {
        let descs = vec![rw_texture(DXGI_FORMAT_R16G16B16A16_FLOAT), rw_texture(DXGI_FORMAT_R11G11B10_FLOAT)];
        let half = PAGE / 2;
        let (p0, p1) = ([5, 0], [5, 1]);
        let spans: [Vec<Span>; 2] = [vec![(p0, 0, PAGE), (p1, 0, half)], vec![(p1, half, PAGE), (p0, 0, PAGE)]];
        let pages_of = vec![vec![p0, p1], vec![p1, p0]];
        let covered: Vec<Vec<bool>> = pages_of.iter().zip(&spans).map(|(pages, its)| covered_pages(pages, its)).collect();
        assert_eq!(covered, vec![vec![true, false], vec![false, true]]);
        let sizes = vec![2 * T, 2 * T];
        let mut shares = shares_of(&pages_of);
        assert!(shares[0][1]);
        assert_eq!(isolate(&descs, &sizes, &pages_of, &covered, &mut shares), 1);
        assert!(!shares[0][1] && !shares[1][0]);
        let sized: Vec<(u64, u64)> = sizes.iter().map(|&s| (s, T)).collect();
        let rules = Tiles { whole: &[false, false], pages_of: &pages_of, covered: &covered, shares: &shares, budget: &unbounded(2) };
        let (_, maps, top) = tile_layout(&sized, &rules);
        let (a, b) = (maps[0].clone().expect("map"), maps[1].clone().expect("map"));
        assert_eq!(a.iter().filter(|t| b.contains(t)).count(), 0, "shared tiles: {a:?} {b:?}");
        assert_eq!(top, 4);
    }

    #[test]
    fn a_layout_that_splits_an_exact_hdr_pair_keeps_it_apart() {
        let descs = vec![
            texture(DXGI_FORMAT_R8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
            rw_texture(DXGI_FORMAT_R16G16B16A16_FLOAT),
            rw_texture(DXGI_FORMAT_R11G11B10_FLOAT),
        ];
        let (r8, a, b) = (0, 1, 2);
        let pages_of = vec![vec![[6, 0]], vec![[6, 0], [6, 1]], vec![[6, 0], [6, 1]]];
        let sizes = vec![T, 2 * T, 2 * T];
        let covered = covered_all(&pages_of);
        let mut shares = shares_of(&pages_of);
        assert_eq!(isolate(&descs, &sizes, &pages_of, &covered, &mut shares), 0, "the same whole pages over as many tiles");
        shares[r8][a] = false;
        shares[a][r8] = false;
        let sized: Vec<(u64, u64)> = sizes.iter().map(|&s| (s, T)).collect();
        let budget = unbounded(3);
        let rules = Tiles { whole: &[false; 3], pages_of: &pages_of, covered: &covered, shares: &shares, budget: &budget };
        let (_, maps, _) = tile_layout(&sized, &rules);
        let map = |i: usize| maps[i].clone().expect("map");
        assert!(partly_shared(&map(a), &map(b)), "B takes R8's tile for the first page: {:?} {:?}", map(a), map(b));
        let partial = |i: usize, j: usize| partly_shared(&map(i), &map(j));
        assert_eq!(keep_apart(&descs, &sizes, &mut shares, partial), 1);
        assert!(!shares[a][b] && !shares[b][a]);
        let rules = Tiles { whole: &[false; 3], pages_of: &pages_of, covered: &covered, shares: &shares, budget: &budget };
        let (_, maps, _) = tile_layout(&sized, &rules);
        let (ma, mb) = (maps[a].clone().expect("map"), maps[b].clone().expect("map"));
        assert!(ma.iter().all(|t| !mb.contains(t)), "{ma:?} {mb:?}");
        assert_eq!(keep_apart(&descs, &sizes, &mut shares, |i, j| partly_shared(maps[i].as_ref().unwrap(), maps[j].as_ref().unwrap())), 0);
        assert!(partly_placed((0, 0, 2 * T), (0, T, 2 * T)));
        assert!(!partly_placed((0, 0, 2 * T), (0, 0, 2 * T)), "the same bytes alias whole");
        assert!(!partly_placed((0, 0, 2 * T), (0, 2 * T, 2 * T)));
        assert!(!partly_placed((0, 0, 2 * T), (1, T, 2 * T)), "another heap");
    }

    #[test]
    fn an_exact_tile_map_takes_only_its_own_count() {
        let tiles: Arc<[u32]> = vec![4, 5, 6].into();
        let loose = TileMap { tiles: tiles.clone(), exact: false };
        let exact = TileMap { tiles, exact: true };
        assert!(!loose.takes(0) && loose.takes(2) && loose.takes(3) && !loose.takes(4));
        assert!(!exact.takes(0) && !exact.takes(2) && exact.takes(3) && !exact.takes(4));
    }

    struct Pool {
        descs: Vec<D3D12_RESOURCE_DESC>,
        sizes: Vec<u64>,
        pages_of: Vec<Vec<[usize; 2]>>,
    }

    const HDR16: usize = 0;
    const HDR11: usize = 1;
    const SAME16: usize = 2;
    const MASK: usize = 3;

    fn hdr_pool() -> Pool {
        let rw = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let pages = |from: usize, to: usize| (from..to).map(|p| [0, p]).collect::<Vec<_>>();
        Pool {
            descs: vec![
                texture(DXGI_FORMAT_R16G16B16A16_FLOAT, rw),
                texture(DXGI_FORMAT_R11G11B10_FLOAT, rw),
                texture(DXGI_FORMAT_R16G16B16A16_FLOAT, rw),
                texture(DXGI_FORMAT_R8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
            ],
            sizes: vec![4 * T, 2 * T, 4 * T, 2 * T],
            pages_of: vec![pages(0, 4), pages(2, 4), pages(0, 4), pages(0, 2)],
        }
    }

    fn overlap(a: (u64, u64), b: (u64, u64)) -> bool {
        a.0 < b.1 && b.0 < a.1
    }

    #[test]
    fn hdr_cross_format_rw_pairs_never_partly_overlap_in_the_placed_packer() {
        let Pool { descs, sizes, pages_of } = hdr_pool();
        let mut shares = shares_of(&pages_of);
        assert!(shares[HDR16][HDR11] && shares[SAME16][HDR11]);
        assert_eq!(isolate(&descs, &sizes, &pages_of, &covered_all(&pages_of), &mut shares), 1);
        assert!(!shares[HDR16][HDR11] && !shares[HDR11][HDR16] && !shares[SAME16][HDR11]);
        assert!(shares[HDR16][SAME16] && shares[HDR16][MASK]);
        assert_eq!(pages_of[HDR11].len(), 2);
        let items: Vec<(u64, u64, usize, usize)> = sizes.iter().enumerate().map(|(i, &s)| (s, T, 0, i)).collect();
        for limit in [None, Some(vec![vec![u64::MAX; 4]; 4])] {
            let (offsets, _, _) = pack_alias_heaps(&items, &shares, limit.as_deref(), 1);
            let span = |i: usize| (offsets[i], offsets[i] + sizes[i]);
            assert!(!overlap(span(HDR16), span(HDR11)));
            assert!(!overlap(span(SAME16), span(HDR11)));
            assert!(overlap(span(HDR16), span(SAME16)), "an exact-match pair still aliases");
            assert!(overlap(span(HDR16), span(MASK)), "a non-HDR pair still aliases");
        }
    }

    #[test]
    fn hdr_cross_format_rw_pairs_never_partly_overlap_in_the_tiled_packer() {
        let Pool { descs, sizes, pages_of } = hdr_pool();
        let mut shares = shares_of(&pages_of);
        assert_eq!(isolate(&descs, &sizes, &pages_of, &covered_all(&pages_of), &mut shares), 1);
        assert_eq!(pages_of[HDR11].len(), 2);
        let sized: Vec<(u64, u64)> = sizes.iter().map(|&s| (s, T)).collect();
        let whole = [false; 4];
        let (offsets, maps, top) = layout(&sized, &whole, &pages_of, &shares);
        let map = |i: usize| maps[i].clone().expect("a tiled member's map");
        assert!(map(HDR11).iter().all(|t| !map(HDR16).contains(t) && !map(SAME16).contains(t)));
        assert_eq!(map(HDR16), map(SAME16), "an exact-match pair still aliases");
        assert!(map(MASK).iter().all(|t| map(HDR16).contains(t)), "a non-HDR pair still aliases");
        assert_eq!(top, 6);
        assert_tiles_shared_only_by_sharers(&tiles_of_layout(&sized, &whole, &offsets, &maps, top), &shares);
    }

    fn rw_texture(format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> D3D12_RESOURCE_DESC {
        texture(format, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
    }

    #[test]
    fn rr_first_reflection_members_are_private_at_the_first_pool_layout() {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;
        let mut desc = texture(DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        desc.Width = 2224;
        desc.Height = 1248;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        let address = 0x7100_0000;
        let object = 0x7200_0000;
        let make = || Member::new(object, address + PAGE, desc, Box::default());
        let mut state = State::default();
        state.register(address, reflection_allocation(make));

        let history = state.member_at(address, Some(object)).unwrap();
        assert_eq!(history.exemption(&desc, true), Some(Exempt::Reflection));
        assert_eq!(history.exemption(&desc, false), None);

        state.unregister(address, object);
        state.register(address, make());
        let reused = state.member_at(address, Some(object)).unwrap();
        assert_eq!(reused.exemption(&desc, true), None);
    }

    #[test]
    fn registered_targets_of_every_reader_are_exempt_by_identity_until_released() {
        use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS as UAV, D3D12_RESOURCE_FLAGS};
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R16G16B16A16_TYPELESS, DXGI_FORMAT_R24G8_TYPELESS,
            DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R8_TYPELESS, DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R8G8_UNORM,
        };
        let _watch = crate::gbuffer::WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let depth: D3D12_RESOURCE_FLAGS = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        const FIRST: usize = 0x7300_0000;
        let members = [
            (DXGI_FORMAT_R8G8B8A8_UNORM, UAV, Exempt::Guide),
            (DXGI_FORMAT_R8G8B8A8_UNORM, UAV, Exempt::Guide),
            (DXGI_FORMAT_R8G8B8A8_UNORM, UAV, Exempt::Guide),
            (DXGI_FORMAT_R32G8X24_TYPELESS, depth, Exempt::DepthStencil),
            (DXGI_FORMAT_R24G8_TYPELESS, depth, Exempt::DepthStencil),
            (DXGI_FORMAT_B8G8R8A8_UNORM, UAV, Exempt::WetCoat),
            (DXGI_FORMAT_B8G8R8A8_TYPELESS, UAV, Exempt::WetCoat),
            (DXGI_FORMAT_R16G16B16A16_TYPELESS, UAV, Exempt::PtStep1),
            (DXGI_FORMAT_R8_TYPELESS, UAV, Exempt::PtStep1),
            (DXGI_FORMAT_R16_FLOAT, UAV, Exempt::PtStep1),
            (DXGI_FORMAT_R8_UINT, UAV, Exempt::PtStep1),
            (DXGI_FORMAT_R8G8_UNORM, UAV, Exempt::PtStep1),
            (DXGI_FORMAT_R32_UINT, UAV, Exempt::PtStep1),
            (DXGI_FORMAT_R11G11B10_FLOAT, UAV, Exempt::PtStep1),
            (DXGI_FORMAT_R16_UINT, UAV, Exempt::PtStep1),
        ];
        let ids: Vec<usize> = (0..members.len()).map(|i| FIRST + i).collect();
        let found = |rr: bool| -> Vec<Option<Exempt>> {
            ids.iter().zip(&members).map(|(&id, &(format, flags, _))| exempt_from_pool(id, &texture(format, flags), rr)).collect()
        };
        let small = texture(DXGI_FORMAT_R32G8X24_TYPELESS, depth);
        assert!(small.Width < 512, "only identity can exempt these");
        assert!(found(true).iter().all(Option::is_none));
        register_rr_pt_targets(&ids);
        assert!(crate::gbuffer::register_front_door_guides(FIRST, FIRST + 1, FIRST + 2));
        let want: Vec<Option<Exempt>> = members.iter().map(|&(_, _, why)| Some(why)).collect();
        assert_eq!(found(true), want);
        assert_eq!(found(false), want, "a tracer without ray reconstruction reads them too");
        assert_eq!(exempt_from_pool(FIRST + members.len(), &small, true), None);
        assert_eq!(exempt_from_pool(0, &small, true), None);
        crate::gbuffer::clear_front_door_guides();
        for &id in &ids {
            assert!(is_rr_pt_target(id));
            gone(id, 0);
            assert!(!is_rr_pt_target(id));
        }
        assert!(found(true).iter().all(Option::is_none), "an object made at a released address is not exempt");
        register_rr_pt_targets(&ids[..2]);
        assert_eq!(ids.iter().map(|&id| is_rr_pt_target(id)).filter(|&held| held).count(), 2);
        register_rr_pt_targets(&[]);
        assert!(ids.iter().all(|&id| !is_rr_pt_target(id)));
    }

    #[test]
    fn full_size_depth_stencil_and_coat_targets_are_exempt_before_they_are_registered() {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D32_FLOAT;
        let sized = |format, flags, width, height| {
            D3D12_RESOURCE_DESC { Width: width, Height: height, DepthOrArraySize: 1, ..texture(format, flags) }
        };
        let (depth, target) = (D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let why = |desc: &D3D12_RESOURCE_DESC, rr| exempt_from_pool(0x7400_0000, desc, rr);
        let scene = sized(DXGI_FORMAT_R32G8X24_TYPELESS, depth, 2560, 1440);
        let coats = [DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_TYPELESS].map(|format| sized(format, target, 1712, 960));
        assert_eq!(why(&scene, true), Some(Exempt::DepthStencil));
        assert_eq!(why(&scene, false), None);
        for coat in &coats {
            assert_eq!(why(coat, true), Some(Exempt::WetCoat));
            assert_eq!(why(coat, false), None);
        }
        for shared in [
            sized(DXGI_FORMAT_D32_FLOAT, depth, 2560, 1440),
            sized(DXGI_FORMAT_R32G8X24_TYPELESS, depth, 256, 256),
            D3D12_RESOURCE_DESC { MipLevels: 5, ..scene },
            D3D12_RESOURCE_DESC { DepthOrArraySize: 4, ..scene },
            D3D12_RESOURCE_DESC { MipLevels: 5, ..coats[0] },
            sized(DXGI_FORMAT_R16G16B16A16_FLOAT, target, 2560, 1440),
        ] {
            assert_eq!(why(&shared, true), None, "{:?} {}x{}", shared.Format, shared.Width, shared.Height);
        }
    }

    #[test]
    fn a_target_registered_after_it_was_shared_asks_for_a_bounded_number_of_resets() {
        let table = RrPtTargets::new();
        let shared = |count| move |_: [usize; RR_PT_TARGETS]| count;
        let unasked = |_: [usize; RR_PT_TARGETS]| -> u64 { panic!("nothing to look at") };
        assert_eq!(table.follow(true, unasked), Follow::Settled);
        table.set(&[7, 8]);
        assert_eq!(table.follow(false, unasked), Follow::Settled, "not looked at until something reads them");
        assert_eq!(table.follow(true, |ids| { assert_eq!(ids[..3], [7, 8, 0]); 1 }), Follow::Reset);
        assert_eq!(table.follow(true, unasked), Follow::Settled, "one reset for one look");
        table.set(&[7, 8]);
        assert_eq!(table.follow(true, unasked), Follow::Settled, "the same targets change nothing");

        table.forget(7);
        table.set(&[7, 8]);
        assert_eq!(table.follow(true, shared(0)), Follow::Settled, "a new object at the old address is looked at again");
        assert_eq!(table.follow(true, shared(0)), Follow::Settled);
        assert_eq!(table.follow(true, unasked), Follow::Settled);

        for want in [Follow::Reset, Follow::Reset, Follow::GaveUp, Follow::GaveUp] {
            table.forget(8);
            table.set(&[7, 8]);
            assert_eq!(table.follow(true, shared(2)), want);
        }
    }

    #[test]
    fn a_shared_target_registered_live_has_its_own_memory_after_the_frame_reset() {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        const HALF: usize = 1 << 20;
        static BASE: AtomicUsize = AtomicUsize::new(0);
        fn halves_share(from: usize, to: usize, out: &mut Vec<(usize, [usize; 2])>) -> bool {
            let base = BASE.load(Relaxed);
            out.extend((from..to).step_by(PAGE).map(|at| (at, [1, (at - base) % HALF])));
            true
        }
        let made = |address: usize| {
            let desc = D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 256,
                Height: 256,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut raw = std::ptr::null();
            let made = crate::resource::create_at_address(
                std::ptr::without_provenance::<u8>(8).cast(), address as u64, std::ptr::from_ref(&desc).cast(),
                crate::barriers::LAYOUT_UNDEFINED, std::ptr::null(), &crate::resource::PAGEABLE_IIDS[0], &mut raw,
            );
            assert_eq!(made, 0);
            unsafe { IUnknown::from_raw(raw.cast_mut().cast()) }
        };
        crate::cardmem::isolated_gpu_test_env(
            concat!(module_path!(), "::a_shared_target_registered_live_has_its_own_memory_after_the_frame_reset"),
            None,
            &[("LARP_ALIAS_SHARE", Some("1"))],
            || {
                if crate::host::host().is_none() {
                    eprintln!("skipped: no D3D12 host here");
                    return;
                }
                let request = Box::leak(Box::new(0u8));
                crate::upscaler::control::reset_hooked(std::ptr::from_mut(request) as usize);
                let room = std::alloc::Layout::from_size_align(2 * HALF, PAGE).unwrap();
                let base = unsafe { std::alloc::alloc_zeroed(room) } as usize;
                BASE.store(base, Relaxed);
                crate::regions::mapped_pages_from(halves_share);
                let (kind, flags, protect) = crate::regions::POOL;
                let title_places_the_pool = || crate::regions::reserved(base, 2 * HALF, kind, flags, protect, false);
                let pooled = |object: &IUnknown| crate::resource::host_copy(object.as_raw().cast()).expect("host copy").pooled();

                title_places_the_pool();
                let [target, sibling] = [base, base + HALF].map(made);
                assert!(pooled(&target) && pooled(&sibling));
                register_rr_pt_targets(&[target.as_raw() as usize]);
                unpool_rr_pt_targets(false);
                crate::upscaler::control::render_frame_begins(1);
                assert_eq!(*request, 0, "nothing reads the target yet");
                unpool_rr_pt_targets(true);
                crate::upscaler::control::render_frame_begins(2);
                assert_eq!(*request, 1);
                assert_eq!(vram_snapshot().rr_pt_shared, 1);

                *request = 0;
                crate::upscaler::control::resetting();
                let released = target.as_raw() as usize;
                drop((target, sibling));
                assert!(!is_rr_pt_target(released));
                title_places_the_pool();
                let [target, sibling, other] = [base, base + HALF, base + HALF / 2].map(made);
                register_rr_pt_targets(&[target.as_raw() as usize]);
                assert!(!pooled(&target) && pooled(&sibling) && pooled(&other));
                for frame in 3..6 {
                    unpool_rr_pt_targets(true);
                    crate::upscaler::control::render_frame_begins(frame);
                }
                assert_eq!(*request, 0);
                let snapshot = vram_snapshot();
                let [copies, bytes] = snapshot.exempt[Exempt::PtStep1 as usize];
                assert!(copies == 1 && bytes >= 256 * 256 * 8, "{copies} {bytes}");
                assert_eq!((snapshot.rr_pt_shared, snapshot.rr_pt_resets), (1, 1));

                drop((target, sibling, other));
                title_places_the_pool();
                crate::dlss::ask_upscaler(Some(crate::dlss::DLSS_RR));
                let history = reflection_allocation(|| made(base));
                let sibling = made(base + HALF);
                let other = made(base + HALF / 2);
                assert!(!pooled(&history) && pooled(&sibling) && pooled(&other));
                assert_eq!(vram_snapshot().exempt[Exempt::Reflection as usize][0], 1);
            },
        );
    }

    #[test]
    fn two_hdr_members_kept_from_a_third_never_share_tiles_with_each_other() {
        let (a, b, c) = (0, 1, 2);
        let descs = vec![
            rw_texture(DXGI_FORMAT_R32G32B32A32_FLOAT),
            rw_texture(DXGI_FORMAT_R16G16B16A16_FLOAT),
            rw_texture(DXGI_FORMAT_R11G11B10_FLOAT),
        ];
        let page = |n: usize| [2, n];
        let pages_of = vec![vec![page(0), page(1), page(2), page(3)], vec![page(1), page(2)], vec![page(1), page(2)]];
        let sizes = vec![4 * T, 2 * T, 2 * T];
        let mut shares = shares_of(&pages_of);
        assert!(shares[b][c]);
        assert_eq!(isolate(&descs, &sizes, &pages_of, &covered_all(&pages_of), &mut shares), 2);
        assert_eq!(pages_of[b].len(), 2, "the console pages stay as the title gave them");
        assert!(!shares[a][b] && !shares[a][c] && !shares[b][c]);
        let sized: Vec<(u64, u64)> = sizes.iter().map(|&s| (s, T)).collect();
        let whole = [false; 3];
        let (offsets, maps, top) = layout(&sized, &whole, &pages_of, &shares);
        let map = |i: usize| maps[i].clone().expect("a tiled member's map");
        assert!(map(b).iter().all(|t| !map(c).contains(t)), "B and C share tiles: {:?} {:?}", map(b), map(c));
        assert!(map(b).iter().chain(&map(c)).all(|t| !map(a).contains(t)));
        assert_eq!(top, 8);
        assert_tiles_shared_only_by_sharers(&tiles_of_layout(&sized, &whole, &offsets, &maps, top), &shares);
    }

    #[test]
    fn equal_console_pages_over_unequal_host_tiles_keep_hdr_members_apart() {
        let descs = vec![rw_texture(DXGI_FORMAT_R16G16B16A16_FLOAT), rw_texture(DXGI_FORMAT_R11G11B10_FLOAT)];
        let pages_of = vec![vec![[3, 0], [3, 1]], vec![[3, 0], [3, 1]]];
        let mut shares = shares_of(&pages_of);
        assert_eq!(isolate(&descs, &[2 * T, 2 * T], &pages_of, &covered_all(&pages_of), &mut shares), 0, "equal pages and tiles alias");
        assert!(shares[0][1]);
        let sizes = vec![2 * T, 3 * T];
        assert_eq!(isolate(&descs, &sizes, &pages_of, &covered_all(&pages_of), &mut shares), 1);
        assert!(!shares[0][1] && !shares[1][0]);
        let sized: Vec<(u64, u64)> = sizes.iter().map(|&s| (s, T)).collect();
        let (_, maps, top) = layout(&sized, &[false, false], &pages_of, &shares);
        let (m0, m1) = (maps[0].clone().expect("map"), maps[1].clone().expect("map"));
        assert!(m0.iter().all(|t| !m1.contains(t)), "{m0:?} {m1:?}");
        assert_eq!(top, 5);
    }

    fn series_s_manifest() -> (Vec<(u64, u64)>, Vec<bool>, Vec<Vec<[usize; 2]>>) {
        const REGIONS: usize = 28;
        const REGION_PAGES: usize = 205;
        let mut rnd = xorshift(0x5e71_e5_0644);
        let mut sizes = Vec::new();
        let mut whole = Vec::new();
        let mut pages_of = Vec::new();
        for k in 0..644usize {
            let len = 8 + rnd(48) as usize;
            let start = (k % REGIONS) * REGION_PAGES + rnd((REGION_PAGES - len) as u64) as usize;
            let mut its: Vec<[usize; 2]> = (start..start + len).map(|p| [7, p]).collect();
            let cut = rnd(len as u64) as usize;
            its.rotate_left(cut);
            let extra = u64::from(k % 8 == 0);
            sizes.push(((len as u64 + extra) * T, T));
            whole.push(k % 16 == 0);
            pages_of.push(its);
        }
        (sizes, whole, pages_of)
    }

    #[test]
    fn a_644_member_series_s_manifest_packs_under_400_mb_in_tiles() {
        let (sizes, whole, pages_of) = series_s_manifest();
        let own: u64 = sizes.iter().map(|s| s.0).sum();
        assert!(own >= 1_057 << 20, "the manifest holds {} MB with memory of its own each", own >> 20);
        let shares = shares_of(&pages_of);
        let (offsets, maps, top) = layout(&sizes, &whole, &pages_of, &shares);
        let held = top * T;
        assert!(held < 400 << 20, "644 members took {} MB of tiles", held >> 20);
        assert_tiles_shared_only_by_sharers(&tiles_of_layout(&sizes, &whole, &offsets, &maps, top), &shares);
        for (i, map) in maps.iter().enumerate() {
            if let Some(map) = map {
                assert_eq!(map.len() as u64, sizes[i].0 / T);
            }
        }
    }
}

#[cfg(test)]
mod tiled_hardware_tests {
    use super::*;
    use std::mem::ManuallyDrop;
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
    use windows::core::Interface;

    const CHILD: &str = "LARP_TEST_POOLHEAP_TILED_CHILD";
    const SIDE: u32 = 256;

    fn run_in_child(test: &str, debug: bool) -> bool {
        if std::env::var(CHILD).as_deref() == Ok(test) {
            return false;
        }
        let name = format!("poolheap::tiled_hardware_tests::{test}");
        let status = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args(["--exact", &name, "--ignored", "--test-threads=1", "--nocapture"])
            .env(CHILD, test)
            .env("LARP_D3D12_DEBUG", if debug { "1" } else { "0" })
            .status()
            .expect("tiled alias pool test child");
        assert!(status.success(), "tiled alias pool test child: {test}: {status}");
        true
    }

    fn graphics_queue(host: &crate::host::Host) -> ID3D12CommandQueue {
        let mut queue = None;
        host.tiles_send(false, |q| queue = Some(q.clone()));
        queue.expect("the host's graphics queue")
    }

    fn finish(host: &crate::host::Host, queue: &ID3D12CommandQueue) {
        unsafe {
            let done: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
            queue.Signal(&done, 1).expect("Signal");
            let event = CreateEventW(None, false, false, None).expect("CreateEventW");
            done.SetEventOnCompletion(1, event).expect("SetEventOnCompletion");
            let waited = WaitForSingleObject(event, 10_000);
            let _ = CloseHandle(event);
            assert_eq!(waited, windows::Win32::Foundation::WAIT_OBJECT_0, "the queue never finished");
        }
    }

    fn transition(resource: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: unsafe { std::mem::transmute_copy(resource) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        }
    }

    fn aliasing(before: &ID3D12Resource, after: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: unsafe { std::mem::transmute_copy(before) },
                    pResourceAfter: unsafe { std::mem::transmute_copy(after) },
                }),
            },
        }
    }

    #[test]
    #[ignore = "requires D3D12 with tiled resources tier 2 and the debug layer"]
    fn d3d12_tiled_alias_pool_maps_discards_and_reads_zero_under_debug_layer() {
        check_tiled_alias_pool("d3d12_tiled_alias_pool_maps_discards_and_reads_zero_under_debug_layer", true);
    }

    #[test]
    #[ignore = "requires D3D12 hardware with tiled resources tier 2"]
    fn d3d12_tiled_alias_pool_maps_discards_and_reads_zero_on_hardware() {
        check_tiled_alias_pool("d3d12_tiled_alias_pool_maps_discards_and_reads_zero_on_hardware", false);
    }

    fn check_tiled_alias_pool(test: &str, debug: bool) {
        if run_in_child(test, debug) {
            return;
        }
        larp_core::logging::init();
        let host = crate::host::host().expect("D3D12 device");
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut options).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() as u32,
            )
        }
        .expect("D3D12 options");
        assert!(
            options.TiledResourcesTier.0 >= D3D12_TILED_RESOURCES_TIER_2.0,
            "the tiled lane needs tiled resources tier 2, the adapter has {}",
            options.TiledResourcesTier.0
        );
        if debug {
            assert!(host.debug_layer(), "the tiled lane needs the D3D12 debug layer's info queue (LARP_D3D12_DEBUG=1)");
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(SIDE),
            Height: SIDE,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let heap: ID3D12Heap = unsafe {
            let mut heap = None;
            host.device
                .CreateHeap(
                    &D3D12_HEAP_DESC {
                        SizeInBytes: 8 * PAGE as u64,
                        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        Alignment: PAGE as u64,
                        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
                    },
                    &mut heap,
                )
                .expect("CreateHeap");
            heap.expect("heap")
        };
        let device: ID3D12Device10 = host.device.cast().expect("ID3D12Device10 for reserved textures");
        let reserved = || -> ID3D12Resource {
            let mut made = None;
            unsafe {
                device.CreateReservedResource2(
                    &reserved_desc(&desc),
                    D3D12_BARRIER_LAYOUT_COMMON,
                    None,
                    None::<&ID3D12ProtectedResourceSession>,
                    None,
                    &mut made,
                ).expect("CreateReservedResource2");
            }
            made.expect("reserved texture")
        };
        let (first, second) = (reserved(), reserved());
        let tiles = TileMap { tiles: vec![6, 7, 2, 3].into(), exact: false };
        assert!(map(&first, &heap, &tiles));
        assert!(map(&second, &heap, &tiles));
        assert!(pooled(&first) && pooled(&second));
        assert_eq!(heap_of(&first), heap_of(&second));
        send(host);
        assert!(MAPPINGS.lock().unwrap_or_else(|e| e.into_inner()).is_empty());
        let queue = graphics_queue(host);
        let rtvs: ID3D12DescriptorHeap = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 2,
                ..Default::default()
            })
        }
        .expect("CreateDescriptorHeap");
        let stride = unsafe { host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) } as usize;
        let start = unsafe { rtvs.GetCPUDescriptorHandleForHeapStart() };
        let rtv = |k: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + k * stride };
        unsafe {
            host.device.CreateRenderTargetView(&first, None, rtv(0));
            host.device.CreateRenderTargetView(&second, None, rtv(1));
        }
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0u64;
        unsafe { host.device.GetCopyableFootprints(&desc, 0, 1, 0, Some(&mut footprint), None, None, Some(&mut total)) };
        let readback = || -> ID3D12Resource { unsafe {
            let mut made = None;
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: total,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: windows::Win32::Graphics::Direct3D12::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut made,
                )
                .expect("readback buffer");
            made.expect("readback")
        } };
        let (painted, zeroed) = (readback(), readback());
        let in_flight = unsafe {
            let allocator: ID3D12CommandAllocator =
                host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("CreateCommandAllocator");
            let list: ID3D12GraphicsCommandList = host
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None::<&ID3D12PipelineState>)
                .expect("CreateCommandList");
            let to = |buffer: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
            };
            let from = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            list.ResourceBarrier(&[transition(&first, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
            list.ClearRenderTargetView(rtv(0), &[1.0, 0.5, 0.25, 1.0], None);
            list.ResourceBarrier(&[transition(&first, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyTextureRegion(&to(&painted), 0, 0, 0, &from(&first), None);
            list.ResourceBarrier(&[aliasing(&first, &second)]);
            list.ResourceBarrier(&[transition(&second, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
            list.DiscardResource(&second, None);
            list.ClearRenderTargetView(rtv(1), &[0.0; 4], None);
            list.ResourceBarrier(&[transition(&second, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyTextureRegion(&to(&zeroed), 0, 0, 0, &from(&second), None);
            list.Close().expect("Close");
            queue.ExecuteCommandLists(&[Some(list.cast().expect("command list"))]);
            (allocator, list)
        };
        finish(host, &queue);
        drop(in_flight);
        unsafe { host.device.GetDeviceRemovedReason() }.expect("device removed");
        let read = |readback: &ID3D12Resource| unsafe {
            let mut at = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut at)).expect("Map");
            let rows = footprint.Footprint.RowPitch as usize;
            let row_bytes = SIDE as usize * 4;
            let base = at.cast::<u8>();
            let bytes: Vec<u8> = (0..SIDE as usize)
                .flat_map(|y| std::slice::from_raw_parts(base.add(y * rows), row_bytes).to_vec())
                .collect();
            readback.Unmap(0, None);
            bytes
        };
        let first_bytes = read(&painted);
        let texel = [first_bytes[0], first_bytes[1], first_bytes[2], first_bytes[3]];
        assert_eq!((texel[0], texel[3]), (255, 255), "the painted alias reads back its clear through the mapped tiles: {texel:?}");
        assert!((127..=128).contains(&texel[1]) && (63..=64).contains(&texel[2]), "{texel:?}");
        assert!(first_bytes.chunks_exact(4).all(|t| t == texel), "every texel of the mapped alias holds the clear");
        assert!(read(&zeroed).iter().all(|&b| b == 0), "the discarded and zero-filled alias read back non-zero");
        assert_eq!(host.log_messages(), None, "the D3D12 debug layer reported an error");
    }

    #[test]
    fn rr_guide_targets_are_exempt_from_shared_pool_only_when_rr_enabled() {
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R16G16_FLOAT, DXGI_SAMPLE_DESC,
        };
        let rt_desc = |format, width, height, flags| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: width,
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: flags,
            ..Default::default()
        };
        let guide_unorm = rt_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 2224, 1248, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let guide_srgb = rt_desc(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, 1712, 960, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let guide_typeless = rt_desc(DXGI_FORMAT_R8G8B8A8_TYPELESS, 1712, 960, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let motion_rg16f = rt_desc(DXGI_FORMAT_R16G16_FLOAT, 2224, 1248, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let depth = rt_desc(DXGI_FORMAT_D32_FLOAT, 2224, 1248, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        let tiny_rt = rt_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 256, 256, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let uav_only = rt_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 2224, 1248, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

        // When RR is enabled: full-res RGBA8 RT guide targets are exempted so pooled == false.
        assert_eq!(exempt_from_pool(0x1000, &guide_unorm, true), Some(Exempt::GuideShaped));
        assert_eq!(exempt_from_pool(0x1000, &guide_srgb, true), Some(Exempt::GuideShaped));
        assert_eq!(exempt_from_pool(0x1000, &guide_typeless, true), Some(Exempt::GuideShaped));
        // Non-guide members stay eligible for shared alias-pool packing.
        assert_eq!(exempt_from_pool(0x1000, &motion_rg16f, true), None);
        assert_eq!(exempt_from_pool(0x1000, &depth, true), None);
        assert_eq!(exempt_from_pool(0x1000, &tiny_rt, true), None);
        assert_eq!(exempt_from_pool(0x1000, &uav_only, true), None);
        // When RR is disabled (DLSS-SR / FSR / XeSS / Own): zero exemptions.
        assert_eq!(exempt_from_pool(0x1000, &guide_unorm, false), None);
        assert_eq!(exempt_from_pool(0x1000, &guide_srgb, false), None);
        assert_eq!(exempt_from_pool(0x1000, &guide_typeless, false), None);

        // Live SR->RR toggle safety: when rr_capable() is true (even if booted in SR), full-res RGBA8 RT targets
        // remain unpooled before gbuffer::guide_slot has even registered them.
        crate::dlss::ask_upscaler(Some(crate::dlss::DLSS_RR));
        assert!(crate::dlss::rr_capable());
        assert_eq!(exempt_from_pool(0x9999, &guide_unorm, crate::dlss::rr_capable()), Some(Exempt::GuideShaped));
        crate::dlss::ask_upscaler(None);
    }
}
