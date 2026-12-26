use super::handle::{
    persistent_pool, HandleError, PcCutMode, PcViewHandle, ResourceId, ResourceIds, TypedNullTable, ViewKind,
};
use larp_shader_abi::pc;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::ops::Range;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicI64, AtomicU32, AtomicU64, AtomicUsize, Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst}, fence};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, TryLockError};
use std::thread::{self, ThreadId};

/// Fence values per queue; zero means the queue never saw the work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct QueueFences {
    pub gfx: u64,
    pub compute: u64,
    pub copy: u64,
}

impl QueueFences {
    pub const NONE: Self = Self { gfx: 0, compute: 0, copy: 0 };

    /// Whether every non-zero value here has been reached in `completed`.
    pub fn complete_in(&self, completed: &QueueFences) -> bool {
        [(self.gfx, completed.gfx), (self.compute, completed.compute), (self.copy, completed.copy)]
            .into_iter()
            .all(|(needed, done)| needed == 0 || needed <= done)
    }

    /// The later of the two values on every queue.
    pub fn latest(self, other: QueueFences) -> QueueFences {
        QueueFences {
            gfx: self.gfx.max(other.gfx),
            compute: self.compute.max(other.compute),
            copy: self.copy.max(other.copy),
        }
    }

    pub fn is_none(&self) -> bool {
        *self == Self::NONE
    }
}

/// When a retired descriptor, material version or backing stops being referenced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RetireTicket {
    pub serial: u64,
    pub fences: QueueFences,
}

impl RetireTicket {
    /// Reclaimable once every list that could have read it is gone (`serial < horizon`) and every queue it named finished.
    pub fn reclaimable(&self, completed: &QueueFences, horizon: u64) -> bool {
        self.serial < horizon && self.fences.complete_in(completed)
    }

    /// A ticket that clears only when both clear: the later serial and the later fence on every queue.
    pub fn merge(self, other: RetireTicket) -> RetireTicket {
        RetireTicket { serial: self.serial.max(other.serial), fences: self.fences.latest(other.fences) }
    }
}

struct TrackerState {
    recording: BTreeSet<u64>,
    submitted: BTreeMap<u64, QueueFences>,
}

/// Command list serials: lists still recording, and submitted lists held until their submission fences complete.
#[derive(Clone)]
pub struct LiveTracker(Arc<TrackerShared>);

struct TrackerShared {
    next: CachePadded<AtomicU64>,
    state: Mutex<TrackerState>,
}

impl Default for LiveTracker {
    fn default() -> Self {
        let state = TrackerState { recording: BTreeSet::new(), submitted: BTreeMap::new() };
        Self(Arc::new(TrackerShared { next: CachePadded(AtomicU64::new(1)), state: Mutex::new(state) }))
    }
}

impl fmt::Debug for LiveTracker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.state();
        f.debug_struct("LiveTracker")
            .field("next", &self.next())
            .field("recording", &state.recording.len())
            .field("submitted", &state.submitted.len())
            .finish()
    }
}

impl LiveTracker {
    pub fn new() -> Self {
        Self::default()
    }

    fn state(&self) -> MutexGuard<'_, TrackerState> {
        self.0.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn next(&self) -> u64 {
        self.0.next.0.load(Acquire)
    }

    /// Whether `other` shares this tracker's state.
    pub fn same_as(&self, other: &LiveTracker) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// Starts recording a list; it holds every retirement stamped at or after its serial until submitted and complete.
    pub fn begin(&self) -> LiveList {
        let serial = self.issue(&mut self.state());
        LiveList { tracker: self.clone(), serial, recording: true }
    }

    fn issue(&self, state: &mut TrackerState) -> u64 {
        let serial = self.next();
        state.recording.insert(serial);
        self.0.next.0.store(serial + 1, SeqCst);
        fence(SeqCst);
        serial
    }

    /// The serial to stamp a retirement with: the last one issued.
    pub fn retire_serial(&self) -> u64 {
        fence(SeqCst);
        self.next() - 1
    }

    /// A ticket for a retirement happening now behind `fences`.
    pub fn ticket(&self, fences: QueueFences) -> RetireTicket {
        RetireTicket { serial: self.retire_serial(), fences }
    }

    /// The oldest serial that may still read a retired descriptor: the oldest recording list or the oldest
    /// submitted list whose fences are not all in `completed`. Submitted lists already complete are dropped.
    pub fn horizon(&self, completed: &QueueFences) -> u64 {
        let mut state = self.state();
        state.submitted.retain(|_, fences| !fences.complete_in(completed));
        let recording = state.recording.first().copied();
        let submitted = state.submitted.keys().next().copied();
        recording.into_iter().chain(submitted).min().unwrap_or_else(|| self.next())
    }

    pub fn recording_count(&self) -> usize {
        self.state().recording.len()
    }

    /// Submitted lists not yet seen complete by [`Self::horizon`].
    pub fn submitted_count(&self) -> usize {
        self.state().submitted.len()
    }
}

/// A recording command list. [`LiveList::submit`] hands its hold to the queues; dropping it abandons the recording.
pub struct LiveList {
    tracker: LiveTracker,
    serial: u64,
    recording: bool,
}

impl fmt::Debug for LiveList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LiveList").field("serial", &self.serial).finish()
    }
}

impl LiveList {
    pub fn serial(&self) -> u64 {
        self.serial
    }

    pub fn tracker(&self) -> &LiveTracker {
        &self.tracker
    }

    /// Abandons the current recording unsubmitted and starts a new one under a fresh serial.
    pub fn reset(&mut self) {
        let mut state = self.tracker.state();
        state.recording.remove(&self.serial);
        self.serial = self.tracker.issue(&mut state);
        self.recording = true;
    }

    /// Hands the list to the GPU: its hold lasts until every non-zero queue in `fences` completes.
    pub fn submit(mut self, fences: QueueFences) {
        let mut state = self.tracker.state();
        state.recording.remove(&self.serial);
        if !fences.is_none() {
            state.submitted.insert(self.serial, fences);
        }
        self.recording = false;
    }

    /// Drops the recording without submitting it; nothing it captured reaches the GPU.
    pub fn abandon(self) {}
}

impl Drop for LiveList {
    fn drop(&mut self) {
        if self.recording {
            self.tracker.state().recording.remove(&self.serial);
        }
    }
}

/// The resources a view reads: a primary and, for UAVs, an optional counter; releasing either ends the view.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ResourceDeps {
    pub primary: Option<ResourceId>,
    pub counter: Option<ResourceId>,
}

impl ResourceDeps {
    pub fn of(primary: ResourceId) -> Self {
        Self { primary: Some(primary), counter: None }
    }

    pub fn with_counter(primary: Option<ResourceId>, counter: ResourceId) -> Self {
        Self { primary, counter: Some(counter) }
    }

    pub fn is_empty(&self) -> bool {
        self.primary.is_none() && self.counter.is_none()
    }

    /// Each distinct resource once.
    pub fn iter(&self) -> impl Iterator<Item = ResourceId> + '_ {
        let counter = self.counter.filter(|counter| Some(*counter) != self.primary);
        self.primary.into_iter().chain(counter)
    }
}

/// Where a resource is in its life: views may only be made over a `Live` one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResourceState {
    Live { in_flight_ops: u32 },
    Closing { in_flight_ops: u32 },
    Released,
}

/// What the heap knows about a live persistent view.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ViewMeta {
    pub kind: ViewKind,
    pub deps: ResourceDeps,
}

/// Sizes of the PC allocator pools inside the frozen view heap partition; every field is checked by
/// [`HeapLayout::new`]. Pools start at their absolute `pc` bases, so a smaller config only leaves pool slots unused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeapConfig {
    pub cut_mode: PcCutMode,
    pub persistent_views: u32,
    pub transient_per_frame: u32,
    pub frames_in_flight: u32,
    pub magazine_batch: u32,
    pub generation_limit: u32,
}

impl HeapConfig {
    /// The full Cuts 1–2 heap: every persistent slot of `[607_808, 799_039)` and three 65,536-view slices.
    pub const fn tier3() -> Self {
        Self::full(PcCutMode::Cuts1To2)
    }

    /// The full Cut 3 heap: the persistent pool grows down to `[1, 799_039)`; every fixed slot stays put.
    pub const fn cut3() -> Self {
        Self::full(PcCutMode::Cut3Final)
    }

    /// The full identity heap over `title_records` title view records; refuses an empty or oversized title region.
    pub fn identity(title_records: u32) -> Result<Self, HeapError> {
        let mode = PcCutMode::identity(title_records)
            .map_err(|_| HeapError::InvalidLayout("title view records reach the transient ring"))?;
        let config = Self::full(mode);
        HeapLayout::new(&config).map(|_| config)
    }

    const fn full(cut_mode: PcCutMode) -> Self {
        let pool = persistent_pool(cut_mode);
        Self {
            cut_mode,
            persistent_views: pool.end - pool.start,
            transient_per_frame: pc::PC_TRANSIENT_SLICE_SIZE,
            frames_in_flight: pc::PC_TRANSIENT_SLICE_COUNT,
            magazine_batch: 256,
            generation_limit: u32::MAX,
        }
    }
}

impl Default for HeapConfig {
    fn default() -> Self {
        Self::tier3()
    }
}

/// The frozen view heap partition of a [`HeapConfig`], in absolute slots; only `persistent` and `transient`
/// depend on the config, and they never leave their `pc` pools.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeapLayout {
    pub cut_mode: PcCutMode,
    /// The title's own view records in identity mode, else empty.
    pub title: Range<u32>,
    /// The isolated legacy domain in Cuts 1–2, the reserved zero slot in Cut 3, or the null guard past the title
    /// records in identity mode.
    pub legacy: Range<u32>,
    pub persistent: Range<u32>,
    /// Every slice the ring owns; each slice uses its first `transient_per_frame` slots.
    pub transient: Range<u32>,
    pub planes: Range<u32>,
    pub side_resources: Range<u32>,
    /// The whole PC globals region; slots past `side_resources` are undeclared and refused.
    pub globals: Range<u32>,
    pub defaults: Range<u32>,
    pub capacity: u32,
}

impl HeapLayout {
    pub fn new(config: &HeapConfig) -> Result<Self, HeapError> {
        let bad = HeapError::InvalidLayout;
        let pool = persistent_pool(config.cut_mode);
        if config.persistent_views > pool.end - pool.start {
            return Err(bad("persistent views exceed the persistent pool"));
        }
        if config.frames_in_flight == 0 || config.transient_per_frame == 0 {
            return Err(bad("the transient ring is empty"));
        }
        if config.frames_in_flight > pc::PC_TRANSIENT_SLICE_COUNT {
            return Err(bad("more frames in flight than transient slices"));
        }
        if config.transient_per_frame > pc::PC_TRANSIENT_SLICE_SIZE {
            return Err(bad("transient frame exceeds its slice"));
        }
        if config.magazine_batch == 0 {
            return Err(bad("magazine batch is zero"));
        }
        if config.generation_limit == 0 {
            return Err(bad("generation limit is zero"));
        }
        if let PcCutMode::Identity { title_records } = config.cut_mode {
            if title_records == 0 {
                return Err(bad("an identity heap has no title view records"));
            }
            if title_records > pc::PC_IDENTITY_MAX_TITLE_RECORDS {
                return Err(bad("title view records reach the transient ring"));
            }
        }
        let title_end = config.cut_mode.title_records();
        Ok(Self {
            cut_mode: config.cut_mode,
            title: 0..title_end,
            legacy: title_end..pool.start,
            persistent: pool.start..pool.start + config.persistent_views,
            transient: pc::PC_TRANSIENT_SLICE_BOUNDS[0]
                ..pc::PC_TRANSIENT_SLICE_BOUNDS[config.frames_in_flight as usize],
            planes: pc::PC_GLOBAL_PLANES_START..pc::PC_GLOBAL_PLANES_END,
            side_resources: pc::PC_SLOT_GLOBAL_STRIDE_SRV..pc::PC_GLOBALS_GENERAL_START,
            globals: pc::PC_GLOBALS_START..pc::PC_GLOBALS_END,
            defaults: pc::PC_DEFAULT_BLOCK_START..pc::PC_DEFAULT_BLOCK_END,
            capacity: pc::PC_VIEW_HEAP_CAPACITY,
        })
    }

    pub fn persistent_capacity(&self) -> u32 {
        self.persistent.end - self.persistent.start
    }
}

/// Why a heap operation was refused; every refusal leaves the heap unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeapError {
    HeapExhausted,
    TransientExhausted,
    EpochExhausted,
    FrameBusy,
    StaleHandle,
    Rotating,
    ReadersActive,
    NotPersistent,
    NoResource,
    CounterOnNonUav(ViewKind),
    GlobalOutOfRange(u32),
    UnknownResource(ResourceId),
    ResourceClosing(ResourceId),
    ResourceReleased(ResourceId),
    AlreadyReleased(ResourceId),
    ReleaseInsideOperation(ResourceId),
    ResourceIdsExhausted,
    InvalidLayout(&'static str),
    Handle(HandleError),
    Corrupt(u32),
    AccountingMismatch,
}

impl fmt::Display for HeapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HeapExhausted => f.write_str("persistent view pool exhausted"),
            Self::TransientExhausted => f.write_str("transient frame slice exhausted"),
            Self::EpochExhausted => f.write_str("transient epochs exhausted; the ring stays closed until teardown"),
            Self::FrameBusy => f.write_str("the next transient frame is still in flight"),
            Self::StaleHandle => f.write_str("handle does not exactly match a live view"),
            Self::Rotating => f.write_str("the view is being rotated by another caller"),
            Self::ReadersActive => f.write_str("a current material version still publishes the view"),
            Self::NotPersistent => f.write_str("handle is not a persistent pool view"),
            Self::NoResource => f.write_str("a persistent view needs a primary or counter resource"),
            Self::CounterOnNonUav(kind) => write!(f, "{kind:?} cannot carry a counter resource"),
            Self::GlobalOutOfRange(index) => write!(f, "global view {index} is outside the global block"),
            Self::UnknownResource(id) => write!(f, "resource {id:?} was never created here or is already reclaimed"),
            Self::ResourceClosing(id) => write!(f, "resource {id:?} is being released"),
            Self::ResourceReleased(id) => write!(f, "resource {id:?} is released"),
            Self::AlreadyReleased(id) => write!(f, "resource {id:?} was already released"),
            Self::ReleaseInsideOperation(id) => {
                write!(f, "resource {id:?} is pinned by an operation on this thread and cannot be released from inside it")
            }
            Self::ResourceIdsExhausted => f.write_str("no resource identities are left"),
            Self::InvalidLayout(why) => write!(f, "invalid heap layout: {why}"),
            Self::Handle(error) => error.fmt(f),
            Self::Corrupt(heap_id) => write!(f, "slot {heap_id} is in an unexpected state"),
            Self::AccountingMismatch => f.write_str("slot states disagree with the heap counters"),
        }
    }
}

impl std::error::Error for HeapError {}

impl From<HandleError> for HeapError {
    fn from(error: HandleError) -> Self {
        Self::Handle(error)
    }
}

/// Why a rotation was refused: by the heap, or by its `publish` step. A refusal before `publish`, or a `publish`
/// refusal before the new view was published, returns the new slot to the pool under a fresh generation and leaves
/// the old view live; a `publish` refusal after the new view was published keeps it live and retires the old view
/// unless a current material version still reads it; a [`HeapError::ReadersActive`] or `Corrupt` refusal after a
/// successful `publish` leaves both views live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotateError<E> {
    Heap(HeapError),
    Publish(E),
}

impl<E: fmt::Display> fmt::Display for RotateError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Heap(error) => error.fmt(f),
            Self::Publish(error) => write!(f, "rotation publish refused: {error}"),
        }
    }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for RotateError<E> {}

impl<E> From<HeapError> for RotateError<E> {
    fn from(error: HeapError) -> Self {
        Self::Heap(error)
    }
}

impl<E> From<HandleError> for RotateError<E> {
    fn from(error: HandleError) -> Self {
        Self::Heap(HeapError::Handle(error))
    }
}

/// Exact pool accounting; `persistent_capacity` excludes slots burned by generation exhaustion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeapStats {
    pub persistent_capacity: u32,
    pub live: u32,
    pub in_magazines: u32,
    pub retired_pending: u32,
    pub free_global: u32,
    pub burned: u32,
    pub transient_used: u32,
    pub high_water_mark: u32,
    pub exhaustion_events: u64,
}

impl HeapStats {
    /// `live + in_magazines + retired_pending + free_global == persistent_capacity`.
    pub fn conserved(&self) -> bool {
        let sum = u64::from(self.live)
            + u64::from(self.in_magazines)
            + u64::from(self.retired_pending)
            + u64::from(self.free_global);
        sum == u64::from(self.persistent_capacity)
    }
}

/// What a reclaim pass returned to the pool and which backings became safe to destroy, each exactly once.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reclaimed {
    pub slots: u32,
    pub burned: u32,
    pub released: Vec<ResourceId>,
}

/// A retirement waiting for its ticket: a view slot at `generation`, or a released backing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetireEntry {
    pub heap_id: Option<u32>,
    pub generation: u32,
    pub ticket: RetireTicket,
    pub backing: Option<ResourceId>,
}

const FREE: u64 = 0;
const MAGAZINE: u64 = 1;
const LIVE: u64 = 2;
const RETIRED: u64 = 3;
const BURNED: u64 = 4;
const DIRECT: u64 = 1 << 8;

fn slot_word(state: u64, generation: u32) -> u64 {
    u64::from(generation) << 32 | state
}

fn direct_word(handle: PcViewHandle) -> u64 {
    handle.bits() - u64::from(handle.index()) | DIRECT | LIVE
}

fn slot_state(word: u64) -> u64 {
    word & 0xff
}

fn slot_generation(word: u64) -> u32 {
    (word >> 32) as u32
}

const FIELD_BITS: u32 = 21;
const FIELD_MASK: u64 = (1 << FIELD_BITS) - 1;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Counts {
    pub live: u32,
    pub in_magazines: u32,
    pub retired: u32,
}

/// A signed change to each packed field, applied all at once or not at all.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Shift {
    pub live: i64,
    pub in_magazines: i64,
    pub retired: i64,
}

impl Counts {
    fn pack(self) -> u64 {
        u64::from(self.live) | u64::from(self.in_magazines) << FIELD_BITS | u64::from(self.retired) << (2 * FIELD_BITS)
    }

    fn unpack(word: u64) -> Self {
        Self {
            live: (word & FIELD_MASK) as u32,
            in_magazines: ((word >> FIELD_BITS) & FIELD_MASK) as u32,
            retired: ((word >> (2 * FIELD_BITS)) & FIELD_MASK) as u32,
        }
    }

    fn shifted(self, by: Shift) -> Option<Self> {
        let field = |now: u32, by: i64| {
            let next = i64::from(now).checked_add(by)?;
            u32::try_from(next).ok().filter(|next| u64::from(*next) <= FIELD_MASK)
        };
        Some(Self {
            live: field(self.live, by.live)?,
            in_magazines: field(self.in_magazines, by.in_magazines)?,
            retired: field(self.retired, by.retired)?,
        })
    }
}

/// Three 21-bit pool counters in one word; a shift that would leave any field outside `0..=FIELD_MASK` is refused
/// whole and counted as a fault, so one field can never borrow from or carry into its neighbour.
#[derive(Debug, Default)]
pub(super) struct PackedCounts {
    word: AtomicU64,
    faults: AtomicU64,
}

impl PackedCounts {
    pub fn try_shift(&self, by: Shift) -> Result<Counts, HeapError> {
        let mut now = self.word.load(Acquire);
        loop {
            let Some(next) = Counts::unpack(now).shifted(by) else {
                self.faults.fetch_add(1, Relaxed);
                return Err(HeapError::AccountingMismatch);
            };
            match self.word.compare_exchange_weak(now, next.pack(), AcqRel, Acquire) {
                Ok(_) => return Ok(next),
                Err(seen) => now = seen,
            }
        }
    }

    pub fn shift(&self, by: Shift) -> Option<Counts> {
        self.try_shift(by).ok()
    }

    pub fn load(&self) -> Counts {
        Counts::unpack(self.word.load(Acquire))
    }

    /// Shifts refused for leaving a field's range; any fault makes [`HeapSlots::audit`] fail.
    pub fn faults(&self) -> u64 {
        self.faults.load(Relaxed)
    }
}

struct Pool {
    free: Vec<u32>,
    retired: Vec<RetireEntry>,
    burned: u32,
}

#[derive(Default)]
struct DirectStripe {
    published: AtomicU32,
    retired: AtomicU32,
    due: Mutex<Vec<RetireEntry>>,
}

impl DirectStripe {
    fn due(&self) -> MutexGuard<'_, Vec<RetireEntry>> {
        self.due.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The persistent pool: per-slot generations, a global free list fed to magazines, and fence-retired slots.
pub struct HeapSlots {
    base: u32,
    batch: u32,
    generation_limit: u32,
    slots: Box<[AtomicU64]>,
    counts: PackedCounts,
    pool: Mutex<Pool>,
    direct: [CachePadded<DirectStripe>; THREAD_STRIPES],
    high_water_mark: AtomicU32,
    exhaustion_events: AtomicU64,
}

impl fmt::Debug for HeapSlots {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HeapSlots").field("range", &self.range()).field("stats", &self.stats()).finish()
    }
}

impl HeapSlots {
    /// `count` slots from heap index `base`, handed to magazines `batch` at a time; every slot must lie in the
    /// persistent pool of `mode`.
    pub fn new(mode: PcCutMode, base: u32, count: u32, batch: u32, generation_limit: u32) -> Result<Self, HeapError> {
        let pool = persistent_pool(mode);
        let inside = base >= pool.start && base.checked_add(count).is_some_and(|end| end <= pool.end);
        if !inside || u64::from(count) > FIELD_MASK {
            return Err(HeapError::InvalidLayout("persistent slots lie outside the persistent pool"));
        }
        Ok(Self {
            base,
            batch: batch.max(1),
            generation_limit: generation_limit.max(1),
            slots: (0..count).map(|_| AtomicU64::new(slot_word(FREE, 1))).collect(),
            counts: PackedCounts::default(),
            pool: Mutex::new(Pool { free: (0..count).rev().collect(), retired: Vec::new(), burned: 0 }),
            direct: std::array::from_fn(|_| CachePadded(DirectStripe::default())),
            high_water_mark: AtomicU32::new(0),
            exhaustion_events: AtomicU64::new(0),
        })
    }

    pub fn range(&self) -> Range<u32> {
        self.base..self.base + self.slots.len() as u32
    }

    fn pool(&self) -> MutexGuard<'_, Pool> {
        self.pool.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn cell(&self, heap_id: u32) -> Option<&AtomicU64> {
        self.slots.get(heap_id.checked_sub(self.base)? as usize)
    }

    /// Whether slot `heap_id` is live at `generation`; [`PcDescriptorHeap::is_live`] also checks the full handle.
    pub fn is_live(&self, heap_id: u32, generation: u32) -> bool {
        self.cell(heap_id).is_some_and(|cell| {
            let word = cell.load(Acquire);
            slot_state(word) == LIVE && slot_generation(word) == generation
        })
    }

    fn is_direct_live(&self, handle: PcViewHandle) -> bool {
        self.cell(handle.index()).is_some_and(|cell| cell.load(Acquire) == direct_word(handle))
    }

    fn settle_direct(&self, _pool: &Pool) {
        let total = |count: fn(&DirectStripe) -> &AtomicU32| -> i64 {
            self.direct.iter().map(|stripe| i64::from(count(&stripe.0).swap(0, AcqRel))).sum()
        };
        let retired = total(|stripe| &stripe.retired);
        let published = total(|stripe| &stripe.published);
        if published == 0 && retired == 0 {
            return;
        }
        let by = Shift { live: published - retired, in_magazines: -published, retired };
        if let Some(counts) = self.counts.shift(by) {
            self.high_water_mark.fetch_max(counts.live, Relaxed);
        }
    }

    fn publish_direct(&self, handle: PcViewHandle) {
        self.slots[(handle.index() - self.base) as usize].store(direct_word(handle), Release);
        self.direct[thread_stripe()].0.published.fetch_add(1, Release);
    }

    fn retire_direct(&self, handle: PcViewHandle, ticket: impl FnOnce() -> RetireTicket) -> Result<(), HeapError> {
        let (heap_id, generation) = (handle.index(), handle.generation());
        self.cell(heap_id)
            .ok_or(HeapError::NotPersistent)?
            .compare_exchange(direct_word(handle), slot_word(RETIRED, generation), AcqRel, Acquire)
            .map_err(|_| HeapError::StaleHandle)?;
        let stripe = &self.direct[thread_stripe()].0;
        stripe.retired.fetch_add(1, Release);
        let entry = RetireEntry { heap_id: Some(heap_id), generation, ticket: ticket(), backing: None };
        stripe.due().push(entry);
        Ok(())
    }

    fn recycle(&self, heap_id: u32, generation: u32, freed: &mut Vec<u32>, reclaimed: &mut Reclaimed) {
        let offset = heap_id - self.base;
        let cell = &self.slots[offset as usize];
        if generation >= self.generation_limit {
            cell.store(slot_word(BURNED, generation), Release);
            reclaimed.burned += 1;
        } else {
            cell.store(slot_word(FREE, generation + 1), Release);
            freed.push(offset);
            reclaimed.slots += 1;
        }
    }

    fn free(&self) -> usize {
        self.pool().free.len()
    }

    fn runs_low(&self) -> bool {
        self.free() <= (self.batch as usize * THREAD_STRIPES).min(self.slots.len() / 8)
    }

    fn refill(&self, magazine: &mut Vec<u32>) -> Result<(), HeapError> {
        let mut pool = self.pool();
        self.settle_direct(&pool);
        let take = pool.free.len().min(self.batch as usize);
        if take == 0 {
            drop(pool);
            self.exhaustion_events.fetch_add(1, Relaxed);
            return Err(HeapError::HeapExhausted);
        }
        let at = pool.free.len() - take;
        for &offset in &pool.free[at..] {
            let word = self.slots[offset as usize].load(Acquire);
            if slot_state(word) != FREE {
                return Err(HeapError::Corrupt(self.base + offset));
            }
        }
        self.counts.try_shift(Shift { in_magazines: take as i64, ..Shift::default() })?;
        for &offset in &pool.free[at..] {
            let cell = &self.slots[offset as usize];
            cell.store(slot_word(MAGAZINE, slot_generation(cell.load(Acquire))), Release);
        }
        magazine.extend(pool.free.drain(at..));
        Ok(())
    }

    fn drain(&self, magazine: &mut Vec<u32>) {
        if magazine.is_empty() {
            return;
        }
        let mut pool = self.pool();
        for &offset in magazine.iter() {
            let cell = &self.slots[offset as usize];
            cell.store(slot_word(FREE, slot_generation(cell.load(Acquire))), Release);
        }
        let returned = magazine.len() as u32;
        pool.free.append(magazine);
        self.counts.shift(Shift { in_magazines: -i64::from(returned), ..Shift::default() });
    }

    fn pop(&self, magazine: &mut Vec<u32>) -> Result<(u32, u32), HeapError> {
        if magazine.is_empty() {
            self.refill(magazine)?;
        }
        let offset = magazine.pop().ok_or(HeapError::HeapExhausted)?;
        let word = self.slots[offset as usize].load(Acquire);
        if slot_state(word) != MAGAZINE {
            return Err(HeapError::Corrupt(self.base + offset));
        }
        Ok((self.base + offset, slot_generation(word)))
    }

    fn unpop(&self, magazine: &mut Vec<u32>, heap_id: u32) {
        magazine.push(heap_id - self.base);
    }

    fn publish(&self, heap_id: u32, generation: u32) {
        self.slots[(heap_id - self.base) as usize].store(slot_word(LIVE, generation), Release);
        if let Some(counts) = self.counts.shift(Shift { live: 1, in_magazines: -1, ..Shift::default() }) {
            self.high_water_mark.fetch_max(counts.live, Relaxed);
        }
    }

    fn unpublish(&self, magazine: &mut Vec<u32>, heap_id: u32, generation: u32) {
        let offset = heap_id - self.base;
        let cell = &self.slots[offset as usize];
        let mut pool = self.pool();
        if generation >= self.generation_limit {
            cell.store(slot_word(BURNED, generation), Release);
            pool.burned += 1;
            self.counts.shift(Shift { live: -1, ..Shift::default() });
        } else {
            cell.store(slot_word(MAGAZINE, generation + 1), Release);
            self.counts.shift(Shift { live: -1, in_magazines: 1, ..Shift::default() });
            magazine.push(offset);
        }
    }

    fn hold_retired(&self, handles: &[PcViewHandle], ticket: RetireTicket) {
        let mut pool = self.pool();
        for entry in pool.retired.iter_mut() {
            let held = handles.iter().any(|handle| {
                entry.heap_id == Some(handle.index()) && entry.generation == handle.generation()
            });
            if held {
                entry.ticket = entry.ticket.merge(ticket);
            }
        }
    }

    fn retire(&self, heap_id: u32, generation: u32, ticket: RetireTicket) -> Result<(), HeapError> {
        let cell = self.cell(heap_id).ok_or(HeapError::NotPersistent)?;
        let mut pool = self.pool();
        cell.compare_exchange(slot_word(LIVE, generation), slot_word(RETIRED, generation), AcqRel, Acquire)
            .map_err(|_| HeapError::Corrupt(heap_id))?;
        self.counts.shift(Shift { live: -1, retired: 1, ..Shift::default() });
        pool.retired.push(RetireEntry { heap_id: Some(heap_id), generation, ticket, backing: None });
        Ok(())
    }

    fn defer(&self, ticket: RetireTicket, backing: ResourceId) {
        self.pool().retired.push(RetireEntry { heap_id: None, generation: 0, ticket, backing: Some(backing) });
    }

    fn reclaim(&self, completed: &QueueFences, horizon: u64) -> Reclaimed {
        let mut reclaimed = Reclaimed::default();
        let mut freed = Vec::new();
        for stripe in &self.direct {
            stripe.0.due().retain(|entry| {
                let Some(heap_id) = entry.heap_id.filter(|_| entry.ticket.reclaimable(completed, horizon)) else {
                    return true;
                };
                self.recycle(heap_id, entry.generation, &mut freed, &mut reclaimed);
                false
            });
        }
        let mut pool = self.pool();
        self.settle_direct(&pool);
        let mut keep = Vec::with_capacity(pool.retired.len());
        for entry in std::mem::take(&mut pool.retired) {
            if !entry.ticket.reclaimable(completed, horizon) {
                keep.push(entry);
                continue;
            }
            reclaimed.released.extend(entry.backing);
            let Some(heap_id) = entry.heap_id else { continue };
            self.recycle(heap_id, entry.generation, &mut freed, &mut reclaimed);
        }
        pool.retired = keep;
        pool.burned += reclaimed.burned;
        pool.free.extend(freed);
        let back = reclaimed.slots + reclaimed.burned;
        if back > 0 {
            self.counts.shift(Shift { retired: -i64::from(back), ..Shift::default() });
        }
        reclaimed
    }

    /// Retirements still waiting on their tickets.
    pub fn pending(&self) -> Vec<RetireEntry> {
        let pool = self.pool();
        let mut pending = pool.retired.clone();
        for stripe in &self.direct {
            pending.extend_from_slice(&stripe.0.due());
        }
        pending
    }

    /// A consistent snapshot of the pool counters.
    pub fn stats(&self) -> HeapStats {
        let pool = self.pool();
        self.settle_direct(&pool);
        let counts = self.counts.load();
        HeapStats {
            persistent_capacity: self.slots.len() as u32 - pool.burned,
            live: counts.live,
            in_magazines: counts.in_magazines,
            retired_pending: counts.retired,
            free_global: pool.free.len() as u32,
            burned: pool.burned,
            transient_used: 0,
            high_water_mark: self.high_water_mark.load(Relaxed),
            exhaustion_events: self.exhaustion_events.load(Relaxed),
        }
    }

    /// Recounts every slot state against the counters; only exact while no thread allocates.
    pub fn audit(&self) -> Result<HeapStats, HeapError> {
        let pool = self.pool();
        self.settle_direct(&pool);
        let mut seen = [0u32; 5];
        for cell in self.slots.iter() {
            let state = slot_state(cell.load(Acquire)) as usize;
            *seen.get_mut(state).ok_or(HeapError::AccountingMismatch)? += 1;
        }
        let counts = self.counts.load();
        let indexed = pool.retired.iter().filter(|entry| entry.heap_id.is_some()).count();
        let direct: usize = self.direct.iter().map(|stripe| stripe.0.due().len()).sum();
        let pending_slots = (indexed + direct) as u32;
        let agrees = seen[FREE as usize] == pool.free.len() as u32
            && seen[MAGAZINE as usize] == counts.in_magazines
            && seen[LIVE as usize] == counts.live
            && seen[RETIRED as usize] == counts.retired
            && seen[RETIRED as usize] == pending_slots
            && seen[BURNED as usize] == pool.burned;
        drop(pool);
        let stats = self.stats();
        if agrees && stats.conserved() && self.counts.faults() == 0 {
            Ok(stats)
        } else {
            Err(HeapError::AccountingMismatch)
        }
    }
}

const TRANSIENT_CURSOR_MASK: u64 = 0x1_FFFF;
const TRANSIENT_FRAME_SHIFT: u32 = 17;
const TRANSIENT_FRAME_MASK: u64 = 0x3;
const TRANSIENT_EPOCH_SHIFT: u32 = 32;
const RING_SEALED_BIT: u32 = 1 << 31;
const RING_ACTIVE_MASK: u32 = !RING_SEALED_BIT;
const THREAD_STRIPES: usize = 16;

static NEXT_THREAD_STRIPE: AtomicUsize = AtomicUsize::new(0);
thread_local! {
    static THREAD_STRIPE: usize = NEXT_THREAD_STRIPE.fetch_add(1, Relaxed) & (THREAD_STRIPES - 1);
}

#[inline]
fn thread_stripe() -> usize {
    THREAD_STRIPE.try_with(|&s| s).unwrap_or(0)
}

const _: () = assert!(pc::PC_TRANSIENT_SLICE_SIZE as u64 <= TRANSIENT_CURSOR_MASK);
const _: () = assert!((pc::PC_TRANSIENT_SLICE_COUNT as u64) - 1 <= TRANSIENT_FRAME_MASK);

#[inline]
const fn pack_live(epoch: Option<u32>, frame: u32, cursor: u32) -> u64 {
    let epoch = match epoch {
        Some(e) => e as u64,
        None => 0,
    };
    (epoch << TRANSIENT_EPOCH_SHIFT) | ((frame as u64) << TRANSIENT_FRAME_SHIFT) | (cursor as u64)
}

#[repr(align(64))]
struct CachePadded<T>(T);

struct RingState {
    frame: u32,
    epoch: Option<u32>,
    pending: Vec<Option<RetireTicket>>,
    sealed: bool,
    past_reserved: u64,
}

/// Lifetime lease totals of a [`TransientRing`]; with no lease open, `reserved == consumed + stranded`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransientStats {
    /// Slots handed to leases.
    pub reserved: u64,
    /// Reserved slots that became views.
    pub consumed: u64,
    /// Reserved slots a dropped lease never used; they stay dark until their slice comes round again.
    pub stranded: u64,
    /// Leases still open.
    pub open_leases: u32,
    /// Whether a frame end has sealed the ring and is waiting for its open leases.
    pub ending: bool,
}

/// Per-frame bump slices for ephemeral views at the absolute `pc` slice bounds, each reused only after its frame's
/// latched ticket clears.
pub struct TransientRing {
    per_frame: u32,
    frames: u32,
    tracker: LiveTracker,
    /// Packed `(epoch: u32 << 32) | (frame: u2 << 17) | (cursor: u17)` for lock-free `is_live` and bump allocs.
    live_state: CachePadded<AtomicU64>,
    /// Per-worker cache-padded stripes of `(RING_SEALED_BIT | active_writers_and_leases: 31)` so `alloc`
    /// keeps its active-writer guard L1-local while `end_frame` seals and drains all stripes before rotating.
    active: [CachePadded<AtomicU32>; THREAD_STRIPES],
    state: Mutex<RingState>,
    idle: Condvar,
    stranded: AtomicU64,
    batch_extra_slots: AtomicI64,
    exhaustion_events: AtomicU64,
}

struct WriterGuard<'a> {
    ring: &'a TransientRing,
    stripe: usize,
}

impl Drop for WriterGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        let prev = self.ring.active[self.stripe].0.fetch_sub(1, AcqRel);
        if prev == (RING_SEALED_BIT | 1) {
            let _ring = self.ring.state();
            self.ring.idle.notify_all();
        }
    }
}

impl fmt::Debug for TransientRing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TransientRing").field("range", &self.range()).field("used", &self.used()).finish()
    }
}

impl TransientRing {
    /// `frames` slices from [`pc::PC_TRANSIENT_SLICE_BOUNDS`], each using its first `per_frame` views, retired
    /// against `tracker`.
    pub fn new(per_frame: u32, frames: u32, tracker: LiveTracker) -> Result<Self, HeapError> {
        let fits = (1..=pc::PC_TRANSIENT_SLICE_SIZE).contains(&per_frame)
            && (1..=pc::PC_TRANSIENT_SLICE_COUNT).contains(&frames);
        if !fits {
            return Err(HeapError::InvalidLayout("transient ring lies outside the transient pool"));
        }
        let state = RingState {
            frame: 0,
            epoch: Some(1),
            pending: vec![None; frames as usize],
            sealed: false,
            past_reserved: 0,
        };
        Ok(Self {
            per_frame,
            frames,
            tracker,
            live_state: CachePadded(AtomicU64::new(pack_live(Some(1), 0, 0))),
            active: std::array::from_fn(|_| CachePadded(AtomicU32::new(0))),
            state: Mutex::new(state),
            idle: Condvar::new(),
            stranded: AtomicU64::new(0),
            batch_extra_slots: AtomicI64::new(0),
            exhaustion_events: AtomicU64::new(0),
        })
    }

    fn state(&self) -> MutexGuard<'_, RingState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn unsealed(&self) -> MutexGuard<'_, RingState> {
        let mut ring = self.state();
        while ring.sealed {
            ring = self.idle.wait(ring).unwrap_or_else(PoisonError::into_inner);
        }
        ring
    }

    #[inline]
    fn enter_writer(&self) -> WriterGuard<'_> {
        let stripe = thread_stripe();
        let slot = &self.active[stripe].0;
        loop {
            if (slot.load(Relaxed) & RING_SEALED_BIT) == 0 {
                let prev = slot.fetch_add(1, Acquire);
                if (prev & RING_SEALED_BIT) == 0 {
                    debug_assert!((prev & RING_ACTIVE_MASK) < RING_ACTIVE_MASK);
                    return WriterGuard { ring: self, stripe };
                }
                let after_sub = slot.fetch_sub(1, AcqRel);
                if after_sub == (RING_SEALED_BIT | 1) {
                    let _ring = self.state();
                    self.idle.notify_all();
                }
            }
            let _ring = self.unsealed();
        }
    }

    pub fn range(&self) -> Range<u32> {
        pc::PC_TRANSIENT_SLICE_BOUNDS[0]..pc::PC_TRANSIENT_SLICE_BOUNDS[self.frames as usize]
    }

    /// Views reserved from the current frame's slice.
    #[inline]
    pub fn used(&self) -> u32 {
        ((self.live_state.0.load(Acquire) & TRANSIENT_CURSOR_MASK) as u32).min(self.per_frame)
    }

    pub fn exhaustion_events(&self) -> u64 {
        self.exhaustion_events.load(Relaxed)
    }

    pub fn lease_stats(&self) -> TransientStats {
        let ring = self.state();
        let cursor = ((self.live_state.0.load(Acquire) & TRANSIENT_CURSOR_MASK) as u32).min(self.per_frame);
        let open_leases: u32 = self.active.iter().map(|s| s.0.load(Acquire) & RING_ACTIVE_MASK).sum();
        let reserved = ring.past_reserved + u64::from(cursor);
        let stranded = self.stranded.load(Acquire);
        let open_slots = (i64::from(open_leases) + self.batch_extra_slots.load(Acquire)).max(0) as u64;
        let consumed = reserved.saturating_sub(stranded).saturating_sub(open_slots);
        TransientStats { reserved, consumed, stranded, open_leases, ending: ring.sealed }
    }

    /// The ticket latched on `slice`, if its frame has ended and it is not yet free.
    pub fn pending_ticket(&self, slice: u32) -> Option<RetireTicket> {
        self.state().pending.get(slice as usize).copied().flatten()
    }

    /// Reserves up to `want` views of the current frame's slice, as many as are left, without locking the ring.
    ///
    /// The frame cannot end while the lease is open, so a thread holding a lease must not end the frame or begin
    /// another lease. Slots the lease never uses are counted as stranded when it drops.
    pub fn begin_batch_lease(&self, want: u32) -> Result<TransientLease<'_>, HeapError> {
        let guard = self.enter_writer();
        let mut state = self.live_state.0.load(Acquire);
        let (epoch, frame, cursor, grant) = loop {
            let epoch = (state >> TRANSIENT_EPOCH_SHIFT) as u32;
            if epoch == 0 {
                return Err(HeapError::EpochExhausted);
            }
            let frame = ((state >> TRANSIENT_FRAME_SHIFT) & TRANSIENT_FRAME_MASK) as u32;
            let cursor = (state & TRANSIENT_CURSOR_MASK) as u32;
            let grant = want.min(self.per_frame.saturating_sub(cursor));
            if grant == 0 && want > 0 {
                self.exhaustion_events.fetch_add(1, Relaxed);
                return Err(HeapError::TransientExhausted);
            }
            if grant == 0 {
                break (epoch, frame, cursor.min(self.per_frame), 0);
            }
            let next = state + u64::from(grant);
            match self.live_state.0.compare_exchange_weak(state, next, AcqRel, Acquire) {
                Ok(_) => break (epoch, frame, cursor, grant),
                Err(actual) => state = actual,
            }
        };
        self.batch_extra_slots.fetch_add(i64::from(grant) - 1, Release);
        let first = pc::PC_TRANSIENT_SLICE_BOUNDS[frame as usize] + cursor;
        Ok(TransientLease { ring: self, first, len: grant, used: 0, epoch, _guard: guard })
    }

    /// A view in the current frame's slice; `init` writes its descriptor at the heap index before the frame can end.
    pub fn alloc(
        &self,
        kind: ViewKind,
        raw_prefix_dwords: u8,
        init: impl FnOnce(u32),
    ) -> Result<PcViewHandle, HeapError> {
        PcViewHandle::new(pc::PC_TRANSIENT_POOL_START, raw_prefix_dwords, kind.class(), 1)?;
        let _guard = self.enter_writer();
        let cur = self.live_state.0.load(Relaxed);
        let epoch = (cur >> TRANSIENT_EPOCH_SHIFT) as u32;
        if epoch == 0 {
            return Err(HeapError::EpochExhausted);
        }
        if (cur & TRANSIENT_CURSOR_MASK) as u32 >= self.per_frame {
            self.exhaustion_events.fetch_add(1, Relaxed);
            return Err(HeapError::TransientExhausted);
        }
        let prev = self.live_state.0.fetch_add(1, AcqRel);
        let offset = (prev & TRANSIENT_CURSOR_MASK) as u32;
        if offset >= self.per_frame {
            self.live_state.0.fetch_sub(1, Relaxed);
            self.exhaustion_events.fetch_add(1, Relaxed);
            return Err(HeapError::TransientExhausted);
        }
        let frame = ((prev >> TRANSIENT_FRAME_SHIFT) & TRANSIENT_FRAME_MASK) as u32;
        let heap_id = pc::PC_TRANSIENT_SLICE_BOUNDS[frame as usize] + offset;
        let handle = PcViewHandle::new(heap_id, raw_prefix_dwords, kind.class(), epoch)?;
        init(heap_id);
        Ok(handle)
    }

    /// Ends the current frame behind `fences` and moves on, refusing while the next slice is still in flight.
    ///
    /// The frame is sealed first, so no new lease opens, and every open lease is drained before the ticket is
    /// taken; views a lease made are therefore covered by it. A refused call lifts the seal, keeps the frame open
    /// and folds `fences` into its latched ticket with a per-queue maximum, so a retry can never lower what the
    /// slice waits for.
    pub fn end_frame(&self, fences: QueueFences, completed: &QueueFences) -> Result<(), HeapError> {
        let mut ring = self.unsealed();
        ring.sealed = true;
        for slot in &self.active {
            slot.0.fetch_or(RING_SEALED_BIT, AcqRel);
        }
        while self.active.iter().any(|s| (s.0.load(Acquire) & RING_ACTIVE_MASK) != 0) {
            ring = self.idle.wait(ring).unwrap_or_else(PoisonError::into_inner);
        }
        let current = ring.frame as usize;
        let ticket = self.tracker.ticket(fences);
        ring.pending[current] = Some(ring.pending[current].map_or(ticket, |held| held.merge(ticket)));
        let next = (ring.frame + 1) % self.frames;
        let horizon = self.tracker.horizon(completed);
        let busy = ring.pending[next as usize].is_some_and(|t| !t.reclaimable(completed, horizon));
        if !busy {
            let used = ((self.live_state.0.load(Acquire) & TRANSIENT_CURSOR_MASK) as u32).min(self.per_frame);
            ring.past_reserved += u64::from(used);
            ring.pending[next as usize] = None;
            ring.frame = next;
            ring.epoch = ring.epoch.and_then(|epoch| epoch.checked_add(1));
            self.live_state.0.store(pack_live(ring.epoch, ring.frame, 0), Release);
        }
        for slot in &self.active { slot.0.fetch_and(!RING_SEALED_BIT, Release); }
        ring.sealed = false;
        drop(ring);
        self.idle.notify_all();
        if busy { Err(HeapError::FrameBusy) } else { Ok(()) }
    }

    /// Whether a transient handle was made in the frame still being recorded.
    #[inline]
    pub fn is_live(&self, handle: PcViewHandle) -> bool {
        let Some(slice) = pc::transient_slice_index(handle.index()) else {
            return false;
        };
        let offset = handle.index() - pc::PC_TRANSIENT_SLICE_BOUNDS[slice as usize];
        if !handle.class().is_heap_view() || slice >= self.frames || offset >= self.per_frame {
            return false;
        }
        let state = self.live_state.0.load(Acquire);
        let epoch = (state >> TRANSIENT_EPOCH_SHIFT) as u32;
        let frame = ((state >> TRANSIENT_FRAME_SHIFT) & TRANSIENT_FRAME_MASK) as u32;
        let cursor = (state & TRANSIENT_CURSOR_MASK) as u32;
        epoch != 0 && epoch == handle.generation() && slice == frame && offset < cursor
    }
}

/// A run of slots reserved from one frame's transient slice; the frame cannot end until it drops.
pub struct TransientLease<'a> {
    ring: &'a TransientRing,
    first: u32,
    len: u32,
    used: u32,
    epoch: u32,
    // Dropped after `TransientLease::drop` records `stranded` and `batch_extra_slots`.
    _guard: WriterGuard<'a>,
}

impl fmt::Debug for TransientLease<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TransientLease")
            .field("first", &self.first)
            .field("len", &self.len)
            .field("used", &self.used)
            .finish()
    }
}

impl TransientLease<'_> {
    pub fn len(&self) -> u32 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn remaining(&self) -> u32 {
        self.len - self.used
    }

    /// The next reserved slot as a view of `kind`; `init` writes its descriptor at the heap index.
    pub fn alloc(
        &mut self,
        kind: ViewKind,
        raw_prefix_dwords: u8,
        init: impl FnOnce(u32),
    ) -> Result<PcViewHandle, HeapError> {
        if self.used == self.len {
            return Err(HeapError::TransientExhausted);
        }
        let heap_id = self.first + self.used;
        let handle = PcViewHandle::new(heap_id, raw_prefix_dwords, kind.class(), self.epoch)?;
        self.used += 1;
        init(heap_id);
        Ok(handle)
    }
}

impl Drop for TransientLease<'_> {
    fn drop(&mut self) {
        let stranded = u64::from(self.len - self.used);
        if stranded > 0 {
            self.ring.stranded.fetch_add(stranded, Release);
        }
        self.ring.batch_extra_slots.fetch_sub(i64::from(self.len) - 1, Release);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecordState {
    Live,
    Rotating,
    Retiring,
}

#[derive(Clone, Copy, Debug)]
struct ViewRecord {
    handle: PcViewHandle,
    meta: ViewMeta,
    state: RecordState,
    admissions: u32,
    readers: u32,
    published: bool,
    held: Option<RetireTicket>,
}

/// One read of a view by a commit: `kept` when the version being replaced already publishes this exact handle in
/// the same place, so the commit adds no new reader of it.
#[derive(Clone, Copy, Debug)]
pub(super) struct ViewUse {
    pub handle: PcViewHandle,
    pub kept: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Live,
    Closing,
    Released,
}

#[derive(Debug)]
struct ResourceEntry {
    phase: Phase,
    pins: Vec<ThreadId>,
    retired_fences: QueueFences,
}

impl ResourceEntry {
    fn state(&self) -> ResourceState {
        let in_flight_ops = self.pins.len() as u32;
        match self.phase {
            Phase::Live => ResourceState::Live { in_flight_ops },
            Phase::Closing => ResourceState::Closing { in_flight_ops },
            Phase::Released => ResourceState::Released,
        }
    }
}

#[derive(Default)]
struct DepIndex {
    waiters: u32,
    by_resource: HashMap<ResourceId, Vec<u32>>,
    by_slot: HashMap<u32, ViewRecord>,
    resources: HashMap<ResourceId, ResourceEntry>,
    ids: ResourceIds,
}

impl DepIndex {
    fn record(&self, handle: PcViewHandle) -> Option<ViewRecord> {
        self.by_slot.get(&handle.index()).filter(|record| record.handle == handle).copied()
    }

    fn record_mut(&mut self, handle: PcViewHandle) -> Option<&mut ViewRecord> {
        self.by_slot.get_mut(&handle.index()).filter(|record| record.handle == handle)
    }

    fn set_state(&mut self, handle: PcViewHandle, state: RecordState) {
        if let Some(record) = self.record_mut(handle) {
            record.state = state;
        }
    }

    fn claim(&mut self, handle: PcViewHandle, state: RecordState) -> Result<ViewRecord, HeapError> {
        let record = self.record(handle).ok_or(HeapError::StaleHandle)?;
        match record.state {
            RecordState::Live => {}
            RecordState::Rotating => return Err(HeapError::Rotating),
            RecordState::Retiring => return Err(HeapError::StaleHandle),
        }
        self.set_state(handle, state);
        Ok(record)
    }

    fn insert(&mut self, handle: PcViewHandle, meta: ViewMeta) {
        self.insert_with_published(handle, meta, false);
    }

    fn insert_with_published(&mut self, handle: PcViewHandle, meta: ViewMeta, published: bool) {
        for id in meta.deps.iter() {
            self.by_resource.entry(id).or_default().push(handle.index());
        }
        let state = RecordState::Live;
        let record = ViewRecord { handle, meta, state, admissions: 0, readers: 0, published, held: None };
        self.by_slot.insert(handle.index(), record);
    }

    fn forget(&mut self, handle: PcViewHandle) -> Option<ViewRecord> {
        let record = self.record(handle)?;
        self.by_slot.remove(&handle.index());
        for id in record.meta.deps.iter() {
            if let Some(slots) = self.by_resource.get_mut(&id) {
                slots.retain(|&slot| slot != handle.index());
                if slots.is_empty() {
                    self.by_resource.remove(&id);
                }
            }
        }
        Some(record)
    }

    fn remove(&mut self, handle: PcViewHandle, ticket: RetireTicket) {
        let Some(record) = self.forget(handle) else { return };
        let fences = record.held.map_or(ticket, |held| held.merge(ticket)).fences;
        for id in record.meta.deps.iter() {
            if let Some(entry) = self.resources.get_mut(&id) {
                entry.retired_fences = entry.retired_fences.latest(fences);
            }
        }
    }

    fn hold(&mut self, handle: PcViewHandle, ticket: RetireTicket) -> bool {
        let Some(record) = self.record_mut(handle) else {
            return false;
        };
        record.held = Some(record.held.map_or(ticket, |held| held.merge(ticket)));
        true
    }

    fn views_of(&self, id: ResourceId) -> Vec<PcViewHandle> {
        let slots = self.by_resource.get(&id).map_or(&[][..], Vec::as_slice);
        slots.iter().filter_map(|slot| self.by_slot.get(slot).map(|record| record.handle)).collect()
    }

    fn admit(&self, deps: &ResourceDeps) -> Result<(), HeapError> {
        for id in deps.iter() {
            match self.resources.get(&id).map(|entry| entry.phase) {
                None => return Err(HeapError::UnknownResource(id)),
                Some(Phase::Live) => {}
                Some(Phase::Closing) => return Err(HeapError::ResourceClosing(id)),
                Some(Phase::Released) => return Err(HeapError::ResourceReleased(id)),
            }
        }
        Ok(())
    }

    fn pin(&mut self, ids: &[ResourceId], thread: ThreadId) {
        for id in ids {
            if let Some(entry) = self.resources.get_mut(id) {
                entry.pins.push(thread);
            }
        }
    }

    fn unpin(&mut self, ids: &[ResourceId], thread: ThreadId) {
        for id in ids {
            if let Some(entry) = self.resources.get_mut(id)
                && let Some(at) = entry.pins.iter().position(|pinned| *pinned == thread)
            {
                entry.pins.swap_remove(at);
            }
        }
    }
}

struct Pin<'h> {
    heap: &'h PcDescriptorHeap,
    ids: Vec<ResourceId>,
    thread: ThreadId,
    held: bool,
}

impl<'h> Pin<'h> {
    fn new(heap: &'h PcDescriptorHeap, index: &mut DepIndex, ids: Vec<ResourceId>, thread: ThreadId) -> Self {
        index.pin(&ids, thread);
        Self { heap, ids, thread, held: true }
    }

    fn release(&mut self, index: &mut DepIndex) {
        if std::mem::take(&mut self.held) {
            index.unpin(&self.ids, self.thread);
            if index.waiters > 0 {
                self.heap.drained.notify_all();
            }
        }
    }
}

impl Drop for Pin<'_> {
    fn drop(&mut self) {
        if self.held {
            let heap = self.heap;
            self.release(&mut heap.index());
        }
    }
}

struct RotationClaim<'h> {
    heap: &'h PcDescriptorHeap,
    old: PcViewHandle,
    held: bool,
}

impl Drop for RotationClaim<'_> {
    fn drop(&mut self) {
        if self.held {
            self.heap.index().set_state(self.old, RecordState::Live);
        }
    }
}

struct StagedView<'h, 'm> {
    heap: &'h PcDescriptorHeap,
    magazine: &'m mut Vec<u32>,
    old: PcViewHandle,
    new: PcViewHandle,
    fences: QueueFences,
    held: bool,
}

impl Drop for StagedView<'_, '_> {
    fn drop(&mut self) {
        if self.held {
            self.heap.settle(self.magazine, self.old, self.new, self.fences);
        }
    }
}

/// Pins the resources of the views a material commit reads and counts the commit on each exact view record, from
/// admission until it drops. A release that started after admission waits for the commit, and so does a rotation
/// or retirement of any admitted view; one that started before refused the admission.
pub(super) struct ViewAdmission<'h> {
    heap: &'h PcDescriptorHeap,
    handles: Vec<PcViewHandle>,
    pin: Pin<'h>,
}

impl ViewAdmission<'_> {
    /// Commits at the point the change becomes visible: marks every admitted view published and counts a reader on
    /// each handle of the versions made current.
    pub(super) fn commit(&self, added: impl IntoIterator<Item = PcViewHandle>) {
        self.commit_replacing(added, std::iter::empty(), None);
    }

    /// [`ViewAdmission::commit`], and for each handle of the versions replaced drops its reader and holds its slot
    /// until `ticket` clears, merged into a live view's eventual retirement or into its pending one.
    pub(super) fn commit_replacing(
        &self,
        added: impl IntoIterator<Item = PcViewHandle>,
        removed: impl IntoIterator<Item = PcViewHandle>,
        ticket: Option<RetireTicket>,
    ) {
        let mut index = self.heap.index();
        for &handle in &self.handles {
            if let Some(record) = index.record_mut(handle) {
                record.published = true;
            }
        }
        for handle in added {
            if let Some(record) = index.record_mut(handle) {
                record.readers += 1;
            }
        }
        let mut late = Vec::new();
        for handle in removed {
            match index.record_mut(handle) {
                Some(record) => {
                    record.readers = record.readers.saturating_sub(1);
                    if let Some(ticket) = ticket {
                        record.held = Some(record.held.map_or(ticket, |held| held.merge(ticket)));
                    }
                }
                None if self.heap.layout.title.contains(&handle.index()) => {}
                None => late.push(handle),
            }
        }
        if let Some(ticket) = ticket.filter(|_| !late.is_empty()) {
            self.heap.slots.hold_retired(&late, ticket);
        }
    }
}

impl Drop for ViewAdmission<'_> {
    fn drop(&mut self) {
        let heap = self.heap;
        let mut index = heap.index();
        for &handle in &self.handles {
            if let Some(record) = index.record_mut(handle) {
                record.admissions = record.admissions.saturating_sub(1);
            }
        }
        self.pin.release(&mut index);
    }
}

/// The shader-visible view heap: reserved slots, fixed globals, a fence-retired persistent pool and a transient ring,
/// all retired against one shared [`LiveTracker`].
pub struct PcDescriptorHeap {
    config: HeapConfig,
    layout: HeapLayout,
    tracker: LiveTracker,
    slots: HeapSlots,
    ring: TransientRing,
    index: Mutex<DepIndex>,
    drained: Condvar,
    reclaiming: Mutex<()>,
    early_horizon: AtomicU64,
    #[cfg(test)]
    pub(super) retire_gate: Mutex<Option<(std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>)>>,
}

impl fmt::Debug for PcDescriptorHeap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PcDescriptorHeap").field("layout", &self.layout).field("stats", &self.stats()).finish()
    }
}

impl PcDescriptorHeap {
    pub fn new(config: HeapConfig) -> Result<Self, HeapError> {
        Self::with_tracker(config, LiveTracker::new())
    }

    /// A heap whose retirements wait on `tracker`, shared with other heaps of the same device.
    pub fn with_tracker(config: HeapConfig, tracker: LiveTracker) -> Result<Self, HeapError> {
        let layout = HeapLayout::new(&config)?;
        let slots = HeapSlots::new(
            config.cut_mode,
            layout.persistent.start,
            layout.persistent_capacity(),
            config.magazine_batch,
            config.generation_limit,
        )?;
        let ring = TransientRing::new(
            config.transient_per_frame,
            config.frames_in_flight,
            tracker.clone(),
        )?;
        Ok(Self {
            config,
            layout,
            tracker,
            slots,
            ring,
            index: Mutex::new(DepIndex::default()),
            drained: Condvar::new(),
            reclaiming: Mutex::new(()),
            early_horizon: AtomicU64::new(0),
            #[cfg(test)]
            retire_gate: Mutex::new(None),
        })
    }

    pub fn config(&self) -> &HeapConfig {
        &self.config
    }

    pub fn layout(&self) -> &HeapLayout {
        &self.layout
    }

    pub fn cut_mode(&self) -> PcCutMode {
        self.config.cut_mode
    }

    pub fn nulls(&self) -> TypedNullTable {
        TypedNullTable::new()
    }

    /// The tracker every retirement on this heap waits on; begin command lists from it.
    pub fn tracker(&self) -> &LiveTracker {
        &self.tracker
    }

    pub fn slots(&self) -> &HeapSlots {
        &self.slots
    }

    pub fn transient(&self) -> &TransientRing {
        &self.ring
    }

    /// A per-thread cache of free slots; dropping it returns its slots to the pool.
    pub fn magazine(&self) -> SlotMagazine<'_> {
        SlotMagazine { heap: self, slots: Vec::new() }
    }

    fn index(&self) -> MutexGuard<'_, DepIndex> {
        self.index.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A new live resource that views may be made over.
    pub fn create_resource(&self) -> Result<ResourceId, HeapError> {
        let mut index = self.index();
        let id = index.ids.create().ok_or(HeapError::ResourceIdsExhausted)?;
        index.resources.insert(id, ResourceEntry { phase: Phase::Live, pins: Vec::new(), retired_fences: QueueFences::NONE });
        Ok(id)
    }

    /// Where `id` is in its life, or `None` once its backing has been reclaimed or if it never existed.
    pub fn resource_state(&self, id: ResourceId) -> Option<ResourceState> {
        self.index().resources.get(&id).map(ResourceEntry::state)
    }

    fn check_persistent(&self, handle: PcViewHandle) -> Result<(), HeapError> {
        if handle.class().is_heap_view() && self.layout.persistent.contains(&handle.index()) {
            Ok(())
        } else {
            Err(HeapError::NotPersistent)
        }
    }

    fn check_shape(kind: ViewKind, deps: &ResourceDeps) -> Result<(), HeapError> {
        if deps.is_empty() {
            return Err(HeapError::NoResource);
        }
        if deps.counter.is_some() && !kind.is_uav() {
            return Err(HeapError::CounterOnNonUav(kind));
        }
        Ok(())
    }

    /// A handle to the title's own view record `index` in identity mode, read as `kind`. Its slot always shows what
    /// the title recorded there last, so the handle never goes stale and nothing retires it.
    pub fn title_view(&self, index: u32, kind: ViewKind) -> Result<PcViewHandle, HeapError> {
        if !self.layout.title.contains(&index) {
            return Err(HeapError::NotPersistent);
        }
        Ok(PcViewHandle::title(index, kind.class()))
    }

    /// A handle to the declared fixed global view at absolute `slot`: a `PlaneRing` plane or a side resource,
    /// typed by [`pc::fixed_global_view`]. Undeclared global slots are refused.
    pub fn global(&self, slot: u32) -> Result<PcViewHandle, HeapError> {
        let view = pc::fixed_global_view(slot).ok_or(HeapError::GlobalOutOfRange(slot))?;
        let kind = ViewKind::from_abi(view, pc::PcComponentType::None).ok_or(HeapError::GlobalOutOfRange(slot))?;
        Ok(PcViewHandle::new_in_mode(slot, 0, kind.class(), 1, self.config.cut_mode)?)
    }

    /// The kind and resources of the live persistent view `handle` names exactly, generation, class and prefix included.
    pub fn view_meta(&self, handle: PcViewHandle) -> Option<ViewMeta> {
        self.check_persistent(handle).ok()?;
        self.index().record(handle).map(|record| record.meta)
    }

    /// Whether `handle` exactly names a live persistent view.
    pub fn is_live(&self, handle: PcViewHandle) -> bool {
        self.check_persistent(handle).is_ok()
            && (self.slots.is_direct_live(handle) || self.view_meta(handle).is_some())
    }

    /// The resources a live persistent view depends on.
    pub fn deps(&self, handle: PcViewHandle) -> Option<ResourceDeps> {
        self.view_meta(handle).map(|meta| meta.deps)
    }

    fn pin(&self, deps: ResourceDeps) -> Result<Pin<'_>, HeapError> {
        let thread = thread::current().id();
        let mut index = self.index();
        index.admit(&deps)?;
        Ok(Pin::new(self, &mut index, deps.iter().collect(), thread))
    }

    /// Admits the live persistent views `uses` name exactly, refusing any whose primary or counter is not `Live`,
    /// any being retired, and any being rotated unless the use is kept. Pins their resources and counts the
    /// admission on each record until the returned admission drops. Every refusal names its handle and holds nothing.
    pub(super) fn admit_views(
        &self,
        uses: &[ViewUse],
    ) -> Result<(Vec<ViewMeta>, ViewAdmission<'_>), (PcViewHandle, HeapError)> {
        let thread = thread::current().id();
        let mut index = self.index();
        let mut metas = Vec::with_capacity(uses.len());
        let mut ids = Vec::new();
        for &ViewUse { handle, kept } in uses {
            self.check_persistent(handle).map_err(|error| (handle, error))?;
            let record = index.record(handle).ok_or((handle, HeapError::StaleHandle))?;
            match record.state {
                RecordState::Live => {}
                RecordState::Rotating if kept => {}
                RecordState::Rotating => return Err((handle, HeapError::Rotating)),
                RecordState::Retiring => return Err((handle, HeapError::StaleHandle)),
            }
            index.admit(&record.meta.deps).map_err(|error| (handle, error))?;
            metas.push(record.meta);
            ids.extend(record.meta.deps.iter());
        }
        let handles: Vec<PcViewHandle> = uses.iter().map(|view| view.handle).collect();
        for &handle in &handles {
            if let Some(record) = index.record_mut(handle) {
                record.admissions += 1;
            }
        }
        let pin = Pin::new(self, &mut index, ids, thread);
        Ok((metas, ViewAdmission { heap: self, handles, pin }))
    }

    /// Marks the live persistent view `handle` names exactly as handed to readers, so a rotation whose `publish`
    /// fails or panics afterwards keeps it live instead of recycling its slot. Material commits mark their views
    /// themselves; call this after publishing a new view anywhere else. Returns whether `handle` was live.
    pub fn mark_published(&self, handle: PcViewHandle) -> bool {
        let mut index = self.index();
        let Some(record) = index.record_mut(handle) else { return false };
        record.published = true;
        true
    }

    #[cfg(test)]
    fn retire_gate<'g>(&'g self, index: MutexGuard<'g, DepIndex>) -> MutexGuard<'g, DepIndex> {
        let gate = self.retire_gate.lock().unwrap_or_else(PoisonError::into_inner).take();
        let Some((paused, go)) = gate else { return index };
        drop(index);
        let _ = paused.send(());
        let _ = go.recv();
        self.index()
    }

    #[cfg(not(test))]
    fn retire_gate<'g>(&'g self, index: MutexGuard<'g, DepIndex>) -> MutexGuard<'g, DepIndex> {
        index
    }

    fn wait_drained<'g>(&self, mut index: MutexGuard<'g, DepIndex>) -> MutexGuard<'g, DepIndex> {
        index.waiters += 1;
        let mut index = self.drained.wait(index).unwrap_or_else(PoisonError::into_inner);
        index.waiters -= 1;
        index
    }

    fn drain<'g>(&self, mut index: MutexGuard<'g, DepIndex>, handle: PcViewHandle) -> MutexGuard<'g, DepIndex> {
        while index.record(handle).is_some_and(|record| record.admissions > 0) {
            index = self.wait_drained(index);
        }
        index
    }

    fn retire_rotated(&self, index: &mut DepIndex, old: PcViewHandle, fences: QueueFences) -> Result<(), HeapError> {
        let record = index.record(old).filter(|record| record.state == RecordState::Rotating);
        let record = record.ok_or(HeapError::Corrupt(old.index()))?;
        let ticket = self.tracker.ticket(fences);
        let ticket = record.held.map_or(ticket, |held| held.merge(ticket));
        self.slots.retire(old.index(), old.generation(), ticket)?;
        index.remove(old, ticket);
        Ok(())
    }

    pub(super) fn replace_readers(&self, removed: impl IntoIterator<Item = PcViewHandle>, ticket: RetireTicket) {
        let none = ViewAdmission { heap: self, handles: Vec::new(), pin: Pin::new(self, &mut self.index(), Vec::new(), thread::current().id()) };
        none.commit_replacing(std::iter::empty(), removed, Some(ticket));
    }

    pub(super) fn drop_readers(&self, handles: impl IntoIterator<Item = PcViewHandle>) {
        let mut index = self.index();
        for handle in handles {
            if let Some(record) = index.record_mut(handle) {
                record.readers = record.readers.saturating_sub(1);
            }
        }
    }

    fn readers(index: &DepIndex, handle: PcViewHandle) -> u32 {
        index.record(handle).map_or(0, |record| record.readers)
    }

    fn visible(index: &DepIndex, handle: PcViewHandle) -> bool {
        index.record(handle).is_some_and(|record| record.published || record.readers > 0)
    }

    fn settle(&self, magazine: &mut Vec<u32>, old: PcViewHandle, new: PcViewHandle, fences: QueueFences) {
        let mut index = self.index();
        if !Self::visible(&index, new) {
            index.set_state(new, RecordState::Retiring);
            index = self.drain(index, new);
            if !Self::visible(&index, new) {
                if index.forget(new).is_some() {
                    self.slots.unpublish(magazine, new.index(), new.generation());
                }
                return;
            }
            index.set_state(new, RecordState::Live);
        }
        let mut index = self.drain(index, old);
        if Self::readers(&index, old) == 0 {
            let _ = self.retire_rotated(&mut index, old, fences);
        } else {
            index.hold(old, self.tracker.ticket(fences));
        }
    }

    fn run_init(&self, magazine: &mut Vec<u32>, heap_id: u32, init: impl FnOnce(u32)) {
        if let Err(payload) = panic::catch_unwind(AssertUnwindSafe(|| init(heap_id))) {
            self.slots.unpop(magazine, heap_id);
            panic::resume_unwind(payload);
        }
    }

    fn take(
        &self,
        magazine: &mut Vec<u32>,
        kind: ViewKind,
        raw_prefix_dwords: u8,
        deps: ResourceDeps,
        init: impl FnOnce(u32),
    ) -> Result<PcViewHandle, HeapError> {
        Self::check_shape(kind, &deps)?;
        let mode = self.config.cut_mode;
        PcViewHandle::new_in_mode(self.layout.persistent.start, raw_prefix_dwords, kind.class(), 1, mode)?;
        let mut pin = self.pin(deps)?;
        let (heap_id, generation) = self.slots.pop(magazine)?;
        let handle = PcViewHandle::new_in_mode(heap_id, raw_prefix_dwords, kind.class(), generation, mode);
        let handle = handle.inspect_err(|_| {
            self.slots.unpop(magazine, heap_id);
        })?;
        self.run_init(magazine, heap_id, init);
        let mut index = self.index();
        self.slots.publish(heap_id, generation);
        index.insert(handle, ViewMeta { kind, deps });
        pin.release(&mut index);
        Ok(handle)
    }

    fn take_unpublished(
        &self,
        magazine: &mut Vec<u32>,
        kind: ViewKind,
        raw_prefix_dwords: u8,
        init: impl FnOnce(u32),
    ) -> Result<PcViewHandle, HeapError> {
        let mode = self.config.cut_mode;
        PcViewHandle::new_in_mode(self.layout.persistent.start, raw_prefix_dwords, kind.class(), 1, mode)?;
        let (heap_id, generation) = self.slots.pop(magazine)?;
        let handle = PcViewHandle::new_in_mode(heap_id, raw_prefix_dwords, kind.class(), generation, mode)
            .inspect_err(|_| {
                self.slots.unpop(magazine, heap_id);
            })?;
        self.run_init(magazine, heap_id, init);
        Ok(handle)
    }

    /// Publishes a persistent view that has no [`ResourceId`]. Its caller alone tracks its readers and must end it
    /// with [`Self::retire_direct_slot`]; materials, rotation and [`Self::retire`] refuse it.
    pub fn alloc_direct_published(
        &self,
        magazine: &mut SlotMagazine<'_>,
        kind: ViewKind,
        raw_prefix_dwords: u8,
        init: impl FnOnce(u32),
    ) -> Result<PcViewHandle, HeapError> {
        assert!(std::ptr::eq(magazine.heap, self), "SlotMagazine belongs to a different PcDescriptorHeap");
        let handle = self.take_unpublished(&mut magazine.slots, kind, raw_prefix_dwords, init)?;
        self.slots.publish_direct(handle);
        Ok(handle)
    }

    /// Retires the view [`Self::alloc_direct_published`] returned as `handle`, which no reader may still pick up.
    /// Any other handle, or a second call, is refused with [`HeapError::StaleHandle`].
    pub fn retire_direct_slot(&self, handle: PcViewHandle, fences: QueueFences) -> Result<(), HeapError> {
        self.check_persistent(handle)?;
        self.slots.retire_direct(handle, || self.tracker.ticket(fences))
    }

    #[cfg(test)]
    pub(super) fn with_every_lock_held(&self, run: impl FnOnce()) {
        let _held = (self.index(), self.slots.pool(), self.tracker.state());
        run();
    }

    fn take_owned_published(
        &self,
        magazine: &mut Vec<u32>,
        kind: ViewKind,
        raw_prefix_dwords: u8,
        init: impl FnOnce(u32),
    ) -> Result<(ResourceId, PcViewHandle), HeapError> {
        let handle = self.take_unpublished(magazine, kind, raw_prefix_dwords, init)?;
        let (heap_id, generation) = (handle.index(), handle.generation());
        let mut index = self.index();
        let Some(id) = index.ids.create() else {
            drop(index);
            self.slots.unpop(magazine, heap_id);
            return Err(HeapError::ResourceIdsExhausted);
        };
        let deps = ResourceDeps::of(id);
        index.resources.insert(
            id,
            ResourceEntry { phase: Phase::Live, pins: Vec::new(), retired_fences: QueueFences::NONE },
        );
        self.slots.publish(heap_id, generation);
        index.insert_with_published(handle, ViewMeta { kind, deps }, true);
        Ok((id, handle))
    }

    /// Creates a new owned resource and publishes one persistent view over it under a single index lock.
    pub fn alloc_owned_published(
        &self,
        magazine: &mut SlotMagazine<'_>,
        kind: ViewKind,
        raw_prefix_dwords: u8,
        init: impl FnOnce(u32),
    ) -> Result<(ResourceId, PcViewHandle), HeapError> {
        assert!(std::ptr::eq(magazine.heap, self), "SlotMagazine belongs to a different PcDescriptorHeap");
        self.take_owned_published(&mut magazine.slots, kind, raw_prefix_dwords, init)
    }

    fn swap<T, E>(
        &self,
        magazine: &mut Vec<u32>,
        old: PcViewHandle,
        init: impl FnOnce(u32),
        publish: impl FnOnce(PcViewHandle) -> Result<T, E>,
        fences: QueueFences,
    ) -> Result<(PcViewHandle, T), RotateError<E>> {
        self.check_persistent(old)?;
        let thread = thread::current().id();
        let (meta, mut pin, mut claim) = {
            let mut index = self.index();
            let record = index.record(old).ok_or(HeapError::StaleHandle)?;
            index.admit(&record.meta.deps)?;
            index.claim(old, RecordState::Rotating)?;
            index.hold(old, self.tracker.ticket(fences));
            let pin = Pin::new(self, &mut index, record.meta.deps.iter().collect(), thread);
            let claim = RotationClaim { heap: self, old, held: true };
            drop(self.drain(index, old));
            (record.meta, pin, claim)
        };
        let (heap_id, generation) = self.slots.pop(magazine)?;
        let new = old.moved_to(heap_id, generation, self.config.cut_mode).inspect_err(|_| {
            self.slots.unpop(magazine, heap_id);
        })?;
        self.run_init(magazine, heap_id, init);
        {
            let mut index = self.index();
            self.slots.publish(heap_id, generation);
            index.insert(new, meta);
        }
        let mut staged = StagedView { heap: self, magazine, old, new, fences, held: true };
        let published = match publish(new) {
            Ok(published) => published,
            Err(error) => {
                drop(staged);
                return Err(RotateError::Publish(error));
            }
        };
        staged.held = false;
        let mut index = self.drain(self.index(), old);
        if Self::readers(&index, old) > 0 {
            index.hold(old, self.tracker.ticket(fences));
            drop(index);
            return Err(HeapError::ReadersActive.into());
        }
        self.retire_rotated(&mut index, old, fences)?;
        claim.held = false;
        pin.release(&mut index);
        Ok((new, published))
    }

    /// Retires the live persistent view `handle` names exactly. Refuses new admissions of the view at once, latches
    /// `fences` on it, waits for commits already admitted to finish, and refuses with [`HeapError::ReadersActive`]
    /// (the view stays live, `fences` stay latched) while any current material version still publishes it.
    pub fn retire(&self, handle: PcViewHandle, fences: QueueFences) -> Result<(), HeapError> {
        self.check_persistent(handle)?;
        let mut index = self.index();
        index.claim(handle, RecordState::Retiring)?;
        index.hold(handle, self.tracker.ticket(fences));
        let index = self.drain(index, handle);
        let mut index = self.retire_gate(index);
        let ticket = self.tracker.ticket(fences);
        let Some(record) = index.record(handle) else {
            self.slots.hold_retired(&[handle], ticket);
            return Ok(());
        };
        if record.readers > 0 {
            index.set_state(handle, RecordState::Live);
            return Err(HeapError::ReadersActive);
        }
        let ticket = record.held.map_or(ticket, |held| held.merge(ticket));
        if let Err(error) = self.slots.retire(handle.index(), handle.generation(), ticket) {
            index.set_state(handle, RecordState::Live);
            return Err(error);
        }
        index.remove(handle, ticket);
        Ok(())
    }

    /// Releases `id` once: waits for operations already pinning it, has `unpublish` drop every view over it from
    /// readers, retires those views, and queues the backing behind the later of `fences` and every fence its views
    /// were ever retired behind. A second call is refused and never queues the backing twice.
    ///
    /// Must not be called from an `init` or `publish` closure of an operation pinning `id` on another thread that
    /// this thread waits for; the same-thread case is refused with [`HeapError::ReleaseInsideOperation`].
    pub fn release_resource(
        &self,
        id: ResourceId,
        unpublish: impl FnOnce(&[PcViewHandle]),
        fences: QueueFences,
    ) -> Result<Vec<PcViewHandle>, HeapError> {
        let thread = thread::current().id();
        let mut index = self.index();
        let entry = index.resources.get_mut(&id).ok_or(HeapError::UnknownResource(id))?;
        if entry.phase != Phase::Live {
            return Err(HeapError::AlreadyReleased(id));
        }
        if entry.pins.contains(&thread) {
            return Err(HeapError::ReleaseInsideOperation(id));
        }
        entry.phase = Phase::Closing;
        while index.resources.get(&id).is_some_and(|entry| !entry.pins.is_empty()) {
            index = self.wait_drained(index);
        }
        let doomed = index.views_of(id);
        drop(index);
        unpublish(&doomed);
        let ticket = self.tracker.ticket(fences);
        let mut index = self.index();
        let mut retired = Vec::with_capacity(doomed.len());
        for handle in doomed {
            let Some(record) = index.record(handle) else { continue };
            let held = record.held.map_or(ticket, |held| held.merge(ticket));
            self.slots.retire(handle.index(), handle.generation(), held)?;
            index.remove(handle, held);
            retired.push(handle);
        }
        let entry = index.resources.get_mut(&id).ok_or(HeapError::UnknownResource(id))?;
        entry.phase = Phase::Released;
        let backing = RetireTicket { serial: ticket.serial, fences: entry.retired_fences.latest(fences) };
        self.slots.defer(backing, id);
        Ok(retired)
    }

    pub(super) fn hold_backing(&self, ids: impl IntoIterator<Item = ResourceId>, fences: QueueFences) {
        let mut index = self.index();
        for id in ids {
            if let Some(entry) = index.resources.get_mut(&id).filter(|entry| entry.phase != Phase::Released) {
                entry.retired_fences = entry.retired_fences.latest(fences);
            }
        }
    }

    /// Returns every retirement whose ticket has cleared against `completed` and the tracker's horizon.
    pub fn reclaim(&self, completed: &QueueFences) -> Reclaimed {
        let _turn = self.reclaim_turn();
        self.reclaim_behind(completed, self.tracker.horizon(completed))
    }

    fn reclaim_turn(&self) -> MutexGuard<'_, ()> {
        self.reclaiming.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn reclaim_early(&self, retired: bool) {
        let _turn = match self.reclaiming.try_lock() {
            Ok(turn) => turn,
            Err(TryLockError::Poisoned(turn)) => turn.into_inner(),
            Err(TryLockError::WouldBlock) => return,
        };
        let horizon = self.tracker.horizon(&QueueFences::NONE);
        if self.early_horizon.swap(horizon, Relaxed) != horizon || retired {
            self.reclaim_behind(&QueueFences::NONE, horizon);
        }
    }

    pub(crate) fn make_room(&self) -> bool {
        let _turn = self.reclaim_turn();
        self.slots.free() != 0
            || self.reclaim_behind(&QueueFences::NONE, self.tracker.horizon(&QueueFences::NONE)).slots != 0
            || self.slots.free() != 0
    }

    fn reclaim_behind(&self, completed: &QueueFences, horizon: u64) -> Reclaimed {
        let reclaimed = self.slots.reclaim(completed, horizon);
        if !reclaimed.released.is_empty() {
            let mut index = self.index();
            for id in &reclaimed.released {
                index.resources.remove(id);
                index.ids.release(*id);
            }
        }
        reclaimed
    }

    /// A view in the current transient frame slice.
    pub fn alloc_transient(&self, kind: ViewKind, raw_prefix_dwords: u8, init: impl FnOnce(u32)) -> Result<PcViewHandle, HeapError> {
        self.ring.alloc(kind, raw_prefix_dwords, init)
    }

    /// Reserves a run of transient views; see [`TransientRing::begin_batch_lease`].
    pub fn begin_batch_lease(&self, want: u32) -> Result<TransientLease<'_>, HeapError> {
        self.ring.begin_batch_lease(want)
    }

    /// Ends the transient frame; see [`TransientRing::end_frame`].
    pub fn end_frame(&self, fences: QueueFences, completed: &QueueFences) -> Result<(), HeapError> {
        self.ring.end_frame(fences, completed)
    }

    /// Pool counters plus the transient ring's use and exhaustion.
    pub fn stats(&self) -> HeapStats {
        let mut stats = self.slots.stats();
        stats.transient_used = self.ring.used();
        stats.exhaustion_events += self.ring.exhaustion_events();
        stats
    }
}

pub(crate) struct DirectSlotBatch {
    heap: Arc<PcDescriptorHeap>,
    slots: Vec<u32>,
    retired_since_refill: bool,
}

impl DirectSlotBatch {
    pub(crate) fn new(heap: Arc<PcDescriptorHeap>) -> Self {
        Self { heap, slots: Vec::new(), retired_since_refill: false }
    }

    pub(crate) fn serves(&self, heap: &PcDescriptorHeap) -> bool {
        std::ptr::eq(&*self.heap, heap)
    }

    pub(crate) fn retire(&mut self, handle: PcViewHandle) -> Result<(), HeapError> {
        self.heap.retire_direct_slot(handle, QueueFences::NONE)?;
        self.retired_since_refill = true;
        Ok(())
    }

    pub(crate) fn alloc_raw(&mut self, mut init: impl FnMut(u32)) -> Result<PcViewHandle, HeapError> {
        if self.slots.is_empty() {
            let retired = std::mem::take(&mut self.retired_since_refill);
            if retired || self.heap.slots.runs_low() {
                self.heap.reclaim_early(retired);
            }
        }
        loop {
            match self.heap.take_unpublished(&mut self.slots, ViewKind::RawBuffer, 0, &mut init) {
                Err(HeapError::HeapExhausted) if self.heap.make_room() => {}
                made => return made.inspect(|&handle| self.heap.slots.publish_direct(handle)),
            }
        }
    }
}

impl Drop for DirectSlotBatch {
    fn drop(&mut self) {
        self.heap.slots.drain(&mut self.slots);
    }
}

/// A thread's private cache of free persistent slots, refilled and drained in [`HeapConfig::magazine_batch`] blocks.
pub struct SlotMagazine<'h> {
    heap: &'h PcDescriptorHeap,
    slots: Vec<u32>,
}

impl SlotMagazine<'_> {
    /// A persistent view of `kind` over live `deps`; `init` writes its descriptor at the heap index.
    pub fn alloc(
        &mut self,
        kind: ViewKind,
        raw_prefix_dwords: u8,
        deps: ResourceDeps,
        init: impl FnOnce(u32),
    ) -> Result<PcViewHandle, HeapError> {
        self.heap.take(&mut self.slots, kind, raw_prefix_dwords, deps, init)
    }

    /// Creates a fresh owned resource and publishes one persistent view over it under a single index lock.
    pub fn alloc_owned_published(
        &mut self,
        kind: ViewKind,
        raw_prefix_dwords: u8,
        init: impl FnOnce(u32),
    ) -> Result<(ResourceId, PcViewHandle), HeapError> {
        self.heap.take_owned_published(&mut self.slots, kind, raw_prefix_dwords, init)
    }

    /// Moves the live view `old` names exactly to a fresh slot (`init` writes it, `publish` hands it to readers),
    /// then retires `old`. Only one rotation of a view runs at a time; a second is refused with [`HeapError::Rotating`].
    /// From the claim on, new admissions of `old` are refused, and commits already admitted finish before `init` runs
    /// and again before `old` retires.
    ///
    /// `publish` must either hand the new view to readers and return `Ok`, or change nothing and return `Err`. On
    /// `Err` or a panic before the new view was published (by a material commit or
    /// [`PcDescriptorHeap::mark_published`]), new admissions of the new view are refused, commits already admitted
    /// on it finish, and only if none of them published it does its slot go back to the pool under a fresh
    /// generation, with `old` live and unclaimed and nothing retired. Once it was published, or a current material
    /// version reads it, an `Err` or a panic keeps the new view live and still retires `old`. `old` is never retired
    /// while a current material version still reads it: it stays live, holding `fences` for its later retirement, and
    /// a rotation that otherwise succeeded returns [`HeapError::ReadersActive`] with both views live. `fences` are
    /// latched on `old` as soon as it is claimed, so a rotation refused before publication (exhaustion, a failed
    /// `init` or an `Err` from `publish`) still holds them for `old`'s later retirement and its backing's release.
    pub fn rotate<T, E>(
        &mut self,
        old: PcViewHandle,
        init: impl FnOnce(u32),
        publish: impl FnOnce(PcViewHandle) -> Result<T, E>,
        fences: QueueFences,
    ) -> Result<(PcViewHandle, T), RotateError<E>> {
        self.heap.swap(&mut self.slots, old, init, publish, fences)
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}

impl Drop for SlotMagazine<'_> {
    fn drop(&mut self) {
        self.heap.slots.drain(&mut self.slots);
    }
}
