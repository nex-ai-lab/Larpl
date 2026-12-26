//! Buffers of streamed memory on the card: pieces of the layer's own
//! buffers, named by addresses of the layer's.
//!
//! **What the title does.** A buffer object (`title_gpu_buffer`) holds its
//! CPU memory at +0x18 and the address the GPU reads at +0x38 (for bind & 4
//! a constant-view record made from it). The title's `gbuf_create_resource`
//! is the one writer of both for the buffers it creates and those placed in
//! a streamed resource; on the console the two are the same bytes. The
//! streaming allocator's arena (`crate::pager`) holds the system copy of
//! every streamed buffer: the bytes the loader read, final from the place
//! to the release (`crate::streamed`), and a vertex copy's bytes, written
//! at each of its fills.
//!
//! **What is done with it.** The front end replaces `gbuf_create_resource`
//! (`apps/larp` `pieces.rs`): a buffer whose memory lies in the arena
//! gets a piece here ([`make`]), its +0x18 stays the system copy and its
//! +0x38 is the piece's address, and the title's readers of +0x38 as a GPU
//! address (the root view setters, the ray-tracing geometry, its views and
//! resource objects, made from it by the title's own callers) name the
//! piece. Its readers of +0x18 as one are rewritten to read +0x38.
//!
//! - **The address.** A range the front end reserves beside the arena at
//!   start-up, by the same call, and never backs with memory ([`open`]): a
//!   piece's address is a number under the title's 40 bits, held wherever
//!   the title and the layer hold a title address (views, records, the
//!   raw-view directory), told apart by a range test ([`holds`]), and a CPU
//!   access through one faults at once. Each [`LARGE`] bytes of the range
//!   is a slot: a large buffer's, or one of an own buffer's.
//! - **The buffers.** Large buffers: buffers on the card of [`LARGE`]
//!   bytes (one raw-view section, `crate::memory`), which shaders may write
//!   (the compute graph's constants are written by programs), made as they
//!   are needed; pieces take their first [`LARGE`] - [`TAIL`] bytes, so a
//!   read rounded up past a piece at the end (a constant view's size to
//!   256, the packed indices' estimate) stays inside the buffer. A piece
//!   over half of one gets a committed buffer of its own, of its size and
//!   the tail.
//! - **A large buffer's memory** is where its pieces lie. The buffer is a
//!   reserved one (`crate::sparse`, class `Geometry`), its memory mapped in
//!   chunks of [`CHUNK`]: a piece holds the chunks it lies on from its
//!   making until its space is free again, and a chunk no piece holds is
//!   unmapped after the reserved buffers' idle time. So the card holds the
//!   pieces' bytes on [`CHUNK`], not [`LARGE`] bytes a buffer: one drive
//!   had 611 MB of pieces in four large buffers, 1,024 MB. Pieces
//!   are placed first fit, which keeps them low and the chunks few. Where
//!   the host cannot do it (`crate::sparse` has from which tier and why)
//!   the buffer is committed whole.
//! - **A piece** is a range of one: on 256 bytes (a constant view's
//!   alignment), its length the buffer's count times stride rounded up to
//!   256. Free space per large buffer: a first-fit list in 256-byte units.
//! - **Bytes up.** At the making the system copy's bytes are read into
//!   upload memory on the making thread (a placed buffer's are final then);
//!   a vertex copy's go up again at each fill ([`filled`]). The copies go
//!   to the copy queue ahead of the next host submission, which runs behind
//!   them (`Host::pieces_send`, [`take`]). Upload bytes waiting are bounded
//!   ([`MOST`]): a making past the bound waits for a submission to take
//!   them, at most a second. The table's lock protects the table: upload
//!   memory is made with no lock held and installed under the lock
//!   afterwards ([`upload`]).
//! - **A piece lives as long as its buffer object.** It is made where the
//!   title makes the object's resource (`gbuf_create_resource`) and
//!   released where the title ends it: `gbuf_release`, which every buffer
//!   class's destructor reaches while the object has memory or a resource,
//!   and which the title also calls on an object it will make again
//!   ([`ended`], told by the front end's detour). Some placed objects the
//!   title never ends: their headers are file data in a chunk, gone when
//!   the chunk is used again.
//!   Those are released
//!   with the system copy: every piece whose system range meets memory the
//!   streaming allocator takes back, a block or a small page's slots
//!   (`crate::pager`, [`released`]), whatever the memory was handed out
//!   for. A released piece's space, and an own buffer's slots, are free
//!   again once the host submissions started before the release have
//!   finished. The title releases memory and waits for no GPU work, and
//!   nothing of its ties a release to the lists that name the buffer:
//!   a list it recorded before a release and sends after the rest reads
//!   what the space holds by then, as the console's card reads memory the
//!   title has freed.
//! - **Several buffer objects over the same bytes.** The title makes more
//!   than one buffer object over one range, or over a part of another's (a
//!   geometry's vertex buffer and its meshlet descriptors' buffers; the
//!   instance lists of map data, each a part of the data another object
//!   holds). Each object has a piece of its own, with the bytes as they
//!   are at its making: nothing is concluded from two objects' addresses
//!   meeting, as nothing tells whether the earlier one is still the
//!   title's. The title's CPU code writes no placed buffer's bytes after
//!   the load, so the copies are equal; a program's write through one
//!   object is not seen through another (the compute graph's constants,
//!   the one place the title does that, name their source's piece:
//!   [`alias_source`]). The makings over bytes a live piece has are
//!   counted, with those bytes.
//! - **Found** by address (a bind; the layer's reads, [`system`]), by
//!   system range (the release, the fills) and by buffer object (the
//!   compute graph's constants, [`alias_source`]).
//!
//! **A bind.** Each large or own buffer has one host copy object
//! (`Shadow::pieces`), owned (the card's memory is the only holder) and
//! never refreshed; `crate::shadow` `found` answers an address in the range
//! with it ([`answer`]) before anything else, so every path that reaches
//! the card through a title address serves pieces with no change. Shader
//! writes declared into one mark the piece ([`gpu_written`]): it is the
//! GPU's from then on, and nothing is copied back.
//!
//! **Where the layer itself reads or writes memory at an address it was
//! given**, a piece's address is not memory. A read goes to the piece's
//! system copy ([`readable`]), counted when a program was declared to
//! write the piece; a write is refused and counted ([`refused`]); none is
//! expected. A copy to or from a piece is made on the card (`crate::list`
//! `copy_owned`).
//!
//! Diagnostics builds count it in the frame lines ([`report`]), with the
//! title's premises the design rests on.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::shadow::Shadow;

/// A large buffer's bytes, and a slot of the address range.
pub(crate) const LARGE: u64 = 256 << 20;
/// The bytes at the end of every buffer no piece takes.
const TAIL: u64 = 1 << 20;
/// A piece's alignment and unit.
const UNIT: u64 = 256;
/// The units of a large buffer pieces may take.
const UNITS: u32 = ((LARGE - TAIL) / UNIT) as u32;
/// Match the dedicated-memory threshold in `sparse::Sparse::new`.
const WARM_SPARE_VRAM: u64 = 19_968 << 20;
const WARM_SPARE_GRACE: Duration = Duration::from_secs(5);
const RECLAIM_FLAG: &str = "LARP_PIECES_RECLAIM";
static AMPLE_CARD: OnceLock<bool> = OnceLock::new();
/// A piece over this many bytes gets a buffer of its own.
const OWN: u64 = LARGE / 2;
/// The bytes of a large buffer that get their memory together: large enough
/// that the pieces made and released each frame map and unmap few of them
/// (a mapping is an operation on the graphics queue, which the copy queue
/// then waits for: `Host::copies_behind_tiles`), small against what a
/// buffer holds.
const CHUNK: u64 = 4 << 20;
/// Upload memory is cut from buffers of this size; a request over
/// [`OWN_UPLOAD`] gets a buffer of its own.
const UPLOAD: u64 = 32 << 20;
const OWN_UPLOAD: u64 = 8 << 20;
/// The most upload bytes that wait for a submission before a making waits.
const MOST: u64 = 256 << 20;
/// The arena's bytes one entry of the index by system copy stands for.
const REACH: usize = 1 << 16;

/// Optional draw-probe view of the live pieces' written bits. Writers already
/// hold STATE. Use one bit per 64 KiB block for whole blocks of a large piece,
/// and one bit per allocation unit for smaller pieces and unaligned edges.
struct WrittenProbe {
    base: u64,
    units: Box<[AtomicU64]>,
    blocks: Box<[AtomicU64]>,
}

const PROBE_BLOCK_UNITS: u64 = (64 << 10) / UNIT;
static WRITTEN_PROBE: OnceLock<WrittenProbe> = OnceLock::new();

fn probe_mark_written(address: u64, len: u64, written: bool) {
    let Some(probe) = WRITTEN_PROBE.get() else { return };
    if probe.base != RANGE[0].load(Relaxed) {
        return;
    }
    let Some(first) = address.checked_sub(probe.base).map(|offset| offset / UNIT) else { return };
    let end = first + len.max(UNIT).div_ceil(UNIT);
    if end > probe.units.len() as u64 * 64 {
        return;
    }
    let first_block = first.div_ceil(PROBE_BLOCK_UNITS);
    let past_block = end / PROBE_BLOCK_UNITS;
    if first_block < past_block {
        probe_mark_bits(&probe.units, first, first_block * PROBE_BLOCK_UNITS, written);
        probe_mark_bits(&probe.units, past_block * PROBE_BLOCK_UNITS, end, written);
        probe_mark_bits(&probe.blocks, first_block, past_block, written);
    } else {
        probe_mark_bits(&probe.units, first, end, written);
    }
}

fn probe_mark_bits(words: &[AtomicU64], first: u64, end: u64, written: bool) {
    if first >= end {
        return;
    }
    for word in first / 64..=(end - 1) / 64 {
        let low = first.saturating_sub(word * 64) as u32;
        let high = (end - word * 64).min(64) as u32;
        let mask = (u64::MAX << low) & (u64::MAX >> (64 - high));
        if written {
            words[word as usize].fetch_or(mask, Ordering::Release);
        } else {
            words[word as usize].fetch_and(!mask, Ordering::Release);
        }
    }
}

/// Does the piece at this address require card-side reads? No live piece
/// here is equivalent to readable_unwritten returning title memory itself.
pub(crate) fn probe_written(address: u64) -> Option<bool> {
    if !holds(address, 1) {
        return Some(false);
    }
    let probe = WRITTEN_PROBE.get()?;
    if probe.base != RANGE[0].load(Relaxed) {
        return None;
    }
    let unit = address.checked_sub(probe.base)? / UNIT;
    let bit = |words: &[AtomicU64], at: u64| {
        Some(words.get((at / 64) as usize)?.load(Ordering::Acquire) & (1 << (at % 64)) != 0)
    };
    Some(bit(&probe.blocks, unit / PROBE_BLOCK_UNITS)? || bit(&probe.units, unit)?)
}

/// The reserved range: start and length (0 before [`open`]).
static RANGE: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The address range `[base, base + len)` was reserved for pieces (by the
/// front end, beside the arena, before the title runs).
pub fn open(base: usize, len: usize) {
    let slots = len as u64 / LARGE;
    if crate::perf_flags::pc_native_telemetry() || crate::pc_bindless::native_emit() {
        WRITTEN_PROBE.get_or_init(|| WrittenProbe {
            base: base as u64,
            units: (0..(slots * LARGE / UNIT / 64)).map(|_| AtomicU64::new(0)).collect(),
            blocks: (0..(slots * LARGE / UNIT / PROBE_BLOCK_UNITS / 64)).map(|_| AtomicU64::new(0)).collect(),
        });
    }
    RANGE[0].store(base as u64, Relaxed);
    RANGE[1].store(slots * LARGE, Relaxed);
    let old = SHADOWS.reset(slots as usize);
    drop(old);
    tracing::debug!(
        base = format_args!("{base:#x}"),
        len = format_args!("{:#x}", slots * LARGE),
        slots,
        "pieces: buffers of streamed memory are named by addresses in this range"
    );
}

/// The address range could not be reserved: no buffer gets a piece (said).
pub fn not_reserved(len: usize) {
    tracing::warn!(
        len = format_args!("{len:#x}"),
        "pieces: their address range could not be reserved; streamed buffers are served from title memory"
    );
}

/// Whether `[at, at + len)` starts in the range of pieces' addresses.
#[inline]
pub fn holds(at: u64, len: u64) -> bool {
    let _ = len;
    let (base, size) = (RANGE[0].load(Relaxed), RANGE[1].load(Relaxed));
    at.wrapping_sub(base) < size
}

/// The classes of buffer objects a piece is counted by: the vtables of a
/// buffer placed in a streamed resource (`gbuf_place_from_resource`) and of
/// a vertex buffer (`gbuf_vertex_buffer_create`; in the arena, a vertex
/// copy's). Set by the front end before the title runs.
static CLASSES: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

pub fn classes(placed: usize, vertex: usize) {
    CLASSES[0].store(placed, Relaxed);
    CLASSES[1].store(vertex, Relaxed);
}

/// A piece's kind, by its buffer object's class; for the report only.
/// The class of placed buffers is also that of the title's plain buffer
/// objects whose bind has no vertex, index or constant bit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Placed = 0,
    VertexCopy = 1,
    Other = 2,
}

impl Kind {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Placed,
            1 => Self::VertexCopy,
            _ => Self::Other,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Placed => "placed",
            Self::VertexCopy => "vertex_copy",
            Self::Other => "other",
        }
    }
}

#[cfg(feature = "diagnostics")]
const KINDS: [&str; 3] = ["placed", "vertex copy", "other"];

fn kind_of(vtable: usize) -> Kind {
    if vtable != 0 && vtable == CLASSES[0].load(Relaxed) {
        Kind::Placed
    } else if vtable != 0 && vtable == CLASSES[1].load(Relaxed) {
        Kind::VertexCopy
    } else {
        Kind::Other
    }
}

struct Piece {
    /// Which making this is (a copy queued for an older one is dropped).
    id: u64,
    /// The slot of its buffer, its offset there and its bytes (on 256).
    slot: u32,
    offset: u64,
    len: u64,
    /// The system copy: the buffer object's memory, and the bytes it uses
    /// (count x stride).
    system: usize,
    used: usize,
    object: usize,
    bind: u16,
    kind: Kind,
    /// A program was declared to write it.
    written: bool,
    /// Guest CPU interior pages were already handled by `LARP_EVICT_PIECES`.
    evicted: bool,
    /// The chunks of its buffer it lies on, where the buffer is a reserved
    /// one: they keep their memory while this is held.
    span: Option<crate::sparse::Span>,
    /// A bind was answered from it (diagnostics).
    #[cfg(feature = "diagnostics")]
    bound: bool,
}

impl Piece {
    fn meets(&self, a: usize, b: usize) -> bool {
        self.system < b && a < self.system + self.used.max(1)
    }
}

/// A buffer of pieces: a large one (its free units) or one of its own.
struct Buffer {
    bytes: u64,
    resource: ID3D12Resource,
    /// The slots it takes.
    slots: u32,
    /// A large buffer's free units: first unit → units, apart.
    free: Option<BTreeMap<u32, u32>>,
    /// A large buffer that is a reserved one: its memory follows its
    /// pieces' spans.
    sparse: Option<Arc<crate::sparse::Sparse>>,
    /// Units removed from the free list by a make running outside STATE.
    reserved_units: u32,
    live_units: u32,
    resting_units: u32,
    empty_since: Option<Instant>,
}

impl Buffer {
    fn is_empty_whole(&self) -> bool {
        self.reserved_units == 0
            && self.live_units == 0
            && self.resting_units == 0
            && self.sparse.is_none()
            && self.free.as_ref().is_some_and(|free| free.get(&0) == Some(&UNITS))
    }
}

/// What waits for the submissions started at a release to finish.
enum Rest {
    /// Units of a large buffer, with the chunks the piece held: a list
    /// started before the release may still read them.
    Units(u32, u32, u32, Option<crate::sparse::Span>),
    /// An own buffer's slots.
    Own(u32),
}

struct Upload {
    upload: std::sync::Arc<crate::host::PooledUpload>,
    used: u64,
}

/// Objects removed from `State` during [`State::settle`] to be dropped
/// after releasing `STATE` (and offloaded to `larp-reaper` on the submit path).
#[allow(dead_code)]
enum SettledDrop {
    Span(crate::sparse::Span),
    Shadows(Vec<ShadowSlot>),
    Buffer(Buffer, Vec<ShadowSlot>),
}
// SAFETY: `ID3D12Resource`, `Sparse`, and `Span` are free-threaded / Send.
unsafe impl Send for SettledDrop {}

struct RawOwn {
    slot: u32,
    buffer: Buffer,
    pins: Vec<Arc<RawBacking>>,
}

#[derive(Default)]
struct State {
    /// By first slot.
    buffers: BTreeMap<u32, Buffer>,
    /// Slots taken, by any buffer.
    taken: Vec<bool>,
    /// By address.
    pieces: BTreeMap<u64, Piece>,
    live_bytes: u64,
    /// By each [`REACH`] bytes of the arena its system copy meets (pieces'
    /// system ranges may meet each other's).
    by_system: crate::host::FastMap<usize, Vec<u64>>,
    /// A buffer object's piece.
    by_object: crate::host::FastMap<usize, u64>,
    resting: VecDeque<(u64, Rest)>,
    /// Slots that just became empty, the warm spare, or raw-mapped empties.
    empty_whole: Vec<u32>,
    /// Newly settled own buffers, ready to detach.
    settled_own: Vec<u32>,
    /// Detached own buffers whose directory entries still reserve their slots.
    raw_own: Vec<RawOwn>,
    /// A new candidate or warm spare needs a submission to check it.
    check_empty: bool,
    /// Detached buffers and their slots, waiting for the last readers.
    retiring: VecDeque<(u64, u32, u32, SettledDrop)>,
    /// Copies waiting for the next submission.
    copies: Vec<crate::host::CopyUp>,
    /// Uploaded pieces queued for guest-CPU probe/discard once their GPU copy finishes.
    evict_queued: Vec<eviction::PendingEvict>,
    /// In-flight GPU upload batches stamped with their submission number.
    evict_inflight: VecDeque<(u64, Vec<eviction::PendingEvict>)>,
    /// Bytes in queued copies plus bytes reserved by upload writers.
    bytes: u64,
    /// The part of `bytes` that has yet to become a queued copy.
    reserved_bytes: u64,
    upload: Option<Upload>,
    next_id: u64,
    large_made: u64,
    own_made: u64,
    /// Units reserved for large-buffer takes that have not published a piece yet.
    reserved_units: u64,
}
// SAFETY: D3D12 objects are free-threaded; the upload mapping is written
// only by the thread that cut its range.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// Lock-free mirrors so [`take`] skips `STATE` when idle.
static HAS_COPIES: AtomicBool = AtomicBool::new(false);
static NEXT_REST: AtomicU64 = AtomicU64::new(u64::MAX);
static CHECK_EMPTY: AtomicBool = AtomicBool::new(false);
static RAW_PINS_CHANGED: AtomicBool = AtomicBool::new(false);
/// Signalled when a submission drains copies or a writer cancels an upload.
static DRAINED: Condvar = Condvar::new();

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Default)]
pub(crate) struct VramSnapshot {
    pub(crate) whole_bytes: u64,
    pub(crate) own_bytes: u64,
    pub(crate) own_buffers: usize,
    pub(crate) live_bytes: u64,
    pub(crate) live_pieces: usize,
    pub(crate) sparse_reserved_bytes: u64,
    pub(crate) sparse_mapped_bytes: u64,
    pub(crate) whole_256m_total: usize,
    pub(crate) whole_256m_empty: usize,
    pub(crate) reserved_units: u64,
}

pub(crate) fn vram_snapshot() -> VramSnapshot {
    let guard = state();
    let Some(state) = guard.as_ref() else { return VramSnapshot::default() };
    state.vram_snapshot()
}

const LANES: usize = 8;

#[repr(align(64))]
pub(crate) struct Lane<T = Shadow> {
    owner: Arc<T>,
}

impl<T> Lane<T> {
    #[inline]
    pub(crate) fn owner(&self) -> &Arc<T> {
        &self.owner
    }
}

type Lanes<T> = Arc<[Arc<Lane<T>>; LANES]>;

fn lanes_of<T>(owner: Arc<T>) -> Lanes<T> {
    Arc::new(std::array::from_fn(|_| Arc::new(Lane { owner: Arc::clone(&owner) })))
}

thread_local! {
    static LANE: std::cell::Cell<usize> = const { std::cell::Cell::new(LANES) };
}

#[inline]
fn thread_lane() -> usize {
    let lane = LANE.get();
    if lane < LANES {
        return lane;
    }
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let lane = NEXT.fetch_add(1, Relaxed) % LANES;
    LANE.set(lane);
    lane
}

struct ShadowSlot<T = Shadow> {
    lanes: Lanes<T>,
    raw: OnceLock<Arc<RawBacking>>,
}

impl<T> ShadowSlot<T> {
    fn new(lanes: Lanes<T>) -> Self {
        Self { lanes, raw: OnceLock::new() }
    }

    fn lane(&self) -> Arc<Lane<T>> {
        Arc::clone(&self.lanes[thread_lane()])
    }
}

#[derive(Default)]
struct RawBacking {
    pins: AtomicUsize,
}

impl RawBacking {
    fn is_mapped(&self) -> bool {
        self.pins.load(Ordering::Acquire) != 0
    }
}

/// Kept until the raw directory clears its pages for this backing. The
/// token has no lock-taking destructor.
pub(crate) struct RawPin {
    backing: Arc<RawBacking>,
}

impl Drop for RawPin {
    fn drop(&mut self) {
        if self.backing.pins.fetch_sub(1, Ordering::AcqRel) == 1 {
            RAW_PINS_CHANGED.store(true, Ordering::Release);
        }
    }
}

#[repr(align(64))]
struct Aligned<T>(T);

#[cfg(any(not(feature = "diagnostics"), test))]
const SHADOW_CACHE_SLOTS: usize = 64;

#[cfg(any(not(feature = "diagnostics"), test))]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Stamp {
    arena: u64,
    revision: u64,
}

#[cfg(any(not(feature = "diagnostics"), test))]
struct CachedShadowSlot<T> {
    slot: u32,
    stamp: Stamp,
    lane: Option<std::sync::Weak<Lane<T>>>,
}

#[cfg(any(not(feature = "diagnostics"), test))]
struct PieceShadowCache<T> {
    slots: [Option<CachedShadowSlot<T>>; SHADOW_CACHE_SLOTS],
    #[cfg(not(feature = "diagnostics"))]
    swept_mutation: u64,
}

#[cfg(any(not(feature = "diagnostics"), test))]
impl<T> PieceShadowCache<T> {
    const fn new() -> Self {
        Self {
            slots: [const { None }; SHADOW_CACHE_SLOTS],
            #[cfg(not(feature = "diagnostics"))]
            swept_mutation: 0,
        }
    }
}

/// Writers hold the slots lock for both the mapping change and its revision
/// publication. Revision storage is allocated once and never relocated.
struct PieceShadowTable<T = Shadow> {
    slots: RwLock<Vec<Option<ShadowSlot<T>>>>,
    arena: Aligned<AtomicU64>,
    mutations: AtomicU64,
    revisions: OnceLock<Box<[AtomicU64]>>,
}

impl<T> Default for PieceShadowTable<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> PieceShadowTable<T> {
    const fn new() -> Self {
        Self {
            slots: RwLock::new(Vec::new()),
            arena: Aligned(AtomicU64::new(0)),
            mutations: AtomicU64::new(0),
            revisions: OnceLock::new(),
        }
    }

    #[cfg(test)]
    fn from_slots(slots: Vec<Option<ShadowSlot<T>>>) -> Self {
        let table = Self::new();
        drop(table.reset(slots.len()));
        *table.write() = slots;
        table
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, Vec<Option<ShadowSlot<T>>>> {
        self.slots.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, Vec<Option<ShadowSlot<T>>>> {
        self.slots.write().unwrap_or_else(|e| e.into_inner())
    }

    fn reset(&self, count: usize) -> Vec<Option<ShadowSlot<T>>> {
        static NEXT_ARENA: AtomicU64 = AtomicU64::new(1);
        let mut slots = self.write();
        let old = std::mem::replace(&mut *slots, (0..count).map(|_| None).collect());
        // Reserve an initial 64 GiB worth of slot metadata. If a later
        // arena grows beyond this allocation, additional slots use the lock.
        self.revisions.get_or_init(|| (0..count.max(256)).map(|_| AtomicU64::new(0)).collect());
        let generation = NEXT_ARENA.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .unwrap_or(u64::MAX);
        self.arena.0.store(generation, Ordering::Release);
        self.mutations.fetch_add(1, Ordering::Release);
        old
    }

    fn revision(&self, slot: u32) -> Option<&AtomicU64> {
        self.revisions.get()?.get(slot as usize)
    }

    fn invalidate(&self, slot: u32) {
        if let Some(rev) = self.revision(slot) {
            rev.store(rev.load(Ordering::Relaxed).saturating_add(1), Ordering::Release);
        }
        self.mutations.fetch_add(1, Ordering::Release);
    }

    fn set_range_with(
        &self,
        start: u32,
        count: u32,
        value: Arc<T>,
        after_write: impl FnOnce(),
    ) -> Vec<ShadowSlot<T>> {
        let lanes = lanes_of(value);
        let mut displaced = Vec::with_capacity(count as usize);
        let mut slots = self.write();
        for s in start..start + count {
            if let Some(e) = slots.get_mut(s as usize) {
                if let Some(old) = e.replace(ShadowSlot::new(Arc::clone(&lanes))) {
                    displaced.push(old);
                }
                self.invalidate(s);
            }
        }
        after_write();
        displaced
    }

    fn detach_locked(
        &self,
        shadows: &mut [Option<ShadowSlot<T>>],
        slot: u32,
        slots: u32,
    ) -> Vec<ShadowSlot<T>> {
        let detached = (slot..slot + slots).filter_map(|s| {
            let entry = shadows.get_mut(s as usize)?.take()?;
            self.invalidate(s);
            Some(entry)
        }).collect();
        let start = slot_address(slot);
        crate::descriptor::stage::changed(start, start + u64::from(slots) * LARGE);
        detached
    }

    fn get_lane(&self, slot: u32) -> Option<Arc<Lane<T>>> {
        self.read().get(slot as usize)?.as_ref().map(ShadowSlot::lane)
    }

    #[cfg(any(not(feature = "diagnostics"), test))]
    #[inline]
    fn stamp(&self, slot: u32) -> Option<Stamp> {
        let arena = self.arena.0.load(Ordering::Acquire);
        let revision = self.revision(slot)?.load(Ordering::Acquire);
        (arena != 0 && arena != u64::MAX && revision != u64::MAX).then_some(Stamp { arena, revision })
    }

    #[cfg(any(not(feature = "diagnostics"), test))]
    #[inline]
    fn lookup(&self, slot: u32, tls: &std::cell::RefCell<PieceShadowCache<T>>) -> Option<Arc<Lane<T>>> {
        let Some(stamp) = self.stamp(slot) else { return self.get_lane(slot) };
        let index = slot as usize & (SHADOW_CACHE_SLOTS - 1);
        if let Ok(cache) = tls.try_borrow()
            && let Some(entry) = &cache.slots[index]
            && entry.slot == slot && entry.stamp == stamp
        {
            let answer = match &entry.lane {
                Some(weak) => weak.upgrade().map(Some),
                None => Some(None),
            };
            // Pins held by active lookups are scoped to the answer. A
            // replacement racing the upgrade must fail this second check.
            drop(cache);
            #[cfg(test)]
            if let Some(replace) = BEFORE_RECHECK.take() {
                replace();
            }
            match answer {
                Some(answer) if self.stamp(slot) == Some(stamp) => return answer,
                Some(_) => {}
                None => ANSWERS.add([(LANE_ENDED, 1)]),
            }
        }
        self.lookup_miss(slot, index, tls)
    }

    #[cfg(any(not(feature = "diagnostics"), test))]
    #[cold]
    #[inline(never)]
    fn lookup_miss(
        &self,
        slot: u32,
        index: usize,
        tls: &std::cell::RefCell<PieceShadowCache<T>>,
    ) -> Option<Arc<Lane<T>>> {
        let (lane, stamp) = {
            let slots = self.read();
            let lane = slots.get(slot as usize).and_then(Option::as_ref).map(ShadowSlot::lane);
            (lane, self.stamp(slot))
        };
        let mut displaced = None;
        if let Some(stamp) = stamp
            && let Ok(mut cache) = tls.try_borrow_mut()
        {
            displaced = cache.slots[index]
                .replace(CachedShadowSlot { slot, stamp, lane: lane.as_ref().map(Arc::downgrade) })
                .and_then(|old| old.lane);
        }
        drop(displaced);
        lane
    }
}

#[cfg(test)]
thread_local! {
    static BEFORE_RECHECK: std::cell::Cell<Option<Box<dyn FnOnce()>>> = const { std::cell::Cell::new(None) };
}

type ShadowSlots = PieceShadowTable<Shadow>;
/// The host copy of each slot, read at binds without the state's lock.
static SHADOWS: ShadowSlots = PieceShadowTable::new();

#[cfg(not(feature = "diagnostics"))]
thread_local! {
    static PIECE_CACHE: std::cell::RefCell<PieceShadowCache<Shadow>> =
        const { std::cell::RefCell::new(PieceShadowCache::new()) };
}

/// Sweep this thread's stale metadata before it parks. Idle cache entries
/// hold weak references, so revocation never depends on another thread waking.
pub fn sweep_stale_tls_cache() {
    #[cfg(not(feature = "diagnostics"))]
    {
        let current = SHADOWS.mutations.load(Ordering::Acquire);
        let _ = PIECE_CACHE.try_with(|tls| {
            if tls.try_borrow().is_ok_and(|cache| cache.swept_mutation == current) {
                return;
            }
            let mut displaced: [Option<std::sync::Weak<Lane>>; SHADOW_CACHE_SLOTS] =
                [const { None }; SHADOW_CACHE_SLOTS];
            let mut count = 0usize;
            if let Ok(mut cache) = tls.try_borrow_mut() {
                if cache.swept_mutation == current {
                    return;
                }
                cache.swept_mutation = current;
                for entry in &mut cache.slots {
                    if entry.as_ref().is_some_and(|e| SHADOWS.stamp(e.slot) != Some(e.stamp)) {
                        if let Some(weak) = entry.take().and_then(|old| old.lane) {
                            displaced[count] = Some(weak);
                            count += 1;
                        }
                    }
                }
            }
            // Drop displaced `Weak` control blocks outside the `RefCell` borrow.
            drop(displaced);
        });
    }
}

pub(crate) fn pin_raw(address: u64, shadow: &Arc<Shadow>) -> Option<RawPin> {
    if !holds(address, 1) {
        return None;
    }
    pin_raw_slot(&SHADOWS, slot_of(address), shadow)
}

fn pin_raw_slot(shadows: &ShadowSlots, slot: u32, shadow: &Arc<Shadow>) -> Option<RawPin> {
    let shadows = shadows.read();
    let entry = shadows.get(slot as usize)?.as_ref()?;
    // The raw directory may have found this copy just before it detached.
    // The read lock prevents detachment between this check and taking a pin.
    Arc::ptr_eq(entry.lanes[0].owner(), shadow).then(|| {
        let backing = entry.raw.get_or_init(Arc::default).clone();
        backing.pins.fetch_add(1, Ordering::Release);
        RawPin { backing }
    })
}

fn slot_of(address: u64) -> u32 {
    ((address - RANGE[0].load(Relaxed)) / LARGE) as u32
}

fn slot_address(slot: u32) -> u64 {
    RANGE[0].load(Relaxed) + u64::from(slot) * LARGE
}

fn reclaim_grace(ample: bool, room: Option<u64>) -> Option<Duration> {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool_default_on(&ON, RECLAIM_FLAG, "empty whole geometry buffer reclaim")
        .then_some(if ample && room.is_some_and(|bytes| bytes >= LARGE) {
            WARM_SPARE_GRACE
        } else {
            Duration::ZERO
        })
}

fn raw_mapped(shadows: &[Option<ShadowSlot>], slot: u32, slots: u32) -> bool {
    (slot..slot + slots).any(|s| {
        shadows.get(s as usize).and_then(Option::as_ref)
            .and_then(|entry| entry.raw.get())
            .is_some_and(|backing| backing.is_mapped())
    })
}

impl State {
    fn vram_snapshot(&self) -> VramSnapshot {
        // Bounded by the slot count, independent of the number of live pieces.
        let mut snapshot = VramSnapshot {
            reserved_units: self.reserved_units, live_bytes: self.live_bytes, live_pieces: self.pieces.len(),
            sparse_mapped_bytes: crate::sparse::geometry_mapped_chunks() * CHUNK,
            ..VramSnapshot::default()
        };
        for buffer in self.buffers.values() {
            if buffer.sparse.is_some() {
                snapshot.sparse_reserved_bytes += buffer.bytes;
            } else if buffer.free.is_none() {
                snapshot.own_buffers += 1;
                snapshot.own_bytes += buffer.bytes;
            } else {
                snapshot.whole_256m_total += 1;
                snapshot.whole_256m_empty += usize::from(buffer.is_empty_whole());
                snapshot.whole_bytes += buffer.bytes;
            }
        }
        snapshot
    }

    /// The piece holding `address`.
    fn at(&self, address: u64) -> Option<(&u64, &Piece)> {
        self.pieces.range(..=address).next_back().filter(|(a, p)| address < **a + p.len.max(UNIT))
    }

    /// Live pieces whose system range meets `[a, b)`, by address.
    fn meeting(&self, a: usize, b: usize) -> Vec<u64> {
        let mut found = Vec::new();
        for part in a / REACH..=(b.max(a + 1) - 1) / REACH {
            let Some(there) = self.by_system.get(&part) else { continue };
            found.extend(there.iter().copied().filter(|address| self.pieces.get(address).is_some_and(|p| p.meets(a, b))));
        }
        found.sort_unstable();
        found.dedup();
        found
    }

    fn take_for_release(&mut self, a: usize, b: usize) -> Vec<u64> {
        if !a.is_multiple_of(REACH) || !b.is_multiple_of(REACH) || b <= a {
            return self.meeting(a, b);
        }
        let mut found = Vec::new();
        for part in a / REACH..b / REACH {
            if let Some(page) = self.by_system.remove(&part) {
                found.extend(page);
            }
        }
        found.sort_unstable();
        found.dedup();
        found
    }

    /// What waited for submissions that have now finished is free again.
    /// Returns detached buffers/spans so the caller drops them outside `STATE`.
    fn settle(&mut self, trim_whole: bool) -> Vec<SettledDrop> {
        let raw_changed = trim_whole && RAW_PINS_CHANGED.swap(false, Ordering::AcqRel);
        let finished = crate::host::finished();
        let mut dropped = Vec::new();
        self.settle_rests(finished, &mut dropped);
        if !self.settled_own.is_empty() {
            self.settle_own(&SHADOWS, crate::host::started, &mut dropped);
        }
        if raw_changed {
            self.retire_unmapped_own(crate::host::started);
        }
        if trim_whole && (self.check_empty || raw_changed) && !self.empty_whole.is_empty() {
            // The cached budget snapshot is lock-free. Adapter memory was
            // queried off-lock at whole-buffer creation.
            let grace = reclaim_grace(AMPLE_CARD.get() == Some(&true), crate::cardmem::room().1);
            self.check_empty = self.reclaim_empty(Instant::now(), grace, &SHADOWS, crate::host::started);
        }
        self.finish_retiring(finished, &mut dropped);
        self.publish_next_rest();
        self.publish_check_empty();
        dropped
    }

    fn settle_rests(&mut self, finished: u64, dropped: &mut Vec<SettledDrop>) {
        while self.resting.front().is_some_and(|r| r.0 <= finished) {
            let Some((_, rest)) = self.resting.pop_front() else { break };
            add(SETTLED, 1);
            match rest {
                Rest::Units(slot, first, n, span) => {
                    let b = self.buffers.get_mut(&slot).expect("resting units hold their buffer");
                    give(b.free.as_mut().expect("resting units belong to a large buffer"), first, n);
                    b.resting_units -= n;
                    if b.is_empty_whole() {
                        self.empty_whole.push(slot);
                        self.check_empty = true;
                    }
                    if let Some(span) = span {
                        dropped.push(SettledDrop::Span(span));
                    }
                }
                Rest::Own(slot) => self.settled_own.push(slot),
            }
        }
    }

    fn settle_own(&mut self, shadows: &ShadowSlots, started: impl Fn() -> u64, dropped: &mut Vec<SettledDrop>) {
        let mut guard = shadows.write();
        for slot in self.settled_own.drain(..) {
            let b = self.buffers.remove(&slot).expect("settled own buffer");
            let slots = b.slots;
            let detached = shadows.detach_locked(&mut guard, slot, slots);
            let bindings = detached.iter().filter_map(|entry| entry.raw.get());
            let was_raw = bindings.clone().next().is_some();
            let pins: Vec<_> = bindings.filter(|backing| backing.is_mapped()).cloned().collect();
            if !pins.is_empty() {
                // The old directory entries keep their backing. Let go of
                // the table's shadows so Memory can still give back orphans.
                self.raw_own.push(RawOwn { slot, buffer: b, pins });
                dropped.push(SettledDrop::Shadows(detached));
            } else if was_raw {
                self.retiring.push_back((started(), slot, slots, SettledDrop::Buffer(b, detached)));
            } else {
                self.taken[slot as usize..(slot + slots) as usize].fill(false);
                dropped.push(SettledDrop::Buffer(b, detached));
            }
        }
    }

    fn retire_unmapped_own(&mut self, started: impl Fn() -> u64) {
        for own in self.raw_own.extract_if(.., |own| own.pins.iter().all(|pin| !pin.is_mapped())) {
            // Once detached, this backing cannot gain any new raw pins.
            self.retiring.push_back((
                started(), own.slot, own.buffer.slots, SettledDrop::Buffer(own.buffer, Vec::new()),
            ));
        }
    }

    fn reclaim_empty(
        &mut self,
        now: Instant,
        grace: Option<Duration>,
        shadows: &ShadowSlots,
        started: impl Fn() -> u64,
    ) -> bool {
        let Some(grace) = grace else {
            self.empty_whole.clear();
            return false;
        };
        // This runs under STATE after settling completed spans. Recheck
        // all three counts before stamping or detaching any candidate.
        self.empty_whole.retain(|slot| {
            let b = self.buffers.get_mut(slot).expect("an empty candidate has a buffer");
            if b.is_empty_whole() {
                b.empty_since.get_or_insert(now);
                true
            } else {
                b.empty_since = None;
                false
            }
        });
        let warm = |slot: &u32| {
            let since = self.buffers[slot].empty_since.expect("stamped empty buffer");
            now.saturating_duration_since(since) < grace
        };
        {
            let guard = shadows.read();
            let mut eligible = self.empty_whole.iter().filter(|slot| !raw_mapped(&guard, **slot, 1));
            let Some(first) = eligible.next() else { return false };
            if warm(first) && eligible.next().is_none() {
                return true;
            }
        }
        // Memory can pin a slot under a read lock, but never while we
        // decide what to detach. This path never takes the Memory lock.
        let mut guard = shadows.write();
        self.empty_whole.sort_unstable_by_key(|slot| (self.buffers[slot].empty_since, *slot));
        let spare = self.empty_whole.iter().rev().copied()
            .find(|slot| warm(slot) && !raw_mapped(&guard, *slot, 1));
        self.empty_whole.retain(|&slot| {
            if spare == Some(slot) || raw_mapped(&guard, slot, 1) {
                return true;
            }
            let b = self.buffers.remove(&slot).expect("reclaiming an empty buffer");
            let detached = SettledDrop::Buffer(b, shadows.detach_locked(&mut guard, slot, 1));
            // Readers can start while a spare is warm. Take their stamp
            // after invalidating the old backing, before freeing its slot.
            self.retiring.push_back((started(), slot, 1, detached));
            false
        });
        spare.is_some()
    }

    fn finish_retiring(&mut self, finished: u64, dropped: &mut Vec<SettledDrop>) {
        while self.retiring.front().is_some_and(|r| r.0 <= finished) {
            let Some((_, slot, slots, buffer)) = self.retiring.pop_front() else { break };
            self.unreserve_slots(slot, slots);
            dropped.push(buffer);
        }
    }

    fn next_rest(&self) -> u64 {
        self.resting.front().map_or(u64::MAX, |r| r.0)
            .min(self.retiring.front().map_or(u64::MAX, |r| r.0))
            .min(self.evict_inflight.front().map_or(u64::MAX, |r| r.0))
    }

    fn take_ready_evictions(&mut self, finished: u64) -> Vec<eviction::PendingEvict> {
        let mut ready = Vec::new();
        while self.evict_inflight.front().is_some_and(|r| r.0 <= finished) {
            if let Some((_, mut batch)) = self.evict_inflight.pop_front() {
                ready.append(&mut batch);
            }
        }
        ready
    }

    fn publish_next_rest(&self) {
        NEXT_REST.store(self.next_rest(), Ordering::Release);
    }

    fn publish_check_empty(&self) {
        CHECK_EMPTY.store(self.check_empty && !self.empty_whole.is_empty(), Ordering::Release);
    }

    /// The first run of `n` free slots.
    fn free_slots(&self, n: u32) -> Option<u32> {
        let mut run = 0;
        for (i, &t) in self.taken.iter().enumerate() {
            run = if t { 0 } else { run + 1 };
            if run == n {
                return Some(i as u32 + 1 - n);
            }
        }
        None
    }

    /// Reserves `slots` contiguous slots in `self.taken` so the D3D12 buffer
    /// can be created without holding `STATE` (#100).
    fn reserve_slots(&mut self, slots: u32) -> Option<u32> {
        if self.taken.is_empty() {
            self.taken = vec![false; (RANGE[1].load(Relaxed) / LARGE) as usize];
        }
        let Some(slot) = self.free_slots(slots) else {
            add(NO_SLOT, 1);
            said_once(&SAID_SLOTS, "pieces: their address range is full; buffers made from now on are served from title memory (said once; counted)");
            return None;
        };
        for s in slot..slot + slots {
            self.taken[s as usize] = true;
        }
        Some(slot)
    }

    fn unreserve_slots(&mut self, slot: u32, slots: u32) {
        for s in slot..slot + slots {
            if let Some(t) = self.taken.get_mut(s as usize) {
                *t = false;
            }
        }
    }

    /// Publishes an already-allocated buffer into `SHADOWS` and `self.buffers`,
    /// taking `take_n` initial units when `large` is true.
    fn publish_buffer(
        &mut self,
        slot: u32,
        slots: u32,
        resource: ID3D12Resource,
        shadow: Arc<Shadow>,
        sparse: Option<Arc<crate::sparse::Sparse>>,
        large: bool,
        take_n: u32,
    ) {
        let start = slot_address(slot);
        let bytes = shadow.span().1;
        let displaced = SHADOWS.set_range_with(slot, slots, shadow, || {
            for s in slot..slot + slots {
                self.taken[s as usize] = true;
            }
            crate::descriptor::stage::changed(start, start + u64::from(slots) * LARGE);
        });
        drop(displaced);
        let free = large.then(|| {
            let mut map = BTreeMap::from([(0, UNITS)]);
            if take_n > 0 {
                let first = take_units(&mut map, take_n);
                debug_assert_eq!(first, Some(0));
            }
            map
        });
        self.buffers.insert(slot, Buffer {
            bytes, resource, slots, free, sparse, reserved_units: 0, live_units: take_n, resting_units: 0, empty_since: None,
        });
        if large {
            self.large_made += 1;
            add(LARGE_MADE, 1);
        } else {
            self.own_made += 1;
            add(OWN_MADE, 1);
        }
    }

    /// Tries to reserve `n` contiguous units inside an existing large buffer,
    /// returning `(slot, first, sparse)` so any sparse tile-heap allocation runs
    /// outside `STATE` (#100).
    fn reserve_existing_units(&mut self, n: u32) -> Option<(u32, u32, Option<Arc<crate::sparse::Sparse>>)> {
        for (&slot, b) in &mut self.buffers {
            let was_empty = b.is_empty_whole();
            let Some(free) = b.free.as_mut() else { continue };
            if let Some(first) = take_units(free, n) {
                b.reserved_units += n;
                self.reserved_units += u64::from(n);
                b.empty_since = None;
                if was_empty {
                    self.empty_whole.retain(|&empty| empty != slot);
                }
                return Some((slot, first, b.sparse.clone()));
            }
        }
        None
    }

    fn cancel_units(&mut self, slot: u32, first: u32, n: u32) {
        let b = self.buffers.get_mut(&slot).expect("reserved units hold their buffer");
        give(b.free.as_mut().expect("reserved units belong to a large buffer"), first, n);
        b.reserved_units -= n;
        self.reserved_units -= u64::from(n);
        if b.is_empty_whole() {
            self.empty_whole.push(slot);
            self.check_empty = true;
        }
    }

    fn publish_units(&mut self, slot: u32, n: u32) {
        let b = self.buffers.get_mut(&slot).expect("reserved units hold their buffer");
        b.reserved_units -= n;
        b.live_units += n;
        self.reserved_units -= u64::from(n);
    }

    /// The piece at `address` is released: its space rests until the
    /// submissions started now have finished, and the staged views' entries
    /// of the views the title made of it end
    /// (`crate::descriptor::stage::left`).
    fn release(&mut self, address: u64) -> Option<(usize, usize)> {
        let released = self.release_at(address, crate::host::started);
        self.publish_next_rest();
        released
    }

    fn release_at(&mut self, address: u64, started: impl FnOnce() -> u64) -> Option<(usize, usize)> {
        let p = self.pieces.remove(&address)?;
        self.live_bytes -= p.len;
        if p.written {
            probe_mark_written(address, p.len, false);
        }
        let sys_range = (p.system, p.used);
        crate::descriptor::stage::left(address, address + p.len.max(1));
        for part in p.system / REACH..=(p.system + p.used.max(1) - 1) / REACH {
            if let Some(there) = self.by_system.get_mut(&part) {
                there.retain(|&a| a != address);
                if there.is_empty() {
                    self.by_system.remove(&part);
                }
            }
        }
        if self.by_object.get(&p.object) == Some(&address) {
            self.by_object.remove(&p.object);
        }
        let started = started();
        let b = self.buffers.get_mut(&p.slot).expect("a live piece holds its buffer");
        let rest = if b.free.is_none() {
            Rest::Own(p.slot)
        } else {
            let n = (p.len / UNIT) as u32;
            b.live_units -= n;
            b.resting_units += n;
            Rest::Units(p.slot, (p.offset / UNIT) as u32, n, p.span)
        };
        self.resting.push_back((started, rest));
        Some(sys_range)
    }

    /// `len` bytes of upload memory, cut from the current upload buffer, or
    /// what must be made first. `made`, memory made for an earlier `Want`
    /// of the same `len`: a buffer of its own is taken; an upload buffer
    /// replaces the current one only if that still lacks room. What is not
    /// used any more (the made buffer, or the one it replaced) is handed
    /// back, to be let go after the lock.
    fn cut(&mut self, len: u64, made: Option<Made>) -> Result<(Cut, Option<Made>), Want> {
        if len > OWN_UPLOAD {
            return match made {
                Some(Made::Own(upload)) => {
                    let data = upload.data();
                    Ok(((upload, 0, data), None))
                }
                _ => Err(Want::Own(len)),
            };
        }
        let len16 = len.next_multiple_of(16);
        let spare = if self.upload.as_ref().is_none_or(|a| a.used + len16 > UPLOAD) {
            match made {
                Some(Made::Upload(a)) => self.upload.replace(a).map(Made::Upload),
                _ => return Err(Want::Upload),
            }
        } else {
            made
        };
        let a = self.upload.as_mut().ok_or(Want::Upload)?;
        let at = a.used;
        a.used += len16;
        // SAFETY: inside the upload buffer's mapping (`UPLOAD` bytes).
        Ok(((a.upload.clone(), at, unsafe { a.upload.data().add(at as usize) }), spare))
    }
}

/// Upload memory a cut lacks ([`State::cut`]): a buffer of its own of that
/// many bytes, or a new upload buffer.
enum Want {
    Own(u64),
    Upload,
}

/// Upload memory made for a [`Want`], with no lock held ([`make_upload`]).
enum Made {
    Own(std::sync::Arc<crate::host::PooledUpload>),
    Upload(Upload),
}

/// A cut of upload memory: the pooled upload handle, the offset in it, where
/// the CPU writes the bytes.
type Cut = (std::sync::Arc<crate::host::PooledUpload>, u64, *mut u8);

/// The upload memory `want` asks for. Called with no lock held: a creation
/// is a driver call. Routed through `UPLOAD_POOL` (Loom C60).
fn make_upload(want: Want) -> Option<Made> {
    let host = crate::host::host()?;
    Some(match want {
        Want::Own(len) => {
            let upload = crate::host::take_pooled_upload_arc(host, crate::hostmem::Pool::Upload, len, "")?;
            Made::Own(upload)
        }
        Want::Upload => {
            let upload = crate::host::take_pooled_upload_arc(
                host,
                crate::hostmem::Pool::Upload,
                UPLOAD,
                "the pieces' upload memory",
            )?;
            Made::Upload(Upload { upload, used: 0 })
        }
    })
}

/// `len` bytes of upload memory: the buffer, the offset in it, where the
/// CPU writes them. `STATE` protects the table only: memory to be made (a
/// new upload buffer, or a buffer of its own over [`OWN_UPLOAD`]) is made
/// with the lock let go ([`make_upload`]), so that a submission's [`take`]
/// is not held up by a creation; then the lock is taken again and the cut
/// made with the new memory, which replaces the current buffer only if that
/// still lacks room (another cut may have made one meanwhile; the spare is
/// let go after the lock).
fn upload(len: u64) -> Option<Cut> {
    let want = {
        let mut g = state();
        match g.get_or_insert_with(State::default).cut(len, None) {
            Ok((cut, _)) => return Some(cut),
            Err(want) => want,
        }
    };
    let made = make_upload(want)?;
    let mut g = state();
    let (cut, spare) = g.get_or_insert_with(State::default).cut(len, Some(made)).ok()?;
    drop(g);
    drop(spare);
    Some(cut)
}

/// `n` units from the first free run that has them.
fn take_units(free: &mut BTreeMap<u32, u32>, n: u32) -> Option<u32> {
    let (&first, &len) = free.iter().find(|&(_, &len)| len >= n)?;
    free.remove(&first);
    if len > n {
        free.insert(first + n, len - n);
    }
    Some(first)
}

/// Units `[first, first + n)` free again, joined with their neighbours.
fn give(free: &mut BTreeMap<u32, u32>, mut first: u32, mut n: u32) {
    if let Some((&a, &len)) = free.range(..first).next_back()
        && a + len == first
    {
        free.remove(&a);
        first = a;
        n += len;
    }
    if let Some(&len) = free.get(&(first + n)) {
        free.remove(&(first + n));
        n += len;
    }
    free.insert(first, n);
}

static SAID_SLOTS: std::sync::Once = std::sync::Once::new();
static SAID_BUFFER: std::sync::Once = std::sync::Once::new();
static SAID_UPLOAD: std::sync::Once = std::sync::Once::new();

fn said_once(once: &'static std::sync::Once, text: &'static str) {
    once.call_once(|| tracing::warn!("{text}"));
}

/// The title creates buffer object `object` (its vtable `vtable`, bind
/// `bind`) over `len` bytes of memory at `system` (`gbuf_create_resource`,
/// replaced by the front end). Memory in the arena gets a piece: its
/// address, which the object's +0x38 holds from now on, its bytes as they
/// are now on their way up. None for memory outside the arena, and
/// (counted) when the card or the range has no room: the buffer is then
/// served from title memory as any other.
pub fn make(object: usize, vtable: usize, system: usize, len: usize, bind: u16) -> Option<u64> {
    if RANGE[1].load(Relaxed) == 0 {
        return None;
    }
    if !crate::pager::in_arena(system, len.max(1)) {
        // The object was made before, over memory in the arena, and not
        // ended since: that piece is not its any more.
        let released_range = {
            let mut g = state();
            if let Some(s) = g.as_mut()
                && let Some(old) = s.by_object.get(&object).copied()
            {
                add(REMADE, 1);
                s.release(old)
            } else {
                None
            }
        };
        if let Some((sys, used)) = released_range {
            eviction::on_range_released(sys, used);
        }
        return None;
    }
    let _zone = larp_tracy::zone!("pieces: made");
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    let kind = kind_of(vtable);
    let plen = (len as u64).max(1).next_multiple_of(UNIT);
    let reserved_units = if plen <= OWN { plen / UNIT } else { 0 };
    // Allocate any new D3D12 buffer or sparse tile span outside `STATE` so
    // concurrent geometry/recording threads never stall behind kernel calls (#100).
    enum RoomPlan {
        Existing { slot: u32, first: u32, n: u32, sparse: Option<Arc<crate::sparse::Sparse>> },
        NewBuffer { slot: u32, slots: u32, size: u64, large: bool, n: u32 },
    }
    let (settled_drop, plan) = {
        let mut g = state();
        let s = g.get_or_insert_with(State::default);
        // Let this allocation reuse units returned by the fence, including
        // a whole buffer that the next submission would otherwise trim.
        let settled = s.settle(false);
        let plan = if plen > OWN {
            let size = (plen + TAIL).next_multiple_of(1 << 16);
            let slots = size.div_ceil(LARGE) as u32;
            s.reserve_slots(slots).map(|slot| RoomPlan::NewBuffer { slot, slots, size, large: false, n: 0 })
        } else {
            let n = (plen / UNIT) as u32;
            if let Some((slot, first, sparse)) = s.reserve_existing_units(n) {
                Some(RoomPlan::Existing { slot, first, n, sparse })
            } else {
                s.reserve_slots(1).map(|slot| RoomPlan::NewBuffer { slot, slots: 1, size: LARGE, large: true, n })
            }
        };
        if matches!(plan, Some(RoomPlan::NewBuffer { .. })) {
            s.reserved_units += reserved_units;
        }
        (settled, plan)
    };
    if !settled_drop.is_empty() {
        crate::host::reap_now(0, settled_drop);
    }
    let Some(plan) = plan else {
        add(REFUSED, 1);
        return None;
    };
    let allocated = match plan {
        RoomPlan::Existing { slot, first, n, sparse } => {
            let offset = u64::from(first) * UNIT;
            let span = match sparse {
                Some(ref s) => match s.span(offset, plen) {
                    Some(span) => Some(span),
                    None => {
                        let mut g = state();
                        if let Some(st) = g.as_mut() {
                            st.cancel_units(slot, first, n);
                            st.publish_check_empty();
                        }
                        add(NO_BUFFER, 1);
                        add(REFUSED, 1);
                        return None;
                    }
                },
                None => None,
            };
            (slot, offset, span, None)
        }
        RoomPlan::NewBuffer { slot, slots, size, large, n } => {
            let made = (|| {
                let host = crate::host::host()?;
                let sparse = if large {
                    let sparse = crate::sparse::Sparse::new(
                        size,
                        CHUNK,
                        windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COMMON,
                        crate::sparse::Class::Geometry,
                    );
                    if sparse.is_none() {
                        crate::sparse::whole(crate::sparse::Class::Geometry);
                        AMPLE_CARD.get_or_init(|| host.adapter_memory() >= WARM_SPARE_VRAM);
                    }
                    sparse
                } else {
                    None
                };
                let resource = match &sparse {
                    Some(s) => {
                        crate::host::note_buffer("streamed geometry's pieces, reserved", s.resource(), size);
                        Some(s.resource().clone())
                    }
                    None => host.uav_buffer(crate::hostmem::Pool::Geometry, size),
                };
                let Some(resource) = resource else {
                    add(NO_BUFFER, 1);
                    said_once(&SAID_BUFFER, "pieces: no buffer on the card for more pieces; buffers made from now on are served from title memory (said once; counted)");
                    return None;
                };
                let span = match &sparse {
                    Some(s) => match s.span(0, plen) {
                        Some(span) => Some(span),
                        None => {
                            add(NO_BUFFER, 1);
                            return None;
                        }
                    },
                    None => None,
                };
                let start = slot_address(slot);
                crate::host::name(&resource, || {
                    format!("pieces {start:#x}+{size:#x}, {}", if large { "large" } else { "a piece's own" })
                });
                let shadow = Arc::new(Shadow::pieces(resource.clone(), start, size));
                Some((resource, shadow, sparse, span))
            })();
            let Some((resource, shadow, sparse, span)) = made else {
                let mut g = state();
                if let Some(st) = g.as_mut() {
                    st.unreserve_slots(slot, slots);
                    st.reserved_units -= reserved_units;
                }
                add(REFUSED, 1);
                return None;
            };
            (slot, 0u64, span, Some((slots, resource, shadow, sparse, large, n)))
        }
    };
    let (slot, offset, span, new_buf) = allocated;
    let (address, id, remade_range) = {
        let mut g = state();
        let s = g.get_or_insert_with(State::default);
        if let Some((slots, resource, shadow, sparse, large, n)) = new_buf {
            s.reserved_units -= reserved_units;
            s.publish_buffer(slot, slots, resource, shadow, sparse, large, n);
        } else {
            s.publish_units(slot, reserved_units as u32);
        }
        // The same object made again with no end between: its piece is
        // not the title's any more.
        let remade_range = if let Some(&old) = s.by_object.get(&object) {
            add(REMADE, 1);
            s.release(old)
        } else {
            None
        };
        let meeting = s.meeting(system, system + len.max(1));
        let over = !meeting.is_empty();
        if over {
            add(OVER_LIVE, 1);
            let twice: usize = meeting
                .iter()
                .filter_map(|a| s.pieces.get(a))
                .map(|p| (system + len).min(p.system + p.used).saturating_sub(system.max(p.system)))
                .max()
                .unwrap_or(0);
            add(OVER_BYTES, twice as u64);
            #[cfg(feature = "diagnostics")]
            for old in &meeting {
                if let Some(p) = s.pieces.get(old) {
                    made_over(*old, p, s.next_id, object, vtable, system, len, bind);
                }
            }
        }
        let address = slot_address(slot) + offset;
        s.next_id += 1;
        let id = s.next_id;
        s.live_bytes += plen;
        s.pieces.insert(
            address,
            Piece {
                id,
                slot,
                offset,
                len: plen,
                system,
                used: len,
                object,
                bind,
                kind,
                written: false,
                evicted: false,
                span,
                #[cfg(feature = "diagnostics")]
                bound: false,
            },
        );
        for part in system / REACH..=(system + len.max(1) - 1) / REACH {
            s.by_system.entry(part).or_default().push(address);
        }
        s.by_object.insert(object, address);
        (address, id, remade_range)
    };
    if let Some((sys, used)) = remade_range {
        eviction::on_range_released(sys, used);
    }
    add(MADE + kind as usize, 1);
    #[cfg(feature = "diagnostics")]
    made_bind(bind, kind, vtable);
    go_up(address, id, system, len, 0, false);
    add(MADE_BYTES, len as u64);
    #[cfg(feature = "diagnostics")]
    add(MADE_US, began.elapsed().as_micros() as u64);
    Some(address)
}

/// The piece made at `address` was not used after all (the title's
/// creation failed after it): released at once.
pub fn unmade(address: u64) {
    let released_range = {
        let mut g = state();
        g.as_mut().and_then(|s| s.release(address))
    };
    if let Some((sys, used)) = released_range {
        eviction::on_range_released(sys, used);
    }
}

/// The title ends buffer object `object`, whose memory is at `system`
/// (`gbuf_release`, before it runs): its piece is released. An object in
/// the arena with no piece is counted (one refused a piece, or one over a
/// piece's address: the compute graph's).
pub fn ended(object: usize, system: usize) {
    if RANGE[1].load(Relaxed) == 0 {
        return;
    }
    let released_range = {
        let mut g = state();
        let Some(s) = g.as_mut() else { return };
        match s.by_object.get(&object).copied() {
            Some(address) => {
                add(ENDED, 1);
                s.release(address)
            }
            None if crate::pager::in_arena(system, 1) => {
                add(ENDED_NO_PIECE, 1);
                None
            }
            None => None,
        }
    };
    if let Some((sys, used)) = released_range {
        eviction::on_range_released(sys, used);
    }
}

fn read_with_probe_restore(
    probe_active: bool,
    system: usize,
    into: &mut [u8],
    tag: eviction::LayerTag,
    mut read_fn: impl FnMut(*const u8, &mut [u8]) -> bool,
) -> bool {
    if !probe_active {
        return read_fn(system as *const u8, into);
    }
    eviction::on_layer_read(system, into.len(), tag);
    if read_fn(system as *const u8, into) {
        return true;
    }
    eviction::on_layer_read(system, into.len(), tag);
    read_fn(system as *const u8, into)
}

/// `len` bytes of the system copy at `system` go up to `at` bytes into the
/// piece `id` at `address`, queued for the next submission; dropped if the
/// piece is gone by then.
fn go_up(address: u64, id: u64, system: usize, len: usize, at: u64, from_filled: bool) {
    if len == 0 {
        return;
    }
    let bytes = len as u64;
    wait_for_room(state(), &DRAINED, bytes);
    let upload = upload(bytes);
    let Some((buffer, offset, data)) = upload else {
        release_room(state(), &DRAINED, bytes);
        add(NO_UPLOAD, 1);
        said_once(&SAID_UPLOAD, "pieces: no upload memory; a piece's bytes did not go up (said once; counted)");
        return;
    };
    // SAFETY: the upload memory cut for these `len` bytes.
    let into = unsafe { std::slice::from_raw_parts_mut(data, len) };
    let tag = if from_filled {
        eviction::LayerTag::Filled
    } else {
        eviction::LayerTag::OverlapMake
    };
    let read_ok = read_with_probe_restore(eviction::is_probe(), system, into, tag, crate::host::read_title);
    if !read_ok {
        add(UNREADABLE, 1);
    }
    let mut g = state();
    let s = g.get_or_insert_with(State::default);
    let Some((to, offset_in, evict_cand)) = s.pieces.get(&address).filter(|p| p.id == id).and_then(|p| {
        let to = s.buffers.get(&p.slot)?.resource.clone();
        let evict_cand = if read_ok && !from_filled {
            eviction::config()
                .and_then(|cfg| eviction::plan_candidate(cfg, p.id, address, p.system, p.used, p.kind, p.bind))
        } else {
            None
        };
        Some((to, p.offset, evict_cand))
    }) else {
        release_room(g, &DRAINED, bytes);
        return;
    };
    s.queue_upload(crate::host::CopyUp {
        class: crate::host::CopyClass::Pieces,
        to,
        from: buffer.resource().clone(),
        offset,
        at: offset_in + at,
        len: bytes,
        upload_guard: Some(buffer),
    });
    if let Some(cand) = evict_cand {
        s.evict_queued.push(cand);
    }
    HAS_COPIES.store(true, Ordering::Release);
}

/// Waits, if upload bytes over the bound wait for a submission, until one
/// took them (at most a second, counted); then counts `len` with them.
fn wait_for_room(mut g: std::sync::MutexGuard<'_, Option<State>>, drained: &Condvar, len: u64) {
    let busy = |g: &Option<State>| g.as_ref().is_some_and(|s| s.bytes > 0 && s.bytes.saturating_add(len) > MOST);
    if busy(&g) {
        add(WAITS, 1);
        let until = std::time::Instant::now() + std::time::Duration::from_secs(1);
        while busy(&g) {
            let left = until.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                add(WAIT_TIMEOUTS, 1);
                break;
            }
            g = drained.wait_timeout(g, left).unwrap_or_else(|e| e.into_inner()).0;
        }
    }
    g.get_or_insert_with(State::default).reserve_upload(len);
}

fn release_room(mut g: std::sync::MutexGuard<'_, Option<State>>, drained: &Condvar, len: u64) {
    let s = g.as_mut().expect("an upload reservation has a piece state");
    s.finish_reservation(len);
    debug_assert!(s.bytes >= len);
    s.bytes = s.bytes.saturating_sub(len);
    drop(g);
    drained.notify_all();
}

impl State {
    fn reserve_upload(&mut self, len: u64) {
        self.bytes += len;
        self.reserved_bytes += len;
    }

    fn finish_reservation(&mut self, len: u64) {
        debug_assert!(self.reserved_bytes >= len);
        self.reserved_bytes = self.reserved_bytes.saturating_sub(len);
    }

    fn queue_upload(&mut self, copy: crate::host::CopyUp) {
        self.finish_reservation(copy.len);
        self.copies.push(copy);
    }

    fn take_uploads(&mut self) -> Vec<crate::host::CopyUp> {
        let copies = std::mem::take(&mut self.copies);
        let drained: u64 = copies.iter().map(|copy| copy.len).sum();
        debug_assert_eq!(self.bytes.checked_sub(self.reserved_bytes), Some(drained));
        self.bytes = self.bytes.saturating_sub(drained);
        copies
    }
}

#[cfg(test)]
pub(crate) fn queue_for_test(copy: crate::host::CopyUp) {
    let mut g = state();
    let s = g.get_or_insert_with(State::default);
    s.reserve_upload(copy.len);
    s.queue_upload(copy);
    HAS_COPIES.store(true, Ordering::Release);
}

/// The copies waiting for the submission about to start (`Host::pieces_send`,
/// ahead of its lists).
pub(crate) fn take() -> Vec<crate::host::CopyUp> {
    if !HAS_COPIES.load(Ordering::Acquire)
        && !CHECK_EMPTY.load(Ordering::Acquire)
        && !RAW_PINS_CHANGED.load(Ordering::Acquire)
        && NEXT_REST.load(Ordering::Acquire) > crate::host::submissions().1
    {
        return Vec::new();
    }
    let mut g = state();
    let Some(s) = g.as_mut() else { return Vec::new() };
    let ready_evictions = s.take_ready_evictions(crate::host::finished());
    let settled_drop = s.settle(true);
    let copies = s.take_uploads();
    if !s.evict_queued.is_empty() {
        let stamp = crate::host::started().max(crate::host::finished().saturating_add(1));
        let batch = std::mem::take(&mut s.evict_queued);
        s.evict_inflight.push_back((stamp, batch));
        s.publish_next_rest();
    }
    HAS_COPIES.store(false, Ordering::Release);
    drop(g);
    if !copies.is_empty() {
        DRAINED.notify_all();
    }
    if !settled_drop.is_empty() {
        crate::host::reap_now(0, settled_drop);
    }
    if !ready_evictions.is_empty() {
        eviction::process_settled(ready_evictions);
    }
    copies
}

#[cfg(test)]
mod whole_reclaim_tests {
    use super::*;
    use std::sync::mpsc::channel;

    pub(super) fn resource() -> ID3D12Resource {
        // The free lists model 256 MiB buffers. A small real resource is
        // enough to exercise the ownership paths without that commitment.
        crate::host::host()
            .expect("D3D12 test adapter")
            .uav_buffer(crate::hostmem::Pool::Geometry, 64)
            .expect("test buffer")
    }

    fn whole_buffers(count: u32) -> State {
        let resource = resource();
        let buffers = (0..count).map(|slot| (slot, Buffer {
            bytes: LARGE,
            resource: resource.clone(),
            slots: 1,
            free: Some(BTreeMap::from([(0, UNITS)])),
            sparse: None,
            reserved_units: 0,
            live_units: 0,
            resting_units: 0,
            empty_since: None,
        })).collect();
        State { buffers, taken: vec![true; count as usize], ..State::default() }
    }

    fn make_piece(s: &mut State, n: u32) -> u64 {
        let (slot, first, sparse) = s.reserve_existing_units(n).expect("free units");
        assert!(sparse.is_none());
        s.publish_units(slot, n);
        let offset = u64::from(first) * UNIT;
        let address = slot_address(slot) + offset;
        s.live_bytes += u64::from(n) * UNIT;
        s.pieces.insert(address, Piece {
            id: address,
            slot,
            offset,
            len: u64::from(n) * UNIT,
            system: 0,
            used: 0,
            object: 0,
            bind: 0,
            kind: Kind::Placed,
            written: false,
            evicted: false,
            span: None,
            #[cfg(feature = "diagnostics")]
            bound: false,
        });
        address
    }

    fn snapshot(s: &State) -> (usize, usize, u64) {
        let v = s.vram_snapshot();
        (v.whole_256m_total, v.whole_256m_empty, v.reserved_units)
    }

    #[test]
    fn snapshot_distinguishes_live_pieces_from_fenced_space() {
        let mut s = whole_buffers(2);
        let address = make_piece(&mut s, 4);
        let v = s.vram_snapshot();
        assert_eq!((v.whole_bytes, v.live_pieces, v.live_bytes), (2 * LARGE, 1, 4 * UNIT));
        s.release_at(address, || 7);
        let v = s.vram_snapshot();
        assert_eq!((v.whole_bytes, v.live_pieces, v.live_bytes), (2 * LARGE, 0, 0));
    }

    #[test]
    fn unlocked_reservation_prevents_reclaim_until_cancelled() {
        let state = Mutex::new(whole_buffers(1));
        let shadows = ShadowSlots::default();
        let now = Instant::now();
        let (reserved, wait_reserved) = channel();
        std::thread::scope(|scope| {
            let (cancel, wait_cancel) = channel();
            let state = &state;
            scope.spawn(move || {
                let (slot, first, _) = state.lock().unwrap().reserve_existing_units(4).unwrap();
                reserved.send(slot).unwrap();
                if wait_cancel.recv().is_ok() {
                    state.lock().unwrap().cancel_units(slot, first, 4);
                }
            });
            let slot = wait_reserved.recv().unwrap();
            let mut s = state.lock().unwrap();
            let b = &s.buffers[&slot];
            assert_eq!((b.reserved_units, b.live_units, b.resting_units), (4, 0, 0));
            assert_eq!(snapshot(&s), (1, 0, 4));
            // Also exercise the at-detach recheck with a stale candidate.
            s.empty_whole.push(slot);
            s.reclaim_empty(now, Some(Duration::ZERO), &shadows, || panic!("reserved buffer detached"));
            assert_eq!(s.buffers[&slot].empty_since, None);
            assert!(s.empty_whole.is_empty());
            drop(s);
            cancel.send(()).unwrap();
        });
        let mut s = state.into_inner().unwrap();
        assert_eq!(snapshot(&s), (1, 1, 0));
        s.reclaim_empty(now, Some(Duration::ZERO), &shadows, || 0);
        assert_eq!(snapshot(&s), (0, 0, 0));
    }

    #[test]
    fn settling_resting_units_starts_the_spare_clock_and_reuse_clears_it() {
        let mut s = whole_buffers(1);
        let shadows = ShadowSlots::default();
        let now = Instant::now();
        let address = make_piece(&mut s, 4);
        assert_eq!(s.buffers[&0].live_units, 4);
        s.release_at(address, || 5);
        let b = &s.buffers[&0];
        assert_eq!((b.reserved_units, b.live_units, b.resting_units), (0, 0, 4));
        let mut dropped = Vec::new();
        s.settle_rests(4, &mut dropped);
        // Reclamation is safe even if a candidate was collected too early.
        s.empty_whole.push(0);
        s.reclaim_empty(now, Some(Duration::ZERO), &shadows, || panic!("resting buffer detached"));
        assert_eq!(snapshot(&s), (1, 0, 0));
        assert_eq!(s.buffers[&0].empty_since, None);

        s.settle_rests(5, &mut dropped);
        s.reclaim_empty(now, Some(WARM_SPARE_GRACE), &shadows, || panic!("warm spare detached"));
        assert_eq!(s.buffers[&0].empty_since, Some(now));
        assert_eq!(snapshot(&s), (1, 1, 0));

        let before_expiry = now + WARM_SPARE_GRACE - Duration::from_millis(1);
        s.reclaim_empty(before_expiry, Some(WARM_SPARE_GRACE), &shadows, || panic!("warm spare expired early"));
        let resource = s.buffers[&0].resource.clone();
        assert_eq!(make_piece(&mut s, 4), address);
        assert_eq!(s.buffers[&0].resource, resource);
        assert_eq!(s.buffers[&0].empty_since, None);
        assert!(s.empty_whole.is_empty());
        s.reclaim_empty(now + WARM_SPARE_GRACE, Some(WARM_SPARE_GRACE), &shadows, || panic!("reused buffer detached"));
        assert_eq!(snapshot(&s), (1, 0, 0));
    }

    #[test]
    fn make_reuses_a_newly_settled_buffer_before_pressure_trimming() {
        let mut s = whole_buffers(1);
        let address = make_piece(&mut s, 4);
        s.release_at(address, || 0);
        assert!(s.settle(false).is_empty());
        assert_eq!(snapshot(&s), (1, 1, 0));
        assert_eq!(make_piece(&mut s, 4), address);
        assert_eq!(snapshot(&s), (1, 0, 0));
        assert!(s.empty_whole.is_empty());
        assert!(s.retiring.is_empty());
    }

    #[test]
    fn a_six_buffer_burst_drains_to_one_spare_then_zero_or_to_zero_under_pressure() {
        let now = Instant::now();
        let shadows = ShadowSlots::default();
        for grace in [WARM_SPARE_GRACE, Duration::ZERO] {
            let mut s = whole_buffers(6);
            let addresses: Vec<_> = (0..12).map(|_| make_piece(&mut s, UNITS / 2)).collect();
            assert_eq!(snapshot(&s), (6, 0, 0));
            for &address in &addresses[..2] {
                s.release_at(address, || 1);
            }
            for &address in &addresses[2..] {
                s.release_at(address, || 2);
            }
            let mut dropped = Vec::new();
            s.settle_rests(1, &mut dropped);
            s.reclaim_empty(now, Some(grace), &shadows, || 1);
            s.finish_retiring(1, &mut dropped);
            let later = now + Duration::from_secs(1);
            s.settle_rests(2, &mut dropped);
            s.reclaim_empty(later, Some(grace), &shadows, || 2);
            let detached: Vec<_> = s.retiring.iter().map(|r| r.1).collect();
            s.finish_retiring(2, &mut dropped);
            if grace.is_zero() {
                assert_eq!(detached, [1, 2, 3, 4, 5]);
                assert_eq!(snapshot(&s), (0, 0, 0));
            } else {
                assert_eq!(detached, [0, 1, 2, 3, 4]);
                assert_eq!(snapshot(&s), (1, 1, 0));
                assert_eq!(s.buffers[&5].empty_since, Some(later));
                s.reclaim_empty(later + grace, Some(grace), &shadows, || 3);
                assert_eq!(s.retiring.front().unwrap().1, 5);
                s.finish_retiring(3, &mut dropped);
            }
            assert_eq!(snapshot(&s), (0, 0, 0));
            assert_eq!(dropped.len(), 6);
            assert_eq!(s.free_slots(6), Some(0));
        }
    }

    #[test]
    fn detaching_invalidates_the_entire_slot_and_defers_shadow_and_va_reuse() {
        let mut s = whole_buffers(1);
        let resource = s.buffers[&0].resource.clone();
        let start = slot_address(0);
        let shadow = Arc::new(Shadow::pieces(resource, start, LARGE));
        let weak = Arc::downgrade(&shadow);
        let shadows = ShadowSlots::from_slots(vec![Some(ShadowSlot::new(lanes_of(shadow)))]);
        let address = make_piece(&mut s, 1);
        s.release_at(address, || 5);
        let mut dropped = Vec::new();
        s.settle_rests(5, &mut dropped);

        std::thread::scope(|scope| {
            let (populated, ready) = std::sync::mpsc::channel();
            let (release, retired) = std::sync::mpsc::channel();
            let table = &shadows;
            scope.spawn(move || {
                let tls = std::cell::RefCell::new(PieceShadowCache::new());
                drop(table.lookup(0, &tls).expect("live resource"));
                populated.send(()).unwrap();
                if retired.recv().is_ok() {
                    assert!(table.lookup(0, &tls).is_none());
                }
            });
            ready.recv().unwrap();
            let stamp = crate::descriptor::stage::seq();
            s.reclaim_empty(Instant::now(), Some(Duration::ZERO), &shadows, || 8);
            assert!(shadows.read()[0].is_none());
            assert!(crate::descriptor::stage::met_since(stamp, (start + LARGE - 1, start + LARGE)));
            assert_eq!(snapshot(&s), (0, 0, 0));
            assert_eq!(s.next_rest(), 8);
            s.finish_retiring(7, &mut dropped);
            assert!(dropped.is_empty());
            assert_eq!(s.free_slots(1), None);
            assert!(weak.upgrade().is_some());

            s.finish_retiring(8, &mut dropped);
            assert_eq!(s.next_rest(), u64::MAX);
            assert_eq!(s.free_slots(1), Some(0));
            assert!(weak.upgrade().is_some());
            drop(dropped);
            assert!(weak.upgrade().is_none());
            release.send(()).unwrap();
        });
    }

    #[test]
    fn raw_mapped_slots_hold_their_backing_until_the_mapping_and_last_reader_leave() {
        let mut s = whole_buffers(2);
        let shadow = Arc::new(Shadow::pieces(s.buffers[&0].resource.clone(), slot_address(0), LARGE));
        let shadows = ShadowSlots::from_slots(vec![Some(ShadowSlot::new(lanes_of(shadow.clone()))), None]);
        let pin = pin_raw_slot(&shadows, 0, &shadow).expect("registered raw backing");
        let addresses: Vec<_> = (0..4).map(|_| make_piece(&mut s, UNITS / 2)).collect();
        for address in addresses {
            s.release_at(address, || 4);
        }
        let mut dropped = Vec::new();
        s.settle_rests(4, &mut dropped);
        let now = Instant::now();
        assert!(s.reclaim_empty(now, Some(WARM_SPARE_GRACE), &shadows, || panic!("spare or raw buffer detached")));
        assert_eq!(snapshot(&s), (2, 2, 0)); // One raw mapping and one ordinary spare.

        let later = now + WARM_SPARE_GRACE;
        // A raw pin alone needs no periodic checks while it is held.
        assert!(!s.reclaim_empty(later, Some(Duration::ZERO), &shadows, || 6));
        s.finish_retiring(6, &mut dropped);
        assert_eq!(snapshot(&s), (1, 1, 0));
        assert_eq!(s.free_slots(1), Some(1));
        assert!(shadows.read()[0].is_some());

        drop(pin);
        s.reclaim_empty(later, Some(Duration::ZERO), &shadows, || 8);
        assert!(pin_raw_slot(&shadows, 0, &shadow).is_none());
        assert!(shadows.read()[0].is_none());
        assert_eq!(snapshot(&s), (0, 0, 0));
        s.finish_retiring(7, &mut dropped);
        assert_eq!(s.free_slots(1), Some(1));
        s.finish_retiring(8, &mut dropped);
        assert_eq!(s.free_slots(2), Some(0));
    }

    #[test]
    fn raw_mapped_own_slot_cannot_be_reassigned_to_a_whole_buffer() {
        let mut s = whole_buffers(1);
        s.buffers.get_mut(&0).unwrap().free = None;
        let shadow = Arc::new(Shadow::pieces(s.buffers[&0].resource.clone(), slot_address(0), LARGE));
        let shadows = ShadowSlots::from_slots(vec![Some(ShadowSlot::new(lanes_of(shadow.clone())))]);
        let pin = pin_raw_slot(&shadows, 0, &shadow).unwrap();
        s.resting.push_back((4, Rest::Own(0)));
        let mut dropped = Vec::new();
        s.settle_rests(4, &mut dropped);
        s.settle_own(&shadows, || panic!("raw-mapped own buffer fence stamped early"), &mut dropped);
        assert!(shadows.read()[0].is_none());
        assert!(pin_raw_slot(&shadows, 0, &shadow).is_none());
        dropped.clear();
        assert_eq!(Arc::strong_count(&shadow), 1); // The raw directory can give back this orphan.
        s.retire_unmapped_own(|| panic!("raw-mapped own buffer retired"));
        assert_eq!(s.free_slots(1), None);
        drop(pin);
        s.retire_unmapped_own(|| 6);
        assert_eq!(s.free_slots(1), None);
        s.finish_retiring(6, &mut dropped);
        assert_eq!(s.free_slots(1), Some(0));
        assert_eq!(dropped.len(), 1);
    }

    #[test]
    fn spare_policy_tracks_budget_and_the_kill_switch_preserves_legacy_retention() {
        use crate::perf_flags::{flag_on_default_on, with_forced};
        for off in ["0", "off", "FALSE", " no "] {
            assert!(!flag_on_default_on(Some(off)));
        }
        assert!(flag_on_default_on(None));
        with_forced(RECLAIM_FLAG, true, || {
            assert_eq!(reclaim_grace(true, Some(LARGE)), Some(WARM_SPARE_GRACE));
            assert_eq!(reclaim_grace(true, Some(LARGE - 1)), Some(Duration::ZERO));
            assert_eq!(reclaim_grace(true, None), Some(Duration::ZERO));
            assert_eq!(reclaim_grace(false, Some(LARGE)), Some(Duration::ZERO));
        });
        with_forced(RECLAIM_FLAG, false, || {
            let mut s = whole_buffers(2);
            let shadows = ShadowSlots::default();
            for _ in 0..4 {
                make_piece(&mut s, UNITS / 2);
            }
            let addresses: Vec<_> = s.pieces.keys().copied().collect();
            for address in addresses {
                s.release_at(address, || 1);
            }
            let mut dropped = Vec::new();
            s.settle_rests(1, &mut dropped);
            s.reclaim_empty(
                Instant::now() + WARM_SPARE_GRACE, reclaim_grace(false, Some(0)), &shadows,
                || panic!("kill switch allowed a buffer to detach"),
            );
            assert_eq!(snapshot(&s), (2, 2, 0));
            assert!(s.buffers.values().all(|b| b.empty_since.is_none()));
            assert!(s.retiring.is_empty());
            assert!(dropped.is_empty());
        });
    }
}

#[cfg(test)]
mod upload_reservation_tests {
    use super::*;
    use std::sync::mpsc::channel;
    use std::time::Duration;

    #[test]
    fn draining_queued_copies_preserves_a_concurrent_writers_reservation() {
        let Some(host) = crate::host::host() else {
            eprintln!("skip: no D3D12 adapter available");
            return;
        };
        let buffer = host.uav_buffer(crate::hostmem::Pool::Geometry, 64).expect("test buffer");
        let copy = |len| crate::host::CopyUp {
            class: crate::host::CopyClass::Pieces,
            to: buffer.clone(),
            from: buffer.clone(),
            offset: 0,
            at: 0,
            len,
            upload_guard: None,
        };
        let state = Mutex::new(Some(State::default()));
        let drained = Condvar::new();
        for len in [17, 23] {
            wait_for_room(state.lock().unwrap(), &drained, len);
            state.lock().unwrap().as_mut().unwrap().queue_upload(copy(len));
        }

        std::thread::scope(|scope| {
            let (reserved, after_reserve) = channel();
            let (publish, after_drain) = channel();
            let (writer_state, writer_drained, writer_copy) = (&state, &drained, copy(41));
            let writer = scope.spawn(move || {
                wait_for_room(writer_state.lock().unwrap(), writer_drained, writer_copy.len);
                reserved.send(()).unwrap();
                after_drain.recv().unwrap();
                writer_state.lock().unwrap().as_mut().unwrap().queue_upload(writer_copy);
            });
            after_reserve.recv().unwrap();
            {
                let mut g = state.lock().unwrap();
                let s = g.as_mut().unwrap();
                assert_eq!(s.bytes, 81);
                let taken = s.take_uploads();
                assert_eq!(taken.iter().map(|copy| copy.len).sum::<u64>(), 40);
                assert!(s.take_uploads().is_empty());
                assert_eq!((s.bytes, s.reserved_bytes), (41, 41));
            }
            publish.send(()).unwrap();
            writer.join().unwrap();
        });

        let mut g = state.lock().unwrap();
        let s = g.as_mut().unwrap();
        assert_eq!(s.take_uploads()[0].len, 41);
        assert_eq!((s.bytes, s.reserved_bytes), (0, 0));
    }

    #[test]
    fn cancelling_an_upload_wakes_a_parked_writer() {
        let state = Mutex::new(Some(State::default()));
        let drained = Condvar::new();
        wait_for_room(state.lock().unwrap(), &drained, MOST);

        std::thread::scope(|scope| {
            let (locked, after_lock) = channel();
            let (reserved, after_reserve) = channel();
            let (writer_state, writer_drained) = (&state, &drained);
            scope.spawn(move || {
                let g = writer_state.lock().unwrap();
                locked.send(()).unwrap();
                wait_for_room(g, writer_drained, 1);
                reserved.send(()).unwrap();
            });
            after_lock.recv().unwrap();
            // The reservation fills the bound. The waiter releases the
            // mutex only when it parks in wait_for_room.
            release_room(state.lock().unwrap(), &drained, MOST);
            after_reserve.recv_timeout(Duration::from_millis(50)).expect("cancelled upload did not wake waiter");
        });

        {
            let g = state.lock().unwrap();
            let s = g.as_ref().unwrap();
            assert_eq!((s.bytes, s.reserved_bytes), (1, 1));
        }
        release_room(state.lock().unwrap(), &drained, 1);
        assert_eq!(state.lock().unwrap().as_ref().unwrap().bytes, 0);
    }
}

/// The title finished writing a vertex copy whose vertex buffer uses `len`
/// bytes at `system` (`crate::streamed::filled`): those bytes of its pieces
/// go up again.
pub(crate) fn filled(system: usize, len: usize) {
    if RANGE[1].load(Relaxed) == 0 || len == 0 {
        return;
    }
    let found: Vec<(u64, u64, usize, usize, u64)> = {
        let mut g = state();
        let Some(s) = g.as_mut() else { return };
        let (a, b) = (system, system + len);
        let meeting = s.meeting(a, b);
        meeting
            .into_iter()
            .filter_map(|address| {
                let p = s.pieces.get_mut(&address)?;
                #[cfg(feature = "diagnostics")]
                if p.bound {
                    add(FILLED_BOUND, 1);
                    p.bound = false;
                }
                let from = a.max(p.system);
                let to = b.min(p.system + p.used);
                (to > from).then(|| (address, p.id, from, to - from, (from - p.system) as u64))
            })
            .collect()
    };
    if found.is_empty() {
        add(FILLS_NO_PIECE, 1);
    }
    for (address, id, from, n, at) in found {
        go_up(address, id, from, n, at, true);
        add(FILLS, 1);
        add(FILL_BYTES, n as u64);
    }
}

/// The streaming allocator takes the memory `[system, system + len)` back
/// (`crate::pager`): the pieces whose system copies meet it are released.
pub(crate) fn released(system: usize, len: usize) {
    if RANGE[1].load(Relaxed) == 0 {
        return;
    }
    let released_ranges: Vec<(usize, usize)> = {
        let mut g = state();
        let Some(s) = g.as_mut() else { return };
        let mut ranges = Vec::new();
        for address in s.take_for_release(system, system + len.max(1)) {
            if let Some(r) = s.release(address) {
                ranges.push(r);
            }
            add(RELEASED, 1);
        }
        ranges
    };
    if eviction::on() {
        eviction::on_range_released(system, len.max(1));
        for (sys, used) in released_ranges {
            eviction::on_range_released(sys, used);
        }
    }
}

#[cfg(test)]
mod release_pages_tests {
    use super::*;

    fn index(s: &mut State, address: u64, system: usize, used: usize) {
        s.live_bytes += (used as u64).max(1).next_multiple_of(UNIT);
        s.pieces.insert(address, Piece {
            id: address,
            slot: 0,
            offset: address,
            len: (used as u64).max(1).next_multiple_of(UNIT),
            system,
            used,
            object: address as usize,
            bind: 0,
            kind: Kind::Placed,
            written: false,
            evicted: false,
            span: None,
            #[cfg(feature = "diagnostics")]
            bound: false,
        });
        for part in system / REACH..=(system + used.max(1) - 1) / REACH {
            s.by_system.entry(part).or_default().push(address);
        }
    }

    #[test]
    fn whole_pages_are_taken_once_in_address_order_and_leave_their_neighbours() {
        let mut s = State::default();
        index(&mut s, 3 * UNIT, REACH - 1, 2);
        index(&mut s, UNIT, 2 * REACH - 1, 2);
        index(&mut s, 2 * UNIT, 2 * REACH, 0);
        index(&mut s, 4 * UNIT, 3 * REACH, 1);
        let expected = s.meeting(REACH, 3 * REACH);
        assert_eq!(expected, [UNIT, 2 * UNIT, 3 * UNIT]);
        assert_eq!(s.take_for_release(REACH, 3 * REACH), expected);
        assert!(!s.by_system.contains_key(&1));
        assert!(!s.by_system.contains_key(&2));
        assert_eq!(s.by_system[&0], [3 * UNIT]);
        assert_eq!(s.by_system[&3], [4 * UNIT]);
    }

    #[test]
    fn a_partial_page_release_filters_like_meeting_and_keeps_the_page() {
        let mut s = State::default();
        index(&mut s, UNIT, 0, 4096);
        index(&mut s, 32 * UNIT, 4096, 4096);
        index(&mut s, 64 * UNIT, 8192, 4096);
        assert_eq!(s.take_for_release(0, 4096), [UNIT]);
        assert_eq!(s.take_for_release(8192, REACH), [64 * UNIT]);
        assert_eq!(s.take_for_release(4096, 8192), [32 * UNIT]);
        assert_eq!(s.by_system[&0], [UNIT, 32 * UNIT, 64 * UNIT]);
    }

    #[test]
    fn dense_and_empty_pages_select_the_same_pieces_as_meeting() {
        let mut s = State::default();
        for i in (0..2048).rev() {
            index(&mut s, (i as u64 + 1) * UNIT, REACH + 32 * i, 32);
        }
        let expected = s.meeting(0, 3 * REACH);
        assert_eq!(expected.len(), 2048);
        assert_eq!(s.take_for_release(0, 3 * REACH), expected);
        assert!(s.by_system.is_empty());
        assert!(s.take_for_release(0, 3 * REACH).is_empty());
    }
}

#[derive(Clone, Copy)]
pub(crate) enum AnswerCaller {
    Copies,
    Found,
    Find,
}

const OWNER_TAKEN: usize = 3;
#[cfg(any(not(feature = "diagnostics"), test))]
const LANE_ENDED: usize = 4;
const LANE_ANSWERS: usize = 5;

static ANSWERS: larp_core::thread_tally::ThreadTally<{ LANE_ANSWERS + LANES }> = larp_core::thread_tally::ThreadTally::new();

pub fn log_answer_shared_exit_summary() {
    let [copies, found, find, owners_taken, lanes_ended, lanes @ ..] = ANSWERS.totals();
    let borrowed = lanes.iter().sum::<u64>().saturating_sub(owners_taken);
    tracing::info!(
        "pieces_answer_shared: copies={copies} found={found} find={find} borrowed={borrowed} \
         owners_taken={owners_taken} lanes_ended={lanes_ended} lanes={lanes:?}"
    );
}

pub(crate) fn note_owner_taken() {
    ANSWERS.add([(OWNER_TAKEN, 1)]);
}

/// The host copy of the piece at this address. Cache entries only keep weak references.
#[track_caller]
pub(crate) fn answer_found(address: u64, caller: AnswerCaller) -> Option<crate::shadow::Found> {
    answer_lane(address, caller).map(crate::shadow::Found::Lane)
}

/// Visit the piece under a short-lived owner, without exposing ownership
/// to the synchronous consumer or holding a table or TLS borrow over it.
#[track_caller]
pub(crate) fn answer_found_with<R>(address: u64, visit: impl FnOnce(&Shadow) -> R) -> Option<R> {
    let lane = answer_lane(address, AnswerCaller::Copies)?;
    Some(visit(lane.owner()))
}

#[track_caller]
fn answer_lane(address: u64, caller: AnswerCaller) -> Option<Arc<Lane>> {
    if !holds(address, 1) {
        return None;
    }
    ANSWERS.add([(caller as usize, 1)]);
    let slot = slot_of(address);
    #[cfg(feature = "diagnostics")]
    let lane = {
        let lane = SHADOWS.get_lane(slot)?;
        ANSWERED.note(std::panic::Location::caller(), 1);
        if let Some(s) = state().as_mut()
            && let Some(address) = s.at(address).map(|(a, _)| *a)
            && let Some(p) = s.pieces.get_mut(&address)
        {
            p.bound = true;
        }
        lane
    };
    #[cfg(not(feature = "diagnostics"))]
    let lane = PIECE_CACHE.try_with(|tls| SHADOWS.lookup(slot, tls))
        .unwrap_or_else(|_| SHADOWS.get_lane(slot))?;
    ANSWERS.add([(LANE_ANSWERS + thread_lane(), 1)]);
    Some(lane)
}

/// Diagnostics: an address of the arena reached the card with no piece
/// behind it (`crate::shadow` `found`): answered as any title memory, and
/// counted with its asker.
#[cfg(feature = "diagnostics")]
pub(crate) fn arena_asked(address: u64, at: &'static std::panic::Location<'static>) {
    ARENA_ASKERS.note(at, 1);
    let mut first = FIRST_ARENA.lock().unwrap_or_else(|e| e.into_inner());
    if first.len() < 8 && !first.contains(&(address >> 16)) {
        first.push(address >> 16);
    }
}

/// The system copy of piece address `address`: where the CPU finds the
/// bytes the piece was made from. None for an address with no live piece.
pub fn system(address: u64) -> Option<u64> {
    if !holds(address, 1) {
        return None;
    }
    let (sys, piece_sys, piece_used) = {
        let g = state();
        let (a, p) = g.as_ref()?.at(address)?;
        (p.system as u64 + (address - a), p.system, p.used)
    };
    if eviction::is_probe() {
        eviction::on_layer_read(piece_sys, piece_used.max(1), eviction::LayerTag::System);
    }
    Some(sys)
}

/// Who reads at an address it was given ([`readable`]).
#[derive(Clone, Copy)]
pub(crate) enum Reader {
    /// A fill of constants or of a list's scratch memory (`HostList::defer_fill`).
    Fill = 0,
    /// A table's constant view off 256 bytes inside a piece (`crate::draw`).
    Constants = 1,
    /// Rectangle expansion (`crate::draw`).
    Rects = 2,
    /// The ray-tracing input's vertex header (`crate::rt`).
    Header = 3,
    /// The packed indices of format 53 (`crate::bvh`).
    PackedIndices = 4,
    /// A `Map` of a resource object at a piece (`crate::resource`).
    Map = 5,
}

#[cfg(feature = "diagnostics")]
const READERS: [&str; 6] = ["fills", "constant views", "rectangles", "vertex headers", "packed indices", "maps"];

/// Where the layer reads `[at, at + len)` (an address it was given): a
/// piece's system copy for a piece's address (counted by reader, and apart
/// where a program was declared to write the piece: its bytes on the card
/// are not the system copy's), else `at`.
pub(crate) fn readable(at: u64, len: u64, reader: Reader) -> u64 {
    if !holds(at, len) {
        return at;
    }
    let (sys, piece_sys, piece_used) = {
        let g = state();
        let Some((a, p)) = g.as_ref().and_then(|s| s.at(at)) else {
            add(READ_NO_PIECE, 1);
            return at;
        };
        add(READS + reader as usize, 1);
        if p.written {
            add(READS_WRITTEN + reader as usize, 1);
        }
        (p.system as u64 + (at - a), p.system, p.used)
    };
    if eviction::is_probe() {
        eviction::on_layer_read(piece_sys, piece_used.max(len as usize), eviction::LayerTag::from_reader(reader));
    }
    sys
}

/// [`readable`] for a piece no program was declared to write: None for
/// the address of one that was (its bytes on the card are not the system
/// copy's).
pub(crate) fn readable_unwritten(at: u64, len: u64, reader: Reader) -> Option<u64> {
    if !holds(at, len) {
        return Some(at);
    }
    let (sys, piece_sys, piece_used) = {
        let g = state();
        let Some((a, p)) = g.as_ref().and_then(|s| s.at(at)) else {
            add(READ_NO_PIECE, 1);
            return Some(at);
        };
        if p.written {
            return None;
        }
        add(READS + reader as usize, 1);
        (p.system as u64 + (at - a), p.system, p.used)
    };
    if eviction::is_probe() {
        eviction::on_layer_read(piece_sys, piece_used.max(len as usize), eviction::LayerTag::from_reader(reader));
    }
    Some(sys)
}

/// Shaders were declared to write `[address, address + len)`, piece
/// addresses (`Shadow::gpu_writes`): the piece is the GPU's from now on.
/// Counted by asker, kind and bind.
#[track_caller]
pub(crate) fn gpu_written(address: u64, len: u64) {
    if cfg!(not(feature = "diagnostics")) && holds(address, 1) && probe_written(address) == Some(true) {
        return;
    }
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    let Some(a) = s.at(address).map(|(a, _)| *a) else {
        add(WRITES_NO_PIECE, 1);
        return;
    };
    let Some(p) = s.pieces.get_mut(&a) else { return };
    if !p.written {
        probe_mark_written(a, p.len, true);
        p.written = true;
    }
    #[cfg(feature = "diagnostics")]
    {
        WRITERS.note(std::panic::Location::caller(), 1);
        add(WRITES + p.kind as usize, 1);
        add(WRITE_BYTES, len);
        let bind = p.bind;
        drop(g);
        let mut binds = WRITE_BINDS.lock().unwrap_or_else(|e| e.into_inner());
        *binds.entry(bind).or_default() += 1;
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = len;
}

/// A write the layer would make itself at a piece's address.
#[derive(Clone, Copy)]
pub(crate) enum Refused {
    /// The ray-tracing post-build size (`crate::rt`).
    PostBuild = 0,
    /// A list's write of a value (`crate::list` `defer_write_on`).
    ListWrite = 1,
    /// A title copy made in memory, to or from a piece (`crate::host`
    /// `copy_mapped`).
    TitleCopy = 2,
}

const REFUSALS: [&str; 3] = ["post-build sizes", "list writes", "title copies in memory"];

/// A write at a piece's address is refused: counted, the first of each
/// kind said.
pub(crate) fn refused(what: Refused, at: u64, len: u64) {
    add(REFUSED_WRITES + what as usize, 1);
    static SAID: [std::sync::Once; 3] = [const { std::sync::Once::new() }; 3];
    SAID[what as usize].call_once(|| {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            len,
            "pieces: a write of the layer's own at a piece's address is refused ({}; said once per kind, counted)",
            REFUSALS[what as usize]
        )
    });
}

/// A write of ours into title memory the layer makes for the card's work.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
pub(crate) enum Ours {
    /// A list's bottom-of-pipe write (`crate::queue`).
    BottomOfPipe = 0,
    /// A title copy carried out in memory (`crate::host` `copy_mapped`).
    TitleCopy = 1,
}

/// Diagnostics: a write of ours into `[at, at + len)` that meets a live
/// piece's system copy is counted (none expected: the piece does not see
/// it).
#[cfg(feature = "diagnostics")]
pub(crate) fn ours(at: usize, len: usize, kind: Ours) {
    if RANGE[1].load(Relaxed) == 0 || !crate::pager::in_arena(at, len.max(1)) {
        return;
    }
    let meets = state().as_ref().is_some_and(|s| !s.meeting(at, at + len.max(1)).is_empty());
    if meets {
        add(OURS + kind as usize, 1);
    }
}

/// The compute graph's source object `object` (`gbuf_uav_alias_slot_create_q`,
/// replaced by the front end) asks for `size` bytes over its buffer: its
/// piece's address, the memory the title's new buffer is made at. None
/// (counted) for a source with no piece; a size past the piece's end is
/// counted and the piece's address given.
pub fn alias_source(object: usize, size: u64) -> Option<u64> {
    if RANGE[1].load(Relaxed) == 0 {
        return None;
    }
    let g = state();
    let s = g.as_ref()?;
    let Some(&address) = s.by_object.get(&object) else {
        add(ALIAS_NO_PIECE, 1);
        return None;
    };
    if s.at(address).is_some_and(|(a, p)| address - a + size > p.len) {
        add(ALIAS_PAST_END, 1);
    }
    Some(address)
}

/// Diagnostics: the ray-tracing input reads the 32 bytes before the vertex
/// buffer at `vb` from `header` (`crate::rt`): counted when `vb` is a
/// piece's and the header lies outside that piece (the format's header is
/// shorter than the input reads).
pub(crate) fn header(header: u64, vb: u64) {
    if !holds(vb, 1) {
        return;
    }
    let g = state();
    let Some(s) = g.as_ref() else { return };
    let same = match (s.at(header), s.at(vb)) {
        (Some((a, _)), Some((b, _))) => a == b,
        _ => false,
    };
    if !same {
        add(HEADER_OUTSIDE, 1);
    }
}

// ---- counts (diagnostics) ----

mod at {
    pub(super) const MADE: usize = 0; // by kind, 3
    pub(super) const MADE_BYTES: usize = 3;
    #[cfg(feature = "diagnostics")]
    pub(super) const MADE_US: usize = 4;
    pub(super) const OVER_LIVE: usize = 5;
    pub(super) const REFUSED: usize = 6;
    pub(super) const NO_SLOT: usize = 7;
    pub(super) const NO_BUFFER: usize = 8;
    pub(super) const LARGE_MADE: usize = 9;
    pub(super) const OWN_MADE: usize = 10;
    pub(super) const RELEASED: usize = 11;
    pub(super) const SETTLED: usize = 12;
    pub(super) const FILLS: usize = 13;
    pub(super) const FILL_BYTES: usize = 14;
    pub(super) const FILLS_NO_PIECE: usize = 15;
    #[cfg(feature = "diagnostics")]
    pub(super) const FILLED_BOUND: usize = 16;
    pub(super) const NO_UPLOAD: usize = 17;
    pub(super) const UNREADABLE: usize = 18;
    pub(super) const WAITS: usize = 19;
    pub(super) const WAIT_TIMEOUTS: usize = 20;
    pub(super) const READS: usize = 21; // by reader, 6
    pub(super) const READS_WRITTEN: usize = 27; // by reader, 6
    pub(super) const READ_NO_PIECE: usize = 33;
    #[cfg(feature = "diagnostics")]
    pub(super) const WRITES: usize = 34; // by kind, 3
    #[cfg(feature = "diagnostics")]
    pub(super) const WRITE_BYTES: usize = 37;
    pub(super) const WRITES_NO_PIECE: usize = 38;
    pub(super) const REFUSED_WRITES: usize = 39; // by kind, 3
    #[cfg(feature = "diagnostics")]
    pub(super) const OURS: usize = 42; // by kind, 2
    pub(super) const ALIAS_NO_PIECE: usize = 44;
    pub(super) const ALIAS_PAST_END: usize = 45;
    pub(super) const HEADER_OUTSIDE: usize = 46;
    #[cfg(feature = "diagnostics")]
    pub(super) const VERTEX_CONSTANT: usize = 47;
    pub(super) const UPLOADED: usize = 48;
    pub(super) const UPLOADED_BYTES: usize = 49;
    pub(super) const REMADE: usize = 50;
    pub(super) const OVER_BYTES: usize = 51;
    pub(super) const ENDED: usize = 52;
    pub(super) const ENDED_NO_PIECE: usize = 53;
    pub(super) const COPY_WAITS: usize = 54;
    pub(super) const RECTS_GONE: usize = 55;
    pub(super) const COUNTS: usize = 56;
}
use at::*;

static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

#[inline]
fn add(i: usize, n: u64) {
    #[cfg(feature = "diagnostics")]
    FRAME[i].fetch_add(n, Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (i, n, &FRAME);
}

/// The copy queue was told to wait for tile mappings of the pieces'
/// buffers before a submission's copies (`Host::copies_behind_tiles`).
pub(crate) fn copies_waited() {
    add(COPY_WAITS, 1);
}

/// The rectangle expansion found a piece's system copy gone at submission
/// (`crate::draw`): its vertices were zeroed.
pub(crate) fn rects_gone() {
    add(RECTS_GONE, 1);
}

/// The copies a submission sent up (`Host::pieces_send`).
pub(crate) fn sent(copies: &[crate::host::CopyUp]) {
    add(UPLOADED, copies.len() as u64);
    add(UPLOADED_BYTES, copies.iter().map(|c| c.len).sum());
}

/// Counts by where in our code they were asked: the place (a `&'static
/// Location` as an address, 0 while free) and its count. No lock.
#[cfg(feature = "diagnostics")]
struct Askers([(AtomicUsize, AtomicU64); 32]);

#[cfg(feature = "diagnostics")]
impl Askers {
    const fn new() -> Askers {
        Askers([const { (AtomicUsize::new(0), AtomicU64::new(0)) }; 32])
    }

    fn note(&self, at: &'static std::panic::Location<'static>, n: u64) {
        let key = std::ptr::from_ref(at) as usize;
        for slot in &self.0 {
            let held = slot.0.load(Relaxed);
            let ours = held == key
                || (held == 0 && slot.0.compare_exchange(0, key, Relaxed, Relaxed).map_or_else(|now| now == key, |_| true));
            if ours {
                slot.1.fetch_add(n, Relaxed);
                return;
            }
        }
    }

    /// The counts since the last take, largest first, as "where n".
    fn take(&self, frames: f64) -> (f64, String) {
        let mut v: Vec<(String, u64)> = self
            .0
            .iter()
            .filter_map(|slot| {
                let (key, n) = (slot.0.load(Relaxed), slot.1.swap(0, Relaxed));
                // SAFETY: a key is the address of the `&'static Location` it was stored from.
                (key != 0 && n > 0).then(|| (unsafe { &*(key as *const std::panic::Location<'static>) }.to_string(), n))
            })
            .collect();
        v.sort_by(|x, y| y.1.cmp(&x.1));
        let all = v.iter().map(|a| a.1).sum::<u64>() as f64 / frames;
        let named = v.iter().take(8).map(|(at, n)| format!("{at} {:.1}", *n as f64 / frames)).collect::<Vec<_>>().join(", ");
        (all, named)
    }
}

#[cfg(feature = "diagnostics")]
static ANSWERED: Askers = Askers::new();
#[cfg(feature = "diagnostics")]
static ARENA_ASKERS: Askers = Askers::new();
#[cfg(feature = "diagnostics")]
static WRITERS: Askers = Askers::new();
/// The first 64 KiB blocks of the arena asked for with no piece since the
/// last line.
#[cfg(feature = "diagnostics")]
static FIRST_ARENA: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// Pieces made by bind bit, since the last line.
#[cfg(feature = "diagnostics")]
static BIND_BITS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
/// Shader writes declared by the piece's bind, since the last line.
#[cfg(feature = "diagnostics")]
static WRITE_BINDS: Mutex<BTreeMap<u16, u64>> = Mutex::new(BTreeMap::new());
/// The classes of the pieces of kind "other" seen, each named once.
#[cfg(feature = "diagnostics")]
static OTHER_CLASSES: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Diagnostics, since the start: buffer objects made over bytes of a live
/// piece, by whether the bytes are the first object's exactly or only meet
/// them, and by whether the first object's header is still as it was made.
#[cfg(feature = "diagnostics")]
static OVER: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// The first of them, named.
#[cfg(feature = "diagnostics")]
static OVER_NAMED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Diagnostics: buffer object `object` is made over bytes of the live
/// piece `old` at `address`: counted by what the two are, the first 24
/// named with the title's chain at the second making. A live piece's
/// object was not ended by the title (`ended`); whether it is still there
/// is read from its header: its memory (+0x18) the piece's system copy
/// and, unless it is a constant buffer (whose +0x38 is a view record), its
/// +0x38 the piece's address. A header that changed is a placed object
/// whose chunk was used again with no end.
#[cfg(feature = "diagnostics")]
#[allow(clippy::too_many_arguments)]
fn made_over(address: u64, old: &Piece, made: u64, object: usize, vtable: usize, system: usize, len: usize, bind: u16) {
    let word = |at: usize| {
        let mut held = [0u8; 8];
        crate::host::read_title((old.object + at) as *const u8, &mut held).then(|| u64::from_le_bytes(held))
    };
    let as_made = word(0x18) == Some(old.system as u64) && (old.bind & 4 != 0 || word(0x38) == Some(address));
    let same_bytes = old.system == system && old.used == len;
    let case = usize::from(!same_bytes) * 2 + usize::from(!as_made);
    OVER[case].fetch_add(1, Relaxed);
    static NAMED: AtomicU64 = AtomicU64::new(0);
    if NAMED.fetch_add(1, Relaxed) < 24 {
        OVER_NAMED.lock().unwrap_or_else(|e| e.into_inner()).push(format!(
            "first: object {:#x} {:?} bind {:#x} memory {:#x}+{:#x} made {} makings ago, its header {}; second: \
             object {object:#x} {:?} bind {bind:#x} memory {system:#x}+{len:#x}; by {}",
            old.object,
            old.kind,
            old.bind,
            old.system,
            old.used,
            made.saturating_sub(old.id),
            if as_made { "as it was made" } else { "changed" },
            kind_of(vtable),
            crate::writers::chain_text(&crate::writers::title_chain()),
        ));
    }
}

/// Diagnostics: a piece made with bind `bind`: counted by bit; one with a
/// vertex or index bit and the constant-buffer bit (its +0x38 a record,
/// which the rewritten loads would bind as an address) is named once; a
/// class of kind "other" is named once.
#[cfg(feature = "diagnostics")]
fn made_bind(bind: u16, kind: Kind, vtable: usize) {
    for (bit, n) in BIND_BITS.iter().enumerate() {
        if bind >> bit & 1 != 0 {
            n.fetch_add(1, Relaxed);
        }
    }
    if bind & 3 != 0 && bind & 4 != 0 {
        add(VERTEX_CONSTANT, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                bind = format_args!("{bind:#x}"),
                vtable = format_args!("{vtable:#x}"),
                "pieces: a buffer with a vertex or index bind and the constant-buffer bit has a piece; its +0x38 is a \
                 view record, which the root view loads take for an address (said once; counted)"
            )
        });
    }
    if kind == Kind::Other {
        let mut seen = OTHER_CLASSES.lock().unwrap_or_else(|e| e.into_inner());
        if !seen.contains(&vtable) {
            seen.push(vtable);
            tracing::debug!(
                vtable = format_args!("{vtable:#x}"),
                bind = format_args!("{bind:#x}"),
                "pieces: a piece of a buffer object of another class than placed buffers and vertex buffers (said once \
                 per class)"
            );
        }
    }
}

/// The frame lines (diagnostics), with the range open.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if RANGE[1].load(Relaxed) == 0 {
        return;
    }
    let c: [u64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed));
    let per = |i: usize| c[i] as f64 / frames;
    let mb = |i: usize| c[i] as f64 / 1e6 / frames;
    let (live, live_bytes, large, own, resting, waiting) = state().as_ref().map_or((0, 0, 0, 0, 0, 0), |s| {
        (
            s.pieces.len(),
            s.pieces.values().map(|p| p.len).sum::<u64>(),
            s.buffers.values().filter(|b| b.free.is_some()).count(),
            s.buffers.values().filter(|b| b.free.is_none()).count(),
            s.resting.len(),
            s.bytes,
        )
    });
    tracing::debug!(
        "  pieces per frame: made {:.2} placed, {:.2} vertex copies, {:.2} other ({:.2} MB, {:.2} ms on the making \
         threads); vertex copies' fills {:.2} ({:.3} MB), fills with no piece {:.2}; copies sent up {:.2} ({:.2} MB); \
         released by the allocator {:.2}, at their object's end {:.2} (ends of objects in the arena with no piece \
         {:.2}), at their object's making again {:.2}; spaces free again once the submissions started at their \
         release finished {:.2}; buffer objects made over bytes a live piece has {:.2} ({:.3} MB of such bytes); large \
         buffers made {:.3}, own buffers made {:.3}; now \
         {live} pieces ({} MB), {large} large buffers, {own} own buffers, {resting} spaces waiting, {:.1} MB up \
         waiting; refused (served from title memory) {}: no slot {}, no buffer {}; upload memory refused {}, reads \
         not all there {}, waits for upload memory {:.2} ({:.2} gave up after 1 s)",
        per(MADE),
        per(MADE + 1),
        per(MADE + 2),
        mb(MADE_BYTES),
        c[MADE_US] as f64 / 1e3 / frames,
        per(FILLS),
        mb(FILL_BYTES),
        per(FILLS_NO_PIECE),
        per(UPLOADED),
        mb(UPLOADED_BYTES),
        per(RELEASED),
        per(ENDED),
        per(ENDED_NO_PIECE),
        per(REMADE),
        per(SETTLED),
        per(OVER_LIVE),
        mb(OVER_BYTES),
        per(LARGE_MADE),
        per(OWN_MADE),
        live_bytes >> 20,
        waiting as f64 / 1e6,
        c[REFUSED],
        c[NO_SLOT],
        c[NO_BUFFER],
        c[NO_UPLOAD],
        c[UNREADABLE],
        per(WAITS),
        per(WAIT_TIMEOUTS),
    );
    let n = crate::sparse::counts(crate::sparse::Class::Geometry);
    let mib = |b: u64| b as f64 / (1 << 20) as f64;
    // What the live pieces would hold with memory in steps of each size:
    // the steps any piece lies on (the pieces are in address order).
    const STEPS: [u64; 4] = [64 << 10, 256 << 10, 1 << 20, 4 << 20];
    let on_steps: [u64; 4] = state().as_ref().map_or([0; 4], |s| {
        let mut held = [0u64; 4];
        let mut next = [0u64; 4];
        for (&address, p) in &s.pieces {
            for (i, step) in STEPS.iter().enumerate() {
                let first = (address / step).max(next[i]);
                let end = (address + p.len).div_ceil(*step);
                if end > first {
                    held[i] += (end - first) * step;
                    next[i] = end;
                }
            }
        }
        held
    });
    tracing::debug!(
        "  pieces, the large buffers as reserved buffers with memory where pieces lie (tiled resources tier {}; from \
         tier 2): {} alive ({:.0} MB reserved, {:.1} MB with memory in {} chunks mapped); per frame: chunks mapped \
         {:.2}, unmapped {:.2}, the copy queue told to wait for mappings {:.2}; since the start: pieces refused for \
         want of a chunk's memory {} (expected 0), large buffers made whole instead {}; the live pieces lie on {:.0} \
         MB in steps of 64 KiB, {:.0} of 256 KiB, {:.0} of 1 MiB, {:.0} of 4 MiB (own buffers with them)",
        n.tier,
        n.buffers,
        mib(n.reserved),
        mib(n.held),
        n.mapped,
        n.maps as f64 / frames,
        n.unmaps as f64 / frames,
        per(COPY_WAITS),
        n.refused,
        n.whole,
        mib(on_steps[0]),
        mib(on_steps[1]),
        mib(on_steps[2]),
        mib(on_steps[3]),
    );
    let (answered, answerers) = ANSWERED.take(frames);
    let (arena, arena_askers) = ARENA_ASKERS.take(frames);
    let first: Vec<u64> = std::mem::take(&mut *FIRST_ARENA.lock().unwrap_or_else(|e| e.into_inner()));
    tracing::debug!(
        "  pieces per frame, lookups answered from pieces {answered:.0} ({answerers}; a bind kept by a draw's memo or \
         a staged view asks once); arena addresses with no piece \
         answered as title memory {arena:.1} ({arena_askers}; the first blocks: {})",
        first.iter().map(|b| format!("{:#x}", b << 16)).collect::<Vec<_>>().join(", "),
    );
    let (writes, writers) = WRITERS.take(frames);
    let binds: BTreeMap<u16, u64> = std::mem::take(&mut *WRITE_BINDS.lock().unwrap_or_else(|e| e.into_inner()));
    tracing::debug!(
        "  pieces per frame, shader writes declared into pieces {writes:.2} ({writers}; {:.2} MB), by kind {}, by bind \
         {}; into the range with no piece {:.2}",
        mb(WRITE_BYTES),
        KINDS.iter().enumerate().map(|(i, k)| format!("{k} {:.2}", per(WRITES + i))).collect::<Vec<_>>().join(", "),
        binds.iter().map(|(b, n)| format!("{b:#x} {:.2}", *n as f64 / frames)).collect::<Vec<_>>().join(", "),
        per(WRITES_NO_PIECE),
    );
    tracing::debug!(
        "  pieces per frame, the layer's reads at a piece's address, from its system copy: {}; of pieces a program was \
         declared to write (the card's bytes differ): {}; at an address of the range with no piece {:.2}; rectangles \
         whose system copy was gone at submission (not drawn) {:.2}; writes of ours refused (expected 0): {}; \
         writes of ours into a live piece's system copy (expected 0): bottom-of-pipe \
         {:.2}, title copies {:.2}",
        READERS.iter().enumerate().map(|(i, r)| format!("{r} {:.2}", per(READS + i))).collect::<Vec<_>>().join(", "),
        READERS
            .iter()
            .enumerate()
            .map(|(i, r)| format!("{r} {:.2}", per(READS_WRITTEN + i)))
            .collect::<Vec<_>>()
            .join(", "),
        per(READ_NO_PIECE),
        per(RECTS_GONE),
        REFUSALS.iter().enumerate().map(|(i, r)| format!("{r} {:.2}", per(REFUSED_WRITES + i))).collect::<Vec<_>>().join(", "),
        per(OURS),
        per(OURS + 1),
    );
    let bits: Vec<String> = BIND_BITS
        .iter()
        .enumerate()
        .filter_map(|(bit, n)| {
            let n = n.swap(0, Relaxed);
            (n > 0).then(|| format!("{:#x} {:.2}", 1u32 << bit, n as f64 / frames))
        })
        .collect();
    tracing::debug!(
        "  pieces per frame, the title's premises: pieces made by bind bit {}; with a vertex or index bit and the \
         constant-buffer bit {:.2} (expected 0); vertex copies filled again after a lookup answered from them {:.2} (expected 0); \
         ray-tracing vertex headers outside the vertex buffer's piece {:.2}; compute graph sources with no piece \
         {:.2}, asking past their piece's end {:.2}",
        if bits.is_empty() { "none".to_owned() } else { bits.join(", ") },
        per(VERTEX_CONSTANT),
        per(FILLED_BOUND),
        per(HEADER_OUTSIDE),
        per(ALIAS_NO_PIECE),
        per(ALIAS_PAST_END),
    );
    let over: Vec<u64> = OVER.iter().map(|n| n.load(Relaxed)).collect();
    if over.iter().any(|&n| n > 0) {
        tracing::debug!(
            "  pieces, buffer objects made over bytes of a live piece since the start: over the same bytes, the first \
             object's header as it was made {}, changed {}; over other bytes that meet them, as it was made {}, \
             changed {}",
            over[0],
            over[1],
            over[2],
            over[3],
        );
        for line in std::mem::take(&mut *OVER_NAMED.lock().unwrap_or_else(|e| e.into_inner())).iter() {
            tracing::debug!("  pieces, a buffer object made over bytes of a live piece: {line}");
        }
    }
}

#[cfg(test)]
mod shadow_table_tests {
    use super::*;
    use std::cell::RefCell;

    fn value<T>(table: &PieceShadowTable<T>, slot: u32, tls: &RefCell<PieceShadowCache<T>>) -> Arc<T> {
        Arc::clone(table.lookup(slot, tls).unwrap().owner())
    }

    #[test]
    fn sparse_large_slots_hit_tls_and_unrelated_changes_keep_the_hit() {
        let table = PieceShadowTable::new();
        drop(table.reset(4));
        let tls = RefCell::new(PieceShadowCache::new());
        let sparse = Arc::new(111);
        drop(table.set_range_with(0, 1, sparse.clone(), || {}));
        assert_eq!(*value(&table, 0, &tls), 111);
        assert_eq!(Arc::strong_count(&sparse), 1 + LANES);

        drop(table.set_range_with(2, 1, Arc::new(222), || {}));
        let _writer = table.write();
        // A miss would need the lock held above.
        assert_eq!(*value(&table, 0, &tls), 111);
    }

    #[test]
    fn direct_mapped_collisions_check_the_full_slot_tag() {
        let table = PieceShadowTable::new();
        let alias = SHADOW_CACHE_SLOTS as u32;
        drop(table.reset(alias as usize + 1));
        drop(table.set_range_with(0, 1, Arc::new(10), || {}));
        drop(table.set_range_with(alias, 1, Arc::new(20), || {}));
        let tls = RefCell::new(PieceShadowCache::new());
        assert_eq!(*value(&table, 0, &tls), 10);
        assert_eq!(*value(&table, alias, &tls), 20);
        assert_eq!(*value(&table, 0, &tls), 10);

        let empty_alias = 2 * alias;
        assert!(table.lookup(empty_alias, &tls).is_none());
        {
            let _writer = table.write();
            assert!(table.lookup(empty_alias, &tls).is_none());
        }
        assert_eq!(*value(&table, alias, &tls), 20);
    }

    #[test]
    fn detached_transient_is_never_used_for_a_recycled_slot() {
        let table = PieceShadowTable::new();
        drop(table.reset(1));
        let old = Arc::new(10);
        drop(table.set_range_with(0, 1, old.clone(), || {}));
        let tls = RefCell::new(PieceShadowCache::new());
        assert!(Arc::ptr_eq(&value(&table, 0, &tls), &old));

        let detached = table.detach_locked(&mut table.write(), 0, 1);
        drop(detached);
        assert!(table.lookup(0, &tls).is_none());
        let new = Arc::new(20);
        drop(table.set_range_with(0, 1, new.clone(), || {}));
        assert!(Arc::ptr_eq(&value(&table, 0, &tls), &new));
    }

    #[test]
    fn replacement_does_not_pin_tls_on_a_parked_thread() {
        let table = PieceShadowTable::new();
        drop(table.reset(2));
        let old = Arc::new(11);
        drop(table.set_range_with(0, 1, old.clone(), || {}));
        let parked = std::sync::Barrier::new(2);
        let replaced = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let tls = RefCell::new(PieceShadowCache::new());
                assert_eq!(*value(&table, 0, &tls), 11);
                assert!(table.lookup(1, &tls).is_none());
                parked.wait();
                replaced.wait();
                assert_eq!(*value(&table, 0, &tls), 22);
                assert_eq!(*value(&table, 1, &tls), 22);
            });
            parked.wait();
            let displaced = table.set_range_with(0, 2, Arc::new(22), || {});
            assert_eq!(Arc::strong_count(&old), 1 + LANES, "local and displaced owners only");
            drop(displaced);
            assert_eq!(Arc::strong_count(&old), 1);
            replaced.wait();
        });
    }

    #[test]
    fn overlapping_reader_owns_its_answer_until_it_releases_it() {
        let table = PieceShadowTable::new();
        drop(table.reset(1));
        let old = Arc::new(11);
        drop(table.set_range_with(0, 1, old.clone(), || {}));
        let obtained = std::sync::Barrier::new(2);
        let revoked = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let tls = RefCell::new(PieceShadowCache::new());
                drop(table.lookup(0, &tls));
                let held = table.lookup(0, &tls).unwrap();
                obtained.wait();
                revoked.wait();
                assert_eq!(**held.owner(), 11);
                assert_eq!(*value(&table, 0, &tls), 22);
            });
            obtained.wait();
            drop(table.set_range_with(0, 1, Arc::new(22), || {}));
            assert_eq!(Arc::strong_count(&old), 2);
            revoked.wait();
        });
        assert_eq!(Arc::strong_count(&old), 1);
    }

    #[test]
    fn exhausted_revision_cannot_reuse_a_cached_answer() {
        let table = PieceShadowTable::new();
        drop(table.reset(1));
        let tls = RefCell::new(PieceShadowCache::new());
        table.revision(0).unwrap().store(u64::MAX - 2, Ordering::Relaxed);
        drop(table.set_range_with(0, 1, Arc::new(11), || {}));
        drop(table.lookup(0, &tls).unwrap());
        drop(table.set_range_with(0, 1, Arc::new(22), || {}));
        assert_eq!(table.revision(0).unwrap().load(Ordering::Acquire), u64::MAX);
        assert_eq!(*value(&table, 0, &tls), 22);
    }

    #[test]
    fn expired_weak_cache_hit_falls_back_to_the_table() {
        let table = PieceShadowTable::new();
        drop(table.reset(1));
        drop(table.set_range_with(0, 1, Arc::new(20), || {}));
        let mut cache = PieceShadowCache::new();
        let expired = Arc::downgrade(&Arc::new(Lane { owner: Arc::new(10) }));
        cache.slots[0] = Some(CachedShadowSlot { slot: 0, stamp: table.stamp(0).unwrap(), lane: Some(expired) });
        let tls = RefCell::new(cache);
        assert_eq!(*value(&table, 0, &tls), 20);
    }

    #[test]
    fn reset_has_a_new_arena_stamp_and_tls_reentry_uses_the_table() {
        let table = PieceShadowTable::new();
        drop(table.reset(1));
        drop(table.set_range_with(0, 1, Arc::new(20), || {}));
        let tls = RefCell::new(PieceShadowCache::new());
        assert_eq!(*value(&table, 0, &tls), 20);
        drop(table.reset(1));
        assert!(table.lookup(0, &tls).is_none());
        drop(table.set_range_with(0, 1, Arc::new(40), || {}));
        let _held = tls.borrow_mut();
        assert_eq!(*value(&table, 0, &tls), 40);
    }

    #[test]
    fn detach_and_reset_never_drop_under_write_lock() {
        struct DropChecksUnlocked {
            table: Arc<PieceShadowTable<DropChecksUnlocked>>,
            dropped_unlocked: Arc<AtomicBool>,
        }
        impl Drop for DropChecksUnlocked {
            fn drop(&mut self) {
                assert!(
                    self.table.slots.try_write().is_ok(),
                    "Shadow must never drop while SHADOWS.write() is held"
                );
                self.dropped_unlocked.store(true, Ordering::Release);
            }
        }

        let table = Arc::new(PieceShadowTable::<DropChecksUnlocked>::new());
        let _ = table.reset(2);
        let dropped_unlocked = Arc::new(AtomicBool::new(false));
        let item = Arc::new(DropChecksUnlocked {
            table: Arc::clone(&table),
            dropped_unlocked: Arc::clone(&dropped_unlocked),
        });
        let _ = table.set_range_with(0, 1, item, || {});

        let detached = {
            let mut guard = table.write();
            table.detach_locked(&mut guard, 0, 1)
        };
        assert!(!dropped_unlocked.load(Ordering::Acquire));
        drop(detached);
        assert!(dropped_unlocked.load(Ordering::Acquire));
    }

    #[test]
    fn eight_threads_borrow_one_shadow_through_eight_owners() {
        let table = PieceShadowTable::new();
        drop(table.reset(1));
        let shadow = Arc::new(7);
        drop(table.set_range_with(0, 1, shadow.clone(), || {}));
        let together = std::sync::Barrier::new(LANES + 1);
        let answers = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for at in 0..LANES {
                let (table, together, answers) = (&table, &together, &answers);
                scope.spawn(move || {
                    LANE.set(at);
                    let tls = RefCell::new(PieceShadowCache::new());
                    drop(table.lookup(0, &tls));
                    let held = table.lookup(0, &tls).unwrap();
                    together.wait();
                    let counted = Arc::strong_count(&held);
                    together.wait();
                    answers.lock().unwrap().push((Arc::as_ptr(&held) as usize, Arc::as_ptr(held.owner()) as usize, counted));
                });
            }
            together.wait();
            let counted = Arc::strong_count(&shadow);
            together.wait();
            assert_eq!(counted, 1 + LANES, "borrowed answers leave the canonical count alone");
        });
        let answers = answers.into_inner().unwrap();
        let outer: std::collections::BTreeSet<_> = answers.iter().map(|(lane, ..)| lane).collect();
        assert_eq!(outer.len(), LANES);
        assert!(outer.iter().all(|lane| **lane % 64 == 0));
        assert!(answers.iter().all(|(_, inner, counted)| (*inner, *counted) == (Arc::as_ptr(&shadow) as usize, 2)));
    }

    #[test]
    fn a_thread_keeps_its_lane_and_new_threads_take_turns() {
        let lanes: Vec<_> = (0..4 * LANES).map(|_| {
            std::thread::spawn(|| {
                let (lane, allocations) = crate::pacing::counting::allocations(thread_lane);
                assert_eq!(allocations, 0);
                assert!((0..100).all(|_| thread_lane() == lane));
                lane
            }).join().unwrap()
        }).collect();
        assert!((0..LANES).all(|lane| lanes.contains(&lane)), "{lanes:?}");
    }

    #[test]
    fn slots_of_one_buffer_share_its_lanes_and_warm_answers_allocate_nothing() {
        let table = PieceShadowTable::new();
        drop(table.reset(4));
        let shadow = Arc::new(7);
        drop(table.set_range_with(0, 4, shadow.clone(), || {}));
        assert_eq!(Arc::strong_count(&shadow), 1 + LANES);
        let tls = RefCell::new(PieceShadowCache::new());
        let first = table.lookup(0, &tls).unwrap();
        for slot in 1..4 {
            assert!(Arc::ptr_eq(&table.lookup(slot, &tls).unwrap(), &first));
        }
        let ((), allocations) = crate::pacing::counting::allocations(|| {
            for slot in 0..400 {
                assert_eq!(**table.lookup(slot % 4, &tls).unwrap().owner(), 7);
            }
        });
        assert_eq!(allocations, 0);
    }

    #[test]
    fn a_replacement_during_lookups_never_answers_with_the_shadow_it_displaced() {
        let table = PieceShadowTable::new();
        drop(table.reset(1));
        drop(table.set_range_with(0, 1, Arc::new(0u64), || {}));
        let published = AtomicU64::new(0);
        let done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let tls = RefCell::new(PieceShadowCache::new());
                    while !done.load(Ordering::Acquire) {
                        let least = published.load(Ordering::Acquire);
                        let lane = table.lookup(0, &tls).unwrap();
                        assert!(**lane.owner() >= least);
                    }
                });
            }
            for next in 1..=20_000 {
                let displaced = table.set_range_with(0, 1, Arc::new(next), || {});
                published.store(next, Ordering::Release);
                drop(displaced);
            }
            done.store(true, Ordering::Release);
        });
    }

    #[test]
    fn a_replacement_between_the_upgrade_and_its_recheck_answers_with_the_new_shadow() {
        let table = Arc::new(PieceShadowTable::new());
        drop(table.reset(1));
        drop(table.set_range_with(0, 1, Arc::new(1), || {}));
        let tls = RefCell::new(PieceShadowCache::new());
        assert_eq!(*value(&table, 0, &tls), 1);
        let replaced = Arc::clone(&table);
        BEFORE_RECHECK.set(Some(Box::new(move || drop(replaced.set_range_with(0, 1, Arc::new(2), || {})))));
        assert_eq!(*value(&table, 0, &tls), 2);
        let detached = Arc::clone(&table);
        BEFORE_RECHECK.set(Some(Box::new(move || drop(detached.detach_locked(&mut detached.write(), 0, 1)))));
        assert!(table.lookup(0, &tls).is_none());
    }

    #[test]
    fn a_displaced_shadow_is_dropped_once_by_its_last_borrower() {
        struct Dropped<'a>(&'a AtomicUsize);
        impl Drop for Dropped<'_> {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::AcqRel);
            }
        }
        let drops = AtomicUsize::new(0);
        let table = PieceShadowTable::new();
        drop(table.reset(2));
        drop(table.set_range_with(0, 2, Arc::new(Dropped(&drops)), || {}));
        let tls = RefCell::new(PieceShadowCache::new());
        let held = table.lookup(0, &tls).unwrap();
        let displaced = table.set_range_with(0, 2, Arc::new(Dropped(&drops)), || {
            assert_eq!(drops.load(Ordering::Acquire), 0);
        });
        assert_eq!(displaced.len(), 2);
        drop(displaced);
        assert_eq!(drops.load(Ordering::Acquire), 0, "the borrower's lane still owns it");
        drop(held);
        assert_eq!(drops.load(Ordering::Acquire), 1);
        let reset = table.reset(2);
        assert_eq!(drops.load(Ordering::Acquire), 1);
        drop(reset);
        assert_eq!(drops.load(Ordering::Acquire), 2);
        assert!(table.lookup(0, &tls).is_none());
        drop((table, tls));
        assert_eq!(drops.load(Ordering::Acquire), 2);
    }

    #[test]
    fn a_cached_absence_ends_when_the_slot_is_filled() {
        let table = PieceShadowTable::new();
        drop(table.reset(1));
        let tls = RefCell::new(PieceShadowCache::new());
        assert!(table.lookup(0, &tls).is_none());
        {
            let _writer = table.write();
            assert!(table.lookup(0, &tls).is_none());
        }
        drop(table.set_range_with(0, 1, Arc::new(5), || {}));
        assert_eq!(*value(&table, 0, &tls), 5);
        drop(table.detach_locked(&mut table.write(), 0, 1));
        assert!(table.lookup(0, &tls).is_none());
    }

    #[test]
    fn an_owner_taken_from_a_borrowed_answer_is_the_canonical_one() {
        let resource = super::whole_reclaim_tests::resource();
        let shadow = Arc::new(Shadow::pieces(resource, LARGE, LARGE));
        let table = ShadowSlots::from_slots(vec![Some(ShadowSlot::new(lanes_of(shadow.clone())))]);
        let tls = RefCell::new(PieceShadowCache::new());
        let found = crate::shadow::Found::Lane(table.lookup(0, &tls).unwrap());
        assert!(Arc::ptr_eq(&found, &shadow));
        assert_eq!(Arc::strong_count(&shadow), 1 + LANES);
        let taken = ANSWERS.totals()[OWNER_TAKEN];
        let owner = found.shared();
        assert!(ANSWERS.totals()[OWNER_TAKEN] > taken);
        assert!(Arc::ptr_eq(&owner, &shadow));
        assert_eq!(Arc::strong_count(&shadow), 2 + LANES);
    }

    #[test]
    fn a_lane_that_ended_under_a_live_stamp_is_counted() {
        let table = PieceShadowTable::new();
        drop(table.reset(1));
        drop(table.set_range_with(0, 1, Arc::new(20), || {}));
        let mut cache = PieceShadowCache::new();
        let ended = Arc::downgrade(&Arc::new(Lane { owner: Arc::new(10) }));
        cache.slots[0] = Some(CachedShadowSlot { slot: 0, stamp: table.stamp(0).unwrap(), lane: Some(ended) });
        let before = ANSWERS.totals()[LANE_ENDED];
        assert_eq!(*value(&table, 0, &RefCell::new(cache)), 20);
        assert!(ANSWERS.totals()[LANE_ENDED] > before);
    }
}


/// Installs the `LARP_EVICT_PIECES=probe` vectored exception handler when probe
/// mode is enabled, ahead of `larp_loader::report_crashes()`.
pub fn arm_eviction() {
    eviction::arm();
}

/// Logs periodic `LARP_EVICT_PIECES` telemetry and flushes newly captured
/// distinct probe fault sites (called from `crate::shadow::memory_line`).
pub(crate) fn report_eviction() {
    eviction::report();
}

pub(crate) fn before_kernel_write(at: usize, len: usize) {
    if eviction::is_probe() {
        eviction::on_layer_read(at, len, eviction::LayerTag::KernelWrite);
    }
}

mod eviction {
    use std::ffi::c_void;
    use std::sync::atomic::{
        AtomicBool, AtomicPtr, AtomicU8, AtomicU16, AtomicU64, AtomicUsize,
        Ordering::{AcqRel, Acquire, Relaxed, Release},
    };
    use std::sync::{Mutex, OnceLock};

    use windows_sys::Win32::Foundation::{ERROR_NOT_LOCKED, GetLastError};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, PAGE_READWRITE,
        VirtualProtect, VirtualQuery, VirtualUnlock,
    };

    use super::{Kind, Piece, Reader, state};
    use crate::title_address::{NOT_TITLE, title_offset};

    pub(super) const EVICT_PAGE: usize = 4096;
    const REGION_SHIFT: usize = 22; // 4 MiB per L2 region (1024 x 4 KiB pages)
    const REGION_PAGES: usize = 1024;
    const L1_SLOTS: usize = 4096;
    const PROBE_FAULT_LOG_CAP: usize = 64;

    const STATE_NONE: u64 = 0;
    const STATE_ARMED: u64 = 1;
    const STATE_RESTORED: u64 = 2;
    const STATE_MASK: u64 = 3;
    const BIND_TALLY_CAP: usize = 64;
    const TOP_BINDS: usize = 6;

    const LAYER_TAG_VEH: u8 = LayerTag::Veh as u8;

    macro_rules! layer_tags {
        ($($reader:ident),+; $($other:ident),+) => {
            #[derive(Clone, Copy, PartialEq, Eq, Debug)]
            pub(super) enum LayerTag { Veh, $($reader,)+ $($other,)+ }

            impl LayerTag {
                pub(super) fn from_reader(r: Reader) -> Self {
                    match r { $(Reader::$reader => Self::$reader,)+ }
                }

                fn name_of(tag: u8) -> &'static str {
                    ["Unknown", $(stringify!($reader),)+ $(stringify!($other),)+]
                        .get(tag as usize).copied().unwrap_or("Unknown")
                }
            }
        };
    }
    layer_tags!(Fill, Constants, Rects, Header, PackedIndices, Map; OverlapMake, Filled, System, KernelWrite);

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(super) enum EvictMode {
        Probe,
        Trim,
    }

    impl EvictMode {
        fn label(self) -> &'static str {
            match self {
                Self::Probe => "probe",
                Self::Trim => "trim",
            }
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(super) struct KindMask(u8);

    impl KindMask {
        pub(super) const PLACED: Self = Self(1 << 0);
        pub(super) const VERTEX: Self = Self(1 << 1);
        pub(super) const OTHER: Self = Self(1 << 2);
        pub(super) const ALL: Self = Self(Self::PLACED.0 | Self::VERTEX.0 | Self::OTHER.0);

        pub(super) fn allows(self, kind: Kind) -> bool {
            let bit = 1u8 << (kind as u8);
            self.0 & bit != 0
        }

        fn label(self) -> String {
            if self == Self::ALL {
                return "all".to_owned();
            }
            let mut parts = Vec::with_capacity(3);
            for (bit, label) in [(Self::PLACED, "placed"), (Self::VERTEX, "vertex"), (Self::OTHER, "other")] {
                if self.0 & bit.0 != 0 { parts.push(label); }
            }
            parts.join(",")
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(super) struct EvictConfig {
        pub(super) mode: EvictMode,
        pub(super) kinds: KindMask,
    }

    impl EvictConfig {
        pub(super) fn allows_kind(self, kind: Kind) -> bool {
            self.kinds.allows(kind)
        }
    }

    pub(super) fn parse_evict_config(raw: Option<&str>) -> Option<EvictConfig> {
        let lower = raw.unwrap_or("trim:placed,vertex").trim().to_ascii_lowercase();
        let (mode, filter) = lower.split_once(':').unwrap_or((&lower, ""));
        let mode = match mode.trim() {
            "probe" => EvictMode::Probe,
            "trim" => EvictMode::Trim,
            _ => return None,
        };
        let kinds = if filter.trim().is_empty() {
            KindMask::ALL
        } else {
            let mut mask = 0;
            for token in filter.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                mask |= match token {
                    "all" => KindMask::ALL,
                    "placed" => KindMask::PLACED,
                    "vertex" | "vertex_copy" | "vertexcopy" => KindMask::VERTEX,
                    "other" => KindMask::OTHER,
                    _ => return None,
                }.0;
            }
            if mask == 0 { return None; }
            KindMask(mask)
        };
        Some(EvictConfig { mode, kinds })
    }

    pub(super) fn config() -> Option<EvictConfig> {
        static CFG: OnceLock<Option<EvictConfig>> = OnceLock::new();
        *CFG.get_or_init(|| {
            let raw = std::env::var("LARP_EVICT_PIECES").ok();
            let parsed = parse_evict_config(raw.as_deref());
            if let Some(cfg) = parsed {
                tracing::info!(
                    mode = cfg.mode.label(),
                    kinds = %cfg.kinds.label(),
                    "pieces: guest CPU page eviction enabled (LARP_EVICT_PIECES)"
                );
            } else if let Some(val) = raw.as_deref().map(str::trim).filter(|v| !v.is_empty())
                && !matches!(val.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
            {
                if val.to_ascii_lowercase().split(':').next().map(str::trim) == Some("discard") {
                    tracing::warn!(
                        value = val,
                        "pieces: LARP_EVICT_PIECES discard is disabled pending page-lifetime ownership (an unsettled \
                         overlapping VertexCopy or a later placed/other alias can still read the pages); staying off, \
                         use trim[:kinds] or probe[:kinds]"
                    );
                } else {
                    tracing::warn!(
                        value = val,
                        "pieces: unrecognized LARP_EVICT_PIECES value; staying off (expected probe[:kinds] | \
                         trim[:kinds]; kinds = placed,vertex,other,all)"
                    );
                }
            }
            parsed
        })
    }

    #[inline]
    pub(super) fn on() -> bool {
        config().is_some()
    }

    #[cfg(test)]
    static TEST_FORCE_PROBE: AtomicUsize = AtomicUsize::new(0);

    #[inline]
    pub(super) fn is_probe() -> bool {
        #[cfg(test)]
        if TEST_FORCE_PROBE.load(Acquire) != 0 {
            return true;
        }
        matches!(config(), Some(EvictConfig { mode: EvictMode::Probe, .. }))
    }

    /// Returns the strictly interior 4 KiB page-aligned range `[lo, hi)` contained
    /// wholly inside `[start, start + len)`, or `None` if no full 4 KiB page fits.
    /// Adjacent objects sharing a partial 4 KiB boundary page are never touched.
    #[inline]
    pub(super) fn interior_page_range(start: usize, len: usize) -> Option<(usize, usize)> {
        if start == 0 || len < EVICT_PAGE {
            return None;
        }
        let end = start.checked_add(len)?;
        let lo = start.checked_next_multiple_of(EVICT_PAGE)?;
        let hi = end & !(EVICT_PAGE - 1);
        (lo < hi).then_some((lo, hi))
    }

    /// Subtracts `excluded` intervals from `[lo, hi)` and returns the sorted,
    /// disjoint sub-intervals that remain.
    pub(super) fn subtract_ranges(lo: usize, hi: usize, excluded: &mut [(usize, usize)]) -> Vec<(usize, usize)> {
        if lo >= hi {
            return Vec::new();
        }
        if excluded.is_empty() {
            return vec![(lo, hi)];
        }
        excluded.sort_unstable();
        let mut out = Vec::new();
        let mut cur = lo;
        for &(a, b) in excluded.iter() {
            if b <= cur { continue; }
            if a >= hi { break; }
            if a > cur { out.push((cur, a)); }
            cur = cur.max(b);
            if cur >= hi { break; }
        }
        if cur < hi {
            out.push((cur, hi));
        }
        out
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(super) struct PendingEvict {
        pub(super) id: u64,
        pub(super) address: u64,
        pub(super) lo: usize,
        pub(super) hi: usize,
        pub(super) kind: Kind,
        pub(super) bind: u16,
        pub(super) size: usize,
    }

    pub(super) fn plan_candidate(
        cfg: EvictConfig,
        id: u64,
        address: u64,
        system: usize,
        used: usize,
        kind: Kind,
        bind: u16,
    ) -> Option<PendingEvict> {
        if !cfg.allows_kind(kind) {
            return None;
        }
        PendingEvict::new(id, address, system, used, kind, bind)
    }

    impl PendingEvict {
        fn new(id: u64, address: u64, system: usize, size: usize, kind: Kind, bind: u16) -> Option<Self> {
            let (lo, hi) = interior_page_range(system, size)?;
            Some(Self { id, address, lo, hi, kind, bind, size })
        }

        fn from_live(address: u64, p: &Piece) -> Option<Self> {
            if !p.evicted { return None; }
            Self::new(p.id, address, p.system, p.used, p.kind, p.bind)
        }
    }

    // ---- Lock-free 2-level probe page table (wait-free reads inside VEH) ----

    #[inline]
    fn pack_entry(state: u64, kind: Kind, bind: u16, chunk_size: u64) -> u64 {
        let clamped_size = chunk_size.min((1u64 << 44) - 1);
        (state & STATE_MASK)
            | (((kind as u64) & 3) << 2)
            | ((u64::from(bind)) << 4)
            | (clamped_size << 20)
    }

    #[inline]
    fn unpack_entry(entry: u64) -> (u64, Kind, u16, u64) {
        let st = entry & STATE_MASK;
        let kind = Kind::from_u8(((entry >> 2) & 3) as u8);
        let bind = ((entry >> 4) & 0xFFFF) as u16;
        let size = entry >> 20;
        (st, kind, bind, size)
    }

    struct ProbeRegion {
        tag: usize,
        pages: [AtomicU64; REGION_PAGES],
    }

    impl ProbeRegion {
        fn new(tag: usize) -> Self {
            Self {
                tag,
                pages: [const { AtomicU64::new(0) }; REGION_PAGES],
            }
        }
    }

    struct ProbePageTable {
        l1: OnceLock<Box<[AtomicPtr<ProbeRegion>; L1_SLOTS]>>,
    }

    impl ProbePageTable {
        const fn new() -> Self {
            Self { l1: OnceLock::new() }
        }

        #[inline]
        fn l1_hash(tag: usize) -> usize {
            tag.wrapping_mul(0x9e37_79b9_7f4a_7c15_u64 as usize) & (L1_SLOTS - 1)
        }

        fn ensure_l1(&self) -> &[AtomicPtr<ProbeRegion>; L1_SLOTS] {
            self.l1.get_or_init(|| {
                let v: Vec<AtomicPtr<ProbeRegion>> = (0..L1_SLOTS).map(|_| AtomicPtr::new(std::ptr::null_mut())).collect();
                v.into_boxed_slice().try_into().expect("L1_SLOTS length")
            })
        }

        // CREATE=false is the wait-free VEH path. Installed regions live forever.
        #[inline]
        fn region<const CREATE: bool>(&self, tag: usize) -> Option<&ProbeRegion> {
            let l1 = if CREATE { self.ensure_l1() } else { self.l1.get()? };
            let start = Self::l1_hash(tag);
            for step in 0..L1_SLOTS {
                let slot = &l1[(start + step) & (L1_SLOTS - 1)];
                let mut ptr = slot.load(Acquire);
                if ptr.is_null() {
                    if !CREATE { return None; }
                    let raw = Box::into_raw(Box::new(ProbeRegion::new(tag)));
                    ptr = match slot.compare_exchange(std::ptr::null_mut(), raw, AcqRel, Acquire) {
                        Ok(_) => raw,
                        Err(winner) => {
                            // SAFETY: only the winning pointer was published.
                            drop(unsafe { Box::from_raw(raw) });
                            winner
                        }
                    };
                }
                // SAFETY: slots only transition from null to a permanent region.
                let region = unsafe { &*ptr };
                if region.tag == tag { return Some(region); }
            }
            None
        }

        #[inline]
        fn page_slot(&self, page: usize) -> Option<&AtomicU64> {
            Some(&self.region::<false>(page >> REGION_SHIFT)?.pages[(page >> 12) & (REGION_PAGES - 1)])
        }

        // One L1 lookup per contiguous region, skipping untracked regions.
        fn pages(&self, lo: usize, hi: usize) -> impl Iterator<Item = (usize, &AtomicU64)> {
            let first = lo >> REGION_SHIFT;
            let end = hi.div_ceil(1 << REGION_SHIFT);
            (first..end).filter_map(|tag| self.region::<false>(tag)).flat_map(move |r| {
                let base = r.tag << REGION_SHIFT;
                let start = lo.saturating_sub(base) / EVICT_PAGE;
                let stop = ((hi - base) / EVICT_PAGE).min(REGION_PAGES);
                (start..stop).map(move |i| (base + i * EVICT_PAGE, &r.pages[i]))
            })
        }

        fn set_range(&self, lo: usize, hi: usize, packed: u64) -> bool {
            for tag in lo >> REGION_SHIFT..hi.div_ceil(1 << REGION_SHIFT) {
                let Some(region) = self.region::<true>(tag) else {
                    self.clear_range(lo, tag << REGION_SHIFT);
                    return false;
                };
                let base = tag << REGION_SHIFT;
                let start = lo.saturating_sub(base) / EVICT_PAGE;
                let stop = ((hi - base) / EVICT_PAGE).min(REGION_PAGES);
                for slot in &region.pages[start..stop] { slot.store(packed, Release); }
            }
            true
        }

        fn clear_range(&self, lo: usize, hi: usize) {
            for (_, slot) in self.pages(lo, hi) { slot.store(STATE_NONE, Release); }
        }
    }

    static PROBE_TABLE: ProbePageTable = ProbePageTable::new();

    // ---- Lock-free fault site collector & counters ----

    macro_rules! atomic_record {
        ($name:ident { $($field:ident: $ty:ty = $init:expr,)+ }) => {
            struct $name { $($field: $ty,)+ }
            impl $name {
                const fn new() -> Self { Self { $($field: $init,)+ } }
            }
        };
    }
    atomic_record!(FaultSlot {
        ready: AtomicBool = AtomicBool::new(false),
        logged: AtomicBool = AtomicBool::new(false),
        rip: AtomicU64 = AtomicU64::new(0),
        fault_addr: AtomicU64 = AtomicU64::new(0),
        chunk_size: AtomicU64 = AtomicU64::new(0),
        kind: AtomicU8 = AtomicU8::new(0),
        bind: AtomicU16 = AtomicU16::new(0),
        write: AtomicBool = AtomicBool::new(false),
        layer_tag: AtomicU8 = AtomicU8::new(0),
    });

    atomic_record!(EvictStats {
        protected_chunks: AtomicU64 = AtomicU64::new(0),
        protected_bytes: AtomicU64 = AtomicU64::new(0),
        read_faults: AtomicU64 = AtomicU64::new(0),
        write_faults: AtomicU64 = AtomicU64::new(0),
        veh_read_faults: AtomicU64 = AtomicU64::new(0),
        veh_write_faults: AtomicU64 = AtomicU64::new(0),
        layer_read_faults: AtomicU64 = AtomicU64::new(0),
        reads_by_kind: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3],
        writes_by_kind: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3],
        distinct_sites: AtomicUsize = AtomicUsize::new(0),
        overlap_skips: AtomicU64 = AtomicU64::new(0),
        applied_chunks_by_kind: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3],
        applied_bytes_by_kind: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3],
        veh_restored_bytes: AtomicU64 = AtomicU64::new(0),
        layer_restored_bytes: AtomicU64 = AtomicU64::new(0),
        restored_bytes_by_kind: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3],
        trimmed_chunks: AtomicU64 = AtomicU64::new(0),
        trimmed_bytes: AtomicU64 = AtomicU64::new(0),
        trim_unlocked_bytes: AtomicU64 = AtomicU64::new(0),
        trim_refused_bytes: AtomicU64 = AtomicU64::new(0),
    });

    static EVICT_STATS: EvictStats = EvictStats::new();

    #[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
    pub(super) struct BindCount {
        pub(super) bind: u16,
        pub(super) chunks: u64,
        pub(super) bytes: u64,
    }

    static BIND_TALLY: Mutex<Vec<BindCount>> = Mutex::new(Vec::new());

    fn mib(bytes: u64) -> f64 {
        bytes as f64 / (1024.0 * 1024.0)
    }

    fn kind_index(kind: Kind) -> usize {
        (kind as usize).min(2)
    }

    pub(super) fn tally_bind(tally: &mut Vec<BindCount>, bind: u16, chunks: u64, bytes: u64) {
        if let Some(entry) = tally.iter_mut().find(|e| e.bind == bind) {
            entry.chunks += chunks;
            entry.bytes += bytes;
        } else if tally.len() < BIND_TALLY_CAP {
            tally.push(BindCount { bind, chunks, bytes });
        }
    }

    pub(super) fn format_top_binds(tally: &[BindCount], top: usize) -> String {
        let mut sorted = tally.to_vec();
        sorted.sort_unstable_by(|a, b| b.bytes.cmp(&a.bytes).then(a.bind.cmp(&b.bind)));
        let shown: Vec<String> = sorted
            .iter()
            .take(top)
            .map(|e| format!("{:#x}={}/{:.1}MiB", e.bind, e.chunks, mib(e.bytes)))
            .collect();
        if shown.is_empty() { "none".to_owned() } else { shown.join(",") }
    }

    fn record_applied(kind: Kind, bytes: u64) {
        let k = kind_index(kind);
        EVICT_STATS.applied_chunks_by_kind[k].fetch_add(1, Relaxed);
        EVICT_STATS.applied_bytes_by_kind[k].fetch_add(bytes, Relaxed);
    }

    fn record_restored(kind: Kind, bytes: u64, from_veh: bool) {
        EVICT_STATS.restored_bytes_by_kind[kind_index(kind)].fetch_add(bytes, Relaxed);
        if from_veh {
            EVICT_STATS.veh_restored_bytes.fetch_add(bytes, Relaxed);
        } else {
            EVICT_STATS.layer_restored_bytes.fetch_add(bytes, Relaxed);
        }
    }
    /// Distinct site keys `(rip_or_nonzero, packed_meta)` for lock-free dedup.
    static SEEN_SITES: [(AtomicU64, AtomicU64); PROBE_FAULT_LOG_CAP] =
        [const { (AtomicU64::new(0), AtomicU64::new(0)) }; PROBE_FAULT_LOG_CAP];
    static FAULT_SLOTS: [FaultSlot; PROBE_FAULT_LOG_CAP] = [const { FaultSlot::new() }; PROBE_FAULT_LOG_CAP];

    /// Serializes `VirtualProtect` / `VirtualUnlock` against `pieces::released()`
    /// and `on_layer_read()`. Strict lock hierarchy: `EVICT_OP_LOCK` -> `STATE`.
    /// NEVER acquired inside the VEH handler.
    static EVICT_OP_LOCK: Mutex<()> = Mutex::new(());

    fn record_fault(rip: u64, fault_addr: u64, write: bool, kind: Kind, bind: u16, chunk_size: u64, layer_tag: u8) {
        let stats = &EVICT_STATS;
        let (total, by_kind, veh) = if write {
            (&stats.write_faults, &stats.writes_by_kind, &stats.veh_write_faults)
        } else {
            (&stats.read_faults, &stats.reads_by_kind, &stats.veh_read_faults)
        };
        total.fetch_add(1, Relaxed);
        by_kind[kind_index(kind)].fetch_add(1, Relaxed);
        if layer_tag == LAYER_TAG_VEH {
            veh.fetch_add(1, Relaxed);
        } else if !write {
            stats.layer_read_faults.fetch_add(1, Relaxed);
        }

        // Lock-free deduplication of up to PROBE_FAULT_LOG_CAP distinct (rip, write, kind, layer_tag) sites.
        let meta = 1u64
            | (u64::from(write) << 1)
            | (((kind as u64) & 3) << 2)
            | (u64::from(layer_tag) << 4);
        let key_rip = if rip == 0 { u64::MAX } else { rip };
        for i in 0..PROBE_FAULT_LOG_CAP {
            let (slot_rip, slot_meta) = &SEEN_SITES[i];
            let existing_meta = slot_meta.load(Acquire);
            if existing_meta == meta && slot_rip.load(Acquire) == key_rip {
                return;
            }
            if existing_meta == 0
                && slot_meta.compare_exchange(0, meta, AcqRel, Acquire).is_ok()
            {
                slot_rip.store(key_rip, Release);
                let f = &FAULT_SLOTS[i];
                f.rip.store(rip, Relaxed);
                f.fault_addr.store(fault_addr, Relaxed);
                f.chunk_size.store(chunk_size, Relaxed);
                f.kind.store(kind as u8, Relaxed);
                f.bind.store(bind, Relaxed);
                f.write.store(write, Relaxed);
                f.layer_tag.store(layer_tag, Relaxed);
                f.ready.store(true, Release);
                EVICT_STATS.distinct_sites.fetch_add(1, Relaxed);
                return;
            }
        }
    }

    unsafe extern "system" fn on_probe_fault(
        info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
    ) -> i32 {
        use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
        use windows_sys::Win32::System::Diagnostics::Debug::{
            EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        };

        const EXECUTE: usize = 8;
        const WRITE: usize = 1;
        // SAFETY: Windows passes valid exception and context records to VEH.
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] == EXECUTE
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        let page = at & !(EVICT_PAGE - 1);
        let Some(slot) = PROBE_TABLE.page_slot(page) else {
            return EXCEPTION_CONTINUE_SEARCH;
        };
        let entry = slot.load(Acquire);
        let st = entry & STATE_MASK;
        if st == STATE_ARMED {
            let mut old = 0u32;
            // SAFETY: restoring PAGE_READWRITE on a committed page we previously protected.
            if unsafe { VirtualProtect(page as *const c_void, EVICT_PAGE, PAGE_READWRITE, &mut old) } == 0 {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let old_base = old & 0xFF;
            if old_base == PAGE_NOACCESS {
                slot.store((entry & !STATE_MASK) | STATE_RESTORED, Release);
                // SAFETY: valid ContextRecord from Windows exception dispatch.
                let rip = unsafe { (*(*info).ContextRecord).Rip };
                let (_, kind, bind, chunk_size) = unpack_entry(entry);
                let write = r.ExceptionInformation[0] == WRITE;
                record_fault(rip, at as u64, write, kind, bind, chunk_size, LAYER_TAG_VEH);
                record_restored(kind, EVICT_PAGE as u64, true);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            if old_base == PAGE_READWRITE {
                slot.store((entry & !STATE_MASK) | STATE_RESTORED, Release);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            let mut _dummy = 0u32;
            unsafe { VirtualProtect(page as *const c_void, EVICT_PAGE, old, &mut _dummy) };
            return EXCEPTION_CONTINUE_SEARCH;
        }
        if st == STATE_RESTORED || st == STATE_NONE {
            let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let queried = unsafe {
                VirtualQuery(page as *const c_void, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>())
            };
            if queried != 0 && mbi.State == MEM_COMMIT && (mbi.Protect & 0xFF) == PAGE_READWRITE {
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
        EXCEPTION_CONTINUE_SEARCH
    }

    pub(super) fn install_probe_veh() {
        use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;

        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| unsafe {
            AddVectoredExceptionHandler(0, Some(on_probe_fault));
        });
    }

    pub(super) fn arm() {
        if is_probe() {
            install_probe_veh();
        }
    }

    /// Protects strictly interior pages `[lo, hi)` with `PAGE_NOACCESS` under
    /// the lock-free probe table so any read or write triggers VEH recovery.
    pub(super) fn probe_protect_span(lo: usize, hi: usize, kind: Kind, bind: u16, chunk_size: u64) -> bool {
        if lo >= hi || (lo & (EVICT_PAGE - 1)) != 0 || (hi & (EVICT_PAGE - 1)) != 0
            || larp_core::large_pages::overlaps_guest_slab(lo, hi)
        {
            return false;
        }
        install_probe_veh();
        let packed = pack_entry(STATE_ARMED, kind, bind, chunk_size);
        if !PROBE_TABLE.set_range(lo, hi, packed) {
            return false;
        }
        let mut old = 0u32;
        // SAFETY: strictly page-aligned interior range of a live committed piece.
        let ok = unsafe { VirtualProtect(lo as *const c_void, hi - lo, PAGE_NOACCESS, &mut old) } != 0;
        if !ok {
            PROBE_TABLE.clear_range(lo, hi);
            return false;
        }
        EVICT_STATS.protected_chunks.fetch_add(1, Relaxed);
        EVICT_STATS.protected_bytes.fetch_add((hi - lo) as u64, Relaxed);
        true
    }

    pub(super) fn trim_span(lo: usize, hi: usize) -> bool {
        if lo >= hi || (lo & (EVICT_PAGE - 1)) != 0 || (hi & (EVICT_PAGE - 1)) != 0
            || larp_core::large_pages::overlaps_guest_slab(lo, hi)
        {
            return false;
        }
        let len = (hi - lo) as u64;
        let unlocked = unsafe { VirtualUnlock(lo as *const c_void, hi - lo) } != 0;
        let trimmed = !unlocked && unsafe { GetLastError() } == ERROR_NOT_LOCKED;
        if unlocked {
            EVICT_STATS.trim_unlocked_bytes.fetch_add(len, Relaxed);
        }
        if unlocked || trimmed {
            EVICT_STATS.trimmed_chunks.fetch_add(1, Relaxed);
            EVICT_STATS.trimmed_bytes.fetch_add(len, Relaxed);
            true
        } else {
            EVICT_STATS.trim_refused_bytes.fetch_add(len, Relaxed);
            false
        }
    }

    /// Restores `PAGE_READWRITE` and clears probe table entries for any tracked
    /// pages intersecting `[start, start + len)` (called outside `STATE` on
    /// piece release / end / remake / pager release).
    pub(super) fn on_range_released(start: usize, len: usize) {
        if !on() || start == 0 || len == 0 {
            return;
        }
        let _op = EVICT_OP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !is_probe() {
            return;
        }
        let Some(end) = start.checked_add(len) else { return };
        let lo = start & !(EVICT_PAGE - 1);
        let Some(hi) = end.checked_next_multiple_of(EVICT_PAGE) else { return };
        restore_and_clear_locked(lo, hi);
    }

    fn restore_and_clear_locked(lo: usize, hi: usize) {
        for (page, slot) in PROBE_TABLE.pages(lo, hi) {
            let state = slot.load(Acquire) & STATE_MASK;
            if state == STATE_ARMED { restore(page); }
            if state != STATE_NONE { slot.store(STATE_NONE, Release); }
        }
    }

    fn restore(page: usize) {
        // SAFETY: best-effort restore under EVICT_OP_LOCK, harmless if already decommitted.
        let mut old = 0;
        unsafe { VirtualProtect(page as *const c_void, EVICT_PAGE, PAGE_READWRITE, &mut old) };
    }

    /// Proactively restores `PAGE_READWRITE` before a layer read (`ReadProcessMemory`,
    /// `safecopy`, `readable`, `go_up`) touches any probe-armed pages, preventing
    /// silent `ReadProcessMemory` failures and recording accurate layer-read telemetry.
    pub(super) fn on_layer_read(start: usize, len: usize, tag: LayerTag) {
        if start == 0 || len == 0 {
            return;
        }
        let Some(end) = start.checked_add(len) else { return };
        let lo = start & !(EVICT_PAGE - 1);
        let Some(hi) = end.checked_next_multiple_of(EVICT_PAGE) else { return };
        if !PROBE_TABLE.pages(lo, hi).any(|(_, s)| s.load(Acquire) & STATE_MASK == STATE_ARMED) {
            return;
        }
        let _op = EVICT_OP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut recorded = false;
        for (page, slot) in PROBE_TABLE.pages(lo, hi) {
            let entry = slot.load(Acquire);
            if entry & STATE_MASK != STATE_ARMED { continue; }
            restore(page);
            slot.store((entry & !STATE_MASK) | STATE_RESTORED, Release);
            let (_, kind, bind, chunk_size) = unpack_entry(entry);
            record_restored(kind, EVICT_PAGE as u64, false);
            if !recorded {
                record_fault(0, page as u64, false, kind, bind, chunk_size, tag as u8);
                recorded = true;
            }
        }
    }

    /// Processes pieces whose GPU upload submission has completed (`finished >= stamp`).
    /// Called strictly outside `STATE` so `VirtualProtect` / `VirtualUnlock`
    /// never hold the main piece table mutex.
    pub(super) fn process_settled(candidates: Vec<PendingEvict>) {
        let Some(cfg) = config() else { return };
        process_settled_with(cfg, candidates);
    }

    pub(super) fn process_settled_with(cfg: EvictConfig, candidates: Vec<PendingEvict>) {
        if candidates.is_empty() {
            return;
        }
        let _op = EVICT_OP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Strict lock order: EVICT_OP_LOCK -> STATE.
        let live_batch: Vec<(PendingEvict, Vec<(usize, usize)>)> = {
            let mut g = state();
            let Some(s) = g.as_mut() else { return };
            let mut out = Vec::with_capacity(candidates.len());
            for cand in candidates {
                let Some(p) = s.pieces.get(&cand.address) else { continue };
                if p.id != cand.id || p.evicted || !cfg.allows_kind(p.kind) {
                    continue;
                }
                let meeting = s.meeting(cand.lo, cand.hi);
                let mut blocked = false;
                let mut already_evicted: Vec<(usize, usize)> = Vec::new();
                for other_addr in meeting {
                    if other_addr == cand.address {
                        continue;
                    }
                    let Some(other) = s.pieces.get(&other_addr) else { continue };
                    if overlap_blocks(cfg, other.kind) {
                        blocked = true;
                        break;
                    }
                    if other.evicted
                        && let Some((olo, ohi)) = interior_page_range(other.system, other.used)
                    {
                        already_evicted.push((olo, ohi));
                    }
                }
                if blocked {
                    EVICT_STATS.overlap_skips.fetch_add(1, Relaxed);
                    continue;
                }
                if larp_core::large_pages::overlaps_guest_slab(cand.lo, cand.hi) {
                    continue;
                }
                let ranges = subtract_ranges(cand.lo, cand.hi, &mut already_evicted);
                if let Some(p) = s.pieces.get_mut(&cand.address) {
                    p.evicted = true;
                }
                if !ranges.is_empty() {
                    out.push((cand, ranges));
                }
            }
            out
        };
        let mut bind_indices = std::collections::HashMap::<u16, usize>::new();
        let mut batch_binds = Vec::<BindCount>::new();
        for (cand, ranges) in live_batch {
            let applied: u64 = ranges
                .into_iter()
                .filter(|&(lo, hi)| apply_span(cfg.mode, lo, hi, cand.kind, cand.bind, cand.size as u64))
                .map(|(lo, hi)| (hi - lo) as u64)
                .sum();
            if applied > 0 {
                record_applied(cand.kind, applied);
                let index = *bind_indices.entry(cand.bind).or_insert_with(|| {
                    batch_binds.push(BindCount { bind: cand.bind, ..BindCount::default() });
                    batch_binds.len() - 1
                });
                batch_binds[index].chunks += 1;
                batch_binds[index].bytes += applied;
            }
        }
        if !batch_binds.is_empty() {
            // Apply the cap only at merge: a bind late in this batch may
            // already have a slot in the cumulative tally.
            let mut tally = BIND_TALLY.lock().unwrap_or_else(|e| e.into_inner());
            for count in batch_binds {
                tally_bind(&mut tally, count.bind, count.chunks, count.bytes);
            }
        }
    }

    pub(super) fn overlap_blocks(cfg: EvictConfig, other_kind: Kind) -> bool {
        !cfg.allows_kind(other_kind)
    }

    fn apply_span(mode: EvictMode, lo: usize, hi: usize, kind: Kind, bind: u16, chunk_size: u64) -> bool {
        match mode {
            EvictMode::Probe => probe_protect_span(lo, hi, kind, bind, chunk_size),
            EvictMode::Trim => trim_span(lo, hi),
        }
    }

    fn format_fault_module(rip: u64, layer_tag: u8) -> String {
        if layer_tag != LAYER_TAG_VEH {
            return format!("layer:{}", LayerTag::name_of(layer_tag));
        }
        let rva = title_offset(rip as usize);
        if rva & NOT_TITLE == 0 {
            return format!("title+{rva:#x}");
        }
        crate::title_address::fault_module(rip, "<unknown>")
    }

    pub(super) fn report() {
        let Some(cfg) = config() else { return };
        match cfg.mode {
            EvictMode::Probe => {
                for slot in &FAULT_SLOTS {
                    if slot.ready.load(Acquire) && !slot.logged.swap(true, AcqRel) {
                        let rip = slot.rip.load(Relaxed);
                        let fault_addr = slot.fault_addr.load(Relaxed);
                        let chunk_size = slot.chunk_size.load(Relaxed);
                        let kind = Kind::from_u8(slot.kind.load(Relaxed));
                        let bind = slot.bind.load(Relaxed);
                        let write = slot.write.load(Relaxed);
                        let layer_tag = slot.layer_tag.load(Relaxed);
                        tracing::warn!(
                            rip = format_args!("{rip:#x}"),
                            module = %format_fault_module(rip, layer_tag),
                            write,
                            chunk_kind = kind.name(),
                            bind = format_args!("{bind:#x}"),
                            chunk_size,
                            fault_addr = format_args!("{fault_addr:#x}"),
                            "pieces_evict probe: CPU touch of uploaded piece page"
                        );
                    }
                }
                tracing::info!(
                    mode = "probe",
                    kinds = %cfg.kinds.label(),
                    pieces_probe_protected_chunks = EVICT_STATS.protected_chunks.load(Relaxed),
                    pieces_probe_protected_mib = format_args!(
                        "{:.1}",
                        EVICT_STATS.protected_bytes.load(Relaxed) as f64 / (1024.0 * 1024.0)
                    ),
                    pieces_probe_overlap_skips = EVICT_STATS.overlap_skips.load(Relaxed),
                    pieces_probe_read_faults = EVICT_STATS.read_faults.load(Relaxed),
                    pieces_probe_write_faults = EVICT_STATS.write_faults.load(Relaxed),
                    pieces_probe_veh_read_faults = EVICT_STATS.veh_read_faults.load(Relaxed),
                    pieces_probe_veh_write_faults = EVICT_STATS.veh_write_faults.load(Relaxed),
                    pieces_probe_layer_read_faults = EVICT_STATS.layer_read_faults.load(Relaxed),
                    pieces_probe_distinct_sites = EVICT_STATS.distinct_sites.load(Relaxed),
                    pieces_probe_placed_reads = EVICT_STATS.reads_by_kind[0].load(Relaxed),
                    pieces_probe_vertex_reads = EVICT_STATS.reads_by_kind[1].load(Relaxed),
                    pieces_probe_other_reads = EVICT_STATS.reads_by_kind[2].load(Relaxed),
                    pieces_probe_placed_writes = EVICT_STATS.writes_by_kind[0].load(Relaxed),
                    pieces_probe_vertex_writes = EVICT_STATS.writes_by_kind[1].load(Relaxed),
                    pieces_probe_other_writes = EVICT_STATS.writes_by_kind[2].load(Relaxed),
                    "memory: pieces eviction probe (LARP_EVICT_PIECES=probe)"
                );
            }
            EvictMode::Trim => {
                tracing::info!(
                    mode = "trim",
                    kinds = %cfg.kinds.label(),
                    pieces_trimmed_chunks = EVICT_STATS.trimmed_chunks.load(Relaxed),
                    pieces_trimmed_mib = format_args!("{:.1}", mib(EVICT_STATS.trimmed_bytes.load(Relaxed))),
                    pieces_trim_unlocked_mib = format_args!("{:.1}", mib(EVICT_STATS.trim_unlocked_bytes.load(Relaxed))),
                    pieces_trim_refused_mib = format_args!("{:.1}", mib(EVICT_STATS.trim_refused_bytes.load(Relaxed))),
                    pieces_trim_overlap_skips = EVICT_STATS.overlap_skips.load(Relaxed),
                    "memory: pieces eviction trim (LARP_EVICT_PIECES=trim)"
                );
            }
        }
        report_breakdown(cfg.mode);
        if cfg.mode != EvictMode::Trim {
            report_census(cfg.mode, &census());
        }
    }

    fn report_breakdown(mode: EvictMode) {
        let top_binds = format_top_binds(&BIND_TALLY.lock().unwrap_or_else(|e| e.into_inner()), TOP_BINDS);
        let chunks = |k: usize| EVICT_STATS.applied_chunks_by_kind[k].load(Relaxed);
        let applied = |k: usize| format!("{:.1}", mib(EVICT_STATS.applied_bytes_by_kind[k].load(Relaxed)));
        let restored = |k: usize| format!("{:.1}", mib(EVICT_STATS.restored_bytes_by_kind[k].load(Relaxed)));
        tracing::info!(
            mode = mode.label(),
            placed_chunks = chunks(0),
            placed_mib = %applied(0),
            vertex_chunks = chunks(1),
            vertex_mib = %applied(1),
            other_chunks = chunks(2),
            other_mib = %applied(2),
            top_binds = %top_binds,
            veh_restored_mib = format_args!("{:.1}", mib(EVICT_STATS.veh_restored_bytes.load(Relaxed))),
            layer_restored_mib = format_args!("{:.1}", mib(EVICT_STATS.layer_restored_bytes.load(Relaxed))),
            placed_restored_mib = %restored(0),
            vertex_restored_mib = %restored(1),
            other_restored_mib = %restored(2),
            "memory: pieces eviction breakdown by kind and bind (LARP_EVICT_PIECES)"
        );
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
    pub(super) struct PageStates {
        pub(super) armed: u64,
        pub(super) restored: u64,
    }

    pub(super) fn page_states(lo: usize, hi: usize) -> PageStates {
        let mut out = PageStates::default();
        for (_, slot) in PROBE_TABLE.pages(lo, hi) {
            match slot.load(Acquire) & STATE_MASK {
                STATE_ARMED => out.armed += 1,
                STATE_RESTORED => out.restored += 1,
                _ => {}
            }
        }
        out
    }

    #[derive(Debug, Default)]
    pub(super) struct Census {
        pub(super) touched_chunks: [u64; 3],
        pub(super) untouched_chunks: [u64; 3],
        pub(super) armed_bytes: [u64; 3],
        pub(super) restored_bytes: [u64; 3],
        pub(super) touched_binds: Vec<BindCount>,
        pub(super) untouched_binds: Vec<BindCount>,
    }

    impl Census {
        pub(super) fn add(&mut self, kind: Kind, bind: u16, states: PageStates) {
            let k = kind_index(kind);
            let page = EVICT_PAGE as u64;
            self.armed_bytes[k] += states.armed * page;
            self.restored_bytes[k] += states.restored * page;
            if states.restored > 0 {
                self.touched_chunks[k] += 1;
                tally_bind(&mut self.touched_binds, bind, 1, (states.armed + states.restored) * page);
            } else if states.armed > 0 {
                self.untouched_chunks[k] += 1;
                tally_bind(&mut self.untouched_binds, bind, 1, states.armed * page);
            }
        }
    }

    fn census() -> Census {
        let mut census = Census::default();
        let snapshot: Vec<_> = {
            let g = state();
            let Some(s) = g.as_ref() else { return census };
            s.pieces.iter().filter_map(|(&address, p)| PendingEvict::from_live(address, p)).collect()
        };
        if snapshot.is_empty() {
            return census;
        }

        let mut sampled: Vec<_> = snapshot
            .into_iter()
            .map(|p| (p, page_states(p.lo, p.hi)))
            .collect();
        {
            let g = state();
            let Some(s) = g.as_ref() else { return census };
            // A piece may have been released and its pages reused during the scan.
            sampled.retain(|(p, _)| {
                s.pieces.get(&p.address).and_then(|live| PendingEvict::from_live(p.address, live)) == Some(*p)
            });
        }
        for (p, states) in sampled {
            census.add(p.kind, p.bind, states);
        }
        census
    }

    fn report_census(mode: EvictMode, c: &Census) {
        let total = |a: &[u64; 3]| a.iter().sum::<u64>();
        let in_mib = |b: u64| format!("{:.1}", mib(b));
        tracing::info!(
            mode = mode.label(),
            touched_chunks = total(&c.touched_chunks),
            untouched_chunks = total(&c.untouched_chunks),
            placed_touched_chunks = c.touched_chunks[0],
            placed_untouched_chunks = c.untouched_chunks[0],
            vertex_touched_chunks = c.touched_chunks[1],
            vertex_untouched_chunks = c.untouched_chunks[1],
            other_touched_chunks = c.touched_chunks[2],
            other_untouched_chunks = c.untouched_chunks[2],
            placed_still_armed_mib = %in_mib(c.armed_bytes[0]),
            vertex_still_armed_mib = %in_mib(c.armed_bytes[1]),
            other_still_armed_mib = %in_mib(c.armed_bytes[2]),
            restored_live_mib = %in_mib(total(&c.restored_bytes)),
            touched_top_binds = %format_top_binds(&c.touched_binds, TOP_BINDS),
            untouched_top_binds = %format_top_binds(&c.untouched_binds, TOP_BINDS),
            "memory: pieces eviction census of live evicted pieces (LARP_EVICT_PIECES)"
        );
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, VirtualAlloc, VirtualFree};

        struct VirtualPages {
            ptr: *mut u8,
            len: usize,
        }

        impl VirtualPages {
            fn alloc(pages: usize) -> Self {
                let len = pages * EVICT_PAGE;
                let ptr = unsafe {
                    VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
                } as *mut u8;
                assert!(!ptr.is_null(), "VirtualAlloc failed");
                Self { ptr, len }
            }

            fn base(&self) -> usize {
                self.ptr as usize
            }
        }

        impl Drop for VirtualPages {
            fn drop(&mut self) {
                let _op = EVICT_OP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                restore_and_clear_locked(self.base(), self.base() + self.len);
                unsafe { VirtualFree(self.ptr as *mut c_void, 0, MEM_RELEASE) };
            }
        }

        #[test]
        fn interior_page_range_never_touches_partial_boundary_pages() {
            assert_eq!(interior_page_range(0, 8192), None);
            assert_eq!(interior_page_range(0x1000, 0), None);
            assert_eq!(interior_page_range(0x1000, 4095), None);
            // Exact single page.
            assert_eq!(interior_page_range(0x1000, 4096), Some((0x1000, 0x2000)));
            // Spans 2 partial pages (4096 bytes starting at +1): touches NEITHER!
            assert_eq!(interior_page_range(0x1001, 4096), None);
            // Leading partial page [0x1000..0x2000) skipped, exact interior [0x2000..0x3000) kept.
            assert_eq!(interior_page_range(0x1001, 0x1fff), Some((0x2000, 0x3000)));
            // Trailing partial page [0x2000..0x3000) skipped, exact interior [0x1000..0x2000) kept.
            assert_eq!(interior_page_range(0x1000, 0x1fff), Some((0x1000, 0x2000)));
            // Both partial leading AND trailing pages skipped.
            assert_eq!(interior_page_range(0x1234, 0x2ccc), Some((0x2000, 0x3000)));
            assert_eq!(interior_page_range(0x1234, 0x3ccc), Some((0x2000, 0x4000)));
            // Overflow guard.
            assert_eq!(interior_page_range(usize::MAX - 16, 8192), None);
        }

        #[test]
        fn evict_config_defaults_to_trim_and_parses_probe_and_trim_filters() {
            let default = parse_evict_config(None).unwrap();
            assert_eq!(default.mode, EvictMode::Trim);
            assert!(default.allows_kind(Kind::Placed));
            assert!(default.allows_kind(Kind::VertexCopy));
            assert!(!default.allows_kind(Kind::Other));
            assert_eq!(Some(default), parse_evict_config(Some("trim:placed,vertex")));
            for raw in ["", "0", " OFF ", "false", "no", "bogus", "trim:bogus", "trim:,,"] {
                assert_eq!(parse_evict_config(Some(raw)), None, "{raw}");
            }
            for (raw, mode, kinds) in [
                ("probe", EvictMode::Probe, KindMask::ALL),
                ("PROBE:placed", EvictMode::Probe, KindMask::PLACED),
                ("TRIM:all", EvictMode::Trim, KindMask::ALL),
                ("trim:placed", EvictMode::Trim, KindMask::PLACED),
                ("trim:vertex", EvictMode::Trim, KindMask::VERTEX),
            ] {
                assert_eq!(parse_evict_config(Some(raw)), Some(EvictConfig { mode, kinds }));
            }
            let trim = parse_evict_config(Some("trim")).unwrap();
            assert_eq!(trim.mode, EvictMode::Trim);
            assert!(trim.allows_kind(Kind::Placed));
            assert!(trim.allows_kind(Kind::VertexCopy));
            assert!(trim.allows_kind(Kind::Other));
        }

        #[test]
        fn discard_stays_off_for_every_kind_selector() {
            for selector in ["", "vertex", "placed", "other", "all", "vertex,placed", "other,vertex"] {
                for mode in ["discard", "DISCARD"] {
                    assert_eq!(parse_evict_config(Some(mode)), None);
                    assert_eq!(parse_evict_config(Some(&format!("{mode}:{selector}"))), None);
                }
            }
        }

        #[test]
        fn selector_keeps_srv_bound_pieces_eligible_by_kind_alone() {
            let probe = parse_evict_config(Some("probe")).unwrap();
            let trim = parse_evict_config(Some("trim")).unwrap();
            for (raw, cfg, kind) in [
                ("probe", probe, Kind::Placed),
                ("trim", trim, Kind::Placed),
            ] {
                for bind in [0x0u16, 0x1, 0x8, 0x9, 0xA, 0x18] {
                    let cand = plan_candidate(cfg, 1, 0x10_000, 0x20_000, 3 * EVICT_PAGE, kind, bind)
                        .unwrap_or_else(|| panic!("{raw}: bind {bind:#x} must stay eligible"));
                    assert_eq!((cand.lo, cand.hi, cand.bind), (0x20_000, 0x23_000, bind));
                }
                assert!(!overlap_blocks(cfg, kind));
            }
            assert!(!overlap_blocks(trim, Kind::Other));

            let selective = parse_evict_config(Some("trim:placed,vertex")).unwrap();
            assert!(overlap_blocks(selective, Kind::Other));
            assert!(!overlap_blocks(selective, Kind::VertexCopy));
        }

        #[test]
        fn bind_tally_merges_by_bind_and_lists_top_binds_by_bytes() {
            let mut tally = Vec::new();
            tally_bind(&mut tally, 0x9, 1, 3 * EVICT_PAGE as u64);
            tally_bind(&mut tally, 0x8, 1, EVICT_PAGE as u64);
            tally_bind(&mut tally, 0x9, 2, 2 * EVICT_PAGE as u64);
            tally_bind(&mut tally, 0xB, 1, 1024 * 1024);
            assert_eq!(
                tally,
                vec![
                    BindCount { bind: 0x9, chunks: 3, bytes: 5 * EVICT_PAGE as u64 },
                    BindCount { bind: 0x8, chunks: 1, bytes: EVICT_PAGE as u64 },
                    BindCount { bind: 0xB, chunks: 1, bytes: 1024 * 1024 },
                ]
            );
            assert_eq!(format_top_binds(&tally, 2), "0xb=1/1.0MiB,0x9=3/0.0MiB");
            assert_eq!(format_top_binds(&[], 6), "none");
            for bind in 0..(BIND_TALLY_CAP as u16 + 8) {
                tally_bind(&mut tally, 0x100 + bind, 1, 1);
            }
            assert_eq!(tally.len(), BIND_TALLY_CAP);
        }

        #[test]
        fn census_splits_touched_and_untouched_chunks_by_kind_and_bind() {
            let mut c = Census::default();
            c.add(Kind::Placed, 0x9, PageStates { armed: 3, restored: 1 });
            c.add(Kind::Placed, 0x8, PageStates { armed: 4, restored: 0 });
            c.add(Kind::VertexCopy, 0x9, PageStates { armed: 2, restored: 0 });
            c.add(Kind::Other, 0x8, PageStates { armed: 0, restored: 2 });
            let page = EVICT_PAGE as u64;
            assert_eq!(c.touched_chunks, [1, 0, 1]);
            assert_eq!(c.untouched_chunks, [1, 1, 0]);
            assert_eq!(c.armed_bytes, [7 * page, 2 * page, 0]);
            assert_eq!(c.restored_bytes, [page, 0, 2 * page]);
            assert_eq!(
                c.untouched_binds,
                vec![BindCount { bind: 0x8, chunks: 1, bytes: 4 * page }, BindCount { bind: 0x9, chunks: 1, bytes: 2 * page }]
            );
            assert_eq!(
                c.touched_binds,
                vec![BindCount { bind: 0x9, chunks: 1, bytes: 4 * page }, BindCount { bind: 0x8, chunks: 1, bytes: 2 * page }]
            );
        }

        #[test]
        fn probe_page_states_count_restores_after_reads() {
            let _probe = ForceProbeGuard::new();
            let buf = VirtualPages::alloc(4);
            let base = buf.base();
            unsafe { std::ptr::write_bytes(buf.ptr, 0x4D, 4 * EVICT_PAGE) };
            let (lo, hi) = (base + EVICT_PAGE, base + 3 * EVICT_PAGE);
            assert!(probe_protect_span(lo, hi, Kind::Placed, 0x9, (2 * EVICT_PAGE) as u64));
            assert_eq!(page_states(lo, hi), PageStates { armed: 2, restored: 0 });

            let layer_restored_before = EVICT_STATS.layer_restored_bytes.load(Relaxed);
            let veh_restored_before = EVICT_STATS.veh_restored_bytes.load(Relaxed);
            on_layer_read(lo, 16, LayerTag::Header);
            assert_eq!(page_states(lo, hi), PageStates { armed: 1, restored: 1 });
            assert!(EVICT_STATS.layer_restored_bytes.load(Relaxed) >= layer_restored_before + EVICT_PAGE as u64);

            assert_eq!(unsafe { buf.ptr.add(2 * EVICT_PAGE + 5).read_volatile() }, 0x4D);
            assert_eq!(page_states(lo, hi), PageStates { armed: 0, restored: 2 });
            assert!(EVICT_STATS.veh_restored_bytes.load(Relaxed) >= veh_restored_before + EVICT_PAGE as u64);
        }

        #[test]
        fn tracked_guest_slab_skips_probe_and_trim() {
            use larp_core::large_pages::{release_guest_slab, track_guest_slab};
            use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, VirtualAlloc};

            let len = 4 * EVICT_PAGE;
            let ptr = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            assert!(!ptr.is_null());
            let base = ptr as usize;
            // Use ordinary pages so even unprivileged Wine detects an
            // accidental VirtualProtect or VirtualUnlock attempt.
            unsafe { track_guest_slab(base, len) };
            let refused = EVICT_STATS.trim_refused_bytes.load(Relaxed);
            let trimmed = EVICT_STATS.trimmed_bytes.load(Relaxed);
            let lo = base + EVICT_PAGE;
            let hi = base + 2 * EVICT_PAGE;
            assert!(!apply_span(EvictMode::Trim, lo, hi, Kind::Placed, 0x9, len as u64));
            assert!(!apply_span(EvictMode::Probe, lo, hi, Kind::Placed, 0x9, len as u64));
            assert_eq!(page_states(lo, hi), PageStates::default());
            assert_eq!(EVICT_STATS.trim_refused_bytes.load(Relaxed), refused);
            assert_eq!(EVICT_STATS.trimmed_bytes.load(Relaxed), trimmed);
            assert!(unsafe { release_guest_slab(base) });
        }

        #[test]
        fn trim_keeps_every_byte_and_counts_trimmed_pages() {
            let buf = VirtualPages::alloc(4);
            let base = buf.base();
            for i in 0..4 * EVICT_PAGE {
                unsafe { buf.ptr.add(i).write(((i * 31 + 7) & 0xFF) as u8) };
            }
            let (lo, hi) = (base + EVICT_PAGE, base + 3 * EVICT_PAGE);
            let trimmed_before = EVICT_STATS.trimmed_bytes.load(Relaxed);
            let refused_before = EVICT_STATS.trim_refused_bytes.load(Relaxed);
            assert!(apply_span(EvictMode::Trim, lo, hi, Kind::Placed, 0x9, (2 * EVICT_PAGE) as u64));
            assert!(!trim_span(lo + 1, hi));
            assert_eq!(EVICT_STATS.trimmed_bytes.load(Relaxed), trimmed_before + (2 * EVICT_PAGE) as u64);
            assert_eq!(EVICT_STATS.trim_refused_bytes.load(Relaxed), refused_before);
            assert_eq!(page_states(lo, hi), PageStates::default());
            for i in 0..4 * EVICT_PAGE {
                assert_eq!(unsafe { buf.ptr.add(i).read_volatile() }, ((i * 31 + 7) & 0xFF) as u8, "byte {i}");
            }
        }

        #[test]
        fn subtract_ranges_excludes_already_evicted_overlaps() {
            let mut ex = vec![(0x2000, 0x3000), (0x5000, 0x7000)];
            assert_eq!(
                subtract_ranges(0x1000, 0x6000, &mut ex),
                vec![(0x1000, 0x2000), (0x3000, 0x5000)]
            );
            let mut full = vec![(0x1000, 0x6000)];
            assert!(subtract_ranges(0x2000, 0x4000, &mut full).is_empty());
        }

        #[test]
        fn probe_veh_restores_rw_on_read_and_write_without_losing_data_or_touching_boundaries() {
            let _probe = ForceProbeGuard::new();
            let buf = VirtualPages::alloc(4);
            let base = buf.base();
            // Fill all 4 pages with distinct deterministic bytes.
            for page in 0..4usize {
                for off in 0..EVICT_PAGE {
                    let val = ((page * 53 + off * 7 + 19) & 0xFF) as u8;
                    unsafe { buf.ptr.add(page * EVICT_PAGE + off).write(val) };
                }
            }
            // Piece spans [base + 123 .. base + 3*4096 + 456): interior pages are strictly pages 1 and 2.
            let chunk_start = base + 123;
            let chunk_len = 3 * EVICT_PAGE + 456 - 123;
            let (lo, hi) = interior_page_range(chunk_start, chunk_len).expect("interior pages 1..3");
            assert_eq!(lo, base + EVICT_PAGE);
            assert_eq!(hi, base + 3 * EVICT_PAGE);

            let read_before = EVICT_STATS.veh_read_faults.load(Relaxed);
            let write_before = EVICT_STATS.veh_write_faults.load(Relaxed);
            let placed_reads_before = EVICT_STATS.reads_by_kind[Kind::Placed as usize].load(Relaxed);
            let placed_writes_before = EVICT_STATS.writes_by_kind[Kind::Placed as usize].load(Relaxed);

            assert!(probe_protect_span(lo, hi, Kind::Placed, 0x11, chunk_len as u64));

            // Boundary pages 0 and 3 MUST remain directly readable & writable with ZERO faults.
            let b0 = unsafe { buf.ptr.add(10).read_volatile() };
            assert_eq!(b0, ((10 * 7 + 19) & 0xFF) as u8);
            unsafe { buf.ptr.add(3 * EVICT_PAGE + 20).write_volatile(0xA5) };
            assert_eq!(unsafe { buf.ptr.add(3 * EVICT_PAGE + 20).read_volatile() }, 0xA5);
            assert_eq!(EVICT_STATS.veh_read_faults.load(Relaxed), read_before);
            assert_eq!(EVICT_STATS.veh_write_faults.load(Relaxed), write_before);

            // Read fault on interior page 1: VEH restores PAGE_READWRITE cleanly with zero data loss!
            let p1_expected = ((53 + 33 * 7 + 19) & 0xFF) as u8;
            let p1_val = unsafe { buf.ptr.add(EVICT_PAGE + 33).read_volatile() };
            assert_eq!(p1_val, p1_expected, "read fault must preserve exact original bytes");
            assert_eq!(EVICT_STATS.veh_read_faults.load(Relaxed), read_before + 1);
            assert_eq!(EVICT_STATS.reads_by_kind[Kind::Placed as usize].load(Relaxed), placed_reads_before + 1);

            // Write fault on interior page 2: VEH restores PAGE_READWRITE cleanly and preserves adjacent bytes!
            let p2_neighbor_expected = ((2 * 53 + 99 * 7 + 19) & 0xFF) as u8;
            unsafe { buf.ptr.add(2 * EVICT_PAGE + 44).write_volatile(0x5C) };
            assert_eq!(unsafe { buf.ptr.add(2 * EVICT_PAGE + 44).read_volatile() }, 0x5C);
            assert_eq!(unsafe { buf.ptr.add(2 * EVICT_PAGE + 99).read_volatile() }, p2_neighbor_expected);
            assert_eq!(EVICT_STATS.veh_write_faults.load(Relaxed), write_before + 1);
            assert_eq!(EVICT_STATS.writes_by_kind[Kind::Placed as usize].load(Relaxed), placed_writes_before + 1);

            // Re-arm and simulate piece release/reuse: restore_and_clear_locked restores RW with zero faults!
            assert!(probe_protect_span(lo, hi, Kind::VertexCopy, 0x01, chunk_len as u64));
            {
                let _op = EVICT_OP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                restore_and_clear_locked(lo, hi);
            }
            let writes_after_release = EVICT_STATS.veh_write_faults.load(Relaxed);
            unsafe { buf.ptr.add(EVICT_PAGE + 12).write_volatile(0x77) };
            assert_eq!(unsafe { buf.ptr.add(EVICT_PAGE + 12).read_volatile() }, 0x77);
            assert_eq!(
                EVICT_STATS.veh_write_faults.load(Relaxed),
                writes_after_release,
                "writing to a released/reused page must not fault"
            );
        }

        #[test]
        fn state_eviction_queue_waits_for_gpu_completion_and_respects_release() {
            let mut st = super::super::State::default();
            st.evict_inflight.push_back((
                10,
                vec![PendingEvict {
                    id: 1,
                    address: 0x1000,
                    lo: 0x2000,
                    hi: 0x4000,
                    kind: Kind::Placed,
                    bind: 1,
                    size: 0x2000,
                }],
            ));
            assert_eq!(st.next_rest(), 10);
            // Submission 9 finished: upload 10 still in-flight, nothing ready yet.
            assert!(st.take_ready_evictions(9).is_empty());
            assert_eq!(st.next_rest(), 10);
            // Submission 10 finished: upload is resident in VRAM, ready to evict.
            let ready = st.take_ready_evictions(10);
            assert_eq!(ready.len(), 1);
            assert_eq!(ready[0].id, 1);
            assert_eq!(st.next_rest(), u64::MAX);
        }

        #[test]
        fn probe_layer_read_proactively_restores_rw_without_firing_veh() {
            let _probe = ForceProbeGuard::new();
            let buf = VirtualPages::alloc(3);
            let base = buf.base();
            unsafe { std::ptr::write_bytes(buf.ptr.add(EVICT_PAGE), 0xE7, EVICT_PAGE) };
            let (lo, hi) = (base + EVICT_PAGE, base + 2 * EVICT_PAGE);
            assert!(probe_protect_span(lo, hi, Kind::Placed, 0x05, EVICT_PAGE as u64));

            let veh_before = EVICT_STATS.veh_read_faults.load(Relaxed);
            let layer_before = EVICT_STATS.layer_read_faults.load(Relaxed);

            on_layer_read(lo, EVICT_PAGE, LayerTag::Header);
            assert_eq!(EVICT_STATS.layer_read_faults.load(Relaxed), layer_before + 1);
            assert_eq!(EVICT_STATS.veh_read_faults.load(Relaxed), veh_before);

            // Subsequent direct read sees intact data and does NOT fire VEH.
            assert_eq!(unsafe { buf.ptr.add(EVICT_PAGE + 7).read_volatile() }, 0xE7);
            assert_eq!(EVICT_STATS.veh_read_faults.load(Relaxed), veh_before);
        }

        struct ForceProbeGuard {
            _lock: std::sync::MutexGuard<'static, ()>,
        }

        impl ForceProbeGuard {
            fn new() -> Self {
                static LOCK: Mutex<()> = Mutex::new(());
                let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
                TEST_FORCE_PROBE.fetch_add(1, AcqRel);
                Self { _lock: guard }
            }
        }

        impl Drop for ForceProbeGuard {
            fn drop(&mut self) {
                TEST_FORCE_PROBE.fetch_sub(1, AcqRel);
            }
        }

        #[test]
        fn probe_kernel_write_begins_restores_rw_without_veh() {
            use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
            use windows_sys::Win32::System::Threading::GetCurrentProcess;

            let _probe = ForceProbeGuard::new();
            let buf = VirtualPages::alloc(3);
            let base = buf.base();
            unsafe { std::ptr::write_bytes(buf.ptr.add(EVICT_PAGE), 0x5C, EVICT_PAGE) };
            let (lo, hi) = (base + EVICT_PAGE, base + 2 * EVICT_PAGE);
            assert!(probe_protect_span(lo, hi, Kind::Placed, 0x07, EVICT_PAGE as u64));

            assert_eq!(LayerTag::name_of(LayerTag::KernelWrite as u8), "KernelWrite");
            assert_eq!(format_fault_module(0, LayerTag::KernelWrite as u8), "layer:KernelWrite");

            let veh_reads_before = EVICT_STATS.veh_read_faults.load(Relaxed);
            let veh_writes_before = EVICT_STATS.veh_write_faults.load(Relaxed);
            let layer_before = EVICT_STATS.layer_read_faults.load(Relaxed);

            crate::watch::kernel_write_begins(lo, EVICT_PAGE);

            assert_eq!(EVICT_STATS.layer_read_faults.load(Relaxed), layer_before + 1);
            assert_eq!(EVICT_STATS.veh_read_faults.load(Relaxed), veh_reads_before);
            assert_eq!(EVICT_STATS.veh_write_faults.load(Relaxed), veh_writes_before);

            let payload = [0xD4u8; 32];
            let mut written = 0usize;
            // SAFETY: writing into our own committed page restored to PAGE_READWRITE by kernel_write_begins.
            let ok = unsafe {
                WriteProcessMemory(
                    GetCurrentProcess(),
                    lo as *const c_void,
                    payload.as_ptr().cast(),
                    payload.len(),
                    &mut written,
                )
            };
            assert_ne!(ok, 0, "kernel write into probe page must succeed after kernel_write_begins");
            assert_eq!(written, payload.len());
            assert_eq!(unsafe { buf.ptr.add(EVICT_PAGE).read_volatile() }, 0xD4);
            assert_eq!(EVICT_STATS.veh_read_faults.load(Relaxed), veh_reads_before);
            assert_eq!(EVICT_STATS.veh_write_faults.load(Relaxed), veh_writes_before);
        }

        #[test]
        fn probe_veh_continues_after_concurrent_restore_to_none_and_rejects_foreign_av() {
            use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
            use windows_sys::Win32::System::Diagnostics::Debug::{
                CONTEXT, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
                EXCEPTION_RECORD,
            };
            use windows_sys::Win32::System::Memory::PAGE_READONLY;

            let buf = VirtualPages::alloc(4);
            let base = buf.base();
            let page1 = base + EVICT_PAGE;
            assert!(probe_protect_span(page1, base + 3 * EVICT_PAGE, Kind::Placed, 0x08, (2 * EVICT_PAGE) as u64));

            {
                let _op = EVICT_OP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                restore_and_clear_locked(page1, page1 + EVICT_PAGE);
            }

            let invoke = |access_kind: usize, addr: usize| -> i32 {
                let mut rec: EXCEPTION_RECORD = unsafe { std::mem::zeroed() };
                rec.ExceptionCode = EXCEPTION_ACCESS_VIOLATION as NTSTATUS;
                rec.NumberParameters = 2;
                rec.ExceptionInformation[0] = access_kind;
                rec.ExceptionInformation[1] = addr;
                let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
                let mut ep = EXCEPTION_POINTERS {
                    ExceptionRecord: &mut rec,
                    ContextRecord: &mut ctx,
                };
                // SAFETY: synthetic exception record pointing at our test page.
                unsafe { on_probe_fault(&mut ep) }
            };

            assert_eq!(invoke(0, page1 + 16), EXCEPTION_CONTINUE_EXECUTION);
            assert_eq!(invoke(1, page1 + 16), EXCEPTION_CONTINUE_EXECUTION);
            assert_eq!(invoke(8, page1 + 16), EXCEPTION_CONTINUE_SEARCH);

            let mut old = 0u32;
            assert_ne!(unsafe { VirtualProtect(page1 as *const c_void, EVICT_PAGE, PAGE_READONLY, &mut old) }, 0);
            assert_eq!(invoke(1, page1 + 16), EXCEPTION_CONTINUE_SEARCH);

            assert_ne!(unsafe { VirtualProtect(page1 as *const c_void, EVICT_PAGE, PAGE_NOACCESS, &mut old) }, 0);
            assert_eq!(invoke(0, page1 + 16), EXCEPTION_CONTINUE_SEARCH);

            assert_ne!(unsafe { VirtualProtect(page1 as *const c_void, EVICT_PAGE, PAGE_READWRITE, &mut old) }, 0);
        }

        #[test]
        fn probe_go_up_read_restores_and_retries_after_concurrent_rearm() {
            let _probe = ForceProbeGuard::new();
            let buf = VirtualPages::alloc(3);
            let base = buf.base();
            unsafe { std::ptr::write_bytes(buf.ptr.add(EVICT_PAGE), 0xA5, EVICT_PAGE) };
            let (lo, hi) = (base + EVICT_PAGE, base + 2 * EVICT_PAGE);
            assert!(probe_protect_span(lo, hi, Kind::Placed, 0x09, EVICT_PAGE as u64));

            let veh_before = EVICT_STATS.veh_read_faults.load(Relaxed);
            let layer_before = EVICT_STATS.layer_read_faults.load(Relaxed);

            let mut dst = vec![0x33u8; EVICT_PAGE];
            let mut attempts = 0usize;
            let ok = super::super::read_with_probe_restore(true, lo, &mut dst, LayerTag::Filled, |src, out| {
                attempts += 1;
                if attempts == 1 {
                    assert!(probe_protect_span(lo, hi, Kind::Placed, 0x09, EVICT_PAGE as u64));
                }
                crate::host::read_title(src, out)
            });

            assert!(ok, "retry after concurrent re-arm must succeed");
            assert_eq!(attempts, 2);
            assert!(dst.iter().all(|&b| b == 0xA5));
            assert_eq!(EVICT_STATS.layer_read_faults.load(Relaxed), layer_before + 2);
            assert_eq!(EVICT_STATS.veh_read_faults.load(Relaxed), veh_before);

            assert!(probe_protect_span(lo, hi, Kind::Placed, 0x09, EVICT_PAGE as u64));
            let layer_before_off = EVICT_STATS.layer_read_faults.load(Relaxed);
            let mut off_attempts = 0usize;
            let off_ok = super::super::read_with_probe_restore(false, lo, &mut dst, LayerTag::Filled, |src, out| {
                off_attempts += 1;
                crate::host::read_title(src, out)
            });
            assert!(!off_ok);
            assert_eq!(off_attempts, 1);
            assert_eq!(EVICT_STATS.layer_read_faults.load(Relaxed), layer_before_off);
        }
    }
}
