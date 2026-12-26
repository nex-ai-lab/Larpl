//! The title's reservations of memory, with the labels the title gave them.
//!
//! On the console every reservation says who may touch the memory:
//! `XMemVirtualAlloc`'s flags name the processors that reach it (CPU, GPU or
//! both) and its protection carries, above the host's bits, the GPU's access
//! (none, read-only, read-write), write-combining and coherence. The host has
//! no such bits and `larp_hle` drops them when it makes the reservation;
//! this table keeps them, by address.
//!
//! In diagnostics builds it also counts, per reservation, what this crate
//! does with the memory: the refreshes asked of its host copies of buffers,
//! the bytes read from it into them, the bytes read from it for any purpose
//! (textures, compares and diagnostics too), and the bytes fetched back and
//! compared after submissions. That is the title's own classification of memory set against
//! our copying, logged with the copy statistics.

// Only diagnostics builds count and log.
#![cfg_attr(not(feature = "diagnostics"), allow(dead_code))]

use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};

/// What is counted per reservation.
#[derive(Clone, Copy)]
enum Count {
    /// Refreshes of a host copy whose range starts here.
    Refreshes,
    /// The bytes those refreshes were asked about.
    Asked,
    /// Their time in microseconds.
    RefreshUs,
    /// Reads of title memory into a buffer's host copy that start here.
    Reads,
    /// Bytes read from here into buffers' host copies.
    Read,
    /// Reads of title memory for any purpose that start here.
    AllReads,
    /// Bytes read from here for any purpose.
    AllRead,
    /// Ranges compared after a submission that start here.
    Compares,
    /// Bytes of here compared after submissions.
    Compared,
    /// Bytes of those written back into title memory.
    WrittenBack,
    /// Microseconds refreshes that start here spent asking the write watch
    /// or the guards which pages were written.
    AskUs,
    /// Bytes read into buffers' host copies, by [`Why`] ([`WHYS`] counts).
    Why,
    /// In memory the GPU owns ([`owned`]): refreshes of
    /// its host copies asked for and not made, and their bytes.
    Kept = 16,
    KeptBytes,
    /// Shader writes declared on its host copies and not compared or put
    /// back, and their bytes.
    Unbacked,
    UnbackedBytes,
    /// The title's GPU copies with a side here, done on the card between
    /// host copies instead of in title memory, and their bytes.
    OnCard,
    OnCardBytes,
    /// Bytes written into title memory here by copies done in title memory
    /// (`crate::host::copy_mapped`), counted only in memory the GPU owns
    /// (copy-backs are [`Count::WrittenBack`]).
    Into,
}

const COUNTS: usize = 23;

/// Why a buffer's host copy read title memory.
#[derive(Clone, Copy)]
pub(crate) enum Why {
    /// The page was never copied before.
    First,
    /// The write watch or the guards said the page was written since.
    Written,
    /// The memory is not watched: copied whole at every refresh.
    Unwatched,
    /// A root view read by the engine's size: copied whole, nothing asked.
    BySize,
    /// A final range, copied once per generation (`crate::finals`).
    Final,
}

const WHYS: usize = 5;
const WHY_WORDS: [&str; WHYS] =
    ["never copied before", "said written", "not watched", "a root view by size", "a final range's one copy"];

struct Region {
    base: usize,
    len: usize,
    /// The allocation type, XMem flags and protection as the title passed
    /// them.
    kind: u32,
    flags: u64,
    protect: u32,
    counts: [AtomicU64; COUNTS],
}

static REGIONS: RwLock<Vec<Region>> = RwLock::new(Vec::new());

fn seqlock_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::perf_flags::env_bool_default_on(&ON, "LARP_REGIONS_SEQLOCK", "lock-free region lookups")
}

const SNAPSHOT_CAP: usize = 128;
const UNAVAILABLE: usize = usize::MAX;

/// Writers are serialized by the authoritative table's write guard. Every
/// payload word is atomic, including words read speculatively during a
/// write. A reader makes one attempt before using the authoritative table.
#[repr(align(64))]
struct RangeSnapshot<const N: usize> {
    sequence: AtomicU64,
    count: AtomicUsize,
    slots: [[AtomicUsize; 3]; N],
}

impl<const N: usize> RangeSnapshot<N> {
    const fn new() -> Self {
        Self {
            sequence: AtomicU64::new(0),
            count: AtomicUsize::new(0),
            slots: [const { [const { AtomicUsize::new(0) }; 3] }; N],
        }
    }

    fn publish(&self, ranges: Option<impl ExactSizeIterator<Item = [usize; 3]>>) {
        let sequence = self.sequence.load(Relaxed);
        self.sequence.store(sequence.wrapping_add(1), Relaxed);
        std::sync::atomic::fence(Release);
        let count = if let Some(ranges) = ranges.filter(|ranges| ranges.len() <= N) {
            let count = ranges.len();
            for (slot, range) in self.slots.iter().zip(ranges) {
                for (word, value) in slot.iter().zip(range) {
                    word.store(value, Relaxed);
                }
            }
            count
        } else {
            UNAVAILABLE
        };
        self.count.store(count, Relaxed);
        self.sequence.store(sequence.wrapping_add(2), Release);
    }

    fn read<T>(&self, query: impl FnOnce(&[[AtomicUsize; 3]]) -> T) -> Option<T> {
        let sequence = self.sequence.load(Acquire);
        if sequence & 1 != 0 {
            return None;
        }
        let slots = self.slots.get(..self.count.load(Relaxed))?;
        let result = query(slots);
        // If a payload read sees a later writer, these fences order that
        // writer's odd sequence store before the final sequence check.
        std::sync::atomic::fence(Acquire);
        (self.sequence.load(Acquire) == sequence).then_some(result)
    }
}

static OWNED_FAST: RangeSnapshot<SNAPSHOT_CAP> = RangeSnapshot::new();
static EXEC_READ_FAST: RangeSnapshot<SNAPSHOT_CAP> = RangeSnapshot::new();
static GRAPHICS_FAST: RangeSnapshot<SNAPSHOT_CAP> = RangeSnapshot::new();

fn snapshot_range(slot: &[AtomicUsize; 3]) -> (usize, usize, usize) {
    (slot[0].load(Relaxed), slot[1].load(Relaxed), slot[2].load(Relaxed))
}

fn floor(slots: &[[AtomicUsize; 3]], at: usize) -> Option<(usize, usize, usize)> {
    slots.partition_point(|s| s[0].load(Relaxed) <= at).checked_sub(1)
        .map(|i| snapshot_range(&slots[i]))
}

fn owned_meeting(
    slots: &[[AtomicUsize; 3]],
    at: usize,
    end: usize,
) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
    let below = slots.partition_point(|s| s[0].load(Relaxed) < end);
    slots[..below].iter().rev().map(snapshot_range).take_while(move |r| r.1 > at)
}

fn publish_owned(index: &RangeSnapshot<SNAPSHOT_CAP>, map: &BTreeMap<usize, (usize, Owner)>) {
    index.publish(Some(map.iter().map(|(&start, &(end, owner))| [start, end, owner as usize])));
}

fn publish_regions(
    execute: &RangeSnapshot<SNAPSHOT_CAP>,
    graphics: &RangeSnapshot<SNAPSHOT_CAP>,
    regions: &[Region],
) {
    let mut executable = Vec::new();
    let mut ambiguous = false;
    for (i, r) in regions.iter().enumerate().filter(|(_, r)| r.protect & GPU_EXECUTE_READ != 0) {
        let end = r.base + r.len;
        if regions.iter().enumerate().any(|(j, other)| {
            i != j && other.len <= r.len && other.base < end && r.base < other.base + other.len
        }) {
            ambiguous = true;
            break;
        }
        executable.push([r.base, end, 0]);
    }
    executable.sort_unstable();
    execute.publish((!ambiguous).then(|| executable.into_iter()));
    let runs = graphics_runs(regions.iter().filter(|r| r.flags == GRAPHICS_HEAP).map(|r| (r.base, r.len)).collect());
    graphics.publish(Some(runs.into_iter().map(|(start, end)| [start as usize, end as usize, 0])));
}
/// The same counts for memory in no reservation.
static OUTSIDE: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// The title's alias pool is owned by the GPU: its host copies are the
/// only holders of its bytes.
///
/// The pool is the reservation `xmem_aliaspool_reserve_va` makes for the
/// render targets and pass-lifetime buffers of the alias groups; the
/// placer maps the same physical pages under resources whose pass ranges
/// do not overlap. No CPU write or read of a pool resource's bytes is in
/// the title's code, and no resource there gets initial data.
/// Mirrored like other title memory, every
/// copy-back into one resource's range marked the pages of every resource
/// sharing them as written, and the next refresh of each read them again
/// (128 MB a frame, with no write of the title's there).
///
/// A host copy of a range wholly in the pool is a buffer in the card's
/// memory with no CPU side: it is never refreshed from title memory,
/// shader writes to it are not snapshotted, compared or put back, and the
/// title's GPU copies to or from it are done on the card between host
/// copies (`crate::list`). What still reads or writes pool bytes in title
/// memory is counted per reservation ([`log`]).
///
/// How the title reserves its alias pool: `XMemVirtualAlloc(0, size,
/// MEM_RESERVE | 64 KiB pages, 0x23, 0x2404)` (`xmem_aliaspool_reserve_va`
/// 0x145EB1FA0, its only call). Of the title's 23 calls of
/// `XMemVirtualAlloc` no other passes these three: the pager's pool view
/// reserves with 0x23 and 0x2004 (GPU read-write, not write-combined), the
/// write-combined heap and the graphics heap's region 3 commit, and the
/// latter with flags 0x27. Write-combined, GPU read-write memory that only
/// physical pages ever back.
pub(crate) const POOL: (u32, u64, u32) = (0x2040_2000, 0x23, 0x2404);

/// Who made a range of [`OWNED`] the GPU's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Owner {
    /// An alias pool reservation.
    Pool,
    /// A buffer of the write-combined heap taken from its creation to its
    /// release (`crate::wcheap`).
    Taken,
}

/// The ranges the GPU owns, by start: (end, who made it the GPU's). They do
/// not overlap, so the range an address lies in is the last one starting
/// at or below it: a lookup by address, however many buffers are taken.
/// The alias pool's reservation alive: the title gives a pool back with
/// `VirtualFree`, which we do not see; its next pool's reservation, or
/// another reservation over its addresses, is what says it is gone
/// ([`reserved`]). Taken buffers come and
/// go with the title's creation and release ([`take`], [`untake`]).
static OWNED: RwLock<BTreeMap<usize, (usize, Owner)>> = RwLock::new(BTreeMap::new());
/// Whether [`OWNED`] holds any range (asked first by [`owned`] and
/// [`touches_owned`], which draws and copies call).
static ANY_OWNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Whether [`OWNED`] holds a taken buffer (asked first by [`touches_taken`],
/// which every read of title memory calls): never set without the heap's
/// hooks.
static ANY_TAKEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Monotonic generation bumped on every [`take`] / [`untake`] under the
/// [`OWNED`] write guard after publishing [`OWNED_FAST`] and [`ANY_TAKEN`].
static TAKEN_EPOCH: AtomicU64 = AtomicU64::new(0);
/// Taken buffers now, and their bytes.
static TAKEN_NOW: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The frame each taken buffer was taken in, by start: said with what met
/// the buffer ([`taken_met`]). Locked after [`OWNED`], never before it.
static TAKEN_FRAME: std::sync::Mutex<BTreeMap<usize, u64>> = std::sync::Mutex::new(BTreeMap::new());

/// The taken buffers sharing a byte with `[at, at + len)`, for a log line:
/// of each its start, its length and the frame it was taken in.
fn taken_met(at: usize, len: usize) -> String {
    let end = at.saturating_add(len.max(1));
    let owned = owned_map();
    let frames = TAKEN_FRAME.lock().unwrap_or_else(|e| e.into_inner());
    let mut met: Vec<String> = meeting(&owned, at, end)
        .filter(|r| r.2 == Owner::Taken)
        .map(|r| match frames.get(&r.0) {
            Some(frame) => format!("{:#x}+{:#x} taken in frame {frame}", r.0, r.1 - r.0),
            None => format!("{:#x}+{:#x}", r.0, r.1 - r.0),
        })
        .collect();
    met.reverse();
    met.join(", ")
}

/// How many of a kind of read of bytes the GPU does not keep in title
/// memory are said one by one ([`stale_read`], [`window_over_taken`]);
/// after them, each one that doubles the count.
const SAID_EACH: u64 = 16;

fn owned_map() -> std::sync::RwLockReadGuard<'static, BTreeMap<usize, (usize, Owner)>> {
    OWNED.read().unwrap_or_else(|e| e.into_inner())
}

/// The ranges of `map` sharing a byte with `[at, end)`, highest first.
fn meeting(map: &BTreeMap<usize, (usize, Owner)>, at: usize, end: usize) -> impl Iterator<Item = (usize, usize, Owner)> + '_ {
    map.range(..end).rev().take_while(move |(_, v)| v.0 > at).map(|(&s, &(e, o))| (s, e, o))
}

/// How the title reserves its write-combined heap: `XMemVirtualAlloc(0,
/// size, MEM_COMMIT | MEM_RESERVE | 2 MiB pages, 0x283, 0x2404)` (memtype
/// 2, 0x141E1D4D6, its only call; `xmem_alloc_from_wc_heap` allocates from
/// it). Of the title's 23 calls of `XMemVirtualAlloc` no other passes these
/// three: the coherent heaps pass 0x183 and 0x22004, the nocache arena 64
/// KiB pages and 0x42404, the depth targets' private allocations 0x2004,
/// the alias pool 64 KiB pages and 0x23. CPU write-combined, GPU
/// read-write memory that the title's buffers with cpu_kind 0/1 are
/// allocated from (`crate::wcheap`).
const WC_HEAP: (u32, u64, u32) = (0x2000_3000, 0x283, 0x2404);

/// Lock-free append-only table of `[base, end)` ranges.
///
/// The title reserves only a handful of heaps (one write-combined, a few
/// coherent and committed) and keeps them for the whole run. Up to `INLINE`
/// ranges live in atomic `(base, end)` slots published by a single `Release`
/// store to `count`, so hot queries (`in_wc_heap`, `meets_wc_heap`,
/// `in_coherent`, `in_committed_heap`) take zero locks and zero atomic RMWs.
/// Any further ranges spill into `overflow`.
struct RangeSet<const INLINE: usize> {
    count: AtomicUsize,
    slots: [(AtomicUsize, AtomicUsize); INLINE],
    overflow: RwLock<Vec<(usize, usize)>>,
}

impl<const INLINE: usize> RangeSet<INLINE> {
    const fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            slots: [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; INLINE],
            overflow: RwLock::new(Vec::new()),
        }
    }

    /// Inserts `[base, base + len)` unless an existing range already covers it.
    /// Returns `true` if a new entry was added.
    fn add(&self, base: usize, len: usize) -> bool {
        let end = base.saturating_add(len);
        let mut overflow = self.overflow.write().unwrap_or_else(|e| e.into_inner());
        let count = self.count.load(Relaxed);
        let inline = count.min(INLINE);
        for i in 0..inline {
            let b = self.slots[i].0.load(Relaxed);
            let e = self.slots[i].1.load(Relaxed);
            if b <= base && end <= e {
                return false;
            }
        }
        if overflow.iter().any(|&(b, e)| b <= base && end <= e) {
            return false;
        }
        if count < INLINE {
            self.slots[count].0.store(base, Relaxed);
            self.slots[count].1.store(end, Relaxed);
            self.count.store(count + 1, Release);
        } else {
            overflow.push((base, end));
            self.count.store(count + 1, Release);
        }
        true
    }

    fn inline_contains(&self, count: usize, at: usize, end: usize) -> bool {
        self.slots[..count.min(INLINE)].iter().any(|(base, stop)| {
            base.load(Relaxed) <= at && end <= stop.load(Relaxed)
        })
    }

    /// Whether all of `[at, at + len)` lies inside one range; `len == 0` asks
    /// about the single byte at `at`.
    #[inline]
    fn contains(&self, at: usize, len: usize) -> bool {
        let count = self.count.load(Acquire);
        if count == 0 {
            return false;
        }
        let end = at.saturating_add(len.max(1));
        if self.inline_contains(count, at, end) {
            return true;
        }
        if count <= INLINE {
            return false;
        }
        self.overflow
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|&(b, e)| b <= at && end <= e)
    }

    fn inline_meets(&self, count: usize, at: usize, end: usize) -> bool {
        self.slots[..count.min(INLINE)].iter().any(|(base, stop)| {
            base.load(Relaxed) < end && at < stop.load(Relaxed)
        })
    }

    fn known_disjoint(&self, at: usize, end: usize) -> bool {
        let count = self.count.load(Acquire);
        count <= INLINE && !self.inline_meets(count, at, end)
    }

    /// Whether any byte of `[at, at + len)` lies inside a range; `len == 0`
    /// asks about the single byte at `at`.
    #[inline]
    fn meets(&self, at: usize, len: usize) -> bool {
        let count = self.count.load(Acquire);
        if count == 0 {
            return false;
        }
        let end = at.saturating_add(len.max(1));
        if self.inline_meets(count, at, end) {
            return true;
        }
        if count <= INLINE {
            return false;
        }
        self.overflow
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|&(b, e)| b < end && at < e)
    }

    #[cfg(feature = "diagnostics")]
    fn parts(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let count = self.count.load(Acquire);
        if count == 0 || from >= to {
            return Vec::new();
        }
        let mut parts = Vec::new();
        let inline = count.min(INLINE);
        for i in 0..inline {
            let b = self.slots[i].0.load(Relaxed);
            let e = self.slots[i].1.load(Relaxed);
            if b < to && from < e {
                parts.push((from.max(b), to.min(e)));
            }
        }
        if count > INLINE {
            for &(b, e) in self.overflow.read().unwrap_or_else(|e| e.into_inner()).iter() {
                if b < to && from < e {
                    parts.push((from.max(b), to.min(e)));
                }
            }
        }
        parts.sort_unstable();
        parts
    }
}

/// Inline capacity for [`WC_HEAPS`], [`COHERENT`] and [`COMMITTED`].
const HEAP_INLINE: usize = 8;

/// The write-combined heap's reservations.
static WC_HEAPS: RangeSet<HEAP_INLINE> = RangeSet::new();

/// Whether all of `[at, at + len)` lies in the write-combined heap's
/// reservation; a `len` of 0 asks about the byte at `at`.
#[inline]
pub(crate) fn in_wc_heap(at: usize, len: usize) -> bool {
    WC_HEAPS.contains(at, len)
}

/// Whether any of `[at, at + len)` lies in the write-combined heap.
#[inline]
pub(crate) fn meets_wc_heap(at: usize, len: usize) -> bool {
    WC_HEAPS.meets(at, len)
}

/// The parts of `[from, to)` in the write-combined heap, in order.
#[cfg(feature = "diagnostics")]
pub(crate) fn wc_heap_parts(from: usize, to: usize) -> Vec<(usize, usize)> {
    WC_HEAPS.parts(from, to)
}

/// Whether these arguments of `XMemVirtualAlloc` are the write-combined
/// heap's ([`WC_HEAP`]).
pub(crate) fn is_wc_heap(kind: u32, flags: u64, protect: u32) -> bool {
    (kind, flags, protect) == WC_HEAP
}

/// A reservation of `[base, base + len)` with these arguments: noted if it
/// is the write-combined heap's.
fn wc_heap(base: usize, len: usize, kind: u32, flags: u64, protect: u32) {
    if (kind, flags, protect) != WC_HEAP {
        return;
    }
    if !WC_HEAPS.add(base, len) {
        return;
    }
    tracing::debug!(
        base = format_args!("{base:#x}"),
        len = format_args!("{len:#x}"),
        "write-combined heap: its reservation (its buffers' final ranges)"
    );
}

/// The console's "GPU coherent" label in a reservation's protection. The
/// title's coherent heaps (memtypes 0, 4 and 5, its general heap) are made
/// with flags 0x183 and protection 0x22004; buffers with cpu_kind 2 or 3
/// are allocated from them.
const GPU_COHERENT: u32 = 0x2_0000;

/// The reservations whose protection carries [`GPU_COHERENT`].
static COHERENT: RangeSet<HEAP_INLINE> = RangeSet::new();

/// Whether all of `[at, at + len)` lies in one reservation labelled GPU
/// coherent; a `len` of 0 asks about the byte at `at`.
#[inline]
pub(crate) fn in_coherent(at: usize, len: usize) -> bool {
    COHERENT.contains(at, len)
}

/// A reservation of `[base, base + len)` with protection `protect`: noted
/// if it is labelled GPU coherent.
fn coherent(base: usize, len: usize, protect: u32) {
    if protect & GPU_COHERENT == 0 {
        return;
    }
    COHERENT.add(base, len);
}

/// The title's heaps committed at their reservation: the write-combined
/// heap and the coherent heaps, each made by one call that reserves and
/// commits it read-write (memtype 2,
/// and memtypes 0, 4 and 5, "commit 2 MB"). The runtime answers such a call
/// with plain committed memory and maps no view into it, the title has no
/// call that changes a protection, and it frees them only as it ends: their
/// bytes are readable for the run (`crate::safecopy::read`). The
/// write-combined heap committed as it is used (`crate::wcdemand`) stays
/// one of them: a read outside a live allocation commits its page.
static COMMITTED: RangeSet<HEAP_INLINE> = RangeSet::new();

/// Whether all of `[at, at + len)` lies in one of the title's heaps
/// committed at their reservation; a `len` of 0 asks about the byte at
/// `at`.
#[inline]
pub(crate) fn in_committed_heap(at: usize, len: usize) -> bool {
    COMMITTED.contains(at, len)
}

/// A coherent descriptor-heap range committed for the run. Unknown,
/// overflowed, guarded and demand-committed ranges are refused here.
pub(crate) fn descriptor_bytes_committed(at: usize, len: usize) -> bool {
    let Some(end) = at.checked_add(len) else { return false };
    COMMITTED.inline_contains(COMMITTED.count.load(Acquire), at, end)
        && WC_HEAPS.known_disjoint(at, end)
        && GUARDED.known_disjoint(at, end)
}

/// Host protection mask including `PAGE_GUARD` (bit 8, matching `xmem::HOST_PROTECTION`).
const HOST_PROTECTION: u32 = 0x1ff;
const PAGE_GUARD: u32 = 0x100;

/// Reservations carrying `PAGE_GUARD`: must never be read via direct/assembly
/// copies (which do not trap `EXCEPTION_GUARD_PAGE` and would strip the guard).
static GUARDED: RangeSet<HEAP_INLINE> = RangeSet::new();

/// Whether any byte of `[at, at + len)` lies in a reservation marked with
/// `PAGE_GUARD`; a `len` of 0 asks about the byte at `at`.
#[inline]
pub(crate) fn meets_guarded(at: usize, len: usize) -> bool {
    GUARDED.meets(at, len)
}

fn guarded(base: usize, len: usize, protect: u32) {
    if protect & PAGE_GUARD != 0 {
        GUARDED.add(base, len);
    }
}

static LAYOUT_EPOCH: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    static EPOCH_BEFORE_RESERVATION_PUBLISH: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

#[inline]
pub(crate) fn layout_epoch() -> u64 {
    LAYOUT_EPOCH.load(Acquire)
}

pub(crate) fn protection_changed() {
    LAYOUT_EPOCH.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
}

pub(crate) fn reservation_holding(at: usize, len: usize) -> Option<(usize, usize)> {
    let end = at.checked_add(len.max(1))?;
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let holder = smallest(&regions, at)?;
    let stop = holder.base + holder.len;
    (end <= stop).then_some((holder.base, stop))
}

// Exact payloads of live list uploads and XMemAllocDefault blocks. Keep these
// out of REGIONS: they are neither VM reservations nor graphics owners.
static LIVE_READ_SOURCES: RwLock<BTreeMap<usize, usize>> = RwLock::new(BTreeMap::new());
static LIVE_READ_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Publishes a live heap or slab payload for kernel copies.
///
/// # Safety
/// The entire range must be committed, must never acquire PAGE_GUARD while
/// registered, and must be forgotten before the allocator can reuse it.
pub unsafe fn note_live_read_source(base: usize, len: usize) {
    if len != 0 && let Some(end) = base.checked_add(len) {
        LIVE_READ_SOURCES.write().unwrap_or_else(|e| e.into_inner()).insert(base, end);
    }
}

/// Retires the payload at its exact base before releasing the allocation.
pub fn forget_live_read_source(base: usize) {
    let mut sources = LIVE_READ_SOURCES.write().unwrap_or_else(|e| e.into_inner());
    if sources.remove(&base).is_some() {
        LIVE_READ_EPOCH.fetch_add(1, Release);
    }
}

/// Repeated reads of the same payload take no lock. Only retirement can
/// invalidate a positive answer, so unrelated allocations leave it warm.
pub(crate) fn in_live_read_source(at: usize, len: usize) -> bool {
    thread_local! {
        static LAST: std::cell::Cell<(usize, usize, u64)> = const { std::cell::Cell::new((0, 0, 0)) };
    }
    let Some(end) = at.checked_add(len.max(1)) else { return false };
    let epoch = LIVE_READ_EPOCH.load(Acquire);
    LAST.with(|last| {
        let (base, stop, seen) = last.get();
        if seen == epoch && base <= at && end <= stop {
            return true;
        }
        let sources = LIVE_READ_SOURCES.read().unwrap_or_else(|e| e.into_inner());
        let Some((&base, &stop)) = sources.range(..=at).next_back().filter(|&(_, &stop)| end <= stop) else {
            return false;
        };
        last.set((base, stop, LIVE_READ_EPOCH.load(Relaxed)));
        true
    })
}

/// A reservation of `[base, base + len)` with these arguments: noted if it
/// is the write-combined heap's or one labelled GPU coherent, and the call
/// commits it readable and writable without `PAGE_GUARD`.
fn committed_heap(base: usize, len: usize, kind: u32, flags: u64, protect: u32) {
    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_READWRITE: u32 = 4;
    let heap = (kind, flags, protect) == WC_HEAP || protect & GPU_COHERENT != 0;
    if !heap || kind & MEM_COMMIT == 0 || protect & HOST_PROTECTION != PAGE_READWRITE {
        return;
    }
    COMMITTED.add(base, len);
}

/// Whether all of `[at, at + len)` is memory the GPU owns;
/// a `len` of 0 asks about the byte at `at`.
pub(crate) fn owned(at: usize, len: usize) -> bool {
    let end = at.saturating_add(len.max(1));
    if seqlock_on() && let Some(found) = OWNED_FAST.read(|slots| floor(slots, at).is_some_and(|r| end <= r.1)) {
        return found;
    }
    if !ANY_OWNED.load(Relaxed) {
        return false;
    }
    owned_map().range(..=at).next_back().is_some_and(|(_, v)| end <= v.0)
}

/// Whether any of `[at, at + len)` is memory the GPU owns.
pub(crate) fn touches_owned(at: usize, len: usize) -> bool {
    let end = at.saturating_add(len.max(1));
    if seqlock_on() && let Some(found) = OWNED_FAST.read(|slots| owned_meeting(slots, at, end).next().is_some()) {
        return found;
    }
    if !ANY_OWNED.load(Relaxed) {
        return false;
    }
    meeting(&owned_map(), at, end).next().is_some()
}

/// Whether any of `[at, at + len)` lies in a taken buffer
/// (`crate::wcheap`): a read of title memory there reads bytes the GPU no
/// longer keeps in it. One atomic load while no buffer is taken.
#[inline]
pub(crate) fn touches_taken(at: usize, len: usize) -> bool {
    if !ANY_TAKEN.load(Acquire) {
        return false;
    }
    let end = at.saturating_add(len.max(1));
    if seqlock_on() && let Some(found) = OWNED_FAST.read(|slots| {
        owned_meeting(slots, at, end).any(|r| r.2 == Owner::Taken as usize)
    }) {
        return found;
    }
    meeting(&owned_map(), at, end).any(|r| r.2 == Owner::Taken)
}

/// Whether all of `[at, at + len)` lies in one taken buffer.
pub(crate) fn in_taken(at: usize, len: usize) -> bool {
    if !ANY_TAKEN.load(Acquire) {
        return false;
    }
    let end = at.saturating_add(len.max(1));
    if seqlock_on() && let Some(found) = OWNED_FAST.read(|slots| {
        floor(slots, at).is_some_and(|r| end <= r.1 && r.2 == Owner::Taken as usize)
    }) {
        return found;
    }
    owned_map().range(..=at).next_back().is_some_and(|(_, v)| end <= v.0 && v.1 == Owner::Taken)
}

/// Sample before looking up a [`taken_gap`], then compare on each reuse.
/// Sampling only after lookup could tag an old gap with a newer generation.
/// Bumped under [`OWNED`] after publishing both [`OWNED_FAST`] and [`ANY_TAKEN`].
#[inline]
pub(crate) fn taken_epoch() -> u64 {
    TAKEN_EPOCH.load(Acquire)
}

fn taken_gap_in_slots(slots: &[[AtomicUsize; 3]], address: usize, end: usize) -> Option<(usize, usize)> {
    if owned_meeting(slots, address, end).any(|r| r.2 == Owner::Taken as usize) {
        return None;
    }
    let split = slots.partition_point(|s| s[0].load(Relaxed) < address);
    let lo = slots[..split]
        .iter()
        .rev()
        .map(snapshot_range)
        .find(|r| r.2 == Owner::Taken as usize)
        .map(|r| r.1)
        .unwrap_or(0);
    let hi = slots[split..]
        .iter()
        .map(snapshot_range)
        .find(|r| r.2 == Owner::Taken as usize)
        .map(|r| r.0)
        .unwrap_or(usize::MAX);
    Some((lo, hi))
}

fn taken_gap_in_map(map: &BTreeMap<usize, (usize, Owner)>, address: usize, end: usize) -> Option<(usize, usize)> {
    if meeting(map, address, end).any(|r| r.2 == Owner::Taken) {
        return None;
    }
    let lo = map
        .range(..address)
        .rev()
        .find(|(_, v)| v.1 == Owner::Taken)
        .map(|(_, v)| v.0)
        .unwrap_or(0);
    let hi = map
        .range(address..)
        .find(|(_, v)| v.1 == Owner::Taken)
        .map(|(&s, _)| s)
        .unwrap_or(usize::MAX);
    Some((lo, hi))
}

/// The taken-free gap holding `[address, address + len)`: `(lo, hi)` with
/// `lo <= address` and `address.saturating_add(len.max(1)) <= hi`, bounded by
/// the taken buffers around it (`0` below the first, `usize::MAX` above the
/// last). `None` if `[address, address + len)` touches a taken buffer.
pub(crate) fn taken_gap(address: usize, len: usize) -> Option<(usize, usize)> {
    if !ANY_TAKEN.load(Acquire) {
        return Some((0, usize::MAX));
    }
    let end = address.saturating_add(len.max(1));
    if seqlock_on()
        && let Some(gap) = OWNED_FAST.read(|slots| taken_gap_in_slots(slots, address, end))
    {
        return gap;
    }
    taken_gap_in_map(&owned_map(), address, end)
}

/// The starts of the taken buffers sharing a byte with `[at, at + len)`.
pub(crate) fn taken_meeting(at: usize, len: usize) -> Vec<usize> {
    if !ANY_TAKEN.load(Acquire) {
        return Vec::new();
    }
    let end = at.saturating_add(len.max(1));
    if seqlock_on() && let Some(found) = OWNED_FAST.read(|slots| {
        owned_meeting(slots, at, end).filter(|r| r.2 == Owner::Taken as usize).map(|r| r.0).collect()
    }) {
        return found;
    }
    meeting(&owned_map(), at, end).filter(|r| r.2 == Owner::Taken).map(|r| r.0).collect()
}

#[inline]
pub(crate) fn any_taken() -> bool {
    ANY_TAKEN.load(Acquire)
}

pub(crate) fn taken_parts(from: usize, to: usize) -> Vec<(usize, usize)> {
    if from >= to || !any_taken() {
        return Vec::new();
    }
    let clip = |(start, end): (usize, usize)| (start.max(from), end.min(to));
    if seqlock_on() && let Some(found) = OWNED_FAST.read(|slots| {
        owned_meeting(slots, from, to)
            .filter(|r| r.2 == Owner::Taken as usize)
            .map(|r| clip((r.0, r.1)))
            .collect::<Vec<_>>()
    }) {
        return found;
    }
    meeting(&owned_map(), from, to).filter(|r| r.2 == Owner::Taken).map(|r| clip((r.0, r.1))).collect()
}

/// The buffer at `[start, start + len)` of the write-combined heap is the
/// GPU's from now on (`crate::wcheap`). False, and nothing changes, if any
/// of it is the GPU's already.
pub(crate) fn take(start: usize, len: usize) -> bool {
    let Some(end) = start.checked_add(len).filter(|_| len > 0) else { return false };
    let mut owned = OWNED.write().unwrap_or_else(|e| e.into_inner());
    if meeting(&owned, start, end).next().is_some() {
        return false;
    }
    owned.insert(start, (end, Owner::Taken));
    TAKEN_FRAME.lock().unwrap_or_else(|e| e.into_inner()).insert(start, crate::frame::current());
    TAKEN_NOW[0].fetch_add(1, Relaxed);
    TAKEN_NOW[1].fetch_add(len as u64, Relaxed);
    if seqlock_on() {
        publish_owned(&OWNED_FAST, &owned);
    }
    ANY_OWNED.store(true, Release);
    ANY_TAKEN.store(true, Release);
    TAKEN_EPOCH.fetch_add(1, Release);
    drop(owned);
    if crate::uma_harvest::on() {
        crate::uma_harvest::taken(start, len, crate::wcheap::creation_tag());
    }
    true
}

/// The taken buffer at `start` is no longer the GPU's (its release, or a
/// creation that failed). False if none was taken there.
pub(crate) fn untake(start: usize) -> bool {
    let mut owned = OWNED.write().unwrap_or_else(|e| e.into_inner());
    let Some(&(end, Owner::Taken)) = owned.get(&start) else { return false };
    owned.remove(&start);
    TAKEN_FRAME.lock().unwrap_or_else(|e| e.into_inner()).remove(&start);
    let left = TAKEN_NOW[0].fetch_sub(1, Relaxed) - 1;
    TAKEN_NOW[1].fetch_sub((end - start) as u64, Relaxed);
    if seqlock_on() {
        publish_owned(&OWNED_FAST, &owned);
    }
    ANY_OWNED.store(!owned.is_empty(), Release);
    if left == 0 {
        ANY_TAKEN.store(false, Release);
    }
    TAKEN_EPOCH.fetch_add(1, Release);
    drop(owned);
    if crate::uma_harvest::on() {
        crate::uma_harvest::untaken(start);
    }
    crate::rt::staging_released(start, end);
    true
}

/// Taken buffers now and their bytes.
pub(crate) fn taken_now() -> [u64; 2] {
    std::array::from_fn(|i| TAKEN_NOW[i].load(Relaxed))
}

/// The alias pool's reservations now: (start, end).
pub(crate) fn pool_ranges() -> Vec<(usize, usize)> {
    owned_map().iter().filter(|(_, v)| v.1 == Owner::Pool).map(|(&s, v)| (s, v.0)).collect()
}

/// The alias pool's reservations the title has made ([`own`]): one for each
/// time it places the pool, the first and at every frame reset.
static POOL_PLACEMENTS: AtomicU64 = AtomicU64::new(0);

/// How many times the title has reserved its alias pool: a reservation at
/// addresses an earlier one had is another placement, with other pages
/// under them.
pub(crate) fn pool_placements() -> u64 {
    POOL_PLACEMENTS.load(Relaxed)
}

/// The alias pool's reservation that holds `address`.
pub(crate) fn pool_range_of(address: usize) -> Option<(usize, usize)> {
    if seqlock_on() && let Some(found) = OWNED_FAST.read(|slots| {
        floor(slots, address).filter(|r| r.2 == Owner::Pool as usize && address < r.1)
            .map(|(start, end, _)| (start, end))
    }) {
        return found;
    }
    owned_map().range(..=address).next_back().filter(|(_, v)| v.1 == Owner::Pool && address < v.0).map(|(&s, v)| (s, v.0))
}

/// The pages of title memory in `[from, to)` that show a physical page now,
/// in address order, each with that page's name ([`MappedPages`]). `None`
/// where `larp_hle` cannot say without waiting, or gave no way to ask.
pub(crate) fn pool_pages(from: usize, to: usize) -> Option<Vec<(usize, [usize; 2])>> {
    let mut pages = Vec::new();
    MAPPED_PAGES.get()?(from, to, &mut pages).then_some(pages)
}

/// What `larp_hle`, which maps the title's physical pages
/// (`XMemMapPhysicalPages`), says is mapped in `[from, to)` now: for each
/// 64 KiB page of title memory there that shows a physical page, its
/// address and that page as two numbers, the same for one physical page
/// at every address it is mapped at. `false`, with nothing listed, where
/// it cannot say now without waiting.
pub type MappedPages = fn(from: usize, to: usize, out: &mut Vec<(usize, [usize; 2])>) -> bool;

/// [`MappedPages`], once `larp_hle` gives it ([`mapped_pages_from`]).
static MAPPED_PAGES: std::sync::OnceLock<MappedPages> = std::sync::OnceLock::new();

/// `larp_hle` gives the way to ask what physical pages are mapped where
/// ([`MappedPages`]): for the alias pool's layout on the host
/// ([`pool_pages`]) and its line ([`log_pool`]).
pub fn mapped_pages_from(pages: MappedPages) {
    let _ = MAPPED_PAGES.set(pages);
}

/// Logs what the alias pool's reservation holds on the card and in
/// physical pages: the host copies of buffers in it (`crate::shadow`), of
/// textures in it (`textures`: each one's title memory, start and end, and
/// its host copy's bytes, from `crate::resource::census`), and the
/// physical pages the title mapped under it ([`MappedPages`]): how many
/// distinct ones, how many of its addresses show one, and which of them
/// lie under a host copy. The title maps one physical page under several
/// resources whose passes do not overlap; a host copy is memory of its own
/// per resource.
///
/// `LARP_ALIAS_POOL_DUMP=1`: with it, a line for each resource of the
/// pool the layer knows (`all`: every texture whose object lies in it,
/// with its host copy's bytes or 0 and its kind; and the buffers' host
/// copies), with the physical pages under it as numbers of this dump's own
/// (runs `a-b`): which resources the title has share pages, for working out
/// offline how the host could share memory between them.
#[cfg(feature = "diagnostics")]
pub(crate) fn log_pool(textures: &[(usize, usize, u64)], all: &[(usize, usize, u64, usize)]) {
    const PAGE: usize = 64 << 10;
    let mib = |v: u64| v as f64 / (1 << 20) as f64;
    let pool = pool_ranges();
    if pool.is_empty() {
        tracing::debug!("memory of the alias pool: no reservation of it alive");
        return;
    }
    let reserved: usize = pool.iter().map(|&(s, e)| e - s).sum();
    // The ranges of each kind of host copy, by start, each with the
    // highest end up to it (windows may overlap): an address page lies
    // under one of them if the highest end among those starting before the
    // page's end is past the page's start.
    fn under(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        ranges.sort_unstable();
        let mut high = 0;
        for range in &mut ranges {
            high = high.max(range.1);
            range.1 = high;
        }
        ranges
    }
    fn lies(ranges: &[(usize, usize)], at: usize) -> bool {
        let i = ranges.partition_point(|&(s, _)| s < at + PAGE);
        i > 0 && ranges[i - 1].1 > at
    }
    // Buffers' copies and windows', each as `crate::shadow` makes it in
    // the card's memory (64 KiB steps).
    let mut buffers = [0u64; 4];
    let mut buffer_ranges = Vec::new();
    static DUMP: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("LARP_ALIAS_POOL_DUMP").is_some_and(|v| v == "1"));
    let mut window_ranges = Vec::new();
    for &(from, to) in &pool {
        for (start, len, window) in crate::shadow::owned_in(from as u64, to as u64) {
            let i = if window { 2 } else { 0 };
            buffers[i] += 1;
            buffers[i + 1] += len.next_multiple_of(PAGE as u64);
            let range = (start as usize, (start + len) as usize);
            if window { window_ranges.push(range) } else { buffer_ranges.push(range) }
        }
    }
    let buffer_raw = buffer_ranges.clone();
    let buffer_ranges = under(buffer_ranges);
    let window_ranges = under(window_ranges);
    let texture_ranges = under(textures.iter().map(|&(s, e, _)| (s, e)).collect());
    let texture_host: u64 = textures.iter().map(|t| t.2).sum();
    let texture_title: u64 = textures.iter().map(|t| (t.1 - t.0) as u64).sum();
    let pages = match MAPPED_PAGES.get() {
        None => "physical pages not known: larp_hle gave no way to ask".to_owned(),
        Some(ask) => {
            // Asked with no lock of ours held: `larp_hle` calls into
            // this crate under its own lock.
            let mut mapped = Vec::new();
            let known = pool.iter().all(|&(from, to)| ask(from, to, &mut mapped));
            if known && *DUMP {
                // The physical pages by a number of this dump's, in the
                // order of their own names.
                let mut names: Vec<[usize; 2]> = mapped.iter().map(|m| m.1).collect();
                names.sort_unstable();
                names.dedup();
                let number: std::collections::HashMap<[usize; 2], usize> = names.iter().enumerate().map(|(i, &n)| (n, i)).collect();
                let by_address: std::collections::BTreeMap<usize, usize> = mapped.iter().map(|&(at, page)| (at, number[&page])).collect();
                let line = |kind: &str, start: usize, end: usize, host: u64| {
                    let mut runs = String::new();
                    let mut run: Option<(usize, usize)> = None;
                    let close = |run: (usize, usize), runs: &mut String| {
                        if !runs.is_empty() {
                            runs.push(',');
                        }
                        if run.0 == run.1 { runs.push_str(&run.0.to_string()) } else { runs.push_str(&format!("{}-{}", run.0, run.1)) }
                    };
                    for (_, &page) in by_address.range(start & !(PAGE - 1)..end) {
                        run = match run {
                            Some((a, b)) if page == b + 1 => Some((a, page)),
                            Some(r) => {
                                close(r, &mut runs);
                                Some((page, page))
                            }
                            None => Some((page, page)),
                        };
                    }
                    if let Some(r) = run {
                        close(r, &mut runs);
                    }
                    tracing::debug!("alias pool dump: {kind} at {start:#x} title bytes {} host bytes {host} pages {runs}", end - start);
                };
                tracing::debug!("alias pool dump: begins, {} physical pages, {} textures, {} buffers", names.len(), all.len(), buffer_raw.len());
                for &(start, end, host, kind) in all {
                    line(crate::resource::KINDS[kind], start, end, host);
                }
                for &(start, end) in &buffer_raw {
                    line("buffer", start, end, ((end - start) as u64).next_multiple_of(PAGE as u64));
                }
                tracing::debug!("alias pool dump: ends");
            }
            // Per address page: under a buffer's copy (1), a texture's (2),
            // a window's (4). Per physical page: how many address pages
            // show it, and the kinds of copy any of them lies under.
            let mut by_address = [0u64; 4];
            let mut physical: std::collections::HashMap<[usize; 2], (u64, u8)> =
                std::collections::HashMap::with_capacity(mapped.len());
            for &(at, page) in &mapped {
                let kinds = u8::from(lies(&buffer_ranges, at))
                    | u8::from(lies(&texture_ranges, at)) << 1
                    | u8::from(lies(&window_ranges, at)) << 2;
                for (bit, n) in by_address.iter_mut().take(3).enumerate() {
                    *n += u64::from(kinds >> bit & 1);
                }
                by_address[3] += u64::from(kinds == 0);
                let entry = physical.entry(page).or_default();
                entry.0 += 1;
                entry.1 |= kinds;
            }
            let shared: u64 = physical.values().filter(|p| p.0 > 1).map(|p| p.0).sum();
            let most = physical.values().map(|p| p.0).max().unwrap_or(0);
            // Distinct physical pages any of whose address pages lies under
            // a buffer's copy, a texture's, either, a window's, none of
            // these at any address.
            let mut distinct = [0u64; 5];
            for &(_, kinds) in physical.values() {
                distinct[0] += u64::from(kinds & 1 != 0);
                distinct[1] += u64::from(kinds & 2 != 0);
                distinct[2] += u64::from(kinds & 3 != 0);
                distinct[3] += u64::from(kinds & 4 != 0);
                distinct[4] += u64::from(kinds == 0);
            }
            let page_mib = |n: u64| mib(n * PAGE as u64);
            let [b, t, e, w, none] = distinct;
            if !known {
                "physical pages not known this time: a mapping call held their table".to_owned()
            } else {
                format!(
                    "address pages mapped {} ({:.1} MiB) of {}; distinct physical pages under them {} ({:.1} MiB); \
                     address pages whose physical page another address page of the pool shows too {}, the most address \
                     pages one physical page shows at {most}; distinct physical pages any of whose address pages lies \
                     under a buffer's host copy {b} ({:.1} MiB), a texture's {t} ({:.1} MiB), either {e} ({:.1} MiB), a \
                     window's {w} ({:.1} MiB), none of these at any address {none} ({:.1} MiB); address pages under a \
                     buffer's host copy {}, a texture's {}, a window's {}, none {}",
                    mapped.len(),
                    page_mib(mapped.len() as u64),
                    reserved / PAGE,
                    physical.len(),
                    page_mib(physical.len() as u64),
                    shared,
                    page_mib(b),
                    page_mib(t),
                    page_mib(e),
                    page_mib(w),
                    page_mib(none),
                    by_address[0],
                    by_address[1],
                    by_address[2],
                    by_address[3],
                )
            }
        }
    };
    tracing::debug!(
        "memory of the alias pool: reserved {} ({:.1} MiB); host copies of buffers in it {} {:.1} MiB, of windows \
         outside buffers {} {:.1} MiB, of textures {} {:.1} MiB ({:.1} MiB of title memory); {pages}",
        pool.iter().map(|&(s, e)| format!("{s:#x}+{:#x}", e - s)).collect::<Vec<_>>().join(", "),
        mib(reserved as u64),
        buffers[0],
        mib(buffers[1]),
        buffers[2],
        mib(buffers[3]),
        textures.len(),
        mib(texture_host),
        mib(texture_title),
    );
}

/// The owned ranges as they change with a reservation of `[base, base +
/// len)`: added if it is the pool's, else, where we chose the address (not
/// a part of a reservation the title placed itself), cut out of the pool's
/// ranges: the pool that held those addresses was given back. Taken buffers
/// lie in the write-combined heap, which is never given back.
fn own(base: usize, len: usize, kind: u32, flags: u64, protect: u32, title_placed: bool) {
    if title_placed && (kind, flags, protect) != POOL {
        return;
    }
    let mut owned = OWNED.write().unwrap_or_else(|e| e.into_inner());
    let end = base + len;
    if (kind, flags, protect) == POOL {
        POOL_PLACEMENTS.fetch_add(1, Relaxed);
        let held = owned.range(..=base).next_back().is_some_and(|(_, v)| end <= v.0);
        if !held {
            // One pool at a time: the title releases the whole pool before
            // it reserves the next (a frame reset, a rebuild), so the
            // ranges of an earlier one are free addresses by now.
            let gone: Vec<(usize, usize)> =
                owned.iter().filter(|(_, v)| v.1 == Owner::Pool).map(|(&b, v)| (b, v.0)).collect();
            for (b, e) in gone {
                owned.remove(&b);
                tracing::debug!(
                    base = format_args!("{b:#x}"),
                    len = format_args!("{:#x}", e - b),
                    "alias pool: a reservation of it was given back: the title reserved its next pool"
                );
            }
            owned.insert(base, (end, Owner::Pool));
            tracing::debug!(
                base = format_args!("{base:#x}"),
                len = format_args!("{len:#x}"),
                "alias pool: its reservation (its memory is the GPU's)"
            );
        }
    } else {
        let cut: Vec<(usize, usize)> =
            meeting(&owned, base, end).filter(|r| r.2 == Owner::Pool).map(|r| (r.0, r.1)).collect();
        for (b, e) in cut {
            tracing::debug!(
                base = format_args!("{b:#x}"),
                len = format_args!("{:#x}", e - b),
                by = format_args!("{base:#x}+{len:#x}"),
                "alias pool: a reservation of it was given back: another reservation lies over it"
            );
            owned.remove(&b);
            if b < base {
                owned.insert(b, (base, Owner::Pool));
            }
            if end < e {
                owned.insert(end, (e, Owner::Pool));
            }
        }
    }
    if seqlock_on() {
        publish_owned(&OWNED_FAST, &owned);
    }
    ANY_OWNED.store(!owned.is_empty(), Relaxed);
}

/// The title reserved `[base, base + len)` with these arguments of
/// `XMemVirtualAlloc`. A reservation inside an earlier one (the parts of a
/// placeholder the title split, each with its own protection) is kept beside
/// it: an address belongs to the smallest reservation that holds it.
/// `title_placed`: the title gave the address (a part of a reservation of
/// its own), we did not choose it.
pub fn reserved(base: usize, len: usize, kind: u32, flags: u64, protect: u32, title_placed: bool) {
    if len == 0 {
        return;
    }
    RESERVED.fetch_add(1, Relaxed);
    own(base, len, kind, flags, protect, title_placed);
    wc_heap(base, len, kind, flags, protect);
    coherent(base, len, protect);
    guarded(base, len, protect);
    committed_heap(base, len, kind, flags, protect);
    let mut regions = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    #[cfg(test)]
    EPOCH_BEFORE_RESERVATION_PUBLISH.set(Some(layout_epoch()));
    if let Some(r) = regions.iter_mut().find(|r| r.base == base && r.len == len) {
        (r.kind, r.flags, r.protect) = (kind, flags, protect);
    } else {
        regions.push(Region {
            base,
            len,
            kind,
            flags,
            protect,
            counts: [const { AtomicU64::new(0) }; COUNTS],
        });
    }
    if seqlock_on() {
        publish_regions(&EXEC_READ_FAST, &GRAPHICS_FAST, &regions);
    }
    protection_changed();
}

fn smallest(regions: &[Region], at: usize) -> Option<&Region> {
    regions.iter().filter(|r| r.base <= at && at - r.base < r.len).min_by_key(|r| r.len)
}

/// The counters of the reservation `at` lies in, and where the next border
/// of any reservation above `at` is.
fn counters(regions: &[Region], at: usize) -> (&[AtomicU64; COUNTS], usize) {
    let border = regions
        .iter()
        .flat_map(|r| [r.base, r.base + r.len])
        .filter(|&b| b > at)
        .min()
        .unwrap_or(usize::MAX);
    (smallest(regions, at).map_or(&OUTSIDE, |r| &r.counts), border)
}

/// One event at `from` with `bytes[from..to)` split at the borders of the
/// reservations.
fn count(from: usize, to: usize, event: Count, bytes: Count) {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let mut at = from;
    while at < to {
        let (c, border) = counters(&regions, at);
        if at == from {
            c[event as usize].fetch_add(1, Relaxed);
        }
        let upto = border.min(to);
        c[bytes as usize].fetch_add((upto - at) as u64, Relaxed);
        at = upto;
    }
}

/// The console's "GPU execute-read" label in a reservation's protection:
/// on the graphics heap only the transient pool carries it (R2;
/// the census line of reservation
/// 0xce90000+0x1b00000, protection 0x8404). The GPU never writes such
/// memory.
const GPU_EXECUTE_READ: u32 = 0x8000;

/// Whether all of `[at, at + len)` lies in one reservation labelled GPU
/// execute-read that is the smallest holding each of its bytes (no
/// reservation with labels of its own inside it meets the range).
pub(crate) fn in_execute_read(at: usize, len: usize) -> bool {
    let end = at.saturating_add(len.max(1));
    if seqlock_on() && let Some(found) = EXEC_READ_FAST.read(|slots| {
        floor(slots, at).is_some_and(|r| at < r.1 && end <= r.1)
    }) {
        return found;
    }
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let Some(holder) = smallest(&regions, at) else {
        return false;
    };
    holder.protect & GPU_EXECUTE_READ != 0
        && end <= holder.base + holder.len
        && !regions.iter().any(|r| r.base > at && r.base < end && r.len < holder.len)
}

/// The base of the smallest reservation that holds `address`, 0 if none does.
#[cfg(feature = "diagnostics")]
pub(crate) fn base_of(address: usize) -> usize {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    regions
        .iter()
        .filter(|r| r.base <= address && address - r.base < r.len)
        .min_by_key(|r| r.len)
        .map_or(0, |r| r.base)
}

/// The reservation at `base` (as [`base_of`] gives it) in words: its range
/// and what it is, by the class the layer knows it as, else by its labels.
#[cfg(feature = "diagnostics")]
pub(crate) fn describe(base: usize) -> String {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let Some(r) = regions.iter().filter(|r| r.base == base).min_by_key(|r| r.len) else {
        return "memory in no reservation".to_owned();
    };
    let class = if in_wc_heap(r.base, r.len) {
        "the write-combined heap".to_owned()
    } else if owned(r.base, r.len) {
        "the alias pool".to_owned()
    } else {
        format!("flags {:#x}, protection {:#x}: {}", r.flags, r.protect, words(r.flags, r.protect))
    };
    format!("reservation {:#x}+{:#x} ({class})", r.base, r.len)
}

/// A refresh of a host copy was asked about title memory `[from, from + len)`
/// and took `us`. The time goes to the reservation the range starts in.
pub(crate) fn refreshed(from: usize, len: usize, us: u64) {
    count(from, from + len, Count::Refreshes, Count::Asked);
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    counters(&regions, from).0[Count::RefreshUs as usize].fetch_add(us, Relaxed);
}

/// Title memory `[from, to)` was read into a buffer's host copy.
pub(crate) fn read(from: usize, to: usize) {
    count(from, to, Count::Reads, Count::Read);
}

/// Title memory `[from, to)` is read into a buffer's host copy for this
/// reason (counted beside [`read`]; what no caller gives a reason for shows
/// as the difference).
pub(crate) fn why(from: usize, to: usize, why: Why) {
    #[cfg(feature = "diagnostics")]
    crate::finals::reading(match why {
        Why::First | Why::Written | Why::Unwatched => crate::finals::Reader::Refresh,
        Why::BySize => crate::finals::Reader::BySize,
        Why::Final => crate::finals::Reader::Once,
    });
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let mut at = from;
    while at < to {
        let (c, border) = counters(&regions, at);
        let upto = border.min(to);
        c[Count::Why as usize + why as usize].fetch_add((upto - at) as u64, Relaxed);
        at = upto;
    }
}

/// A refresh that starts at `from` spent `us` asking which pages were
/// written.
pub(crate) fn asked(from: usize, us: u64) {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    counters(&regions, from).0[Count::AskUs as usize].fetch_add(us, Relaxed);
}

/// Reservations told since the start ([`reserved`]): what a list taken
/// from [`with_flags`] is as old as.
static RESERVED: AtomicU64 = AtomicU64::new(0);

/// The count of reservations told so far.
pub(crate) fn told() -> u64 {
    RESERVED.load(Relaxed)
}

/// The reservations made with these XMem flags, as (base, bytes).
pub(crate) fn with_flags(flags: u64) -> Vec<(usize, usize)> {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    regions.iter().filter(|r| r.flags == flags).map(|r| (r.base, r.len)).collect()
}

/// The flags of the title's reservations that make up its graphics heap.
const GRAPHICS_HEAP: u64 = 0x27;

/// Whether `[at, end)` lies in the title's graphics heap.
pub(crate) fn in_graphics_heap(at: usize, end: usize) -> bool {
    if at >= end {
        return true;
    }
    if seqlock_on() && let Some(found) = GRAPHICS_FAST.read(|slots| floor(slots, at).is_some_and(|r| end <= r.1)) {
        return found;
    }
    let mut regions = with_flags(GRAPHICS_HEAP);
    regions.sort_unstable();
    let mut reached = at;
    for (base, len) in regions {
        if base <= reached && base + len > reached {
            reached = base + len;
        }
    }
    reached >= end
}

/// The title's graphics heap as runs of addresses `[start, end)`, in
/// order, reservations that touch joined: its transient pool and its frame
/// heaps, with the pools and record regions beside them.
/// The title hands memory there out anew
/// every frame; the reservations themselves stand for the run.
pub(crate) fn graphics_heap() -> Vec<(u64, u64)> {
    if seqlock_on() && let Some(runs) = GRAPHICS_FAST.read(|slots| {
        slots.iter().map(|s| (s[0].load(Relaxed) as u64, s[1].load(Relaxed) as u64)).collect()
    }) {
        return runs;
    }
    graphics_runs(with_flags(GRAPHICS_HEAP))
}

fn graphics_runs(mut regions: Vec<(usize, usize)>) -> Vec<(u64, u64)> {
    regions.sort_unstable();
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for (base, len) in regions {
        let (start, end) = (base as u64, (base + len) as u64);
        match runs.last_mut() {
            Some(run) if start <= run.1 => run.1 = run.1.max(end),
            _ => runs.push((start, end)),
        }
    }
    runs
}

#[cfg(test)]
mod seqlock_tests {
    use super::*;
    use std::sync::{Barrier, Mutex};

    #[test]
    fn region_writer_replaces_protection_and_falls_back_for_nested_or_overlapping_ranges() {
        let region = |base, len, protect| Region {
            base,
            len,
            kind: 0,
            flags: GRAPHICS_HEAP,
            protect,
            counts: [const { AtomicU64::new(0) }; COUNTS],
        };
        let exec = RangeSnapshot::new();
        let graphics = RangeSnapshot::new();
        let mut regions = vec![region(0x2000, 0x2000, GPU_EXECUTE_READ), region(0x4000, 0x1000, 0)];
        publish_regions(&exec, &graphics, &regions);
        assert_eq!(exec.read(|s| floor(s, 0x2010)), Some(Some((0x2000, 0x4000, 0))));
        assert_eq!(graphics.read(|s| floor(s, 0x2010)), Some(Some((0x2000, 0x5000, 0))));
        regions.push(region(0x2800, 0x1000, 0));
        publish_regions(&exec, &graphics, &regions);
        assert_eq!(exec.read(|s| floor(s, 0x2010)), None);
        regions[0].protect = 0;
        publish_regions(&exec, &graphics, &regions);
        assert_eq!(exec.read(|s| floor(s, 0x2010)), Some(None));
    }

    #[test]
    fn eight_region_readers_never_accept_mixed_generations() {
        const VARIANTS: [[[usize; 3]; 2]; 2] = [
            [[0x1000, 0x2800, Owner::Pool as usize], [0x7000, 0x7800, Owner::Taken as usize]],
            [[0x3000, 0x3800, Owner::Taken as usize], [0x5000, 0x5800, Owner::Pool as usize]],
        ];
        let snapshot = RangeSnapshot::<2>::new();
        snapshot.publish(Some(VARIANTS[0].into_iter()));
        let start = Barrier::new(10);
        let writers = Mutex::new(());
        let fallback = AtomicU64::new(0);
        let hits = AtomicU64::new(0);
        std::thread::scope(|scope| {
            for writer in 0..2 {
                let (snapshot, start, writers) = (&snapshot, &start, &writers);
                scope.spawn(move || {
                    start.wait();
                    for i in 0..10_000 {
                        let _writer = writers.lock().unwrap();
                        if i % 5 == 0 {
                            snapshot.publish(Some([[0, 0, 0]; 3].into_iter()));
                        } else {
                            snapshot.publish(Some(VARIANTS[(i + writer) % 2].into_iter()));
                        }
                    }
                });
            }
            for _ in 0..8 {
                scope.spawn(|| {
                    start.wait();
                    for _ in 0..20_000 {
                        match snapshot.read(|slots| {
                            let values = [snapshot_range(&slots[0]), snapshot_range(&slots[1])];
                            let gap = owned_meeting(slots, 0x2800, 0x2900).next();
                            (values, gap)
                        }) {
                            Some((values, gap)) => {
                                assert!(VARIANTS.iter().any(|variant| variant.map(|[a, b, o]| (a, b, o)) == values));
                                assert!(gap.is_none());
                                hits.fetch_add(1, Relaxed);
                            }
                            None => {
                                fallback.fetch_add(1, Relaxed);
                            }
                        }
                    }
                });
            }
        });
        assert_eq!(hits.load(Relaxed) + fallback.load(Relaxed), 160_000);
        snapshot.publish(Some(VARIANTS[1].into_iter()));
        assert_eq!(snapshot.read(|s| floor(s, 0x5010)), Some(Some((0x5000, 0x5800, Owner::Pool as usize))));
        // An interrupted writer cannot send a reader into a retry loop.
        snapshot.sequence.fetch_add(1, Relaxed);
        assert_eq!(snapshot.read(|s| s.len()), None);
    }
}

/// `len` bytes at `from` were read by one of the two functions every read
/// of title memory goes through (`crate::host::copy_mapped`, `read_into`).
pub(crate) fn read_any(from: usize, len: usize) {
    count(from, from + len, Count::AllReads, Count::AllRead);
    #[cfg(feature = "diagnostics")]
    crate::finals::read(from, len);
}

/// Title memory `[from, from + len)` was compared with what shaders left in
/// its host copy after a submission, and `written` bytes of it put back.
pub(crate) fn compared(from: usize, len: usize, written: usize) {
    count(from, from + len, Count::Compares, Count::Compared);
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    counters(&regions, from).0[Count::WrittenBack as usize].fetch_add(written as u64, Relaxed);
}

/// A refresh of a host copy of memory the GPU owns was
/// asked for `[from, from + len)` and not made.
pub(crate) fn kept(from: usize, len: usize) {
    count(from, from + len, Count::Kept, Count::KeptBytes);
}

/// Shaders of a list may write `[from, from + len)` of
/// a host copy of memory the GPU owns; nothing is snapshotted, compared or
/// put back.
pub(crate) fn unbacked(from: usize, len: usize) {
    count(from, from + len, Count::Unbacked, Count::UnbackedBytes);
}

/// A GPU copy of the title's of `len` bytes from `src`
/// to `dst` was done on the card between host copies; counted where the
/// side the GPU owns is (the destination if both are).
pub(crate) fn on_card(dst: usize, src: usize, len: usize) {
    let at = if owned(dst, len) { dst } else { src };
    count(at, at + len, Count::OnCard, Count::OnCardBytes);
}

/// A copy done in title memory writes `[to, to + len)`.
pub(crate) fn into(to: usize, len: usize) {
    if !touches_owned(to, len) {
        return;
    }
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let mut at = to;
    while at < to + len {
        let (c, border) = counters(&regions, at);
        let upto = border.min(to + len);
        // (Only where the GPU owns the memory: the line is the pool's.)
        if owned(at, 1) {
            c[Count::Into as usize].fetch_add((upto - at) as u64, Relaxed);
        }
        at = upto;
    }
}

/// What still went through title memory where the GPU
/// owns it, by kind ([`REFUSED_WORDS`]): left undone, or done as before
/// where nothing else can be. Counted in every build, said once each.
pub(crate) static REFUSED: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

const REFUSED_WORDS: [&str; 9] = [
    "rectangle lists whose vertices lie in it not drawn",
    "read backs into it not made (a pitch or offset the host cannot copy to)",
    "bottom-of-pipe writes into it made in title memory only",
    "constants in it read from title memory (no room on the card for the list)",
    "title copies over it not made (no host copy)",
    "windows of title memory outside buffers made in it",
    "windows of title memory made partly over a taken buffer (mirrored: their bytes there are title memory's)",
    "windows of title memory already over a buffer when it was taken (mirrored as before)",
    "title copies partly over it made in title memory (a side neither wholly the GPU's nor wholly not)",
];

/// Kinds of [`REFUSED`].
#[derive(Clone, Copy)]
pub(crate) enum Refused {
    Rects,
    ReadBack,
    Write,
    Constants,
    Copy,
    Window,
    /// A window outside buffers made partly over a taken buffer.
    WindowPart,
    /// A window outside buffers that lay over a buffer when it was taken.
    WindowBefore,
    /// A title copy with a side partly in memory the GPU owns.
    CopyPart,
}

/// Something of kind `kind` at `[at, at + len)` went through title memory
/// that the GPU owns ([`REFUSED`]); said once per kind.
pub(crate) fn refused(kind: Refused, at: usize, len: usize) {
    if REFUSED[kind as usize].fetch_add(1, Relaxed) == 0 {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            len,
            "memory the GPU owns: {} (said once; diagnostics builds count them with the reservations)",
            REFUSED_WORDS[kind as usize]
        );
    }
}

/// A window of title memory outside buffers, `[start, start + bytes)` for
/// an ask of `[at, at + len)` made at `asker`, lies partly over a taken
/// buffer: it is mirrored as any window, so on the card it shows title
/// memory's bytes there and not what the GPU wrote into the buffer.
/// Counted with [`REFUSED`]. Harmless while no ask reads those bytes (an
/// ask inside the buffer gets the buffer's copy, and a view through the
/// window reads only its own range), so said only at the debug level; an
/// ask that reads them is [`ask_reaches_taken`].
#[cold]
pub(crate) fn window_over_taken(at: usize, len: usize, start: usize, bytes: usize, asker: &'static std::panic::Location<'static>) {
    let nth = REFUSED[Refused::WindowPart as usize].fetch_add(1, Relaxed) + 1;
    tracing::debug!(
        at = format_args!("{at:#x}"),
        len,
        window = format_args!("{start:#x}+{bytes:#x}"),
        asker = %asker,
        nth,
        "memory the GPU owns: a window of title memory outside buffers is made partly over a buffer the GPU \
         owns (harmless unless an ask through it reads there)"
    );
}

/// Asks through windows of title memory that read part of a taken buffer,
/// since the start.
pub(crate) static WINDOW_READS_TAKEN: AtomicU64 = AtomicU64::new(0);

/// An ask of `[at, at + len)` made at `asker`, through the window
/// `[start, start + bytes)` of title memory outside buffers, reads part of
/// a taken buffer: on the card it gets title memory's bytes there, not
/// what the GPU wrote into the buffer. Counted, and said as an error, the
/// first [`SAID_EACH`] one by one with the buffers met and the frame.
#[cold]
pub(crate) fn ask_reaches_taken(at: usize, len: usize, start: usize, bytes: usize, asker: &'static std::panic::Location<'static>) {
    let nth = WINDOW_READS_TAKEN.fetch_add(1, Relaxed) + 1;
    if nth <= SAID_EACH || nth.is_power_of_two() {
        tracing::error!(
            at = format_args!("{at:#x}"),
            len,
            window = format_args!("{start:#x}+{bytes:#x}"),
            asker = %asker,
            nth,
            frame = crate::frame::current(),
            buffers = %taken_met(at, len),
            "memory the GPU owns: an ask through a window of title memory outside buffers reads part of a \
             buffer the GPU owns: it gets title memory's bytes there, not what the GPU holds (the first 16 \
             said, then each that doubles the count)"
        );
    }
}

/// Reads of title memory inside taken buffers by the layer
/// (`crate::host::copy_mapped`, `read_into`): bytes the GPU no longer keeps
/// there, read all the same by a reader with no path to the card. Since the
/// start: reads, bytes; and per frame (taken by the frame lines).
pub(crate) static STALE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`STALE`] by where in the layer the read was made.
static STALE_AT: std::sync::Mutex<Vec<(&'static std::panic::Location<'static>, u64, u64)>> =
    std::sync::Mutex::new(Vec::new());

/// A read of title memory `[at, at + len)` made at `from` met a taken
/// buffer ([`touches_taken`]): counted, and said as an error, a reader's
/// first [`SAID_EACH`] one by one with the buffers met and the frame: what
/// was read is not what the GPU holds, and whatever is made of it (a
/// buffer's copy on the card, a compare) is wrong from there on. (Said
/// once per reader as a warning, it stood unread at the second of the
/// upscaler's level change in three runs.)
#[cold]
pub(crate) fn stale_read(at: usize, len: usize, from: &'static std::panic::Location<'static>) {
    STALE[0].fetch_add(1, Relaxed);
    STALE[1].fetch_add(len as u64, Relaxed);
    STALE[2].fetch_add(1, Relaxed);
    STALE[3].fetch_add(len as u64, Relaxed);
    let nth = {
        let mut by = STALE_AT.lock().unwrap_or_else(|e| e.into_inner());
        match by.iter_mut().find(|e| std::ptr::eq(e.0, from)) {
            Some(e) => {
                e.1 += 1;
                e.2 += len as u64;
                e.1
            }
            None => {
                by.push((from, 1, len as u64));
                1
            }
        }
    };
    if nth <= SAID_EACH || nth.is_power_of_two() {
        tracing::error!(
            at = format_args!("{at:#x}"),
            len,
            reader = %from,
            nth,
            frame = crate::frame::current(),
            buffers = %taken_met(at, len),
            "title memory read inside a buffer the GPU owns: the bytes there are not what the GPU holds \
             (a reader's first 16 said, then each that doubles its count)"
        );
    }
}

/// The stale reads by reader since the start, most bytes first.
pub(crate) fn stale_readers() -> Vec<(String, u64, u64)> {
    let by = STALE_AT.lock().unwrap_or_else(|e| e.into_inner());
    let mut out: Vec<(String, u64, u64)> = by.iter().map(|e| (e.0.to_string(), e.1, e.2)).collect();
    out.sort_by(|a, b| b.2.cmp(&a.2));
    out
}

/// The console's protection bits in words.
fn words(flags: u64, protect: u32) -> String {
    let mut w = Vec::new();
    w.push(match flags & 3 {
        1 => "reached by the CPU only",
        2 => "reached by the GPU only",
        3 => "reached by both",
        _ => "reached by neither",
    });
    w.push(match protect & 0xff {
        1 => "CPU no access",
        2 => "CPU read-only",
        4 => "CPU read-write",
        _ => "CPU other",
    });
    for (bit, word) in [
        (0x400, "write-combined"),
        (0x800, "GPU no access"),
        (0x1000, "GPU read-only"),
        (0x2000, "GPU read-write"),
        (0x4000, "GPU execute"),
        (0x8000, "GPU execute-read"),
        (0x1_0000, "GPU execute-read-write"),
        (0x2_0000, "GPU coherent"),
        (0x4_0000, "GPU uncached"),
    ] {
        if protect & bit != 0 {
            w.push(word);
        }
    }
    w.join(", ")
}

/// Logs the counts per frame, the reservations with most bytes read first,
/// and once the whole table.
pub(crate) fn log(frames: f64) {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    static TABLE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    if TABLE.swap(regions.len(), Relaxed) != regions.len() {
        tracing::debug!("  the title's reservations: {} (an address belongs to the smallest that holds it)", regions.len());
        let mut all: Vec<&Region> = regions.iter().collect();
        all.sort_by_key(|r| (r.base, std::cmp::Reverse(r.len)));
        for r in all {
            tracing::debug!(
                "  reservation {:#x}+{:#x} ({:.1} MB): allocation type {:#x}, XMem flags {:#x}, protection {:#x} ({})",
                r.base,
                r.len,
                r.len as f64 / 1e6,
                r.kind,
                r.flags,
                r.protect,
                words(r.flags, r.protect),
            );
        }
    }
    let take = |c: &[AtomicU64; COUNTS]| -> [f64; COUNTS] { std::array::from_fn(|i| c[i].swap(0, Relaxed) as f64 / frames) };
    let mut rows: Vec<(String, [f64; COUNTS])> = regions
        .iter()
        .map(|r| {
            (
                format!("{:#x}+{:#x} (flags {:#x}, protection {:#x}: {})", r.base, r.len, r.flags, r.protect, words(r.flags, r.protect)),
                take(&r.counts),
            )
        })
        .collect();
    rows.push(("none (memory in no reservation)".to_string(), take(&OUTSIDE)));
    rows.retain(|(_, c)| c.iter().any(|&v| v > 0.0));
    rows.sort_by(|a, b| b.1[Count::AllRead as usize].total_cmp(&a.1[Count::AllRead as usize]));
    let sum = |i: Count| rows.iter().map(|(_, c)| c[i as usize]).sum::<f64>();
    tracing::debug!(
        "  title memory by the title's reservations, per frame: {:.0} refreshes of buffers' host copies asked about {:.1} MB \
         in {:.1} ms; {:.1} MB read into those copies in {:.0} reads; {:.1} MB read for any purpose in {:.0} reads; {:.1} MB \
         compared after submissions in {:.0} ranges, {:.2} MB of it written back (bytes are split at the reservations' \
         borders; a refresh's time and a range's written-back bytes go where it starts)",
        sum(Count::Refreshes),
        sum(Count::Asked) / 1e6,
        sum(Count::RefreshUs) / 1e3,
        sum(Count::Read) / 1e6,
        sum(Count::Reads),
        sum(Count::AllRead) / 1e6,
        sum(Count::AllReads),
        sum(Count::Compared) / 1e6,
        sum(Count::Compares),
        sum(Count::WrittenBack) / 1e6,
    );
    for (name, c) in rows {
        let v = |i: Count| c[i as usize];
        tracing::debug!(
            "  by reservation {name}: {:.0} refreshes asked about {:.1} MB in {:.1} ms; {:.2} MB read into copies in {:.0} \
             reads; {:.2} MB read for any purpose in {:.0} reads; {:.2} MB compared in {:.0} ranges, {:.3} MB written back",
            v(Count::Refreshes),
            v(Count::Asked) / 1e6,
            v(Count::RefreshUs) / 1e3,
            v(Count::Read) / 1e6,
            v(Count::Reads),
            v(Count::AllRead) / 1e6,
            v(Count::AllReads),
            v(Count::Compared) / 1e6,
            v(Count::Compares),
            v(Count::WrittenBack) / 1e6,
        );
        let given: f64 = (0..WHYS).map(|i| c[Count::Why as usize + i]).sum();
        if v(Count::Read) > 0.0 || v(Count::AskUs) > 0.0 {
            let whys: Vec<String> = (0..WHYS)
                .filter(|&i| c[Count::Why as usize + i] > 0.0)
                .map(|i| format!("{} {:.2} MB", WHY_WORDS[i], c[Count::Why as usize + i] / 1e6))
                .collect();
            tracing::debug!(
                "    its refreshes asked what was written for {:.1} ms; read into copies because: {}; no reason given {:.2} MB",
                v(Count::AskUs) / 1e3,
                if whys.is_empty() { "nothing".to_owned() } else { whys.join(", ") },
                (v(Count::Read) - given).max(0.0) / 1e6,
            );
        }
        if (Count::Kept as usize..=Count::Into as usize).any(|i| c[i] > 0.0) {
            tracing::debug!(
                "    owned by the GPU: {:.0} refreshes of its host copies not made ({:.1} MB asked); {:.0} ranges shaders \
                 may write not compared ({:.1} MB); {:.1} of the title's copies done on the card between host copies \
                 ({:.2} MB); {:.3} MB written into its title memory by copies done there",
                v(Count::Kept),
                v(Count::KeptBytes) / 1e6,
                v(Count::Unbacked),
                v(Count::UnbackedBytes) / 1e6,
                v(Count::OnCard),
                v(Count::OnCardBytes) / 1e6,
                v(Count::Into) / 1e6,
            );
        }
    }
    {
        let owned: Vec<(usize, usize)> =
            owned_map().iter().filter(|(_, v)| v.1 == Owner::Pool).map(|(&s, v)| (s, v.0 - s)).collect();
        let [copies, bytes, windows] = crate::shadow::owned_copies();
        let refused: Vec<String> = REFUSED
            .iter()
            .zip(REFUSED_WORDS)
            .filter(|(n, _)| n.load(Relaxed) > 0)
            .map(|(n, w)| format!("{} {w}", n.load(Relaxed)))
            .collect();
        let [taken, taken_bytes] = taken_now();
        tracing::debug!(
            "  memory the GPU owns: {} alias pool ranges ({}) and {taken} taken buffers of the write-combined heap \
             ({:.1} MB); {copies} host copies alive in the card's memory ({:.1} MB), {windows} of them windows \
             outside buffers; since the start: {}",
            owned.len(),
            owned.iter().map(|(b, n)| format!("{b:#x}+{n:#x}")).collect::<Vec<_>>().join(", "),
            taken_bytes as f64 / 1e6,
            bytes as f64 / 1e6,
            if refused.is_empty() { "nothing went through title memory".to_owned() } else { refused.join("; ") },
        );
        if ANY_TAKEN.load(Relaxed) || STALE[0].load(Relaxed) > 0 {
            let frame = [STALE[2].swap(0, Relaxed), STALE[3].swap(0, Relaxed)];
            let readers = stale_readers();
            tracing::debug!(
                "  memory the GPU owns, title memory read inside taken buffers by readers with no path to the card \
                 (stale bytes): per frame {:.1} reads, {:.3} MB; since the start {} reads, {:.2} MB; by reader: {}",
                frame[0] as f64 / frames,
                frame[1] as f64 / 1e6 / frames,
                STALE[0].load(Relaxed),
                STALE[1].load(Relaxed) as f64 / 1e6,
                if readers.is_empty() {
                    "none".to_owned()
                } else {
                    readers.iter().take(12).map(|(at, n, b)| format!("{at} {n} reads {:.2} MB", *b as f64 / 1e6)).collect::<Vec<_>>().join(", ")
                },
            );
        }
    }
}

/// Which kind of memory a title reservation is, by its XMem flags and console protection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReservationClass {
    CpuOnly,
    GpuProtect,
    GraphicsFlag,
    Alloc32Bit,
}

const CLASSES: usize = 4;
const XMEM_GPU_REACHES: u64 = 2;
const XMEM_ADDRESS_32BIT: u64 = 4;
const CONSOLE_GPU_PROTECTION: u32 = 0x7_f800;

impl ReservationClass {
    /// Classifies `XMemVirtualAlloc` flags and protection: 32-bit memory first, then memory the
    /// GPU reaches by flag, then memory with console GPU protection bits (0x800 to 0x40000).
    pub const fn of(flags: u64, protect: u32) -> Self {
        if flags & XMEM_ADDRESS_32BIT != 0 {
            Self::Alloc32Bit
        } else if flags & XMEM_GPU_REACHES != 0 {
            Self::GraphicsFlag
        } else if protect & CONSOLE_GPU_PROTECTION != 0 {
            Self::GpuProtect
        } else {
            Self::CpuOnly
        }
    }

    const fn index(self) -> usize {
        self as usize
    }

    /// The class as the census logs name it.
    pub const fn label(self) -> &'static str {
        match self {
            Self::CpuOnly => "cpu_only",
            Self::GpuProtect => "gpu_protect",
            Self::GraphicsFlag => "graphics_flag",
            Self::Alloc32Bit => "alloc_32bit",
        }
    }
}

/// A reservation's boot-stable identity for `LARP_XMEM_LP_ARENAS`: its size, XMem flags and
/// console protection, written `<size>:<flags>:<protect>` in hex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LpSignature {
    pub len: usize,
    pub flags: u64,
    pub protect: u32,
}

impl LpSignature {
    /// Parses a comma-separated list of signatures, skipping malformed entries.
    pub fn parse_list(value: &str) -> Vec<Self> {
        value.split(',').filter_map(|entry| Self::parse(entry.trim())).collect()
    }

    fn parse(entry: &str) -> Option<Self> {
        let mut parts = entry.split(':');
        let hex = |part: Option<&str>| {
            let part = part?.trim();
            u64::from_str_radix(part.strip_prefix("0x").or_else(|| part.strip_prefix("0X")).unwrap_or(part), 16).ok()
        };
        let (len, flags, protect) = (hex(parts.next())?, hex(parts.next())?, hex(parts.next())?);
        if parts.next().is_some() || len == 0 {
            return None;
        }
        Some(Self { len: usize::try_from(len).ok()?, flags, protect: u32::try_from(protect).ok()? })
    }
}

impl std::fmt::Display for LpSignature {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:#x}:{:#x}:{:#x}", self.len, self.flags, self.protect)
    }
}

/// A reservation `larp_hle` made at an address of its choosing, for the census.
#[derive(Clone, Copy, Debug)]
pub struct CensusReservation {
    pub base: usize,
    pub len: usize,
    pub committed: usize,
    pub class: ReservationClass,
    pub dropped_watch: bool,
    pub large_pages: bool,
    pub aligned_2m: bool,
    pub alloc_kind: u32,
    pub flags: u64,
    pub protect: u32,
    pub write_watch: bool,
    pub lp_eligible: bool,
}

/// High bit of [`CensusEntry::committed_and_asked`] marks the reservation asked,
/// linearizing first-ask against concurrent commits without double-counting.
const CENSUS_ASKED_BIT: u64 = 1u64 << 63;

struct CensusEntry {
    end: usize,
    class: ReservationClass,
    committed_and_asked: AtomicU64,
    dropped_watch: bool,
    misses: AtomicU64,
    ordinal: u64,
    upfront: usize,
    large_pages: bool,
    alloc_kind: u32,
    flags: u64,
    protect: u32,
    write_watch: bool,
    lp_eligible: bool,
    asked_calls: AtomicU64,
    asked_bytes: AtomicU64,
}

struct ClassCounts {
    reservations: AtomicU64,
    committed: AtomicU64,
    asked_reservations: AtomicU64,
    asked_committed: AtomicU64,
}

static CENSUS_DETAIL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static CENSUS: RwLock<BTreeMap<usize, CensusEntry>> = RwLock::new(BTreeMap::new());
static CLASS_COUNTS: [ClassCounts; CLASSES] = [const {
    ClassCounts {
        reservations: AtomicU64::new(0),
        committed: AtomicU64::new(0),
        asked_reservations: AtomicU64::new(0),
        asked_committed: AtomicU64::new(0),
    }
}; CLASSES];
static DROPPED_WATCH_BYTES: AtomicU64 = AtomicU64::new(0);
static LARGE_PAGE_BYTES: AtomicU64 = AtomicU64::new(0);
static ALIGNED_2M_BYTES: AtomicU64 = AtomicU64::new(0);
static WATCH_MISS_UNWATCHED: AtomicU64 = AtomicU64::new(0);
static SLAB_UNDER_SHADOW: AtomicU64 = AtomicU64::new(0);
static UNANSWERED_OTHER: AtomicU64 = AtomicU64::new(0);
static CENSUS_PRESENTS: AtomicU64 = AtomicU64::new(0);
static CENSUS_ORDINAL: AtomicU64 = AtomicU64::new(0);
static CENSUS_EXTRA: std::sync::OnceLock<fn(&'static str)> = std::sync::OnceLock::new();
const RESERVATION_ROWS_MOST: usize = 64;
const REGION_WALK_MOST: usize = 4096;

/// Bytes of physical pages mapped at exactly one address and at several, `None` while the
/// mapping table is busy.
pub type SectionSharing = fn() -> Option<(u64, u64)>;

static SECTION_SHARING: std::sync::OnceLock<SectionSharing> = std::sync::OnceLock::new();

/// `larp_hle` gives the way to measure how its physical sections are aliased.
pub fn section_sharing_from(sharing: SectionSharing) {
    let _ = SECTION_SHARING.set(sharing);
}

/// `larp_hle` gives rows it logs after each `xmem_lp_reservations` table, such as its sections.
pub fn census_extra_from(extra: fn(&'static str)) {
    let _ = CENSUS_EXTRA.set(extra);
}

/// Records a reservation for the census, forgetting earlier ones it overlaps: the title
/// released those itself.
pub fn census_reserved(r: CensusReservation) {
    if r.len == 0 {
        return;
    }
    // Resolve the option before a journal caller can see a census row.
    census_detail();
    let end = r.base.saturating_add(r.len);
    {
        let mut census = CENSUS.write().unwrap_or_else(|e| e.into_inner());
        let stale: Vec<usize> =
            census.range(..end).rev().take_while(|(_, e)| e.end > r.base).map(|(&at, _)| at).collect();
        for at in stale {
            census.remove(&at);
        }
        census.insert(
            r.base,
            CensusEntry {
                end,
                class: r.class,
                committed_and_asked: AtomicU64::new((r.committed as u64) & !CENSUS_ASKED_BIT),
                dropped_watch: r.dropped_watch,
                misses: AtomicU64::new(0),
                ordinal: CENSUS_ORDINAL.fetch_add(1, Relaxed),
                upfront: r.committed,
                large_pages: r.large_pages,
                alloc_kind: r.alloc_kind,
                flags: r.flags,
                protect: r.protect,
                write_watch: r.write_watch,
                lp_eligible: r.lp_eligible,
                asked_calls: AtomicU64::new(0),
                asked_bytes: AtomicU64::new(0),
            },
        );
    }
    let counts = &CLASS_COUNTS[r.class.index()];
    counts.reservations.fetch_add(1, Relaxed);
    counts.committed.fetch_add(r.committed as u64, Relaxed);
    if r.dropped_watch {
        DROPPED_WATCH_BYTES.fetch_add(r.committed as u64, Relaxed);
    }
    if r.large_pages {
        LARGE_PAGE_BYTES.fetch_add(r.committed as u64, Relaxed);
    }
    if r.aligned_2m {
        ALIGNED_2M_BYTES.fetch_add(r.len as u64, Relaxed);
    }
}

fn census_meeting(census: &BTreeMap<usize, CensusEntry>, start: usize, end: usize) -> impl Iterator<Item = (usize, &CensusEntry)> {
    census.range(..end).rev().map(|(&base, e)| (base, e)).take_while(move |(_, e)| e.end > start)
}

pub(crate) fn census_asked(start: usize, end: usize) {
    if CENSUS_DETAIL.get() != Some(&true) {
        return;
    }
    let census = CENSUS.read().unwrap_or_else(|e| e.into_inner());
    for (base, e) in census_meeting(&census, start, end) {
        e.asked_calls.fetch_add(1, Relaxed);
        e.asked_bytes.fetch_add(end.min(e.end).saturating_sub(start.max(base)) as u64, Relaxed);
        let prev = e.committed_and_asked.fetch_or(CENSUS_ASKED_BIT, Relaxed);
        if prev & CENSUS_ASKED_BIT == 0 {
            let counts = &CLASS_COUNTS[e.class.index()];
            counts.asked_reservations.fetch_add(1, Relaxed);
            counts.asked_committed.fetch_add(prev, Relaxed);
        }
    }
}

/// Records `bytes` committed at `at` inside a reservation the census already holds.
pub fn census_committed(at: usize, bytes: usize) {
    let census = CENSUS.read().unwrap_or_else(|e| e.into_inner());
    let Some((_, e)) = census_meeting(&census, at, at.saturating_add(1)).next() else {
        return;
    };
    let added = (bytes as u64) & !CENSUS_ASKED_BIT;
    let prev = e.committed_and_asked.fetch_add(added, Relaxed);
    let counts = &CLASS_COUNTS[e.class.index()];
    counts.committed.fetch_add(added, Relaxed);
    if prev & CENSUS_ASKED_BIT != 0 {
        counts.asked_committed.fetch_add(added, Relaxed);
    }
}

pub(crate) fn census_unanswered(start: usize, end: usize) {
    let census = CENSUS.read().unwrap_or_else(|e| e.into_inner());
    let mut dropped = false;
    for (_, e) in census_meeting(&census, start, end).filter(|(_, e)| e.dropped_watch) {
        e.misses.fetch_add(1, Relaxed);
        dropped = true;
    }
    drop(census);
    if dropped {
        WATCH_MISS_UNWATCHED.fetch_add(1, Relaxed);
    } else if larp_core::large_pages::overlaps_guest_slab(start, end) {
        SLAB_UNDER_SHADOW.fetch_add(1, Relaxed);
    } else {
        UNANSWERED_OTHER.fetch_add(1, Relaxed);
    }
}

/// Refreshes asked of memory whose write watch the census policy dropped. Any is a policy bug.
pub fn watch_miss_unwatched() -> u64 {
    WATCH_MISS_UNWATCHED.load(Relaxed)
}

/// The census misses of the reservation starting at `base`, `None` if it is not recorded.
pub fn census_misses_at(base: usize) -> Option<u64> {
    let census = CENSUS.read().unwrap_or_else(|e| e.into_inner());
    census.get(&base).map(|e| e.misses.load(Relaxed))
}

/// Counts a present and logs the census at the first one.
pub fn census_tick() {
    let presents = CENSUS_PRESENTS.fetch_add(1, Relaxed) + 1;
    if presents == 1 {
        log_census("first_present");
    } else if presents >= 1024 && presents.is_power_of_two() && crate::perf_flags::uma_census() {
        log_census("periodic");
        if census_detail() {
            log_census_reservations("periodic");
        }
    }
}

/// One live census reservation as the `xmem_lp_reservation` rows report it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReservationRow {
    pub ordinal: u64,
    pub base: usize,
    pub len: usize,
    pub committed: u64,
    pub upfront: usize,
    pub class: ReservationClass,
    pub alloc_kind: u32,
    pub flags: u64,
    pub protect: u32,
    pub write_watch: bool,
    pub dropped_watch: bool,
    pub large_pages: bool,
    pub lp_eligible: bool,
    pub asked: bool,
    pub asked_calls: u64,
    pub asked_bytes: u64,
    pub misses: u64,
}

impl ReservationRow {
    /// The row's identity for `LARP_XMEM_LP_ARENAS`.
    pub const fn signature(&self) -> LpSignature {
        LpSignature { len: self.len, flags: self.flags, protect: self.protect }
    }
}

/// The reservations the census holds now, in address order.
pub fn census_rows() -> Vec<ReservationRow> {
    let census = CENSUS.read().unwrap_or_else(|e| e.into_inner());
    census
        .iter()
        .map(|(&base, e)| {
            let committed_and_asked = e.committed_and_asked.load(Relaxed);
            ReservationRow {
                ordinal: e.ordinal,
                base,
                len: e.end - base,
                committed: committed_and_asked & !CENSUS_ASKED_BIT,
                upfront: e.upfront,
                class: e.class,
                alloc_kind: e.alloc_kind,
                flags: e.flags,
                protect: e.protect,
                write_watch: e.write_watch,
                dropped_watch: e.dropped_watch,
                large_pages: e.large_pages,
                lp_eligible: e.lp_eligible,
                asked: committed_and_asked & CENSUS_ASKED_BIT != 0,
                asked_calls: e.asked_calls.load(Relaxed),
                asked_bytes: e.asked_bytes.load(Relaxed),
                misses: e.misses.load(Relaxed),
            }
        })
        .collect()
}

/// Logs one `xmem_lp_reservations` header and an `xmem_lp_reservation` row per live census
/// reservation, with its committed bytes and 2 MiB backing measured now, then `larp_hle`'s rows.
pub fn log_census_reservations(when: &'static str) {
    let rows = census_rows();
    let mib = |v: u64| v as f64 / (1u64 << 20) as f64;
    let arena = larp_core::large_pages::mimalloc_arena_fresh_probe();
    tracing::info!(
        when,
        rows = rows.len(),
        shown = rows.len().min(RESERVATION_ROWS_MOST),
        lp_arenas = lp_arena_signatures().len(),
        mimalloc_arena_mib = arena.arena_len >> 20,
        mimalloc_fresh_64k_in_arena = arena.inside[0],
        mimalloc_fresh_1m_in_arena = arena.inside[1],
        mimalloc_fresh_8m_in_arena = arena.inside[2],
        "xmem_lp_reservations"
    );
    for row in rows.iter().take(RESERVATION_ROWS_MOST) {
        let live = larp_core::large_pages::allocation_state(row.base, row.len, REGION_WALK_MOST);
        let proof = larp_core::large_pages::verify_large_page_va(row.base as *const u8, row.len);
        tracing::info!(
            when,
            idx = row.ordinal,
            base = format_args!("{:#x}", row.base),
            reserved_mib = mib(row.len as u64),
            committed_mib = mib(row.committed),
            committed_now_mib = mib(live.committed as u64),
            upfront_commit_mib = mib(row.upfront as u64),
            regions = live.regions,
            walk_truncated = live.truncated,
            alive = live.alive,
            class = row.class.label(),
            write_watch = row.write_watch,
            dropped_watch = row.dropped_watch,
            large_pages = row.large_pages,
            lp_large_slots = proof.large_slots,
            lp_small_slots = proof.small_slots,
            lp_eligible = row.lp_eligible,
            asked = row.asked,
            asked_calls = row.asked_calls,
            asked_traffic_mib = mib(row.asked_bytes),
            misses = row.misses,
            alloc_kind = format_args!("{:#x}", row.alloc_kind),
            alloc_flags = format_args!("{:#x}", row.flags),
            alloc_protect = format_args!("{:#x}", row.protect),
            sig = %row.signature(),
            "xmem_lp_reservation"
        );
    }
    if let Some(extra) = CENSUS_EXTRA.get() {
        extra(when);
    }
    if let Some(probe) = larp_core::large_pages::placeholder_probe_once() {
        tracing::info!(
            when,
            write_watch = %probe.write_watch.label(),
            commit_after_reserve = %probe.commit_after_reserve.label(),
            replace_private = %probe.replace_private.label(),
            replace_section_view = %probe.replace_section_view.label(),
            section_view = %probe.section_view.label(),
            "xmem_lp_placeholder_probe"
        );
    }
}

/// Whether the heavy per-reservation census rows are wanted: `LARP_XMEM_LP_CENSUS_DETAIL` is on or
/// `LARP_XMEM_LP_ARENAS` is set.
pub fn census_detail() -> bool {
    *CENSUS_DETAIL.get_or_init(|| {
        census_detail_on(
            std::env::var("LARP_XMEM_LP_CENSUS_DETAIL").ok().as_deref(),
            std::env::var("LARP_XMEM_LP_ARENAS").ok().as_deref(),
        )
    })
}

fn census_detail_on(detail: Option<&str>, lp_arenas: Option<&str>) -> bool {
    crate::perf_flags::flag_on_with_default(detail, false) || lp_arenas.is_some_and(|v| !v.trim().is_empty())
}

/// The signatures `LARP_XMEM_LP_ARENAS` selects for 2 MiB arenas, empty when it is unset.
pub fn lp_arena_signatures() -> &'static [LpSignature] {
    static SIGNATURES: std::sync::OnceLock<Vec<LpSignature>> = std::sync::OnceLock::new();
    SIGNATURES.get_or_init(|| std::env::var("LARP_XMEM_LP_ARENAS").map(|v| LpSignature::parse_list(&v)).unwrap_or_default())
}

/// Logs one `xmem_lp_census` line.
pub fn log_census(when: &'static str) {
    let pruned_slabs = larp_core::large_pages::prune_released_guest_slabs();
    let mib = |v: u64| v as f64 / (1u64 << 20) as f64;
    let class = |c: ReservationClass| {
        let counts = &CLASS_COUNTS[c.index()];
        (
            counts.reservations.load(Relaxed),
            mib(counts.committed.load(Relaxed)),
            counts.asked_reservations.load(Relaxed),
            mib(counts.asked_committed.load(Relaxed)),
        )
    };
    let (cpu_n, cpu_mib, cpu_asked_n, cpu_asked_mib) = class(ReservationClass::CpuOnly);
    let (gp_n, gp_mib, gp_asked_n, gp_asked_mib) = class(ReservationClass::GpuProtect);
    let (gf_n, gf_mib, gf_asked_n, gf_asked_mib) = class(ReservationClass::GraphicsFlag);
    let (lo_n, lo_mib, lo_asked_n, lo_asked_mib) = class(ReservationClass::Alloc32Bit);
    let sections = SECTION_SHARING.get().and_then(|sharing| sharing());
    let live = CENSUS.read().unwrap_or_else(|e| e.into_inner()).len();
    tracing::info!(
        when,
        live,
        asked_tracking = census_detail(),
        cpu_only_n = cpu_n, cpu_only_committed_mib = cpu_mib, cpu_only_asked_n = cpu_asked_n, cpu_only_asked_mib = cpu_asked_mib,
        gpu_protect_n = gp_n, gpu_protect_committed_mib = gp_mib, gpu_protect_asked_n = gp_asked_n, gpu_protect_asked_mib = gp_asked_mib,
        graphics_flag_n = gf_n, graphics_flag_committed_mib = gf_mib, graphics_flag_asked_n = gf_asked_n, graphics_flag_asked_mib = gf_asked_mib,
        alloc_32bit_n = lo_n, alloc_32bit_committed_mib = lo_mib, alloc_32bit_asked_n = lo_asked_n, alloc_32bit_asked_mib = lo_asked_mib,
        dropped_watch_mib = mib(DROPPED_WATCH_BYTES.load(Relaxed)),
        large_page_arena_mib = mib(LARGE_PAGE_BYTES.load(Relaxed)),
        aligned_2m_mib = mib(ALIGNED_2M_BYTES.load(Relaxed)),
        watch_miss_unwatched = WATCH_MISS_UNWATCHED.load(Relaxed),
        slab_under_shadow = SLAB_UNDER_SHADOW.load(Relaxed),
        unanswered_other = UNANSWERED_OTHER.load(Relaxed),
        section_single_mib = sections.map(|s| mib(s.0)),
        section_aliased_mib = sections.map(|s| mib(s.1)),
        pruned_slabs,
        "xmem_lp_census"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The title places its pool at the same address again after a reset of
    /// its renderer: a new placement, though the reservation's range is
    /// held already (`crate::poolheap` lays the pool out anew for it).
    #[test]
    fn the_pool_reserved_again_at_the_same_address_is_a_new_placement() {
        // Addresses no other test has, never read or written.
        let (base, len) = (0x7100_0000_0000usize, 0x1000_0000usize);
        let (kind, flags, protect) = POOL;
        let before = pool_placements();
        own(base, len, kind, flags, protect, false);
        let first = pool_placements();
        own(base, len, kind, flags, protect, false);
        let second = pool_placements();
        assert!(before < first && first < second, "{before} {first} {second}");
        assert_eq!(pool_range_of(base + 0x1000), Some((base, base + len)));
    }

    #[test]
    fn range_set_inline_and_overflow_contains_and_meets() {
        let set: RangeSet<2> = RangeSet::new();
        assert!(!set.contains(0x1000, 0x100));
        assert!(!set.meets(0x1000, 0x100));

        assert!(set.add(0x1000, 0x1000));
        // Duplicate or sub-range must be ignored.
        assert!(!set.add(0x1200, 0x400));
        assert_eq!(set.count.load(Relaxed), 1);

        assert!(set.contains(0x1000, 0x1000));
        assert!(set.contains(0x1FFF, 0));
        assert!(!set.contains(0x2000, 0));
        assert!(!set.contains(0x1800, 0x1000));
        assert!(set.meets(0x1800, 0x1000));
        assert!(set.meets(0x0800, 0x0801));
        assert!(!set.meets(0x0800, 0x0800));

        // Fill second inline slot and spill a third into overflow.
        assert!(set.add(0x4000, 0x1000));
        assert!(set.add(0x8000, 0x2000));
        assert_eq!(set.count.load(Relaxed), 3);
        assert!(!set.add(0x8100, 0x100));

        assert!(set.contains(0x4000, 0x100));
        assert!(set.contains(0x8000, 0x2000));
        assert!(set.meets(0x9FFF, 0x100));
        assert!(!set.meets(0xA000, 0x100));

        // Near usize::MAX must saturate cleanly without overflow.
        assert!(set.add(usize::MAX - 0xFF, 0x100));
        assert!(set.contains(usize::MAX - 0xFF, 0xFF));
        assert!(!set.contains(usize::MAX - 0x100, 0x100));
    }

    #[test]
    fn range_set_concurrent_publish_and_overflow_stress() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicBool;

        const ROUNDS: usize = 32;
        const WRITERS: usize = 2;
        const READERS: usize = 4;
        // Exceeds HEAP_INLINE (8) so every round crosses the inline-to-overflow boundary.
        const TOTAL: usize = HEAP_INLINE * 3;
        const STRIDE: usize = 0x10_0000;
        const LEN: usize = 0x1000;

        for _ in 0..ROUNDS {
            let set: RangeSet<HEAP_INLINE> = RangeSet::new();
            let published: [AtomicBool; TOTAL] = [const { AtomicBool::new(false) }; TOTAL];
            let done = AtomicBool::new(false);
            let writers_done = AtomicUsize::new(0);
            let start = Barrier::new(WRITERS + READERS);

            let (set_ref, published_ref, done_ref, writers_done_ref, start_ref) =
                (&set, &published, &done, &writers_done, &start);

            std::thread::scope(|s| {
                for r in 0..READERS {
                    s.spawn(move || {
                        let mut seen = [false; TOTAL];
                        start_ref.wait();
                        let mut iter = 0usize;
                        loop {
                            let finished = done_ref.load(Acquire);
                            // Low address below all ranges catches torn `(0, end)` slot visibility.
                            assert!(!set_ref.contains(0x1000, 0x100));
                            assert!(!set_ref.meets(0x1000, 0x100));

                            for k in 0..TOTAL {
                                let base = (k + 1) * STRIDE;
                                let gap = base + LEN + 0x1000;
                                assert!(!set_ref.contains(gap, 0x100));
                                assert!(!set_ref.meets(gap, 0x100));

                                let was_published = published_ref[k].load(Acquire);
                                let has = set_ref.contains(base, LEN);
                                let touches = set_ref.meets(base + LEN / 2, LEN);
                                if was_published {
                                    assert!(has, "published range {k} missing from contains");
                                    assert!(touches, "published range {k} missing from meets");
                                }
                                if seen[k] {
                                    assert!(has, "previously visible range {k} disappeared");
                                }
                                if has {
                                    seen[k] = true;
                                    // Exact boundaries must never be torn.
                                    assert!(set_ref.contains(base, 0));
                                    assert!(set_ref.contains(base + LEN - 1, 0));
                                    assert!(!set_ref.contains(base + LEN, 0));
                                    assert!(!set_ref.meets(base - 0x100, 0x100));
                                }
                            }

                            iter += 1;
                            if finished && iter > 2 {
                                break;
                            }
                            if (iter + r).is_multiple_of(8) {
                                std::thread::yield_now();
                            }
                        }
                        assert!(seen.iter().all(|&ok| ok));
                    });
                }

                for w in 0..WRITERS {
                    s.spawn(move || {
                        start_ref.wait();
                        for k in (w..TOTAL).step_by(WRITERS) {
                            let base = (k + 1) * STRIDE;
                            assert!(set_ref.add(base, LEN));
                            // Duplicate/sub-range insert under contention must be a no-op.
                            assert!(!set_ref.add(base + 0x100, 0x200));
                            published_ref[k].store(true, Release);
                        }
                        if writers_done_ref.fetch_add(1, Release) + 1 == WRITERS {
                            done_ref.store(true, Release);
                        }
                    });
                }
            });

            assert_eq!(set.count.load(Acquire), TOTAL);
            for k in 0..TOTAL {
                let base = (k + 1) * STRIDE;
                assert!(set.contains(base, LEN));
                assert!(set.meets(base + LEN - 1, 0x100));
                assert!(!set.contains(base + LEN, 1));
            }
        }
    }

    #[test]
    fn untake_clears_any_taken_when_last_buffer_released() {
        let base = 0x5555_0000_0000usize;
        assert!(take(base, 0x1000));
        assert!(ANY_TAKEN.load(Acquire));
        assert!(in_taken(base, 0x1000));
        assert!(touches_taken(base + 0x800, 0x1000));
        assert!(untake(base));
        assert!(!in_taken(base, 0x1000));
        assert!(!touches_taken(base, 0x1000));
        // (Not that `ANY_TAKEN` is clear: other tests of this binary take and
        // untake buffers of their own meanwhile.)
    }

    #[test]
    fn taken_epoch_advances_on_take_and_release() {
        let base = usize::MAX - 0x40_0000;
        let mut epoch = taken_epoch();
        for start in [base, base + 0x2000, base + 0x1000] {
            assert!(take(start, 0x100));
            assert_ne!(taken_epoch(), epoch);
            epoch = taken_epoch();
        }
        for start in [base + 0x1000, base, base + 0x2000] {
            assert!(untake(start));
            assert_ne!(taken_epoch(), epoch);
            epoch = taken_epoch();
        }
    }

    #[test]
    fn taken_gap_matches_between_seqlock_and_map_and_skips_pool_ranges() {
        let mut map = BTreeMap::new();
        map.insert(0x1000, (0x1800, Owner::Pool));
        map.insert(0x2000, (0x3000, Owner::Taken));
        map.insert(0x3200, (0x3800, Owner::Pool));
        map.insert(0x4000, (0x5000, Owner::Taken));
        let snap = RangeSnapshot::<SNAPSHOT_CAP>::new();
        publish_owned(&snap, &map);

        let check = |addr: usize, len: usize, expected: Option<(usize, usize)>| {
            let end = addr.saturating_add(len.max(1));
            assert_eq!(taken_gap_in_map(&map, addr, end), expected, "map ({addr:#x}, {len:#x})");
            let fast = snap.read(|slots| taken_gap_in_slots(slots, addr, end)).expect("snapshot");
            assert_eq!(fast, expected, "fast ({addr:#x}, {len:#x})");
        };

        // Pool ranges do not bound taken gaps.
        check(0x1000, 0x800, Some((0, 0x2000)));
        check(0x3000, 0x1000, Some((0x3000, 0x4000)));
        check(0x5000, 0x1000, Some((0x5000, usize::MAX)));
        // Exact boundary and overlap checks.
        check(0x2000, 0, None);
        check(0x2000, 1, None);
        check(0x2FFF, 1, None);
        check(0x1FFF, 2, None);
        check(0x2FFF, 0x1001, None);
        check(0x3FFF, 1, Some((0x3000, 0x4000)));
        check(0x3FFF, 2, None);
    }

    #[test]
    #[ignore = "benchmark"]
    fn benchmark_range_set_vs_rwlock() {
        use std::time::Instant;

        let ranges = [
            (0x1_0000_0000usize, 0x4000_0000usize),
            (0x2_0000_0000usize, 0x4000_0000usize),
            (0x3_0000_0000usize, 0x4000_0000usize),
            (0x4_0000_0000usize, 0x4000_0000usize),
        ];
        let old: RwLock<Vec<(usize, usize)>> = RwLock::new(ranges.to_vec());
        let new: RangeSet<HEAP_INLINE> = RangeSet::new();
        for &(b, n) in &ranges {
            new.add(b, n);
        }

        let probes = [
            (0x1_1234_0000usize, 0x1000usize),
            (0x4_2000_0000usize, 0x4000usize),
            (0x9_0000_0000usize, 0x1000usize),
            (0x3_3FFF_F000usize, 0x1000usize),
        ];
        let threads = 8usize;
        let iters = 1_000_000usize;

        let t0 = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let mut hits = 0usize;
                    for i in 0..iters {
                        let (at, len) = probes[i & 3];
                        let end = at.saturating_add(len.max(1));
                        let ok = old
                            .read()
                            .unwrap()
                            .iter()
                            .any(|&(b, n)| b <= at && end <= b + n);
                        hits += usize::from(ok);
                    }
                    std::hint::black_box(hits);
                });
            }
        });
        let old_dt = t0.elapsed();

        let t1 = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let mut hits = 0usize;
                    for i in 0..iters {
                        let (at, len) = probes[i & 3];
                        hits += usize::from(new.contains(at, len));
                    }
                    std::hint::black_box(hits);
                });
            }
        });
        let new_dt = t1.elapsed();

        eprintln!(
            "8T x {iters} queries (4 committed heaps): old(RwLock)={:.2} ms -> new(RangeSet)={:.2} ms, speedup={:.2}x",
            old_dt.as_secs_f64() * 1e3,
            new_dt.as_secs_f64() * 1e3,
            old_dt.as_secs_f64() / new_dt.as_secs_f64(),
        );
    }
}

#[cfg(test)]
mod census_tests {
    use super::*;

    #[test]
    fn reservation_class_puts_32bit_then_gpu_flag_then_gpu_protection_before_cpu_only() {
        assert_eq!(ReservationClass::of(1, 0x4), ReservationClass::CpuOnly);
        assert_eq!(ReservationClass::of(0, 0x4), ReservationClass::CpuOnly);
        assert_eq!(ReservationClass::of(1, 0x404), ReservationClass::CpuOnly);
        for gpu_bit in [0x800, 0x1000, 0x2000, 0x4000, 0x8000, 0x1_0000, 0x2_0000, 0x4_0000] {
            assert_eq!(ReservationClass::of(1, 0x4 | gpu_bit), ReservationClass::GpuProtect, "{gpu_bit:#x}");
        }
        assert_eq!(ReservationClass::of(1, 0x8_0004), ReservationClass::CpuOnly);
        assert_eq!(ReservationClass::of(2, 0x4), ReservationClass::GraphicsFlag);
        assert_eq!(ReservationClass::of(3, 0x2404), ReservationClass::GraphicsFlag);
        assert_eq!(ReservationClass::of(0x283, 0x2000_0004), ReservationClass::GraphicsFlag);
        assert_eq!(ReservationClass::of(3 | 4, 0x4), ReservationClass::Alloc32Bit);
        assert_eq!(ReservationClass::of(1 | 4, 0x1004), ReservationClass::Alloc32Bit);
    }

    fn reservation(base: usize, len: usize, class: ReservationClass, dropped_watch: bool) -> CensusReservation {
        CensusReservation {
            base,
            len,
            committed: len,
            class,
            dropped_watch,
            large_pages: false,
            aligned_2m: false,
            alloc_kind: 0x3000,
            flags: 3,
            protect: 0x4,
            write_watch: !dropped_watch,
            lp_eligible: true,
        }
    }

    fn row_at(base: usize) -> ReservationRow {
        census_rows().into_iter().find(|r| r.base == base).expect("row recorded")
    }

    #[test]
    fn reservation_rows_keep_identity_upfront_commit_and_count_asks_by_overlap() {
        const CHILD: &str = "LARP_TEST_RESERVATION_ASKS_CHILD";
        let Ok(mode) = std::env::var(CHILD) else {
            let name = concat!(module_path!(), "::reservation_rows_keep_identity_upfront_commit_and_count_asks_by_overlap")
                .split_once("::").unwrap().1;
            for mode in ["0", "1"] {
                let result = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", name, "--nocapture"])
                    .env(CHILD, mode).env("LARP_XMEM_LP_CENSUS_DETAIL", mode).env_remove("LARP_XMEM_LP_ARENAS")
                    .output().unwrap();
                assert!(
                    result.status.success() && String::from_utf8_lossy(&result.stdout).contains("1 passed"),
                    "detail={mode}: {}{}", String::from_utf8_lossy(&result.stdout), String::from_utf8_lossy(&result.stderr),
                );
            }
            return;
        };
        let detail = mode == "1";
        let base = 0x7e40_0000_0000usize;
        let mib = 1 << 20;
        census_reserved(CensusReservation {
            committed: 0,
            alloc_kind: 0x2000,
            flags: 0x283,
            protect: 0x2000_0004,
            lp_eligible: false,
            ..reservation(base, 64 * mib, ReservationClass::GraphicsFlag, false)
        });
        census_reserved(reservation(base + 64 * mib, 8 * mib, ReservationClass::CpuOnly, false));
        assert_eq!(CENSUS_DETAIL.get(), Some(&detail), "reservations prewarm detail");
        let (first, second) = (row_at(base), row_at(base + 64 * mib));
        assert!(second.ordinal > first.ordinal);
        assert_eq!((first.len, first.upfront, first.committed), (64 * mib, 0, 0));
        assert_eq!((first.alloc_kind, first.flags, first.protect), (0x2000, 0x283, 0x2000_0004));
        assert_eq!(first.class, ReservationClass::GraphicsFlag);
        assert!(first.write_watch && !first.lp_eligible && !first.asked);

        census_committed(base + 4 * mib, 2 * mib);
        let committed = row_at(base);
        assert_eq!((committed.upfront, committed.committed), (0, 2 * mib as u64));

        census_asked(base + 62 * mib, base + 66 * mib);
        census_asked(base + 63 * mib, base + 64 * mib);
        let (first, second) = (row_at(base), row_at(base + 64 * mib));
        let tracked = u64::from(detail);
        assert_eq!((first.asked, second.asked), (detail, detail));
        assert_eq!((first.asked_calls, first.asked_bytes), (2 * tracked, 3 * mib as u64 * tracked));
        assert_eq!((second.asked_calls, second.asked_bytes), (tracked, 2 * mib as u64 * tracked));
        assert_eq!(second.committed, 8 * mib as u64);
        assert!(!row_at(base + 64 * mib).dropped_watch);
    }

    #[test]
    fn reservation_epoch_advances_after_region_publication() {
        const CHILD: &str = "LARP_TEST_RESERVATION_EPOCH_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let name = concat!(module_path!(), "::reservation_epoch_advances_after_region_publication")
                .split_once("::").unwrap().1;
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name, "--nocapture"]).env(CHILD, "1").output().unwrap();
            assert!(
                result.status.success() && String::from_utf8_lossy(&result.stdout).contains("1 passed"),
                "{}{}", String::from_utf8_lossy(&result.stdout), String::from_utf8_lossy(&result.stderr),
            );
            return;
        }
        let base = 0x7e41_0000_0000;
        let old = layout_epoch();
        reserved(base, 4096, 0x2000, 0, 4, false);
        assert_eq!(EPOCH_BEFORE_RESERVATION_PUBLISH.get(), Some(old));
        assert_eq!(layout_epoch(), old + 1);
        assert_eq!(reservation_holding(base, 4096), Some((base, base + 4096)));
    }

    #[test]
    fn lp_signatures_round_trip_and_skip_malformed_entries() {
        let sig = LpSignature { len: 0x4000_0000, flags: 0x283, protect: 0x2000_0004 };
        assert_eq!(sig.to_string(), "0x40000000:0x283:0x20000004");
        assert_eq!(LpSignature::parse_list(&sig.to_string()), vec![sig]);
        assert_eq!(
            LpSignature::parse_list(" 0x200000:3:4 , bogus, 0x0:3:4, 1:2, 1:2:3:4, 0X400000:0x1:0x4"),
            vec![
                LpSignature { len: 0x20_0000, flags: 3, protect: 4 },
                LpSignature { len: 0x40_0000, flags: 1, protect: 4 },
            ]
        );
        assert!(LpSignature::parse_list("").is_empty());
        let row = ReservationRow {
            ordinal: 0,
            base: 0,
            len: 0x20_0000,
            committed: 0,
            upfront: 0,
            class: ReservationClass::CpuOnly,
            alloc_kind: 0,
            flags: 1,
            protect: 4,
            write_watch: true,
            dropped_watch: false,
            large_pages: false,
            lp_eligible: true,
            asked: false,
            asked_calls: 0,
            asked_bytes: 0,
            misses: 0,
        };
        assert_eq!(row.signature().to_string(), "0x200000:0x1:0x4");
    }

    #[test]
    fn census_detail_is_opt_in_and_follows_lp_arenas() {
        assert!(!census_detail_on(None, None));
        for off in ["", "0", "off", "false", "no", "2"] {
            assert!(!census_detail_on(Some(off), None), "{off:?}");
        }
        for on in ["1", "on", "true", " TRUE ", "On", "yes"] {
            assert!(census_detail_on(Some(on), None), "{on:?}");
        }
        assert!(!census_detail_on(None, Some("")));
        assert!(!census_detail_on(None, Some("  ")));
        assert!(census_detail_on(None, Some("0x400000:0x2:0x20000004")));
        assert!(census_detail_on(None, Some("bogus")));
        assert!(census_detail_on(Some("0"), Some("0x400000:0x2:0x20000004")));
    }

    #[test]
    fn class_labels_name_each_census_class() {
        assert_eq!(
            [ReservationClass::CpuOnly, ReservationClass::GpuProtect, ReservationClass::GraphicsFlag, ReservationClass::Alloc32Bit]
                .map(ReservationClass::label),
            ["cpu_only", "gpu_protect", "graphics_flag", "alloc_32bit"]
        );
    }

    #[test]
    fn census_counts_misses_only_on_dropped_watch_entries_and_forgets_overlapped_ones() {
        let base = 0x7e00_0000_0000usize;
        let mib = 1 << 20;
        census_reserved(reservation(base, 4 * mib, ReservationClass::CpuOnly, true));
        census_reserved(reservation(base + 8 * mib, 4 * mib, ReservationClass::GraphicsFlag, false));
        census_unanswered(base + mib, base + 2 * mib);
        census_unanswered(base + 8 * mib, base + 9 * mib);
        assert_eq!(census_misses_at(base), Some(1));
        assert_eq!(census_misses_at(base + 8 * mib), Some(0));
        census_reserved(reservation(base + 2 * mib, 8 * mib, ReservationClass::CpuOnly, false));
        assert_eq!(census_misses_at(base), None);
        assert_eq!(census_misses_at(base + 8 * mib), None);
        assert_eq!(census_misses_at(base + 2 * mib), Some(0));
    }

    #[test]
    fn committed_heap_rejects_page_guard_and_noaccess_and_marks_guarded() {
        const MEM_COMMIT: u32 = 0x1000;
        const MEM_RESERVE: u32 = 0x2000;
        const PAGE_NOACCESS: u32 = 0x1;
        const PAGE_READWRITE: u32 = 0x4;
        let base = 0x7f10_0000_0000usize;
        let len = 0x10000usize;
        reserved(base, len, MEM_RESERVE | MEM_COMMIT, 0x183, GPU_COHERENT | PAGE_READWRITE | PAGE_GUARD, false);
        assert!(!in_committed_heap(base, len), "PAGE_GUARD reservation must not enter COMMITTED");
        assert!(meets_guarded(base, 64), "PAGE_GUARD reservation must be tracked in GUARDED");
        assert!(meets_guarded(base + len - 1, 1));
        assert!(!meets_guarded(base + len, 64));

        let noaccess = base + 0x20000;
        reserved(noaccess, len, MEM_RESERVE | MEM_COMMIT, 0x183, GPU_COHERENT | PAGE_NOACCESS, false);
        assert!(!in_committed_heap(noaccess, len), "PAGE_NOACCESS reservation must not enter COMMITTED");
        assert!(!meets_guarded(noaccess, len));

        let ok = base + 0x40000;
        reserved(ok, len, MEM_RESERVE | MEM_COMMIT, 0x183, GPU_COHERENT | PAGE_READWRITE, false);
        assert!(in_committed_heap(ok, len), "plain committed coherent RW reservation enters COMMITTED");
        assert!(!meets_guarded(ok, len));
    }
}
