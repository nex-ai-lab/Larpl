//! Lock-free 2-level 64 KiB direct radix page table for [`super::BUFFERS`].
//!
//! Geometry:
//! - `GRANULE_LOG2 = 16` (`64 KiB` granule = `65,536` bytes)
//! - `LEAF_LOG2 = 16` (`65,536` `AtomicU64` slots per `4 GiB` leaf = `512 KiB`/leaf)
//! - `TOP_LEN = 256` (`256 * 4 GiB = 1 TiB = 1 << 40` byte direct aperture)
//!
//! Each `AtomicU64` leaf cell encodes one of:
//! - `EMPTY_CELL` (`0`): no registered entry overlaps this 64 KiB granule.
//! - `TAG_DIRECT` (`0b01` in bits `62..64`): exactly one registered entry overlaps
//!   this granule (`slot_id` in `0..24`, monotonic `slot_gen` in `24..60`,
//!   `fed_kept` at bit `60`, `materialized` at bit `61`).
//! - `TAG_SPLIT` (`0b10` in bits `62..64`): 2+ registered entries overlap this
//!   granule (`split_id` in `0..24`, monotonic `split_gen` in `24..62`), pointing
//!   to an inline 4-entry `SmallRuns` (spilled `Box<[SplitRun]>` above 4) sorted
//!   in exact reverse `(start, resource)` precedence order.
//!
//! Invalidation and snapshot consistency use a single monotonic even/odd
//! `epoch: AtomicU64` (even = quiescent, odd = writer active under `BUFFERS.write()`),
//! never a 256-slot leaf-count scan.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock, Weak};

/// Log2 of the 64 KiB radix granule size.
pub(super) const GRANULE_LOG2: u32 = 16;
/// 64 KiB radix granule size in bytes.
#[allow(dead_code)]
pub(super) const GRANULE_SIZE: u64 = 1 << GRANULE_LOG2;
/// Log2 of entries per 4 GiB leaf (65,536 granules).
pub(super) const LEAF_LOG2: u32 = 16;
/// Number of 64 KiB granules in one 4 GiB leaf.
pub(super) const LEAF_LEN: usize = 1 << LEAF_LOG2;
/// Number of 4 GiB top-level entries covering the 1 TiB (40-bit) direct aperture.
pub(super) const TOP_LEN: usize = 256;
/// Exclusive upper bound of the 2-level direct radix aperture (`1 TiB`).
pub(super) const APERTURE_END: u64 = (TOP_LEN as u64) << (GRANULE_LOG2 + LEAF_LOG2);

/// Cap single-entry radix fan-out at `16 GiB` (`262,144` granules) so synthetic
/// huge spans (e.g. `u64::MAX`) fall back cleanly via `overflow_entries` instead
/// of allocating 128 MiB of leaves.
const MAX_RADIX_SPAN_GRANULES: u64 = 1 << 18;

const EMPTY_CELL: u64 = 0;
const TAG_SHIFT: u32 = 62;
const TAG_DIRECT: u64 = 1;
const TAG_SPLIT: u64 = 2;

const SLOT_ID_MASK: u64 = (1u64 << 24) - 1;
const MAX_SLOTS: u32 = 1 << 24;

const DIRECT_GEN_SHIFT: u32 = 24;
const DIRECT_GEN_MASK: u64 = (1u64 << 36) - 1;
const DIRECT_FED_KEPT_BIT: u64 = 1u64 << 60;
const DIRECT_MATERIALIZED_BIT: u64 = 1u64 << 61;

const SPLIT_GEN_SHIFT: u32 = 24;
const SPLIT_GEN_MASK: u64 = (1u64 << 38) - 1;

const SHARD_BITS: u32 = 6;
const NUM_SHARDS: usize = 1 << SHARD_BITS; // 64 cache-line-aligned shards

const TLS_SLOT_CAP: usize = 128;
const TLS_SPLIT_CAP: usize = 16;
const SPLIT_INLINE: usize = 4;

type Leaf = Box<[AtomicU64; LEAF_LEN]>;

#[inline]
fn pack_direct(slot_id: u32, generation: u64, materialized: bool, fed_kept: bool) -> u64 {
    debug_assert!(slot_id < MAX_SLOTS);
    debug_assert!(generation != 0 && generation <= DIRECT_GEN_MASK);
    (TAG_DIRECT << TAG_SHIFT)
        | if materialized { DIRECT_MATERIALIZED_BIT } else { 0 }
        | if fed_kept { DIRECT_FED_KEPT_BIT } else { 0 }
        | ((generation & DIRECT_GEN_MASK) << DIRECT_GEN_SHIFT)
        | u64::from(slot_id)
}

#[inline]
fn pack_split(split_id: u32, generation: u64) -> u64 {
    debug_assert!(split_id < MAX_SLOTS);
    debug_assert!(generation != 0 && generation <= SPLIT_GEN_MASK);
    (TAG_SPLIT << TAG_SHIFT) | ((generation & SPLIT_GEN_MASK) << SPLIT_GEN_SHIFT) | u64::from(split_id)
}

#[inline]
fn alloc_leaf() -> Leaf {
    let mut vec = Vec::with_capacity(LEAF_LEN);
    vec.resize_with(LEAF_LEN, || AtomicU64::new(EMPTY_CELL));
    vec.into_boxed_slice().try_into().unwrap_or_else(|_| unreachable!())
}

#[inline]
fn alloc_boxed_array<T, const N: usize>(mut init: impl FnMut() -> T) -> Box<[T; N]> {
    let mut vec = Vec::with_capacity(N);
    vec.resize_with(N, &mut init);
    vec.into_boxed_slice().try_into().unwrap_or_else(|_| unreachable!())
}

/// One registered buffer span overlapping a split 64 KiB granule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SplitRun {
    start: u64,
    end: u64,
    resource: usize,
    slot_word: u64,
}

impl SplitRun {
    const EMPTY: Self = Self { start: 0, end: 0, resource: 0, slot_word: 0 };

    #[inline]
    fn slot_id(self) -> u32 {
        (self.slot_word & SLOT_ID_MASK) as u32
    }

    #[inline]
    fn sort_key(self) -> (u64, usize) {
        (self.start, self.resource)
    }
}

/// `SmallVec`-style inline 4-run storage for split 64 KiB granules (zero heap
/// spill for `<= 4` overlapping buffers; spills to `Box<[SplitRun]>` above 4).
/// Always sorted strictly descending by `(start, resource)` to match
/// `BTreeMap::range(..=(address, usize::MAX)).rev()`.
#[derive(Clone, Debug)]
enum SmallRuns {
    Inline { len: u8, buf: [SplitRun; SPLIT_INLINE] },
    Spilled(Box<[SplitRun]>),
}

enum RemoveRunOutcome {
    Empty,
    Single(SplitRun),
    Split(SmallRuns),
}

impl SmallRuns {
    #[inline]
    fn as_slice(&self) -> &[SplitRun] {
        match self {
            Self::Inline { len, buf } => &buf[..usize::from(*len)],
            Self::Spilled(slice) => slice,
        }
    }

    fn from_pair_sorted(a: SplitRun, b: SplitRun) -> Self {
        let mut buf = [SplitRun::EMPTY; SPLIT_INLINE];
        if a.sort_key() >= b.sort_key() {
            buf[0] = a;
            buf[1] = b;
        } else {
            buf[0] = b;
            buf[1] = a;
        }
        Self::Inline { len: 2, buf }
    }

    fn with_inserted(&self, run: SplitRun) -> Self {
        let cur = self.as_slice();
        let pos = cur.partition_point(|r| r.sort_key() > run.sort_key());
        if cur.len() < SPLIT_INLINE {
            let mut buf = [SplitRun::EMPTY; SPLIT_INLINE];
            buf[..pos].copy_from_slice(&cur[..pos]);
            buf[pos] = run;
            buf[pos + 1..=cur.len()].copy_from_slice(&cur[pos..]);
            Self::Inline { len: (cur.len() + 1) as u8, buf }
        } else {
            let mut out = Vec::with_capacity(cur.len() + 1);
            out.extend_from_slice(&cur[..pos]);
            out.push(run);
            out.extend_from_slice(&cur[pos..]);
            Self::Spilled(out.into_boxed_slice())
        }
    }

    fn with_removed(&self, slot_id: u32) -> RemoveRunOutcome {
        let cur = self.as_slice();
        let Some(pos) = cur.iter().position(|r| r.slot_id() == slot_id) else {
            return match cur.len() {
                0 => RemoveRunOutcome::Empty,
                1 => RemoveRunOutcome::Single(cur[0]),
                _ => RemoveRunOutcome::Split(self.clone()),
            };
        };
        let new_len = cur.len() - 1;
        match new_len {
            0 => RemoveRunOutcome::Empty,
            1 => RemoveRunOutcome::Single(cur[1 - pos]),
            n if n <= SPLIT_INLINE => {
                let mut buf = [SplitRun::EMPTY; SPLIT_INLINE];
                buf[..pos].copy_from_slice(&cur[..pos]);
                buf[pos..n].copy_from_slice(&cur[pos + 1..]);
                RemoveRunOutcome::Split(Self::Inline { len: n as u8, buf })
            }
            n => {
                let mut out = Vec::with_capacity(n);
                out.extend_from_slice(&cur[..pos]);
                out.extend_from_slice(&cur[pos + 1..]);
                RemoveRunOutcome::Split(Self::Spilled(out.into_boxed_slice()))
            }
        }
    }

    fn with_updated_word(&self, slot_id: u32, new_word: u64) -> Self {
        match self {
            Self::Inline { len, buf } => {
                let mut next = *buf;
                for run in &mut next[..usize::from(*len)] {
                    if run.slot_id() == slot_id {
                        run.slot_word = new_word;
                        break;
                    }
                }
                Self::Inline { len: *len, buf: next }
            }
            Self::Spilled(slice) => {
                let mut out: Vec<SplitRun> = slice.to_vec();
                for run in &mut out {
                    if run.slot_id() == slot_id {
                        run.slot_word = new_word;
                        break;
                    }
                }
                Self::Spilled(out.into_boxed_slice())
            }
        }
    }
}

#[derive(Debug)]
struct SplitGranule {
    word: u64,
    runs: SmallRuns,
}

impl SplitGranule {
    #[inline]
    fn find_holder(&self, address: u64, end: u64) -> Option<SplitRun> {
        self.runs.as_slice().iter().copied().find(|r| r.start <= address && r.end >= end)
    }
}

struct SlotRecord<T> {
    word: u64,
    start: u64,
    end: u64,
    resource: usize,
    has_object: bool,
    shadow: Option<Arc<T>>,
}

impl<T> SlotRecord<T> {
    fn empty() -> Self {
        Self { word: EMPTY_CELL, start: 0, end: 0, resource: 0, has_object: false, shadow: None }
    }
}

#[repr(align(64))]
struct SlotShard<T> {
    entries: RwLock<Vec<SlotRecord<T>>>,
}

impl<T> SlotShard<T> {
    const fn new() -> Self {
        Self { entries: RwLock::new(Vec::new()) }
    }
}

#[repr(align(64))]
struct SplitShard {
    entries: RwLock<Vec<Option<Arc<SplitGranule>>>>,
}

impl SplitShard {
    const fn new() -> Self {
        Self { entries: RwLock::new(Vec::new()) }
    }
}

#[repr(align(64))]
struct RadixHeader {
    /// Single monotonic even/odd table epoch:
    /// - even = quiescent table state
    /// - odd  = `BUFFERS` write lock currently held
    epoch: AtomicU64,
    /// Number of entries overlapping `< APERTURE_END` that could not be indexed
    /// in radix leaves (e.g. single span `> 16 GiB` or `slot_id` exhaustion).
    /// Always `0` in normal gameplay.
    overflow_entries: AtomicU32,
}

impl RadixHeader {
    const fn new() -> Self {
        Self { epoch: AtomicU64::new(0), overflow_entries: AtomicU32::new(0) }
    }
}

/// Handle stored on each authoritative `BUFFERS` entry linking it to its
/// radix representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RadixHandle {
    /// Zero-length entry or `start >= APERTURE_END`: not placed in radix leaves.
    Unindexed,
    /// Giant span (`> MAX_RADIX_SPAN_GRANULES`) or slot exhaustion overlapping
    /// `< APERTURE_END`: increments `overflow_entries`.
    Overflow,
    /// Indexed across granules `g_lo..=g_hi` under `slot_id` with packed `word`.
    Indexed { slot_id: u32, word: u64, g_lo: u64, g_hi: u64 },
}

impl RadixHandle {
    #[inline]
    pub(super) fn has_shadow(&self) -> bool {
        matches!(self, Self::Indexed { .. })
    }
}

/// Writer-side slot/split allocators owned exclusively under `BUFFERS.write()`.
pub(super) struct RadixWriter {
    slot_free: Vec<u32>,
    next_slot: u32,
    split_free: Vec<u32>,
    next_split: u32,
    next_slot_gen: u64,
    next_split_gen: u64,
}

impl RadixWriter {
    pub(super) const fn new() -> Self {
        Self {
            slot_free: Vec::new(),
            next_slot: 0,
            split_free: Vec::new(),
            next_split: 0,
            next_slot_gen: 0,
            next_split_gen: 0,
        }
    }

    #[inline]
    fn alloc_slot_id(&mut self) -> Option<u32> {
        if let Some(id) = self.slot_free.pop() {
            return Some(id);
        }
        if self.next_slot >= MAX_SLOTS {
            return None;
        }
        let id = self.next_slot;
        self.next_slot += 1;
        Some(id)
    }

    #[inline]
    fn alloc_split_id(&mut self) -> Option<u32> {
        if let Some(id) = self.split_free.pop() {
            return Some(id);
        }
        if self.next_split >= MAX_SLOTS {
            return None;
        }
        let id = self.next_split;
        self.next_split += 1;
        Some(id)
    }

    #[inline]
    fn alloc_slot_gen(&mut self) -> u64 {
        self.next_slot_gen = (self.next_slot_gen % DIRECT_GEN_MASK) + 1;
        self.next_slot_gen
    }

    #[inline]
    fn alloc_split_gen(&mut self) -> u64 {
        self.next_split_gen = (self.next_split_gen % SPLIT_GEN_MASK) + 1;
        self.next_split_gen
    }

    /// Inserts a newly registered entry into `radix` while `BUFFERS.write()` is held.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn insert<T>(
        &mut self,
        radix: &BufferRadix<T>,
        start: u64,
        end: u64,
        resource: usize,
        has_object: bool,
        shadow: Option<Arc<T>>,
        fed_kept: bool,
    ) -> RadixHandle {
        if end <= start || start >= APERTURE_END {
            return RadixHandle::Unindexed;
        }
        let radix_end = end.min(APERTURE_END);
        let g_lo = start >> GRANULE_LOG2;
        let g_hi = (radix_end - 1) >> GRANULE_LOG2;
        if g_hi - g_lo + 1 > MAX_RADIX_SPAN_GRANULES {
            radix.header.overflow_entries.fetch_add(1, Ordering::Release);
            return RadixHandle::Overflow;
        }
        let Some(slot_id) = self.alloc_slot_id() else {
            radix.header.overflow_entries.fetch_add(1, Ordering::Release);
            return RadixHandle::Overflow;
        };
        let slot_gen = self.alloc_slot_gen();
        let word = pack_direct(slot_id, slot_gen, shadow.is_some(), fed_kept);

        // Publish SlotRecord BEFORE storing `word` into any leaf cell.
        let shard_ix = (slot_id as usize) & (NUM_SHARDS - 1);
        let local_ix = (slot_id as usize) >> SHARD_BITS;
        {
            let mut guard = radix.slot_shards[shard_ix].entries.write().unwrap_or_else(|e| e.into_inner());
            if guard.len() <= local_ix {
                guard.resize_with(local_ix + 1, SlotRecord::empty);
            }
            guard[local_ix] = SlotRecord { word, start, end, resource, has_object, shadow };
        }

        let new_run = SplitRun { start, end, resource, slot_word: word };
        let mut g = g_lo;
        while g <= g_hi {
            let top_ix = (g >> LEAF_LOG2) as usize;
            let leaf_end_g = (((top_ix as u64) + 1) << LEAF_LOG2) - 1;
            let chunk_hi = g_hi.min(leaf_end_g);
            let leaf = radix.top[top_ix].get_or_init(alloc_leaf);

            for cur_g in g..=chunk_hi {
                let cell = &leaf[(cur_g as usize) & (LEAF_LEN - 1)];
                let cur = cell.load(Ordering::Relaxed);
                if cur == EMPTY_CELL {
                    cell.store(word, Ordering::Release);
                    continue;
                }
                match cur >> TAG_SHIFT {
                    TAG_DIRECT => {
                        let other_slot = (cur & SLOT_ID_MASK) as u32;
                        let other_run = {
                            let s_ix = (other_slot as usize) & (NUM_SHARDS - 1);
                            let l_ix = (other_slot as usize) >> SHARD_BITS;
                            let guard = radix.slot_shards[s_ix].entries.read().unwrap_or_else(|e| e.into_inner());
                            let rec = &guard[l_ix];
                            debug_assert_eq!(rec.word, cur);
                            SplitRun { start: rec.start, end: rec.end, resource: rec.resource, slot_word: cur }
                        };
                        let split_id = self.alloc_split_id().expect("MAX_GRANULES == MAX_SLOTS");
                        let split_gen = self.alloc_split_gen();
                        let split_word = pack_split(split_id, split_gen);
                        let runs = SmallRuns::from_pair_sorted(new_run, other_run);
                        let granule = Arc::new(SplitGranule { word: split_word, runs });
                        {
                            let s_ix = (split_id as usize) & (NUM_SHARDS - 1);
                            let l_ix = (split_id as usize) >> SHARD_BITS;
                            let mut guard =
                                radix.split_shards[s_ix].entries.write().unwrap_or_else(|e| e.into_inner());
                            if guard.len() <= l_ix {
                                guard.resize_with(l_ix + 1, || None);
                            }
                            guard[l_ix] = Some(granule);
                        }
                        cell.store(split_word, Ordering::Release);
                    }
                    TAG_SPLIT => {
                        let split_id = (cur & SLOT_ID_MASK) as u32;
                        let split_gen = self.alloc_split_gen();
                        let new_split_word = pack_split(split_id, split_gen);
                        {
                            let s_ix = (split_id as usize) & (NUM_SHARDS - 1);
                            let l_ix = (split_id as usize) >> SHARD_BITS;
                            let mut guard =
                                radix.split_shards[s_ix].entries.write().unwrap_or_else(|e| e.into_inner());
                            let old = guard[l_ix].as_ref().expect("active split granule");
                            let runs = old.runs.with_inserted(new_run);
                            guard[l_ix] = Some(Arc::new(SplitGranule { word: new_split_word, runs }));
                        }
                        cell.store(new_split_word, Ordering::Release);
                    }
                    _ => unreachable!("invalid radix cell tag"),
                }
            }
            g = chunk_hi + 1;
        }

        RadixHandle::Indexed { slot_id, word, g_lo, g_hi }
    }

    /// Removes an entry from `radix` while `BUFFERS.write()` is held.
    /// Returns any `Arc<T>` held in the slot so the caller can drop it outside locks.
    pub(super) fn remove<T>(&mut self, radix: &BufferRadix<T>, handle: RadixHandle) -> Option<Arc<T>> {
        match handle {
            RadixHandle::Unindexed => None,
            RadixHandle::Overflow => {
                radix.header.overflow_entries.fetch_sub(1, Ordering::Release);
                None
            }
            RadixHandle::Indexed { slot_id, g_lo, g_hi, .. } => {
                let mut g = g_lo;
                while g <= g_hi {
                    let top_ix = (g >> LEAF_LOG2) as usize;
                    let leaf_end_g = (((top_ix as u64) + 1) << LEAF_LOG2) - 1;
                    let chunk_hi = g_hi.min(leaf_end_g);
                    let leaf = radix.top[top_ix].get().expect("indexed leaf exists");

                    for cur_g in g..=chunk_hi {
                        let cell = &leaf[(cur_g as usize) & (LEAF_LEN - 1)];
                        let cur = cell.load(Ordering::Relaxed);
                        match cur >> TAG_SHIFT {
                            TAG_DIRECT => {
                                debug_assert_eq!((cur & SLOT_ID_MASK) as u32, slot_id);
                                cell.store(EMPTY_CELL, Ordering::Release);
                            }
                            TAG_SPLIT => {
                                let split_id = (cur & SLOT_ID_MASK) as u32;
                                let s_ix = (split_id as usize) & (NUM_SHARDS - 1);
                                let l_ix = (split_id as usize) >> SHARD_BITS;
                                let outcome = {
                                    let guard =
                                        radix.split_shards[s_ix].entries.read().unwrap_or_else(|e| e.into_inner());
                                    let old = guard[l_ix].as_ref().expect("active split granule");
                                    old.runs.with_removed(slot_id)
                                };
                                match outcome {
                                    RemoveRunOutcome::Empty => {
                                        // Update leaf FIRST before clearing split slot.
                                        cell.store(EMPTY_CELL, Ordering::Release);
                                        let mut guard = radix.split_shards[s_ix]
                                            .entries
                                            .write()
                                            .unwrap_or_else(|e| e.into_inner());
                                        guard[l_ix] = None;
                                        self.split_free.push(split_id);
                                    }
                                    RemoveRunOutcome::Single(only) => {
                                        // Update leaf to DIRECT FIRST before clearing split slot.
                                        cell.store(only.slot_word, Ordering::Release);
                                        let mut guard = radix.split_shards[s_ix]
                                            .entries
                                            .write()
                                            .unwrap_or_else(|e| e.into_inner());
                                        guard[l_ix] = None;
                                        self.split_free.push(split_id);
                                    }
                                    RemoveRunOutcome::Split(runs) => {
                                        let new_split_gen = self.alloc_split_gen();
                                        let new_split_word = pack_split(split_id, new_split_gen);
                                        {
                                            let mut guard = radix.split_shards[s_ix]
                                                .entries
                                                .write()
                                                .unwrap_or_else(|e| e.into_inner());
                                            guard[l_ix] = Some(Arc::new(SplitGranule { word: new_split_word, runs }));
                                        }
                                        cell.store(new_split_word, Ordering::Release);
                                    }
                                }
                            }
                            _ => unreachable!("indexed granule cannot be empty"),
                        }
                    }
                    g = chunk_hi + 1;
                }

                // Clear SlotRecord AFTER all leaves stop referencing `slot_id`.
                let shard_ix = (slot_id as usize) & (NUM_SHARDS - 1);
                let local_ix = (slot_id as usize) >> SHARD_BITS;
                let old_shadow = {
                    let mut guard = radix.slot_shards[shard_ix].entries.write().unwrap_or_else(|e| e.into_inner());
                    std::mem::replace(&mut guard[local_ix], SlotRecord::empty()).shadow
                };
                self.slot_free.push(slot_id);
                old_shadow
            }
        }
    }

    /// Publishes a newly materialized or replaced `Arc<T>` into `radix` while
    /// `BUFFERS.write()` is held. Returns any previous `Arc<T>` to drop outside locks.
    pub(super) fn set_shadow<T>(
        &mut self,
        radix: &BufferRadix<T>,
        handle: &mut RadixHandle,
        copy: Arc<T>,
        fed_kept: bool,
    ) -> Option<Arc<T>> {
        let RadixHandle::Indexed { slot_id, word, g_lo, g_hi } = *handle else {
            return None;
        };
        let slot_gen = self.alloc_slot_gen();
        let new_word = pack_direct(slot_id, slot_gen, true, fed_kept);

        // Publish updated SlotRecord FIRST.
        let shard_ix = (slot_id as usize) & (NUM_SHARDS - 1);
        let local_ix = (slot_id as usize) >> SHARD_BITS;
        let old_shadow = {
            let mut guard = radix.slot_shards[shard_ix].entries.write().unwrap_or_else(|e| e.into_inner());
            let rec = &mut guard[local_ix];
            debug_assert_eq!(rec.word, word);
            rec.word = new_word;
            rec.shadow.replace(copy)
        };

        let mut g = g_lo;
        while g <= g_hi {
            let top_ix = (g >> LEAF_LOG2) as usize;
            let leaf_end_g = (((top_ix as u64) + 1) << LEAF_LOG2) - 1;
            let chunk_hi = g_hi.min(leaf_end_g);
            let leaf = radix.top[top_ix].get().expect("indexed leaf exists");

            for cur_g in g..=chunk_hi {
                let cell = &leaf[(cur_g as usize) & (LEAF_LEN - 1)];
                let cur = cell.load(Ordering::Relaxed);
                match cur >> TAG_SHIFT {
                    TAG_DIRECT => {
                        debug_assert_eq!((cur & SLOT_ID_MASK) as u32, slot_id);
                        cell.store(new_word, Ordering::Release);
                    }
                    TAG_SPLIT => {
                        let split_id = (cur & SLOT_ID_MASK) as u32;
                        let s_ix = (split_id as usize) & (NUM_SHARDS - 1);
                        let l_ix = (split_id as usize) >> SHARD_BITS;
                        let new_split_gen = self.alloc_split_gen();
                        let new_split_word = pack_split(split_id, new_split_gen);
                        {
                            let mut guard =
                                radix.split_shards[s_ix].entries.write().unwrap_or_else(|e| e.into_inner());
                            let old = guard[l_ix].as_ref().expect("active split granule");
                            let runs = old.runs.with_updated_word(slot_id, new_word);
                            guard[l_ix] = Some(Arc::new(SplitGranule { word: new_split_word, runs }));
                        }
                        cell.store(new_split_word, Ordering::Release);
                    }
                    _ => unreachable!("indexed granule cannot be empty"),
                }
            }
            g = chunk_hi + 1;
        }

        *handle = RadixHandle::Indexed { slot_id, word: new_word, g_lo, g_hi };
        old_shadow
    }

    /// Clears the materialized `Arc<T>` from `radix` (leaving the buffer entry
    /// registered so the next lookup remakes it) while `BUFFERS.write()` is held.
    /// Returns the previous `Arc<T>` to drop strictly outside locks.
    pub(super) fn clear_shadow<T>(
        &mut self,
        radix: &BufferRadix<T>,
        handle: &mut RadixHandle,
    ) -> Option<Arc<T>> {
        let RadixHandle::Indexed { slot_id, word, g_lo, g_hi } = *handle else {
            return None;
        };
        let slot_gen = self.alloc_slot_gen();
        let new_word = pack_direct(slot_id, slot_gen, false, false);

        // Publish cleared SlotRecord FIRST so readers see `materialized = false`.
        let shard_ix = (slot_id as usize) & (NUM_SHARDS - 1);
        let local_ix = (slot_id as usize) >> SHARD_BITS;
        let old_shadow = {
            let mut guard = radix.slot_shards[shard_ix].entries.write().unwrap_or_else(|e| e.into_inner());
            let rec = &mut guard[local_ix];
            debug_assert_eq!(rec.word, word);
            rec.word = new_word;
            rec.shadow.take()
        };

        let mut g = g_lo;
        while g <= g_hi {
            let top_ix = (g >> LEAF_LOG2) as usize;
            let leaf_end_g = (((top_ix as u64) + 1) << LEAF_LOG2) - 1;
            let chunk_hi = g_hi.min(leaf_end_g);
            let leaf = radix.top[top_ix].get().expect("indexed leaf exists");

            for cur_g in g..=chunk_hi {
                let cell = &leaf[(cur_g as usize) & (LEAF_LEN - 1)];
                let cur = cell.load(Ordering::Relaxed);
                match cur >> TAG_SHIFT {
                    TAG_DIRECT => {
                        debug_assert_eq!((cur & SLOT_ID_MASK) as u32, slot_id);
                        cell.store(new_word, Ordering::Release);
                    }
                    TAG_SPLIT => {
                        let split_id = (cur & SLOT_ID_MASK) as u32;
                        let s_ix = (split_id as usize) & (NUM_SHARDS - 1);
                        let l_ix = (split_id as usize) >> SHARD_BITS;
                        let new_split_gen = self.alloc_split_gen();
                        let new_split_word = pack_split(split_id, new_split_gen);
                        {
                            let mut guard =
                                radix.split_shards[s_ix].entries.write().unwrap_or_else(|e| e.into_inner());
                            let old = guard[l_ix].as_ref().expect("active split granule");
                            let runs = old.runs.with_updated_word(slot_id, new_word);
                            guard[l_ix] = Some(Arc::new(SplitGranule { word: new_split_word, runs }));
                        }
                        cell.store(new_split_word, Ordering::Release);
                    }
                    _ => unreachable!("indexed granule cannot be empty"),
                }
            }
            g = chunk_hi + 1;
        }

        *handle = RadixHandle::Indexed { slot_id, word: new_word, g_lo, g_hi };
        old_shadow
    }
}

struct TlsSlotEntry<T> {
    word: u64,
    start: u64,
    end: u64,
    has_object: bool,
    weak: Weak<T>,
}

impl<T> TlsSlotEntry<T> {
    fn empty() -> Self {
        Self { word: EMPTY_CELL, start: 0, end: 0, has_object: false, weak: Weak::new() }
    }
}

struct TlsSplitEntry {
    word: u64,
    granule: Option<Arc<SplitGranule>>,
}

impl TlsSplitEntry {
    fn empty() -> Self {
        Self { word: EMPTY_CELL, granule: None }
    }
}

/// Per-thread direct-mapped `Weak<T>` slot & split cache for lock-free radix reads.
/// Stores `Weak<T>` (never strong `Arc<T>`) so an idle thread can never pin a
/// retired buffer's VRAM or inflate `Arc::strong_count`.
pub(super) struct TlsCache<T> {
    epoch: u64,
    slot_mask: [u64; 2],
    slots: Option<Box<[TlsSlotEntry<T>; TLS_SLOT_CAP]>>,
    split_mask: u16,
    splits: Option<Box<[TlsSplitEntry; TLS_SPLIT_CAP]>>,
}

impl<T> TlsCache<T> {
    pub(super) const fn new() -> Self {
        Self { epoch: 0, slot_mask: [0; 2], slots: None, split_mask: 0, splits: None }
    }

    #[cold]
    #[inline(never)]
    fn sweep_dead(&mut self, epoch: u64) {
        if let Some(slots) = self.slots.as_mut() {
            for word_ix in 0..2 {
                let mut mask = self.slot_mask[word_ix];
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let idx = word_ix * 64 + bit;
                    if slots[idx].weak.strong_count() == 0 {
                        slots[idx] = TlsSlotEntry::empty();
                        self.slot_mask[word_ix] &= !(1u64 << bit);
                    }
                }
            }
        }
        if let Some(splits) = self.splits.as_mut() {
            let mut mask = self.split_mask;
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                splits[bit] = TlsSplitEntry::empty();
            }
            self.split_mask = 0;
        }
        if epoch & 1 == 0 {
            self.epoch = epoch;
        }
    }

    #[inline]
    fn probe_slot(&self, slot_id: u32, word: u64, address: u64, end: u64) -> Option<FastLookup<T>> {
        let slots = self.slots.as_ref()?;
        let idx = (slot_id as usize) & (TLS_SLOT_CAP - 1);
        let entry = &slots[idx];
        if entry.word != word {
            return None;
        }
        if address < entry.start || end > entry.end {
            return Some(FastLookup::Miss { empty_granule: false });
        }
        let copy = entry.weak.upgrade()?;
        Some(FastLookup::Hit { copy, has_object: entry.has_object })
    }

    #[inline]
    fn probe_slot_bounds(&self, slot_id: u32, word: u64, base: u64, end: u64) -> Option<bool> {
        let slots = self.slots.as_ref()?;
        let idx = (slot_id as usize) & (TLS_SLOT_CAP - 1);
        let entry = &slots[idx];
        if entry.word != word {
            return None;
        }
        Some(entry.start <= base && end <= entry.end)
    }

    #[inline]
    fn insert_slot(&mut self, slot_id: u32, word: u64, start: u64, end: u64, has_object: bool, weak: Weak<T>) {
        let slots = self.slots.get_or_insert_with(|| alloc_boxed_array(TlsSlotEntry::empty));
        let idx = (slot_id as usize) & (TLS_SLOT_CAP - 1);
        slots[idx] = TlsSlotEntry { word, start, end, has_object, weak };
        self.slot_mask[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    fn probe_split_holder(&self, split_id: u32, word: u64, address: u64, end: u64) -> Option<Option<SplitRun>> {
        let splits = self.splits.as_ref()?;
        let idx = (split_id as usize) & (TLS_SPLIT_CAP - 1);
        let entry = &splits[idx];
        if entry.word != word {
            return None;
        }
        Some(entry.granule.as_ref()?.find_holder(address, end))
    }

    #[inline]
    fn probe_split_ref(&self, split_id: u32, word: u64) -> Option<&SplitGranule> {
        let splits = self.splits.as_ref()?;
        let idx = (split_id as usize) & (TLS_SPLIT_CAP - 1);
        let entry = &splits[idx];
        if entry.word != word {
            return None;
        }
        entry.granule.as_deref()
    }

    #[inline]
    fn insert_split(&mut self, split_id: u32, word: u64, granule: Arc<SplitGranule>) {
        let splits = self.splits.get_or_insert_with(|| alloc_boxed_array(TlsSplitEntry::empty));
        let idx = (split_id as usize) & (TLS_SPLIT_CAP - 1);
        splits[idx] = TlsSplitEntry { word, granule: Some(granule) };
        self.split_mask |= 1u16 << idx;
    }
}

/// Outcome of a lock-free radix lookup for `[address, end)`.
pub(super) enum FastLookup<T> {
    /// Materialized, non-`fed_kept` holder found lock-free.
    Hit { copy: Arc<T>, has_object: bool },
    /// Guaranteed miss: no registered entry holds `[address, end)`.
    Miss { empty_granule: bool },
    /// Fall back to the authoritative `BUFFERS` read/write lock path
    /// (unmaterialized entry, `fed_kept` TLS-span install, `>= 1 TiB`, overflow,
    /// or concurrent mutation).
    SlowPath,
}

/// Outcome of a lock-free `view_extent` membership probe.
pub(super) enum FastViewExtent {
    /// A registered buffer holds `[base, end)` -> return `width`.
    Held,
    /// Granule `base >> 16` is completely empty -> no non-empty buffer starts at `base`.
    EmptyGranule,
    /// Fall back to `BUFFERS.read()`.
    SlowPath,
}

/// Authoritative holder resolved directly from [`BufferRadix`] while `BUFFERS`
/// (read or write lock) is held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LockedHolder {
    pub(super) key: (u64, usize),
    /// Sound lower bound for TLS `Kept` spans (`>= g_start`, `>= key.0`, and
    /// `>= end` of every higher-precedence run overlapping granule `g` that
    /// starts `<= address` and ends `< end`).
    pub(super) min_from: u64,
}

/// Lock-free 2-level 64 KiB direct radix page table (`TOP_LEN = 256` x `65,536`
/// `AtomicU64` leaves) paired with a single monotonic `epoch: AtomicU64`.
pub(super) struct BufferRadix<T> {
    header: RadixHeader,
    top: [OnceLock<Leaf>; TOP_LEN],
    slot_shards: [SlotShard<T>; NUM_SHARDS],
    split_shards: [SplitShard; NUM_SHARDS],
}

impl<T> BufferRadix<T> {
    pub(super) const fn new() -> Self {
        Self {
            header: RadixHeader::new(),
            top: [const { OnceLock::new() }; TOP_LEN],
            slot_shards: [const { SlotShard::new() }; NUM_SHARDS],
            split_shards: [const { SplitShard::new() }; NUM_SHARDS],
        }
    }

    /// Current monotonic epoch (`Acquire`). Even = quiescent, odd = writer active.
    #[inline]
    pub(super) fn epoch(&self) -> u64 {
        self.header.epoch.load(Ordering::Acquire)
    }

    /// Current monotonic epoch (`Relaxed`, for diagnostics reporting).
    #[cfg(feature = "diagnostics")]
    #[inline]
    pub(super) fn epoch_relaxed(&self) -> u64 {
        self.header.epoch.load(Ordering::Relaxed)
    }

    /// Marks the start of a `BUFFERS.write()` mutation (even -> odd).
    #[inline]
    pub(super) fn begin_write(&self) {
        let prev = self.header.epoch.fetch_add(1, Ordering::AcqRel);
        debug_assert_eq!(prev & 1, 0, "radix begin_write while epoch already odd");
    }

    /// Marks the end of a `BUFFERS.write()` mutation (odd -> even), publishing
    /// all leaf/shard stores before `BUFFERS.write()` is released.
    #[inline]
    pub(super) fn end_write(&self) {
        let prev = self.header.epoch.fetch_add(1, Ordering::Release);
        debug_assert_eq!(prev & 1, 1, "radix end_write while epoch already even");
    }

    /// Permanently forces lock-free readers onto the `BUFFERS` fallback path if a
    /// writer ever panics mid-mutation (leaving radix leaves partially updated).
    #[cold]
    pub(super) fn mark_poisoned(&self) {
        self.header.overflow_entries.fetch_add(1, Ordering::Release);
    }

    /// Resolves the innermost entry holding `[address, end)` directly from the
    /// radix table while `BUFFERS` (read or write lock) is held.
    ///
    /// Returns `Ok(Some(holder))` / `Ok(None)` when answered authoritatively by
    /// the radix (`address < APERTURE_END && overflow_entries == 0`), or `Err(())`
    /// when the caller must fall back to an unbounded `BTreeMap` reverse scan.
    pub(super) fn holding_locked(&self, address: u64, end: u64) -> Result<Option<LockedHolder>, ()> {
        if address >= APERTURE_END || self.header.overflow_entries.load(Ordering::Relaxed) != 0 {
            return Err(());
        }
        let g = address >> GRANULE_LOG2;
        let g_start = g << GRANULE_LOG2;
        let top_ix = (g >> LEAF_LOG2) as usize;
        let Some(leaf) = self.top[top_ix].get() else {
            return Ok(None);
        };
        let word = leaf[(g as usize) & (LEAF_LEN - 1)].load(Ordering::Relaxed);
        if word == EMPTY_CELL {
            return Ok(None);
        }
        match word >> TAG_SHIFT {
            TAG_DIRECT => {
                let slot_id = (word & SLOT_ID_MASK) as u32;
                let shard_ix = (slot_id as usize) & (NUM_SHARDS - 1);
                let local_ix = (slot_id as usize) >> SHARD_BITS;
                let guard = self.slot_shards[shard_ix].entries.read().unwrap_or_else(|e| e.into_inner());
                let rec = &guard[local_ix];
                debug_assert_eq!(rec.word, word);
                if rec.start <= address && end <= rec.end {
                    Ok(Some(LockedHolder { key: (rec.start, rec.resource), min_from: g_start.max(rec.start) }))
                } else {
                    Ok(None)
                }
            }
            TAG_SPLIT => {
                let split_id = (word & SLOT_ID_MASK) as u32;
                let shard_ix = (split_id as usize) & (NUM_SHARDS - 1);
                let local_ix = (split_id as usize) >> SHARD_BITS;
                let guard = self.split_shards[shard_ix].entries.read().unwrap_or_else(|e| e.into_inner());
                let granule = guard[local_ix].as_ref().expect("active split granule");
                debug_assert_eq!(granule.word, word);
                let mut passed = g_start;
                for &run in granule.runs.as_slice() {
                    if run.start > address {
                        continue;
                    }
                    if run.end >= end {
                        return Ok(Some(LockedHolder {
                            key: (run.start, run.resource),
                            min_from: passed.max(run.start),
                        }));
                    }
                    passed = passed.max(run.end);
                }
                Ok(None)
            }
            _ => unreachable!("invalid radix cell tag"),
        }
    }

    /// Lock-free lookup of `[address, end)` (`address < end`) using caller-supplied
    /// `epoch` (`self.epoch()`) and per-thread `tls` cache.
    #[inline]
    pub(super) fn lookup_with_tls(
        &self,
        tls: &mut TlsCache<T>,
        epoch: u64,
        address: u64,
        end: u64,
    ) -> FastLookup<T> {
        if (epoch & 1) != 0
            || address >= APERTURE_END
            || self.header.overflow_entries.load(Ordering::Acquire) != 0
        {
            return FastLookup::SlowPath;
        }
        if tls.epoch != epoch {
            tls.sweep_dead(epoch);
        }
        let g = address >> GRANULE_LOG2;
        let top_ix = (g >> LEAF_LOG2) as usize;
        let Some(leaf) = self.top[top_ix].get() else {
            return if self.header.epoch.load(Ordering::Acquire) == epoch {
                FastLookup::Miss { empty_granule: true }
            } else {
                FastLookup::SlowPath
            };
        };
        let cell = &leaf[(g as usize) & (LEAF_LEN - 1)];

        for _ in 0..4 {
            let word = cell.load(Ordering::Acquire);
            let res = if word == EMPTY_CELL {
                Some(FastLookup::Miss { empty_granule: true })
            } else {
                match word >> TAG_SHIFT {
                    TAG_DIRECT => self.resolve_direct(tls, word, address, end),
                    TAG_SPLIT => self.resolve_split(tls, word, address, end),
                    _ => Some(FastLookup::SlowPath),
                }
            };
            if let Some(outcome) = res {
                // Verify no writer mutated the table while we read `cell` and shards
                // so multi-step mutations (e.g. remove+insert) never expose transient misses.
                if self.header.epoch.load(Ordering::Acquire) == epoch {
                    return outcome;
                }
                return FastLookup::SlowPath;
            }
            if self.header.epoch.load(Ordering::Acquire) != epoch {
                return FastLookup::SlowPath;
            }
        }
        FastLookup::SlowPath
    }

    #[inline]
    fn resolve_direct(&self, tls: &mut TlsCache<T>, word: u64, address: u64, end: u64) -> Option<FastLookup<T>> {
        if (word & DIRECT_FED_KEPT_BIT) != 0 {
            return Some(FastLookup::SlowPath);
        }
        let materialized = (word & DIRECT_MATERIALIZED_BIT) != 0;
        let slot_id = (word & SLOT_ID_MASK) as u32;
        if materialized && let Some(hit) = tls.probe_slot(slot_id, word, address, end) {
            return Some(hit);
        }
        let shard_ix = (slot_id as usize) & (NUM_SHARDS - 1);
        let local_ix = (slot_id as usize) >> SHARD_BITS;
        let guard = self.slot_shards[shard_ix].entries.read().unwrap_or_else(|e| e.into_inner());
        let rec = guard.get(local_ix)?;
        if rec.word != word {
            return None;
        }
        if address < rec.start || end > rec.end {
            return Some(FastLookup::Miss { empty_granule: false });
        }
        let Some(copy) = rec.shadow.as_ref().cloned() else {
            return Some(FastLookup::SlowPath);
        };
        let (start, rec_end, has_object) = (rec.start, rec.end, rec.has_object);
        drop(guard);
        if materialized {
            tls.insert_slot(slot_id, word, start, rec_end, has_object, Arc::downgrade(&copy));
        }
        Some(FastLookup::Hit { copy, has_object })
    }

    fn resolve_split(&self, tls: &mut TlsCache<T>, word: u64, address: u64, end: u64) -> Option<FastLookup<T>> {
        let split_id = (word & SLOT_ID_MASK) as u32;
        let holder = if let Some(found) = tls.probe_split_holder(split_id, word, address, end) {
            found
        } else {
            let shard_ix = (split_id as usize) & (NUM_SHARDS - 1);
            let local_ix = (split_id as usize) >> SHARD_BITS;
            let guard = self.split_shards[shard_ix].entries.read().unwrap_or_else(|e| e.into_inner());
            let g = guard.get(local_ix)?.as_ref()?;
            if g.word != word {
                return None;
            }
            let found = g.find_holder(address, end);
            let cloned = Arc::clone(g);
            drop(guard);
            tls.insert_split(split_id, word, cloned);
            found
        };
        let Some(run) = holder else {
            return Some(FastLookup::Miss { empty_granule: false });
        };
        let slot_word = run.slot_word;
        if (slot_word & DIRECT_FED_KEPT_BIT) != 0 || (slot_word & DIRECT_MATERIALIZED_BIT) == 0 {
            return Some(FastLookup::SlowPath);
        }
        self.resolve_direct(tls, slot_word, address, end)
    }

    /// Lock-free check for [`super::view_extent`]: whether any registered entry
    /// holds `[base, end)`, or granule `base >> 16` is completely empty.
    #[inline]
    pub(super) fn check_held_with_tls(
        &self,
        tls: &mut TlsCache<T>,
        epoch: u64,
        base: u64,
        end: u64,
    ) -> FastViewExtent {
        if (epoch & 1) != 0
            || base >= APERTURE_END
            || self.header.overflow_entries.load(Ordering::Acquire) != 0
        {
            return FastViewExtent::SlowPath;
        }
        if tls.epoch != epoch {
            tls.sweep_dead(epoch);
        }
        let g = base >> GRANULE_LOG2;
        let top_ix = (g >> LEAF_LOG2) as usize;
        let Some(leaf) = self.top[top_ix].get() else {
            return if self.header.epoch.load(Ordering::Acquire) == epoch {
                FastViewExtent::EmptyGranule
            } else {
                FastViewExtent::SlowPath
            };
        };
        let cell = &leaf[(g as usize) & (LEAF_LEN - 1)];

        for _ in 0..4 {
            let word = cell.load(Ordering::Acquire);
            let res = if word == EMPTY_CELL {
                Some(FastViewExtent::EmptyGranule)
            } else {
                match word >> TAG_SHIFT {
                    TAG_DIRECT => {
                        let slot_id = (word & SLOT_ID_MASK) as u32;
                        if let Some(held) = tls.probe_slot_bounds(slot_id, word, base, end) {
                            Some(if held { FastViewExtent::Held } else { FastViewExtent::SlowPath })
                        } else {
                            let shard_ix = (slot_id as usize) & (NUM_SHARDS - 1);
                            let local_ix = (slot_id as usize) >> SHARD_BITS;
                            let guard =
                                self.slot_shards[shard_ix].entries.read().unwrap_or_else(|e| e.into_inner());
                            guard.get(local_ix).filter(|rec| rec.word == word).map(|rec| {
                                if rec.start <= base && end <= rec.end {
                                    FastViewExtent::Held
                                } else {
                                    FastViewExtent::SlowPath
                                }
                            })
                        }
                    }
                    TAG_SPLIT => {
                        let split_id = (word & SLOT_ID_MASK) as u32;
                        let holder = if let Some(found) = tls.probe_split_holder(split_id, word, base, end) {
                            Some(found)
                        } else {
                            let shard_ix = (split_id as usize) & (NUM_SHARDS - 1);
                            let local_ix = (split_id as usize) >> SHARD_BITS;
                            let loaded = {
                                let guard =
                                    self.split_shards[shard_ix].entries.read().unwrap_or_else(|e| e.into_inner());
                                guard
                                    .get(local_ix)
                                    .and_then(|opt| opt.as_ref())
                                    .filter(|g| g.word == word)
                                    .map(|g| (g.find_holder(base, end), Arc::clone(g)))
                            };
                            loaded.map(|(found, cloned)| {
                                tls.insert_split(split_id, word, cloned);
                                found
                            })
                        };
                        holder.map(|opt| {
                            if opt.is_some() {
                                FastViewExtent::Held
                            } else {
                                FastViewExtent::SlowPath
                            }
                        })
                    }
                    _ => Some(FastViewExtent::SlowPath),
                }
            };
            if let Some(outcome) = res {
                if self.header.epoch.load(Ordering::Acquire) == epoch {
                    return outcome;
                }
                return FastViewExtent::SlowPath;
            }
            if self.header.epoch.load(Ordering::Acquire) != epoch {
                return FastViewExtent::SlowPath;
            }
        }
        FastViewExtent::SlowPath
    }

    /// Lock-free check for [`super::copies`]: whether any registered entry
    /// containing `address` has a materialized copy satisfying `matches`.
    /// Returns `None` if the caller should fall back to `BUFFERS.read()`.
    pub(super) fn any_copy_at_with_tls(
        &self,
        tls: &mut TlsCache<T>,
        epoch: u64,
        address: u64,
        mut matches: impl FnMut(&T) -> bool,
    ) -> Option<bool> {
        if (epoch & 1) != 0
            || address >= APERTURE_END
            || self.header.overflow_entries.load(Ordering::Acquire) != 0
        {
            return None;
        }
        if tls.epoch != epoch {
            tls.sweep_dead(epoch);
        }
        let g = address >> GRANULE_LOG2;
        let top_ix = (g >> LEAF_LOG2) as usize;
        let Some(leaf) = self.top[top_ix].get() else {
            return (self.header.epoch.load(Ordering::Acquire) == epoch).then_some(false);
        };
        let cell = &leaf[(g as usize) & (LEAF_LEN - 1)];

        for _ in 0..4 {
            let word = cell.load(Ordering::Acquire);
            let res = if word == EMPTY_CELL {
                Some(false)
            } else {
                match word >> TAG_SHIFT {
                    TAG_DIRECT => self.match_slot_at(tls, word, address, &mut matches),
                    TAG_SPLIT => {
                        let split_id = (word & SLOT_ID_MASK) as u32;
                        let mut matched_words = [0u64; SPLIT_INLINE];
                        let mut matched_inline = 0usize;
                        let mut matched_spilled: Vec<u64> = Vec::new();
                        let collect_runs = |g: &SplitGranule,
                                            inline: &mut [u64; SPLIT_INLINE],
                                            n: &mut usize,
                                            spilled: &mut Vec<u64>| {
                            for &run in g.runs.as_slice() {
                                if run.start <= address
                                    && run.end > address
                                    && (run.slot_word & DIRECT_MATERIALIZED_BIT) != 0
                                {
                                    if *n < SPLIT_INLINE {
                                        inline[*n] = run.slot_word;
                                        *n += 1;
                                    } else {
                                        spilled.push(run.slot_word);
                                    }
                                }
                            }
                        };
                        let found_split = if let Some(g) = tls.probe_split_ref(split_id, word) {
                            collect_runs(g, &mut matched_words, &mut matched_inline, &mut matched_spilled);
                            true
                        } else {
                            let shard_ix = (split_id as usize) & (NUM_SHARDS - 1);
                            let local_ix = (split_id as usize) >> SHARD_BITS;
                            let loaded = {
                                let guard =
                                    self.split_shards[shard_ix].entries.read().unwrap_or_else(|e| e.into_inner());
                                guard
                                    .get(local_ix)
                                    .and_then(|o| o.as_ref())
                                    .filter(|g| g.word == word)
                                    .map(Arc::clone)
                            };
                            if let Some(g) = loaded {
                                collect_runs(&g, &mut matched_words, &mut matched_inline, &mut matched_spilled);
                                tls.insert_split(split_id, word, g);
                                true
                            } else {
                                false
                            }
                        };
                        if !found_split {
                            None
                        } else {
                            let mut hit = Some(false);
                            for &sw in matched_words[..matched_inline].iter().chain(matched_spilled.iter()) {
                                match self.match_slot_at(tls, sw, address, &mut matches) {
                                    Some(true) => {
                                        hit = Some(true);
                                        break;
                                    }
                                    Some(false) => {}
                                    None => {
                                        hit = None;
                                        break;
                                    }
                                }
                            }
                            hit
                        }
                    }
                    _ => return None,
                }
            };
            if let Some(ans) = res {
                return (self.header.epoch.load(Ordering::Acquire) == epoch).then_some(ans);
            }
            if self.header.epoch.load(Ordering::Acquire) != epoch {
                return None;
            }
        }
        None
    }

    #[inline]
    fn match_slot_at(
        &self,
        tls: &mut TlsCache<T>,
        word: u64,
        address: u64,
        matches: &mut impl FnMut(&T) -> bool,
    ) -> Option<bool> {
        if (word & DIRECT_MATERIALIZED_BIT) == 0 {
            return Some(false);
        }
        let slot_id = (word & SLOT_ID_MASK) as u32;
        if let Some(slots) = tls.slots.as_ref() {
            let idx = (slot_id as usize) & (TLS_SLOT_CAP - 1);
            let entry = &slots[idx];
            if entry.word == word {
                if address < entry.start || address >= entry.end {
                    return Some(false);
                }
                if let Some(copy) = entry.weak.upgrade() {
                    return Some(matches(&copy));
                }
            }
        }
        let shard_ix = (slot_id as usize) & (NUM_SHARDS - 1);
        let local_ix = (slot_id as usize) >> SHARD_BITS;
        let guard = self.slot_shards[shard_ix].entries.read().unwrap_or_else(|e| e.into_inner());
        let rec = guard.get(local_ix)?;
        if rec.word != word {
            return None;
        }
        if address < rec.start || address >= rec.end {
            return Some(false);
        }
        let Some(copy) = rec.shadow.as_ref().cloned() else {
            return Some(false);
        };
        let (start, rec_end, has_object) = (rec.start, rec.end, rec.has_object);
        drop(guard);
        if (word & DIRECT_FED_KEPT_BIT) == 0 {
            tls.insert_slot(slot_id, word, start, rec_end, has_object, Arc::downgrade(&copy));
        }
        Some(matches(&copy))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::Barrier;

    #[derive(Debug, PartialEq, Eq)]
    struct TestPayload {
        id: u64,
        start: u64,
        end: u64,
    }

    struct Harness {
        radix: Box<BufferRadix<TestPayload>>,
        state: RwLock<(BTreeMap<(u64, usize), (u64, RadixHandle, Option<Arc<TestPayload>>, bool)>, RadixWriter)>,
    }

    impl Harness {
        fn new() -> Self {
            Self {
                radix: Box::new(BufferRadix::new()),
                state: RwLock::new((BTreeMap::new(), RadixWriter::new())),
            }
        }

        fn insert(&self, resource: usize, start: u64, len: u64, payload: Option<Arc<TestPayload>>, fed_kept: bool) {
            let end = start.saturating_add(len);
            let mut old_shadows = Vec::new();
            {
                let mut guard = self.state.write().unwrap();
                self.radix.begin_write();
                let (map, writer) = &mut *guard;
                if let Some((_, old_handle, old_shadow, _)) = map.remove(&(start, resource)) {
                    old_shadows.extend(writer.remove(&self.radix, old_handle));
                    old_shadows.extend(old_shadow);
                }
                let handle = writer.insert(&self.radix, start, end, resource, false, payload.clone(), fed_kept);
                map.insert((start, resource), (end, handle, payload, fed_kept));
                self.radix.end_write();
            }
            drop(old_shadows);
        }

        fn set_shadow(&self, resource: usize, start: u64, payload: Arc<TestPayload>, fed_kept: bool) {
            let old = {
                let mut guard = self.state.write().unwrap();
                self.radix.begin_write();
                let (map, writer) = &mut *guard;
                let mut old = Vec::new();
                if let Some((_, handle, slot, fk)) = map.get_mut(&(start, resource)) {
                    old.extend(writer.set_shadow(&self.radix, handle, payload.clone(), fed_kept));
                    old.extend(slot.replace(payload));
                    *fk = fed_kept;
                }
                self.radix.end_write();
                old
            };
            drop(old);
        }

        fn remove(&self, resource: usize, start: u64) -> Option<Arc<TestPayload>> {
            let (removed, slot_shadow) = {
                let mut guard = self.state.write().unwrap();
                self.radix.begin_write();
                let (map, writer) = &mut *guard;
                let res = if let Some((_, handle, shadow, _)) = map.remove(&(start, resource)) {
                    let s2 = writer.remove(&self.radix, handle);
                    (shadow, s2)
                } else {
                    (None, None)
                };
                self.radix.end_write();
                res
            };
            drop(slot_shadow);
            removed
        }

        /// Reference `BTreeMap` lookup matching `shadow::holding_entry` semantics.
        fn reference_lookup(&self, address: u64, end: u64) -> Option<Option<Arc<TestPayload>>> {
            let guard = self.state.read().unwrap();
            let (map, _) = &*guard;
            map.range(..=(address, usize::MAX))
                .rev()
                .find(|(_, (e_end, ..))| *e_end >= end)
                .map(|(_, (_, _, shadow, _))| shadow.clone())
        }

        fn lookup(&self, tls: &mut TlsCache<TestPayload>, address: u64, end: u64) -> Option<Option<Arc<TestPayload>>> {
            let epoch = self.radix.epoch();
            match self.radix.lookup_with_tls(tls, epoch, address, end) {
                FastLookup::Hit { copy, .. } => Some(Some(copy)),
                FastLookup::Miss { .. } => None,
                FastLookup::SlowPath => self.reference_lookup(address, end),
            }
        }
    }

    #[test]
    fn multi_granule_spans_and_leaf_boundary_crossing() {
        let h = Harness::new();
        let mut tls = TlsCache::new();

        // Span crossing the 4 GiB leaf 0 -> leaf 1 boundary (`0xFFFF_0000 .. 0x1_0003_0000`).
        let start = (1u64 << 32) - GRANULE_SIZE;
        let len = 4 * GRANULE_SIZE;
        let p = Arc::new(TestPayload { id: 42, start, end: start + len });
        h.insert(1, start, len, Some(p.clone()), false);

        for (addr, qlen, expect_hit) in [
            (start - 1, 1, false),
            (start, 1, true),
            (start, len, true),
            (start + GRANULE_SIZE - 16, 64, true), // crosses 4 GiB leaf boundary
            (1u64 << 32, GRANULE_SIZE, true),      // inside leaf 1
            (start + len - 1, 1, true),
            (start + len - 1, 2, false),           // extends 1 byte past end
            (start + len, 1, false),
        ] {
            let epoch = h.radix.epoch();
            let fast = h.radix.lookup_with_tls(&mut tls, epoch, addr, addr + qlen);
            if expect_hit {
                match fast {
                    FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &p), "at {addr:#x}+{qlen:#x}"),
                    _ => panic!("expected fast Hit at {addr:#x}+{qlen:#x}"),
                }
            } else {
                assert!(matches!(fast, FastLookup::Miss { .. }), "expected fast Miss at {addr:#x}+{qlen:#x}");
            }
        }

        // Unregistering leaves all 4 granules across both leaves empty.
        h.remove(1, start);
        for off in [0, GRANULE_SIZE, 2 * GRANULE_SIZE, 3 * GRANULE_SIZE] {
            let epoch = h.radix.epoch();
            assert!(matches!(
                h.radix.lookup_with_tls(&mut tls, epoch, start + off, start + off + 1),
                FastLookup::Miss { empty_granule: true }
            ));
        }
    }

    #[test]
    fn sub_64k_split_overlap_nested_duplicate_start_and_spill_fallback() {
        let h = Harness::new();
        let mut tls = TlsCache::new();
        let base = 0x2000_0000u64;

        // Outer buffer [base, base + 256 KiB)
        let outer = Arc::new(TestPayload { id: 1, start: base, end: base + 4 * GRANULE_SIZE });
        h.insert(1, base, 4 * GRANULE_SIZE, Some(outer.clone()), false);

        // Inner buffer 1: [base + 0x1000, base + 0x2000), resource = 2
        let inner1 = Arc::new(TestPayload { id: 2, start: base + 0x1000, end: base + 0x2000 });
        h.insert(2, base + 0x1000, 0x1000, Some(inner1.clone()), false);

        // Duplicate start at base + 0x1000 with higher resource = 5, SHORTER end, UNMATERIALIZED (`None`)!
        // Must mask `inner1` for asks ending <= base + 0x1800, while asks ending in (0x1800, 0x2000] fall through to `inner1`!
        h.insert(5, base + 0x1000, 0x0800, None, false);

        // Inner buffer 2 crossing granule 0 -> granule 1 boundary: [base + 0xFFE0, base + 0x1_0040)
        let cross = Arc::new(TestPayload { id: 3, start: base + 0xFFE0, end: base + 0x1_0040 });
        h.insert(3, base + 0xFFE0, 0x60, Some(cross.clone()), false);

        // Force spill beyond SPLIT_INLINE (4): add 6 more tiny buffers in granule 0.
        let mut extras = Vec::new();
        for i in 0..6u64 {
            let s = base + 0x4000 + i * 0x200;
            let p = Arc::new(TestPayload { id: 100 + i, start: s, end: s + 0x100 });
            h.insert(10 + i as usize, s, 0x100, Some(p.clone()), false);
            extras.push((s, p));
        }

        // Verify unmaterialized duplicate-start masking returns SlowPath (never leaks inner1!).
        let epoch = h.radix.epoch();
        assert!(matches!(h.radix.lookup_with_tls(&mut tls, epoch, base + 0x1000, base + 0x1400), FastLookup::SlowPath));
        assert!(h.lookup(&mut tls, base + 0x1000, base + 0x1400).unwrap().is_none());

        // Ask extending past unmaterialized shorter entry (0x1800) hits `inner1` (ends 0x2000) directly via fast path!
        match h.radix.lookup_with_tls(&mut tls, epoch, base + 0x1000, base + 0x1900) {
            FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &inner1)),
            _ => panic!("expected fast Hit on inner1"),
        }

        // Ask extending past `inner1` (0x2000) falls through to `outer` directly via fast path!
        match h.radix.lookup_with_tls(&mut tls, epoch, base + 0x1000, base + 0x3000) {
            FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &outer)),
            _ => panic!("expected fast Hit on outer"),
        }

        // Boundary-crossing tiny buffer in both granule 0 and granule 1.
        for (a, b) in [(base + 0xFFE0, base + 0x1_0020), (base + 0x1_0000, base + 0x1_0040)] {
            match h.radix.lookup_with_tls(&mut tls, epoch, a, b) {
                FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &cross)),
                _ => panic!("expected fast Hit on boundary-crossing buffer at {a:#x}..{b:#x}"),
            }
        }
        // Extending 1 byte past `cross` falls back to `outer`.
        match h.radix.lookup_with_tls(&mut tls, epoch, base + 0x1_0000, base + 0x1_0041) {
            FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &outer)),
            _ => panic!("expected fallback to outer past cross end"),
        }

        // Spilled (>4) split entries all resolve accurately; gaps between them hit `outer`.
        for (s, p) in &extras {
            match h.radix.lookup_with_tls(&mut tls, epoch, *s, *s + 0x100) {
                FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, p)),
                _ => panic!("expected fast Hit on spilled entry at {s:#x}"),
            }
            match h.radix.lookup_with_tls(&mut tls, epoch, *s + 0x100, *s + 0x180) {
                FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &outer)),
                _ => panic!("expected outer in gap at {:#x}", *s + 0x100),
            }
        }

        // Remove all inner/spilled entries and verify split collapses cleanly back to DIRECT (`outer`) then EMPTY!
        h.remove(5, base + 0x1000);
        h.remove(2, base + 0x1000);
        h.remove(3, base + 0xFFE0);
        for (i, (s, _)) in extras.iter().enumerate() {
            h.remove(10 + i, *s);
        }
        let epoch2 = h.radix.epoch();
        match h.radix.lookup_with_tls(&mut tls, epoch2, base + 0x1000, base + 0x1400) {
            FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &outer)),
            _ => panic!("expected outer after collapsing split back to direct"),
        }
        h.remove(1, base);
        let epoch3 = h.radix.epoch();
        assert!(matches!(
            h.radix.lookup_with_tls(&mut tls, epoch3, base + 0x1000, base + 0x1400),
            FastLookup::Miss { empty_granule: true }
        ));
    }

    #[test]
    fn unmap_reinsert_same_leaf_invalidates_epoch_and_does_not_pin_retired_arc() {
        let h = Harness::new();
        let mut tls = TlsCache::new();
        let addr = 0x5000_0000u64;

        let p1 = Arc::new(TestPayload { id: 1, start: addr, end: addr + GRANULE_SIZE });
        let weak_p1 = Arc::downgrade(&p1);
        h.insert(1, addr, GRANULE_SIZE, Some(p1), false);
        let ep1 = h.radix.epoch();

        // Prime TLS cache.
        match h.radix.lookup_with_tls(&mut tls, ep1, addr, addr + 64) {
            FastLookup::Hit { copy, .. } => assert_eq!(copy.id, 1),
            _ => panic!("expected Hit for p1"),
        }
        // TLS cache stores Weak<T> only, so strong count is solely owned by Harness.
        assert_eq!(weak_p1.strong_count(), 2); // map + slot_shards

        // Remove p1 -> strong count must drop to 0 IMMEDIATELY even while TLS still holds its Weak!
        let dropped = h.remove(1, addr);
        drop(dropped);
        assert_eq!(weak_p1.strong_count(), 0, "TLS cache must never pin retired Arc<Shadow>");
        let ep2 = h.radix.epoch();
        assert!(ep2 > ep1, "unmap inside same allocated leaf must advance monotonic epoch");

        // Reinsert a brand-new payload at the EXACT SAME address in the SAME leaf (the exact
        // scenario v2's buggy active_leaf_count() missed!).
        let p2 = Arc::new(TestPayload { id: 2, start: addr, end: addr + GRANULE_SIZE });
        h.insert(1, addr, GRANULE_SIZE, Some(p2.clone()), false);
        let ep3 = h.radix.epoch();
        assert!(ep3 > ep2, "reinsert inside same allocated leaf must advance monotonic epoch");

        match h.radix.lookup_with_tls(&mut tls, ep3, addr, addr + 64) {
            FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &p2), "must observe p2, never stale p1"),
            _ => panic!("expected Hit for p2"),
        }

        // Replace payload in-place via set_shadow -> epoch & slot_gen must both advance!
        let p3 = Arc::new(TestPayload { id: 3, start: addr, end: addr + GRANULE_SIZE });
        h.set_shadow(1, addr, p3.clone(), false);
        let ep4 = h.radix.epoch();
        assert!(ep4 > ep3);
        match h.radix.lookup_with_tls(&mut tls, ep4, addr, addr + 64) {
            FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &p3), "must observe replaced p3"),
            _ => panic!("expected Hit for p3"),
        }
    }

    #[test]
    fn boundary_vas_aperture_straddle_high_va_zero_len_and_giant_overflow() {
        let h = Harness::new();
        let mut tls = TlsCache::new();

        // 1. Address 0..0x10000 (first granule).
        let p_zero = Arc::new(TestPayload { id: 1, start: 0, end: 0x1000 });
        h.insert(1, 0, 0x1000, Some(p_zero.clone()), false);
        let ep = h.radix.epoch();
        match h.radix.lookup_with_tls(&mut tls, ep, 0, 1) {
            FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &p_zero)),
            _ => panic!("expected Hit at VA 0"),
        }
        assert!(matches!(h.radix.lookup_with_tls(&mut tls, ep, 0x1000, 0x1001), FastLookup::Miss { .. }));

        // 2. Last granule of leaf 255 straddling APERTURE_END (1 TiB).
        let straddle_start = APERTURE_END - GRANULE_SIZE;
        let straddle_len = 2 * GRANULE_SIZE;
        let p_straddle = Arc::new(TestPayload { id: 2, start: straddle_start, end: straddle_start + straddle_len });
        h.insert(2, straddle_start, straddle_len, Some(p_straddle.clone()), false);
        let ep = h.radix.epoch();
        // Ask starting below 1 TiB and extending above 1 TiB hits radix DIRECT cell!
        match h.radix.lookup_with_tls(&mut tls, ep, straddle_start + 0x8000, APERTURE_END + 0x8000) {
            FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &p_straddle)),
            _ => panic!("expected Hit straddling APERTURE_END"),
        }
        // Ask starting >= 1 TiB falls back cleanly to SlowPath -> reference BTreeMap finds it.
        assert!(matches!(
            h.radix.lookup_with_tls(&mut tls, ep, APERTURE_END, APERTURE_END + 64),
            FastLookup::SlowPath
        ));
        assert!(Arc::ptr_eq(&h.lookup(&mut tls, APERTURE_END, APERTURE_END + 64).unwrap().unwrap(), &p_straddle));

        // 3. Pure high VA >= 1 TiB (e.g. 47-bit Windows user space 0x7e00_0000_0000) does NOT disable radix for < 1 TiB!
        let high_va = 0x7e00_0000_0000u64;
        let p_high = Arc::new(TestPayload { id: 3, start: high_va, end: high_va + 0x4000 });
        h.insert(3, high_va, 0x4000, Some(p_high.clone()), false);
        assert_eq!(h.radix.header.overflow_entries.load(Ordering::Acquire), 0);
        let ep = h.radix.epoch();
        // Low VA still hits fast path while high VA is registered.
        assert!(matches!(h.radix.lookup_with_tls(&mut tls, ep, 0, 1), FastLookup::Hit { .. }));
        assert!(Arc::ptr_eq(&h.lookup(&mut tls, high_va + 16, high_va + 32).unwrap().unwrap(), &p_high));

        // 4. Zero-length entry is safely unindexed and never holds a non-empty ask.
        h.insert(4, 0x10_0000, 0, None, false);
        let ep = h.radix.epoch();
        assert!(matches!(
            h.radix.lookup_with_tls(&mut tls, ep, 0x10_0000, 0x10_0001),
            FastLookup::Miss { empty_granule: true }
        ));
        h.remove(4, 0x10_0000);

        // 5. Giant span (> 16 GiB) activates overflow_entries cleanly and restores fast path upon removal.
        let giant_len = (MAX_RADIX_SPAN_GRANULES + 16) * GRANULE_SIZE;
        let p_giant = Arc::new(TestPayload { id: 5, start: 0x1_0000_0000, end: 0x1_0000_0000 + giant_len });
        h.insert(5, 0x1_0000_0000, giant_len, Some(p_giant.clone()), false);
        assert_eq!(h.radix.header.overflow_entries.load(Ordering::Acquire), 1);
        let ep = h.radix.epoch();
        assert!(matches!(h.radix.lookup_with_tls(&mut tls, ep, 0, 1), FastLookup::SlowPath));
        assert!(Arc::ptr_eq(
            &h.lookup(&mut tls, 0x2_0000_0000, 0x2_0000_0100).unwrap().unwrap(),
            &p_giant
        ));
        h.remove(5, 0x1_0000_0000);
        assert_eq!(h.radix.header.overflow_entries.load(Ordering::Acquire), 0);
        let ep = h.radix.epoch();
        assert!(matches!(h.radix.lookup_with_tls(&mut tls, ep, 0, 1), FastLookup::Hit { .. }));
    }

    #[test]
    fn concurrent_readers_and_writers_preserve_linearizable_invariants() {
        let h = Arc::new(Harness::new());
        let base = 0x3000_0000u64;
        // Pre-install a permanent outer buffer so split/direct transitions happen continuously.
        let outer = Arc::new(TestPayload { id: 999, start: base, end: base + 16 * GRANULE_SIZE });
        h.insert(1, base, 16 * GRANULE_SIZE, Some(outer.clone()), false);

        const READERS: usize = 6;
        const WRITERS: usize = 2;
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let start_barrier = Arc::new(Barrier::new(READERS + WRITERS));

        std::thread::scope(|scope| {
            let mut readers = Vec::new();
            for tid in 0..READERS {
                let h = h.clone();
                let done = done.clone();
                let start_barrier = start_barrier.clone();
                readers.push(scope.spawn(move || {
                    let mut tls = TlsCache::new();
                    let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ (tid as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    let mut next = || {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        seed
                    };
                    start_barrier.wait();
                    let mut checks = 0u64;
                    while !done.load(Ordering::Acquire) || checks < 2_000 {
                        let off = (next() % (18 * GRANULE_SIZE)) & !15;
                        let len = 1 + (next() % 0x2000);
                        let addr = base + off;
                        let end = addr + len;
                        if let Some(Some(copy)) = h.lookup(&mut tls, addr, end) {
                            assert!(
                                copy.start <= addr && end <= copy.end,
                                "torn/invalid payload {:?} for [{addr:#x}, {end:#x})",
                                copy
                            );
                        }
                        let ep = h.radix.epoch();
                        let _ = h.radix.check_held_with_tls(&mut tls, ep, addr, end);
                        let _ = h.radix.any_copy_at_with_tls(&mut tls, ep, addr, |p| p.id == 999);
                        checks += 1;
                    }
                }));
            }

            let mut writers = Vec::new();
            for wid in 0..WRITERS {
                let h = h.clone();
                let start_barrier = start_barrier.clone();
                writers.push(scope.spawn(move || {
                    let mut seed = 0xD1B5_4A32_D192_ED03u64 ^ (wid as u64 + 1).wrapping_mul(0x94D0_49BB_1331_11EB);
                    let mut next = || {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        seed
                    };
                    let res_base = 100 + wid * 64;
                    let mut live: Vec<(usize, u64)> = Vec::new();
                    start_barrier.wait();
                    for step in 0..600u64 {
                        let op = next() % 4;
                        if (op == 0 || live.is_empty()) && live.len() < 16 {
                            let res = res_base + (next() as usize % 32);
                            let off = (next() % (17 * GRANULE_SIZE)) & !0xFF;
                            let len = 0x100 + (next() % (3 * GRANULE_SIZE));
                            let start = base + off;
                            let mat = (next() & 1) == 0;
                            let payload = mat.then(|| {
                                Arc::new(TestPayload { id: step * 10 + wid as u64, start, end: start + len })
                            });
                            h.insert(res, start, len, payload, false);
                            if !live.contains(&(res, start)) {
                                live.push((res, start));
                            }
                        } else if op == 1 {
                            let idx = (next() as usize) % live.len();
                            let (res, start) = live[idx];
                            // Read authoritative end so TestPayload.end matches stored end.
                            let end = {
                                let g = h.state.read().unwrap();
                                g.0.get(&(start, res)).map(|(e, ..)| *e)
                            };
                            if let Some(end) = end {
                                let p = Arc::new(TestPayload { id: 100_000 + step, start, end });
                                h.set_shadow(res, start, p, false);
                            }
                        } else {
                            let idx = (next() as usize) % live.len();
                            let (res, start) = live.swap_remove(idx);
                            h.remove(res, start);
                        }
                    }
                    for (res, start) in live {
                        h.remove(res, start);
                    }
                }));
            }

            for w in writers {
                w.join().unwrap();
            }
            done.store(true, Ordering::Release);
            for r in readers {
                r.join().unwrap();
            }
        });

        // After all writers settle, only `outer` remains and matches reference everywhere.
        let mut tls = TlsCache::new();
        for g in 0..18u64 {
            let addr = base + g * GRANULE_SIZE + 0x100;
            let got = h.lookup(&mut tls, addr, addr + 0x200);
            let want = h.reference_lookup(addr, addr + 0x200);
            assert_eq!(got, want, "post-stress mismatch at granule {g}");
        }
    }

    #[test]
    fn differential_fuzz_matches_btreemap_exactly() {
        let h = Harness::new();
        let mut tls = TlsCache::new();
        let base = 0x8000_0000u64;
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut live: Vec<(usize, u64, u64)> = Vec::new();

        for step in 0..500u64 {
            match next() % 5 {
                0 | 1 if live.len() < 40 => {
                    let res = 1 + (next() as usize % 64);
                    let off = (next() % (8 * GRANULE_SIZE)) & !0xFF;
                    let len = if next() % 5 == 0 {
                        (1 + next() % 4) * GRANULE_SIZE
                    } else {
                        0x100 + (next() % 0x4000)
                    };
                    let start = base + off;
                    let mat = next() % 3 != 0;
                    let payload = mat.then(|| Arc::new(TestPayload { id: step, start, end: start + len }));
                    h.insert(res, start, len, payload, false);
                    live.retain(|&(r, s, _)| !(r == res && s == start));
                    live.push((res, start, start + len));
                }
                2 if !live.is_empty() => {
                    let idx = (next() as usize) % live.len();
                    let (res, start, end) = live[idx];
                    h.set_shadow(res, start, Arc::new(TestPayload { id: 10_000 + step, start, end }), false);
                }
                3 if !live.is_empty() => {
                    let idx = (next() as usize) % live.len();
                    let (res, start, _) = live.swap_remove(idx);
                    h.remove(res, start);
                }
                _ => {}
            }

            // Probe 16 random addresses & ranges and assert exact parity with BTreeMap.
            let ep = h.radix.epoch();
            for _ in 0..16 {
                let off = (next() % (10 * GRANULE_SIZE)) & !0xF;
                let len = 1 + (next() % 0x8000);
                let addr = base + off;
                let end = addr + len;
                let got = h.lookup(&mut tls, addr, end);
                let want = h.reference_lookup(addr, end);
                assert_eq!(got, want, "step {step} addr={addr:#x}..{end:#x}");

                let held_fast = h.radix.check_held_with_tls(&mut tls, ep, addr, end);
                if matches!(held_fast, FastViewExtent::Held) {
                    assert!(want.is_some(), "check_held_with_tls false positive at {addr:#x}..{end:#x}");
                }
                if matches!(held_fast, FastViewExtent::EmptyGranule) {
                    assert!(want.is_none(), "check_held_with_tls EmptyGranule false negative at {addr:#x}..{end:#x}");
                }
            }
        }
    }

    #[test]
    fn fed_kept_routes_to_slow_path_and_copies_probe_handles_direct_and_split() {
        let h = Harness::new();
        let mut tls = TlsCache::new();
        let base = 0x4000_0000u64;

        let fed = Arc::new(TestPayload { id: 77, start: base, end: base + 2 * GRANULE_SIZE });
        h.insert(1, base, 2 * GRANULE_SIZE, Some(fed.clone()), true);
        let ep = h.radix.epoch();
        // Direct fed_kept entry must route to SlowPath so KEPT_ANSWERS (Rc<Arc<Shadow>>) is populated.
        assert!(matches!(h.radix.lookup_with_tls(&mut tls, ep, base + 0x10, base + 0x20), FastLookup::SlowPath));
        assert_eq!(h.radix.any_copy_at_with_tls(&mut tls, ep, base + 0x10, |p| p.id == 77), Some(true));
        assert_eq!(h.radix.any_copy_at_with_tls(&mut tls, ep, base + 0x10, |p| p.id == 88), Some(false));

        // Add non-fed inner buffer in granule 0 -> split cell.
        let inner = Arc::new(TestPayload { id: 88, start: base + 0x100, end: base + 0x200 });
        h.insert(2, base + 0x100, 0x100, Some(inner.clone()), false);
        let ep2 = h.radix.epoch();
        // Inside inner -> fast Hit on inner.
        match h.radix.lookup_with_tls(&mut tls, ep2, base + 0x100, base + 0x180) {
            FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &inner)),
            _ => panic!("expected fast Hit on non-fed inner buffer inside fed split granule"),
        }
        // Outside inner -> fed_kept outer routes to SlowPath.
        assert!(matches!(h.radix.lookup_with_tls(&mut tls, ep2, base + 0x300, base + 0x320), FastLookup::SlowPath));
        // Both copies exist at base + 0x110 in `any_copy_at_with_tls`.
        assert_eq!(h.radix.any_copy_at_with_tls(&mut tls, ep2, base + 0x110, |p| p.id == 77), Some(true));
        assert_eq!(h.radix.any_copy_at_with_tls(&mut tls, ep2, base + 0x110, |p| p.id == 88), Some(true));
        assert_eq!(h.radix.any_copy_at_with_tls(&mut tls, ep2, base + 0x300, |p| p.id == 88), Some(false));
        assert_eq!(h.radix.any_copy_at_with_tls(&mut tls, ep2, base + 0x300, |p| p.id == 77), Some(true));
    }

    #[test]
    fn outer_buffer_behind_more_than_64_inner_buffers_agrees_across_all_paths() {
        let h = Harness::new();
        let mut tls = TlsCache::new();
        let base = 0x6000_0000u64;
        let outer_len = 8 * GRANULE_SIZE;

        // Register outer buffer P initially UNMATERIALIZED, then 80 small inner buffers
        // between P.start and a gap X in granule 4 (`base + 4 * GRANULE_SIZE + 0x400`).
        h.insert(1, base, outer_len, None, false);
        for i in 0..80u64 {
            let s = base + 0x1000 + i * 0x800;
            let p = Arc::new(TestPayload { id: 1000 + i, start: s, end: s + 0x400 });
            h.insert(10 + i as usize, s, 0x400, Some(p), false);
        }
        let gap = base + 4 * GRANULE_SIZE + 0x400;
        let gap_end = gap + 0x100;

        // Before P is materialized: fast path routes to SlowPath, locked radix lookup
        // AND unbounded reference lookup BOTH find P (key = (base, 1)) — zero .take(64) drop!
        let ep1 = h.radix.epoch();
        assert!(matches!(h.radix.lookup_with_tls(&mut tls, ep1, gap, gap_end), FastLookup::SlowPath));
        assert!(matches!(h.radix.check_held_with_tls(&mut tls, ep1, gap, gap_end), FastViewExtent::Held));
        assert_eq!(h.radix.any_copy_at_with_tls(&mut tls, ep1, gap, |_| true), Some(false));
        {
            let _g = h.state.read().unwrap();
            let locked = h.radix.holding_locked(gap, gap_end).unwrap().expect("outer P must be found");
            assert_eq!(locked.key, (base, 1));
            assert!(locked.min_from <= gap);
        }
        assert!(h.reference_lookup(gap, gap_end).unwrap().is_none());

        // Materialize P: fast lookup, locked lookup, check_held, and any_copy_at all agree on P.
        let outer = Arc::new(TestPayload { id: 42, start: base, end: base + outer_len });
        h.set_shadow(1, base, outer.clone(), false);
        let ep2 = h.radix.epoch();
        match h.radix.lookup_with_tls(&mut tls, ep2, gap, gap_end) {
            FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &outer)),
            _ => panic!("expected fast Hit on outer P behind >64 inner buffers"),
        }
        assert!(matches!(h.radix.check_held_with_tls(&mut tls, ep2, gap, gap_end), FastViewExtent::Held));
        assert_eq!(h.radix.any_copy_at_with_tls(&mut tls, ep2, gap, |p| p.id == 42), Some(true));
        {
            let _g = h.state.read().unwrap();
            let locked = h.radix.holding_locked(gap, gap_end).unwrap().expect("outer P must be found");
            assert_eq!(locked.key, (base, 1));
        }
        assert!(Arc::ptr_eq(&h.reference_lookup(gap, gap_end).unwrap().unwrap(), &outer));
    }

    #[test]
    fn clear_shadow_drops_strong_ref_and_routes_readers_to_slow_path() {
        let h = Harness::new();
        let base = 0x0000_3000_0000u64;
        let len = 4 * GRANULE_SIZE;
        let payload = Arc::new(TestPayload { id: 77, start: base, end: base + len });
        h.insert(1, base, base + len, Some(payload.clone()), false);

        let mut tls = TlsCache::new();
        let ep1 = h.radix.epoch();
        match h.radix.lookup_with_tls(&mut tls, ep1, base, base + 64) {
            FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &payload)),
            _ => panic!("expected Hit before clear_shadow"),
        }

        // Clear materialized shadow while keeping entry registered.
        let (old_entry, old_radix) = {
            let mut guard = h.state.write().unwrap();
            h.radix.begin_write();
            let (map, writer) = &mut *guard;
            let entry = map.get_mut(&(base, 1)).unwrap();
            assert!(entry.1.has_shadow());
            let old_r = writer.clear_shadow(&h.radix, &mut entry.1);
            let old_e = entry.2.take();
            h.radix.end_write();
            (old_e, old_r)
        };
        assert!(old_entry.is_some() && old_radix.is_some());
        drop(old_entry);
        drop(old_radix);
        assert_eq!(Arc::strong_count(&payload), 1, "only test local Arc remains after clear_shadow");

        // Readers now route to SlowPath (remake) instead of returning stale Hit.
        let ep2 = h.radix.epoch();
        assert!(matches!(h.radix.lookup_with_tls(&mut tls, ep2, base, base + 64), FastLookup::SlowPath));
    }
}
