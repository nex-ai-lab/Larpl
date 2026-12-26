use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};

use larp_shader_abi::pc::PcBindingSourceDesc;

use crate::pipeline::pc_root::PcPassPipelineMeta;

pub(crate) const CBV_DWORDS: u32 = larp_shader_abi::pc::PC_CBV_ALIGNMENT_BYTES / 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Fallback {
    Unlinked,
    UnsupportedRoute,
    Pending,
    Nonfed,
    OwnerChanged,
    Bounds,
    NoBias,
    Shape,
    Copyback,
    Alias,
    Rtas,
    Sampler,
    GlobalUncertified,
    ExternalRoot,
    CapSpans,
    CapUses,
    CapGlobals,
    CapPage,
    CapOther,
    P3Store,
}

impl Fallback {
    pub(crate) const COUNT: usize = 20;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Count {
    MeshAdmitted,
    MeshDirectAdmitted,
    MeshIndirectAdmitted,
    CleanReuses,
    MaterialWrites,
    EmitPageExhaustions,
    VerifyChecked,
    VerifyMismatches,
    VerifyRaced,
    StagedFlushes,
    SlotReads,
    Restages,
    LegacyPacks,
    StrandedDraws,
    RasterAdmitted,
    ComputeAdmitted,
    LooseEmits,
    CbvSpans,
    CbvCopyBytes,
    TablesWritten,
    GlobalReads,
    StoreSpans,
    ColdList,
    PipelineKey,
    MovedTable,
    LooseRoots,
    Globals,
    Revision,
    Stamp,
    ExpiredSpan,
    Refusal,
    PartialTableReuses,
    PartialWithLooseReuses,
    UnreadTableMoves,
    WholeAllTablesDirty,
    WholeStaticTable,
    WholeStampsChanged,
    WholeNotStanding,
    WholePlanIneligible,
    WholePartialFailed,
    WholeHighOrRtas,
    RevisionRescuedClean,
    RevisionRescuedPartial,
    RevisionRealChange,
    HoldsRenewed,
    DenseLeaves,
    DenseLateClears,
}

impl Count {
    pub(crate) const COUNT: usize = Self::DenseLateClears as usize + 1;
}

static COUNTS: [AtomicU64; Count::COUNT] = [const { AtomicU64::new(0) }; Count::COUNT];
static FALLBACKS: [AtomicU64; Fallback::COUNT] = [const { AtomicU64::new(0) }; Fallback::COUNT];
static PUBLISHED: AtomicU64 = AtomicU64::new(0);
static EAGER: AtomicU64 = AtomicU64::new(0);
static TICKETED: AtomicU64 = AtomicU64::new(0);
static SETTLED: [AtomicU64; Settled::COUNT] = [const { AtomicU64::new(0) }; Settled::COUNT];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Settled {
    Made,
    Republished,
    Ended,
    Unsettled,
    AliasLearned,
    AliasListed,
    Unpublished,
}

impl Settled {
    pub(crate) const COUNT: usize = 7;
}

pub(crate) fn note_settled(how: Settled) {
    SETTLED[how as usize].fetch_add(1, Ordering::Relaxed);
}

#[cfg(all(test, feature = "runtime-shader-compiler"))]
pub(crate) fn settled(how: Settled) -> u64 {
    SETTLED[how as usize].load(Ordering::Relaxed)
}

pub(crate) fn total(count: Count) -> u64 {
    COUNTS[count as usize].load(Ordering::Relaxed)
}

#[derive(Clone, Copy)]
pub(crate) struct Tally {
    counts: [u64; Count::COUNT],
    fallbacks: [u64; Fallback::COUNT],
}

impl Default for Tally {
    fn default() -> Self {
        Self { counts: [0; Count::COUNT], fallbacks: [0; Fallback::COUNT] }
    }
}

impl Tally {
    #[inline]
    pub(crate) fn add(&mut self, count: Count, by: u64) {
        self.counts[count as usize] += by;
    }

    #[inline]
    pub(crate) fn fell(&mut self, why: Fallback) {
        self.fallbacks[why as usize] += 1;
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(crate) fn of(&self, count: Count) -> u64 {
        self.counts[count as usize]
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(crate) fn fallen(&self, why: Fallback) -> u64 {
        self.fallbacks[why as usize]
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(crate) fn fallbacks(&self) -> u64 {
        self.fallbacks.iter().sum()
    }

    pub(crate) fn flush(&mut self) {
        for (total, count) in COUNTS.iter().zip(&mut self.counts) {
            if *count != 0 {
                total.fetch_add(std::mem::take(count), Ordering::Relaxed);
            }
        }
        for (total, count) in FALLBACKS.iter().zip(&mut self.fallbacks) {
            if *count != 0 {
                total.fetch_add(std::mem::take(count), Ordering::Relaxed);
            }
        }
    }
}

pub(crate) fn note_published() {
    PUBLISHED.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_eager() {
    EAGER.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_ticketed() {
    TICKETED.fetch_add(1, Ordering::Relaxed);
}

#[cfg(all(test, feature = "runtime-shader-compiler"))]
pub(crate) fn eager_publishes() -> u64 {
    EAGER.load(Ordering::Relaxed)
}

pub(crate) fn log_counts() {
    if !super::native_emit() {
        return;
    }
    let [mesh_admitted, mesh_direct_admitted, mesh_indirect_admitted, clean_reuses, material_writes, emit_page_exhaustions,
        verify_checked, verify_mismatches, verify_raced, staged_flushes, slot_reads, restages, legacy_packs, stranded_draws,
        raster_admitted, compute_admitted, loose_emits, cbv_spans, cbv_copy_bytes, tables_written, global_reads, store_spans,
        cold_list, pipeline_key, moved_table, loose_roots, globals, revision, stamp, expired_span, refusal, partial_table_reuses, partial_with_loose_reuses, unread_table_moves,
        whole_all_tables_dirty, whole_static_table, whole_stamps_changed,
        whole_not_standing, whole_plan_ineligible, whole_partial_failed, whole_high_or_rtas,
        revision_rescued_clean, revision_rescued_partial, revision_real_change, holds_renewed,
        dense_leaves, dense_late_clears] =
        COUNTS.each_ref().map(|count| count.load(Ordering::Relaxed));
    tracing::info!(cold_list, pipeline_key, moved_table, loose_roots, globals, revision, stamp, expired_span, refusal,
        "pc bindless: pack_point misses");
    tracing::info!(partial_table_reuses, partial_with_loose_reuses, unread_table_moves, "pc bindless: native table reuse");
    tracing::info!(
        whole_all_tables_dirty, whole_static_table, whole_stamps_changed,
        whole_not_standing, whole_plan_ineligible, whole_partial_failed, whole_high_or_rtas,
        "pc bindless: moved tables requiring whole plans");
    tracing::info!(revision_rescued_clean, revision_rescued_partial, revision_real_change, holds_renewed,
        dense_leaves, dense_late_clears,
        "pc bindless: packets checked slot by slot after a publication change");
    let [unlinked, unsupported_route, pending, nonfed, owner_changed, bounds, no_bias, shape, copyback, alias, rtas,
        sampler, global_uncertified, external_root, cap_spans, cap_uses, cap_globals, cap_page, cap_other, p3_store] =
        FALLBACKS.each_ref().map(|count| count.load(Ordering::Relaxed));
    let capacity = cap_spans + cap_uses + cap_globals + cap_page + cap_other;
    let published_views_ready = PUBLISHED.load(Ordering::Relaxed);
    let eager_buffer_publishes = EAGER.load(Ordering::Relaxed);
    let ticketed_slot_frees = TICKETED.load(Ordering::Relaxed);
    tracing::info!(mesh_admitted, mesh_direct_admitted, mesh_indirect_admitted, clean_reuses, material_writes,
        emit_page_exhaustions, published_views_ready, eager_buffer_publishes, verify_checked, verify_mismatches, verify_raced,
        "pc bindless: native emit");
    tracing::info!(unlinked, unsupported_route, pending, nonfed, owner_changed, bounds, no_bias, shape, copyback,
        alias, rtas, sampler, global_uncertified, external_root, capacity, cap_spans, cap_uses, cap_globals, cap_page,
        cap_other, p3_store,
        "pc bindless: native emit fallbacks");
    tracing::info!(staged_flushes, slot_reads, restages, legacy_packs, stranded_draws, ticketed_slot_frees,
        raster_admitted, compute_admitted, loose_emits, cbv_spans, cbv_copy_bytes, tables_written, global_reads, store_spans,
        "pc bindless: native emit work");
    let [made, republished, ended, unsettled, alias_learned, alias_listed, unpublished] =
        SETTLED.each_ref().map(|count| count.load(Ordering::Relaxed));
    tracing::info!(made, republished, ended, unsettled, alias_learned, alias_listed, unpublished,
        "pc bindless: native views settled at their draw");
}

pub(crate) fn refusal(meta: &PcPassPipelineMeta) -> Option<Fallback> {
    if meta.routes.len() != meta.bindings.len() {
        return Some(Fallback::Unlinked);
    }
    meta.routes.iter().find_map(|(source, kind)| match *source {
        PcBindingSourceDesc::TableEntry { is_sampler: true, .. }
        | PcBindingSourceDesc::TableDynamicArray { is_sampler: true, .. }
        | PcBindingSourceDesc::UnlistedImmediateSampler { .. } => Some(Fallback::Sampler),
        PcBindingSourceDesc::TableEntry { .. }
        | PcBindingSourceDesc::TableEntryRawAlias { .. }
        | PcBindingSourceDesc::TableDynamicArray { .. }
        | PcBindingSourceDesc::RootDescriptor { .. }
        | PcBindingSourceDesc::DemotedRootCbv { .. }
        | PcBindingSourceDesc::RtasView { .. }
        | PcBindingSourceDesc::RtasInstances { .. }
        | PcBindingSourceDesc::RtasPositionPool
        | PcBindingSourceDesc::RtasDiagCounts => kind.is_none().then_some(Fallback::Shape),
    })
}

pub(crate) struct EmitPage {
    map: NonNull<u32>,
    gpu: u64,
    first: u32,
    next: u32,
    end: u32,
}

unsafe impl Send for EmitPage {}

impl EmitPage {
    pub(crate) unsafe fn over(card: NonNull<u32>, gpu: u64, first: u32, dwords: u32) -> Self {
        Self { map: card, gpu, first, next: first, end: first + dwords }
    }

    #[inline]
    pub(crate) fn take_cbv(&mut self, dwords: u32) -> Option<(u32, u64)> {
        let start = self.next.checked_next_multiple_of(CBV_DWORDS)?;
        let end = start.checked_add(dwords.max(1).checked_next_multiple_of(CBV_DWORDS)?).filter(|end| *end <= self.end)?;
        self.next = end;
        Some((start, self.gpu + u64::from(start) * 4))
    }

    #[inline]
    pub(crate) unsafe fn fill_cbv(&self, start: u32, from: *const u8, bytes: usize, dwords: u32) {
        unsafe { std::ptr::copy_nonoverlapping(from, self.clear_past(start, bytes, dwords), bytes) };
    }

    pub(crate) unsafe fn clear_past(&self, start: u32, bytes: usize, dwords: u32) -> *mut u8 {
        let room = dwords.max(1).next_multiple_of(CBV_DWORDS);
        assert!(start >= self.first && start + room <= self.next && bytes <= room as usize * 4);
        unsafe {
            let to = self.map.as_ptr().add(start as usize).cast::<u8>();
            std::ptr::write_bytes(to.add(bytes), 0, room as usize * 4 - bytes);
            to
        }
    }

    pub(crate) fn left(&self) -> u32 {
        self.end.saturating_sub(self.next.next_multiple_of(CBV_DWORDS))
    }

    pub(crate) fn used(&self) -> u32 {
        self.next - self.first
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fact {
    pub(crate) byte_length: u32,
    pub(crate) stride: u32,
    pub(crate) flags: u16,
    pub(crate) address: u64,
    pub(crate) owner: u64,
    pub(crate) raw: RawSiblings,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RawSiblings(u64);

impl RawSiblings {
    const ID_BITS: u32 = 20;
    const ID_MASK: u64 = (1 << Self::ID_BITS) - 1;
    const BIAS_SHIFT: u32 = 2 * Self::ID_BITS;
    const KNOWN: u64 = 1 << 63;

    pub(crate) fn of([loads, stores]: [Option<u32>; 2], raw_bias: u32) -> Self {
        let id = |id: Option<u32>| u64::from(id.unwrap_or(0));
        debug_assert!(id(loads) <= Self::ID_MASK && id(stores) <= Self::ID_MASK && raw_bias < 16);
        Self(Self::KNOWN | id(loads) | id(stores) << Self::ID_BITS | u64::from(raw_bias) << Self::BIAS_SHIFT)
    }

    #[inline]
    pub(crate) fn known(self) -> bool {
        self.0 & Self::KNOWN != 0
    }

    #[inline]
    pub(crate) fn at(self, stores: bool) -> Option<(u32, u32)> {
        let shift = if stores { Self::ID_BITS } else { 0 };
        let id = (self.0 >> shift & Self::ID_MASK) as u32;
        (id != 0).then_some((id, (self.0 >> Self::BIAS_SHIFT & 15) as u32))
    }
}

const _: () = assert!(crate::pc_bindless::PORTABLE_VIEWS as u64 <= RawSiblings::ID_MASK);

impl Fact {
    pub(crate) const BUFFER: u16 = 1;
    pub(crate) const UNORDERED: u16 = 2;
    pub(crate) const FED: u16 = 4;
    pub(crate) const TYPED: u16 = 8;
    pub(crate) const PLACED: u16 = 32;
    pub(crate) const COUNTED: u16 = 64;
    pub(crate) const HALVED: u16 = 128;
    pub(crate) const NULL: u16 = 256;
    pub(crate) const ENDED: u16 = 512;
    pub(crate) const UNSIZED: u16 = 1024;
    pub(crate) const CONSTANT: u16 = 2048;
    const OWNER_BITS: u32 = 48;
    const OWNER_MAX: u64 = (1 << Self::OWNER_BITS) - 1;

    pub(crate) fn bare(flags: u16) -> Self {
        Self { byte_length: 0, stride: 0, flags, address: 0, owner: 0, raw: RawSiblings::default() }
    }

    fn packed(self) -> [u64; 4] {
        [
            u64::from(self.byte_length) | u64::from(self.stride) << 32,
            self.address,
            self.owner | u64::from(self.flags) << Self::OWNER_BITS,
            self.raw.0,
        ]
    }

    fn unpacked([sizes, address, owned, raw]: [u64; 4]) -> Self {
        Self {
            byte_length: sizes as u32,
            stride: (sizes >> 32) as u32,
            flags: (owned >> Self::OWNER_BITS) as u16,
            address,
            owner: owned & Self::OWNER_MAX,
            raw: RawSiblings(raw),
        }
    }

    pub(crate) fn fits(self) -> bool {
        self.owner <= Self::OWNER_MAX
    }

    #[inline]
    pub(crate) fn has(self, flag: u16) -> bool {
        self.flags & flag != 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PublishedSnapshot {
    Ready(Fact, u64),
    Missing(u64),
    Raced,
}

struct Cell {
    ready: AtomicU64,
    sequence: AtomicU64,
    fact: [AtomicU64; 4],
}

impl Cell {
    const WRITING: u64 = 1;
    // The upper bits are the invalidation revision. The remaining even
    // sequence values cover filling an empty slot and learning its raw hint
    // without invalidating a packet that already holds the same descriptor.
    const REVISION_SHIFT: u32 = 3;
    const LOCAL_MASK: u64 = (1 << Self::REVISION_SHIFT) - 1;

    fn lock(&self) -> u64 {
        let mut before = self.sequence.load(Ordering::Relaxed);
        loop {
            if before & Self::WRITING == 0 {
                match self.sequence.compare_exchange_weak(
                    before, before | Self::WRITING, Ordering::Acquire, Ordering::Relaxed,
                ) {
                    Ok(_) => return before,
                    Err(now) => before = now,
                }
            } else {
                std::hint::spin_loop();
                before = self.sequence.load(Ordering::Relaxed);
            }
        }
    }

    #[inline]
    fn read_once(&self) -> [u64; 4] {
        self.fact.each_ref().map(|word| {
            let read = word.load(Ordering::Relaxed);
            #[cfg(test)]
            tests::word_was_read();
            read
        })
    }

    #[inline]
    fn unchanged(&self, before: u64) -> bool {
        // Seeing a payload store after the writer's Release fence also
        // puts its odd sequence before this final load.
        std::sync::atomic::fence(Ordering::Acquire);
        self.sequence.load(Ordering::Relaxed) == before
    }
}

pub(crate) struct PublishedViews {
    cells: Box<[Cell]>,
    revision: AtomicU64,
    arrivals: AtomicU64,
}

impl PublishedViews {
    pub(crate) fn new(views: u32) -> Self {
        let cell = |_| Cell { ready: AtomicU64::new(0), sequence: AtomicU64::new(0), fact: [const { AtomicU64::new(0) }; 4] };
        Self { cells: (0..views).map(cell).collect(), revision: AtomicU64::new(1), arrivals: AtomicU64::new(1) }
    }

    pub(crate) fn publish(&self, index: u32, key: u64, fact: Fact) {
        let Some(cell) = self.cells.get(index as usize) else { return };
        if key == 0 || !fact.fits() {
            self.withdraw(index);
            return;
        }
        let before = cell.lock();
        let replaces = cell.ready.load(Ordering::Relaxed) != 0;
        std::sync::atomic::fence(Ordering::Release);
        for (at, word) in cell.fact.iter().zip(fact.packed()) {
            at.store(word, Ordering::Relaxed);
        }
        cell.ready.store(key, Ordering::Relaxed);
        self.finish_write(cell, before, replaces);
        self.arrivals.fetch_add(1, Ordering::AcqRel);
        note_published();
    }

    pub(crate) fn learn_raw(&self, index: u32, key: u64, generation: u64, raw: RawSiblings) {
        let Some(cell) = self.cells.get(index as usize) else { return };
        let before = cell.lock();
        if before >> Cell::REVISION_SHIFT != generation || key == 0 || cell.ready.load(Ordering::Relaxed) != key
            || cell.fact[3].load(Ordering::Relaxed) == raw.0
        {
            cell.sequence.store(before, Ordering::Release);
            return;
        }
        std::sync::atomic::fence(Ordering::Release);
        cell.fact[3].store(raw.0, Ordering::Relaxed);
        self.finish_write(cell, before, false);
    }

    pub(crate) fn withdraw(&self, index: u32) {
        let Some(cell) = self.cells.get(index as usize) else { return };
        let before = cell.sequence.load(Ordering::Acquire);
        if before & Cell::WRITING == 0 && cell.ready.load(Ordering::Relaxed) == 0 && cell.unchanged(before) {
            return;
        }
        let before = cell.lock();
        if cell.ready.load(Ordering::Relaxed) == 0 {
            cell.sequence.store(before, Ordering::Release);
            return;
        }
        std::sync::atomic::fence(Ordering::Release);
        cell.ready.store(0, Ordering::Relaxed);
        self.finish_write(cell, before, true);
    }

    pub(crate) fn rewritten(&self, index: u32) {
        let Some(cell) = self.cells.get(index as usize) else { return };
        let before = cell.lock();
        if cell.ready.load(Ordering::Relaxed) == 0 {
            cell.sequence.store(before, Ordering::Release);
        } else {
            self.finish_write(cell, before, true);
        }
    }

    pub(crate) fn altered(&self, index: u32) {
        if let Some(cell) = self.cells.get(index as usize) {
            let before = cell.lock();
            self.finish_write(cell, before, true);
        }
    }

    fn finish_write(&self, cell: &Cell, before: u64, invalidates: bool) {
        let next = if invalidates || before & Cell::LOCAL_MASK == Cell::LOCAL_MASK - 1 {
            let revision = self.revision.fetch_add(1, Ordering::AcqRel) + 1;
            // Refuse to wrap the sequence back to an earlier publication.
            if revision > u64::MAX >> Cell::REVISION_SHIFT {
                std::process::abort();
            }
            revision << Cell::REVISION_SHIFT
        } else {
            before + 2
        };
        cell.sequence.store(next, Ordering::Release);
    }

    #[inline]
    pub(crate) fn checked_generation(&self, index: u32) -> Option<u64> {
        let sequence = self.cells.get(index as usize)?.sequence.load(Ordering::Acquire);
        (sequence & Cell::WRITING == 0).then_some(sequence >> Cell::REVISION_SHIFT)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn generation(&self, index: u32) -> u64 {
        self.checked_generation(index).unwrap_or(0)
    }

    #[inline]
    pub(crate) fn ready_at(&self, index: u32, key: u64, generation: u64) -> Option<bool> {
        let cell = self.cells.get(index as usize)?;
        let before = cell.sequence.load(Ordering::Acquire);
        if before & Cell::WRITING != 0 || before >> Cell::REVISION_SHIFT != generation {
            return None;
        }
        let ready = key != 0 && cell.ready.load(Ordering::Relaxed) == key;
        cell.unchanged(before).then_some(ready)
    }

    pub(crate) fn versioned(&self, index: u32, record: u64) -> Option<(Fact, u64)> {
        match self.snapshot(index, record) {
            PublishedSnapshot::Ready(fact, generation) => Some((fact, generation)),
            PublishedSnapshot::Missing(_) | PublishedSnapshot::Raced => None,
        }
    }

    #[inline]
    pub(crate) fn snapshot(&self, index: u32, record: u64) -> PublishedSnapshot {
        let Some(cell) = self.cells.get(index as usize) else { return PublishedSnapshot::Raced };
        let before = cell.sequence.load(Ordering::Acquire);
        if before & Cell::WRITING != 0 {
            return PublishedSnapshot::Raced;
        }
        let words = (record != 0 && cell.ready.load(Ordering::Relaxed) == record).then(|| cell.read_once());
        if !cell.unchanged(before) {
            return PublishedSnapshot::Raced;
        }
        let generation = before >> Cell::REVISION_SHIFT;
        match words {
            Some(words) => PublishedSnapshot::Ready(Fact::unpacked(words), generation),
            None => PublishedSnapshot::Missing(generation),
        }
    }

    #[inline]
    pub(crate) fn arrivals(&self) -> u64 {
        self.arrivals.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn get(&self, index: u32, key: u64) -> Option<Fact> {
        self.versioned(index, key).map(|(fact, _)| fact)
    }

    #[cfg(test)]
    pub(crate) fn touch(&self) {
        self.revision.fetch_add(1, Ordering::AcqRel);
    }

    #[inline]
    pub(crate) fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }
}

pub(crate) struct DenseUses {
    held: Box<[u64]>,
    touched: Box<[u32]>,
    len: usize,
    flooded: bool,
    late_dirty: bool,
    stamp: (u64, [u32; 3]),
    since: u64,
    late: Box<[(u32, u64); DenseUses::LATE]>,
}

impl DenseUses {
    const TOUCHED: usize = 1024;
    const LATE: usize = 256;

    pub(crate) fn new(views: u32) -> Self {
        Self {
            held: vec![0; (views as usize).div_ceil(64)].into_boxed_slice(),
            touched: vec![0; Self::TOUCHED].into_boxed_slice(),
            len: 0,
            flooded: false,
            late_dirty: false,
            stamp: (0, [0; 3]),
            since: 0,
            late: Box::new([(0, 0); Self::LATE]),
        }
    }

    pub(crate) fn views(&self) -> usize {
        self.held.len() * 64
    }

    pub(crate) fn begin(&mut self, stamp: (u64, [u32; 3]), revision: u64) {
        if self.stamp == stamp {
            return;
        }
        self.clear();
        (self.stamp, self.since) = (stamp, revision);
    }

    pub(crate) fn leave(&mut self) -> bool {
        self.clear();
        self.stamp = (0, [0; 3]);
        if self.late_dirty {
            self.late.fill((0, 0));
            self.late_dirty = false;
            true
        } else {
            false
        }
    }

    fn clear(&mut self) {
        if self.flooded {
            self.held.fill(0);
        } else {
            for &word in &self.touched[..self.len] {
                self.held[word as usize] = 0;
            }
        }
        (self.len, self.flooded) = (0, false);
    }

    #[inline]
    pub(crate) fn holds(&self, index: u32, generation: u64) -> bool {
        self.names(index) && (generation <= self.since || self.late[index as usize % Self::LATE] == (index, generation))
    }

    #[inline]
    pub(crate) fn names(&self, index: u32) -> bool {
        self.held.get(index as usize / 64).is_some_and(|word| word >> (index % 64) & 1 != 0)
    }

    #[inline]
    pub(crate) fn hold(&mut self, index: u32, generation: u64) -> bool {
        let at = index as usize / 64;
        let Some(word) = self.held.get_mut(at) else { return false };
        if *word == 0 {
            if self.len < self.touched.len() {
                self.touched[self.len] = at as u32;
                self.len += 1;
            } else {
                self.flooded = true;
            }
        }
        let bit = 1 << (index % 64);
        let renewed = *word & bit != 0;
        *word |= bit;
        if generation > self.since {
            self.late[index as usize % Self::LATE] = (index, generation);
            self.late_dirty = true;
        }
        renewed
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::sync::Arc;

    use super::*;

    type Interruption = (usize, Box<dyn FnOnce()>);

    thread_local! {
        static INTERRUPTION: RefCell<Option<Interruption>> = const { RefCell::new(None) };
    }

    pub(super) fn word_was_read() {
        let due = INTERRUPTION.with_borrow_mut(|armed| {
            let (words, _) = armed.as_mut()?;
            *words -= 1;
            if *words == 0 { armed.take() } else { None }
        });
        if let Some((_, interrupt)) = due {
            interrupt();
        }
    }

    #[test]
    fn an_emit_page_aligns_constant_spans_to_256_bytes_and_zeroes_their_tails() {
        const GPU: u64 = 0x1_0000_0000;
        let mut memory = vec![!0u32; 512];
        let mut page = unsafe { EmitPage::over(NonNull::new(memory.as_mut_ptr()).unwrap(), GPU, 8, 384) };
        let spans = [3u32, 64, 65].map(|dwords| page.take_cbv(dwords).unwrap());
        assert_eq!(spans, [64u32, 128, 192].map(|start| (start, GPU + u64::from(start) * 4)));
        assert_eq!((page.take_cbv(64), page.used()), (Some((320, GPU + 1280)), 376));
        assert_eq!((page.take_cbv(1), page.used()), (None, 376));
        let words = [1u32, 2, 3];
        unsafe { page.fill_cbv(64, words.as_ptr().cast(), 10, 3) };
        drop(page);
        assert_eq!(memory[64..68], [1, 2, 3, 0]);
        assert!(memory[68..128].iter().all(|word| *word == 0));
        assert!(memory[..64].iter().chain(&memory[128..]).all(|word| *word == !0));
    }

    #[test]
    fn a_published_view_is_ready_only_for_the_key_it_was_published_with() {
        let views = PublishedViews::new(8);
        let fact = Fact { byte_length: 4096, stride: 12, flags: Fact::BUFFER | Fact::FED | Fact::NULL, address: 0x1_2345_6000, owner: 91, raw: RawSiblings::of([Some(7), None], 12) };
        assert_eq!(views.get(3, 77), None);
        let before = (views.revision(), views.arrivals());
        views.publish(3, 77, fact);
        assert_eq!(views.get(3, 77), Some(fact));
        assert_eq!(views.get(3, 78), None);
        assert_eq!(views.get(4, 77), None);
        assert_eq!(views.revision(), before.0);
        assert_ne!(views.arrivals(), before.1);
        views.rewritten(4);
        assert_eq!(views.revision(), before.0);
        views.rewritten(3);
        assert_ne!(views.revision(), before.0);
        let rewritten = views.revision();
        views.publish(3, 78, fact);
        assert_eq!((views.get(3, 77), views.get(3, 78)), (None, Some(fact)));
        assert_ne!(views.revision(), rewritten);
        let published = views.revision();
        views.withdraw(3);
        assert_eq!(views.get(3, 78), None);
        assert_ne!(views.revision(), published);
        let withdrawn = views.revision();
        views.withdraw(3);
        assert_eq!(views.revision(), withdrawn);
        views.publish(9, 1, fact);
        assert_eq!(views.get(9, 1), None);
    }

    #[test]
    fn a_fact_too_wide_for_its_cell_is_never_published() {
        let views = PublishedViews::new(2);
        let wide = Fact { byte_length: 16, stride: 4, flags: Fact::BUFFER, address: 0, owner: 1 << 48, raw: RawSiblings::default() };
        views.publish(1, 5, wide);
        assert_eq!(views.get(1, 5), None);
    }

    #[test]
    fn a_fact_keeps_every_bit_of_its_sizes_address_owner_and_flags() {
        let views = PublishedViews::new(2);
        let every = Fact {
            byte_length: u32::MAX, stride: u32::MAX, flags: u16::MAX, address: u64::MAX, owner: (1 << 48) - 1, raw: RawSiblings(u64::MAX),
        };
        let bare = Fact::bare(0);
        let each = [
            every,
            Fact { stride: 1 << 20, ..bare },
            Fact { flags: Fact::CONSTANT, ..bare },
            Fact { byte_length: u32::MAX, ..bare },
            Fact { address: u64::MAX, ..bare },
            Fact { owner: (1 << 48) - 1, ..bare },
        ];
        for fact in each {
            views.publish(1, 5, fact);
            assert_eq!(views.get(1, 5), Some(fact));
        }
    }

    #[test]
    fn raw_siblings_tell_a_missing_view_from_one_never_looked_for() {
        let siblings = RawSiblings::of([Some(crate::pc_bindless::PORTABLE_VIEWS - 1), None], 12);
        assert!(siblings.known() && !RawSiblings::default().known());
        assert_eq!(siblings.at(false), Some((crate::pc_bindless::PORTABLE_VIEWS - 1, 12)));
        assert_eq!((siblings.at(true), RawSiblings::default().at(false)), (None, None));
        assert_eq!(RawSiblings::of([None, Some(3)], 4).at(true), Some((3, 4)));
    }

    #[test]
    fn dense_uses_forget_every_view_when_the_list_or_its_writes_change() {
        let mut uses = DenseUses::new(4096);
        uses.begin((1, [0; 3]), 5);
        assert!(!uses.names(70));
        uses.hold(70, 5);
        uses.hold(4000, 5);
        assert!(uses.holds(70, 5) && uses.holds(4000, 5) && !uses.names(71));
        uses.begin((1, [0; 3]), 6);
        assert!(uses.holds(70, 5));
        uses.begin((1, [0, 0, 1]), 6);
        assert!(!uses.names(70) && !uses.names(4000));
        uses.hold(9000, 5);
        assert!(!uses.names(9000));
    }

    #[test]
    fn dense_uses_flooded_past_their_touched_list_still_clear_whole() {
        let mut uses = DenseUses::new((DenseUses::TOUCHED as u32 + 8) * 64);
        uses.begin((1, [0; 3]), 1);
        for word in 0..DenseUses::TOUCHED as u32 + 4 {
            uses.hold(word * 64, 1);
        }
        assert!(uses.flooded);
        uses.begin((2, [0; 3]), 1);
        assert!((0..DenseUses::TOUCHED as u32 + 4).all(|word| !uses.names(word * 64)));
    }

    #[test]
    fn dense_uses_hold_a_view_only_as_it_was_published_when_held() {
        let views = PublishedViews::new(2 * DenseUses::LATE as u32);
        let publish = |index, key| {
            views.publish(index, key, Fact::bare(0));
            views.generation(index)
        };
        let old = [publish(3, 7), publish(4, 7)];
        let mut uses = DenseUses::new(4096);
        uses.begin((1, [0; 3]), views.revision());
        assert!(!uses.hold(3, old[0]) && !uses.hold(4, old[1]));
        let new = publish(3, 8);
        assert!(new == views.revision() && new > old[0]);
        assert!(!uses.holds(3, new), "the view held before the slot was written over");
        assert!(uses.holds(4, old[1]), "another slot keeps its hold");
        assert!(uses.hold(3, new));
        assert!(uses.holds(3, new) && uses.holds(4, old[1]));
        let again = publish(3, 7);
        assert!(again > new && !uses.holds(3, again), "the first record again is another publication");
        uses.hold(3, again);
        let far = 3 + DenseUses::LATE as u32;
        let shared = [publish(far, 7), publish(far, 8)][1];
        uses.hold(far, shared);
        assert!(uses.holds(far, shared) && !uses.holds(3, again), "a hold pushed out is only asked for again");
        uses.begin((1, [1, 0, 0]), views.revision());
        assert!(!uses.names(3) && !uses.names(far));
        uses.hold(3, again);
        assert!(uses.holds(3, again));
        assert!(uses.leave());
        assert!(!uses.leave());
        uses.begin((1, [1, 0, 0]), 0);
        assert!(!uses.names(3) && !uses.holds(3, again));
    }

    #[test]
    fn dense_uses_guard_late_clear_across_first_writes_collisions_and_resets() {
        let mut uses = DenseUses::new(2 * DenseUses::LATE as u32 + 64);
        assert!(!uses.late_dirty);
        assert!(!uses.leave(), "empty list skips late clear");
        uses.begin((1, [0; 3]), 10);
        assert!(!uses.hold(5, 0) && !uses.hold(6, 10));
        assert!(!uses.late_dirty);
        assert!(!uses.leave(), "ordinary holds at or below since skip late clear");

        uses.begin((2, [0; 3]), 10);
        assert!(!uses.hold(7, 11), "first late write is not a renewal");
        assert!(uses.late_dirty && uses.holds(7, 11));
        uses.begin((2, [1, 0, 0]), 12);
        assert!(uses.late_dirty, "intermediate clear preserves late_dirty while late entries remain");
        assert!(!uses.names(7));
        let collide = 7 + DenseUses::LATE as u32;
        assert!(!uses.hold(collide, 15));
        assert!(uses.holds(collide, 15) && !uses.holds(7, 11));
        assert!(uses.leave(), "dirty leave clears late table");
        assert!(!uses.late_dirty);
        assert!(uses.late.iter().all(|&entry| entry == (0, 0)));
        assert!(!uses.leave(), "second leave after clear skips fill");
    }

    #[test]
    fn published_snapshot_distinguishes_ready_missing_generation_zero_and_oob() {
        let views = PublishedViews::new(4);
        let fact = Fact::bare(Fact::CONSTANT);
        assert_eq!(views.snapshot(0, 1), PublishedSnapshot::Missing(0));
        assert_eq!(views.snapshot(4, 1), PublishedSnapshot::Raced);
        assert_eq!(views.checked_generation(4), None);
        views.publish(0, 77, fact);
        assert_eq!(views.snapshot(0, 77), PublishedSnapshot::Ready(fact, 0));
        assert_eq!(views.snapshot(0, 78), PublishedSnapshot::Missing(0));
        views.altered(0);
        let moved = views.checked_generation(0).unwrap();
        assert!(moved > 0);
        assert_eq!(views.snapshot(0, 77), PublishedSnapshot::Ready(fact, moved));
        views.withdraw(0);
        let withdrawn = views.checked_generation(0).unwrap();
        assert!(withdrawn > moved);
        assert_eq!(views.snapshot(0, 77), PublishedSnapshot::Missing(withdrawn));
    }

    #[test]
    fn a_snapshot_never_mixes_two_publications_while_a_withdrawal_has_yet_to_move_the_generation() {
        const KEY: u64 = 77;
        let old = Fact {
            byte_length: 4096, stride: 12, flags: Fact::BUFFER, address: 0x1_2345_6000, owner: 91, raw: RawSiblings::of([Some(7), None], 12),
        };
        let new = Fact {
            byte_length: 256, stride: 4, flags: Fact::FED, address: 0x2_0000_0000, owner: 92, raw: RawSiblings::of([None, Some(9)], 4),
        };
        for next_key in [KEY, KEY + 1] {
            for words in 1..=4 {
                let views = Arc::new(PublishedViews::new(1));
                views.publish(0, KEY, old);
                assert_eq!(views.snapshot(0, KEY), PublishedSnapshot::Ready(old, 0));
                let writers = Arc::clone(&views);
                let withdraw_then_publish = move || {
                    let cell = &writers.cells[0];
                    let before = cell.lock();
                    std::sync::atomic::fence(Ordering::Release);
                    cell.ready.store(0, Ordering::Relaxed);
                    assert_eq!(writers.snapshot(0, KEY), PublishedSnapshot::Raced);
                    assert_eq!(writers.checked_generation(0), None);
                    writers.finish_write(cell, before, true);
                    writers.publish(0, next_key, new);
                };
                INTERRUPTION.set(Some((words, Box::new(withdraw_then_publish))));
                assert_eq!(views.snapshot(0, KEY), PublishedSnapshot::Raced, "after {words} words, next key {next_key}");
                assert!(INTERRUPTION.take().is_none(), "the slot was never published over");
                let moved = views.generation(0);
                assert!(moved > 0);
                assert_eq!(views.snapshot(0, next_key), PublishedSnapshot::Ready(new, moved));
            }
        }
    }

    #[test]
    fn concurrent_publish_withdraw_and_snapshot_keep_whole_facts_and_every_invalidation() {
        use std::sync::{Barrier, atomic::AtomicBool};

        const KEY: u64 = 77;
        const ROUNDS: usize = 4096;
        let old = Fact {
            byte_length: 4096, stride: 12, flags: Fact::BUFFER, address: 0x1_2345_6000, owner: 91, raw: RawSiblings::of([Some(7), None], 12),
        };
        let new = Fact {
            byte_length: 256, stride: 4, flags: Fact::FED, address: 0x2_0000_0000, owner: 92, raw: RawSiblings::of([None, Some(9)], 4),
        };
        let views = PublishedViews::new(1);
        let turn = Barrier::new(3);
        let started = Barrier::new(2);
        let done = AtomicBool::new(false);
        views.publish(0, KEY, old);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for _ in 0..ROUNDS {
                    turn.wait();
                    views.publish(0, KEY, new);
                    turn.wait();
                }
            });
            scope.spawn(|| {
                for _ in 0..ROUNDS {
                    turn.wait();
                    views.withdraw(0);
                    turn.wait();
                }
            });
            let reader = scope.spawn(|| {
                assert!(matches!(views.snapshot(0, KEY), PublishedSnapshot::Ready(fact, 0) if fact == old));
                started.wait();
                let mut reads = 1;
                while !done.load(Ordering::Acquire) {
                    if let PublishedSnapshot::Ready(fact, _) = views.snapshot(0, KEY) {
                        assert!(fact == old || fact == new, "torn fact: {fact:x?}");
                        reads += 1;
                    }
                }
                reads
            });
            started.wait();
            let mut observations = Vec::with_capacity(ROUNDS);
            for _ in 0..ROUNDS {
                views.publish(0, KEY, old);
                let before = views.revision();
                turn.wait();
                turn.wait();
                observations.push((before, views.revision(), views.snapshot(0, KEY)));
            }
            done.store(true, Ordering::Release);
            assert!(reader.join().unwrap() > 0);
            for (before, after, snapshot) in observations {
                let invalidations = match snapshot {
                    PublishedSnapshot::Ready(fact, generation) => {
                        assert_eq!((fact, generation), (new, before + 1));
                        1
                    }
                    PublishedSnapshot::Missing(generation) => {
                        assert_eq!(generation, before + 2);
                        2
                    }
                    PublishedSnapshot::Raced => panic!("the two writers are waiting for the next round"),
                };
                assert_eq!(after, before + invalidations);
            }
        });
    }

    #[test]
    fn raw_learning_cannot_update_a_reused_key_with_an_old_generation() {
        let views = PublishedViews::new(1);
        let fact = Fact::bare(Fact::BUFFER);
        let raw = RawSiblings::of([Some(7), None], 12);
        views.publish(0, 1, fact);
        let old = views.generation(0);
        views.withdraw(0);
        views.publish(0, 1, fact);
        views.learn_raw(0, 1, old, raw);
        assert_eq!(views.get(0, 1), Some(fact));
        let current = views.generation(0);
        views.learn_raw(0, 1, current, raw);
        assert_eq!(views.snapshot(0, 1), PublishedSnapshot::Ready(Fact { raw, ..fact }, current));
    }

    #[test]
    fn a_generation_moves_with_every_change_of_its_own_slot_and_never_trails_the_revision_that_told_it() {
        const SLOTS: u32 = 4;
        const ROUNDS: u64 = 2000;
        let views = PublishedViews::new(SLOTS);
        assert_eq!([views.generation(0), views.generation(SLOTS)], [0, 0]);
        views.altered(SLOTS);
        assert_eq!(views.revision(), 1, "a slot past the end tells nothing");
        views.publish(0, 1, Fact::bare(0));
        assert_eq!((views.generation(0), views.revision()), (0, 1), "a first publication changes nothing already read");
        let changes: [fn(&PublishedViews); 3] = [|views| views.rewritten(0), |views| views.altered(0), |views| views.withdraw(0)];
        for change in changes {
            let (generation, other) = (views.generation(0), views.generation(1));
            change(&views);
            assert!(views.generation(0) > generation && views.generation(0) >= views.revision());
            assert_eq!(views.generation(1), other);
        }
        let generation = views.generation(0);
        assert_eq!((views.ready_at(0, 1, generation), views.ready_at(0, 0, generation)), (Some(false), Some(false)));
        assert_eq!(views.ready_at(0, 1, 0), None);
        std::thread::scope(|scope| {
            for index in 0..SLOTS {
                let views = &views;
                scope.spawn(move || {
                    for key in 1..=ROUNDS {
                        let before = views.revision();
                        views.publish(index, key, Fact::bare(0));
                        views.rewritten(index);
                        let generation = views.generation(index);
                        assert!(generation > before);
                        assert_eq!(views.ready_at(index, key, generation), Some(true));
                    }
                });
            }
            scope.spawn(|| {
                let mut seen = [0; SLOTS as usize];
                while views.revision() < ROUNDS {
                    for (index, seen) in seen.iter_mut().enumerate() {
                        let Some(now) = views.checked_generation(index as u32) else { continue };
                        assert!(now >= *seen);
                        *seen = now;
                    }
                }
            });
        });
    }
}
