use std::cell::Cell;

use super::*;
use crate::heapfeed::{self, ConstantStoreSite, p3::ListWrites};
use crate::pc_bindless::emit::{Count, DenseUses, EmitPage, PublishedSnapshot, PublishedViews, Tally, refusal};

mod bind;
mod mesh;
pub(in crate::draw) use mesh::MeshRunStats;
use mesh::Producer;
pub(super) use mesh::{ColorCbvs, color_cbv_census};
use crate::draw::mesh_contract::{DrawRow, MeshBindlessBatch, MeshBindlessItem, NO_ROOT, NO_ROWS, UNNAMED_ROW};
mod copies;
mod probe;

use super::telemetry::{Failure, Refusals, Site};
use copies::{CardCopy, Fills, HeldCopy, HeldUse, WantedBy, WantedCopy, page_room};

pub(crate) const FLUSH_WORDS: usize = 34;
const TABLES_AT: usize = 9;
use crate::pipeline::native_plan::{LOOSE, OTHER, TABLES, table_group};
const RUNS_AT: usize = TABLES_AT + 4 * TABLES;
const COMPUTE: usize = 1;
const TABLE_KEPT: usize = 1;
const TABLE_PERSISTENT: usize = 2;
const TABLE_FILLED: usize = 3;
const EMIT_REFUSED: u8 = 0;
const EMIT_STAGED: u8 = 1;
const EMIT_VERIFIED: u8 = 2;

const LAYOUT_COUNTS: [usize; 3] = [0x0B, 0x0D, 0x0F];
const LAYOUT_ENTRIES: usize = 0x18;
const ORDINALS: usize = 1024;
const CONFIRMED: usize = 256;
const PAGE_DWORDS: [u32; 2] = [1 << 14, 1 << 18];
const SMALL_LISTS: u32 = 64;
const GLOBALS: usize = 4;
const LOGGED_MISMATCHES: u64 = 32;
const UNCAPTURED: u64 = u64::MAX;
const INITIAL_READS: usize = 128;

#[derive(Clone, Copy)]
pub(super) enum Capture {
    None,
    Own(u32),
    Alias(u32),
}

#[cfg(test)]
thread_local! {
    pub(crate) static BREAK: Cell<Break> = const { Cell::new(Break::None) };
    pub(crate) static BOUND: Cell<Option<&'static HostPipeline>> = const { Cell::new(None) };
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Break {
    None,
    #[cfg(feature = "runtime-shader-compiler")]
    SwapSlots(usize, usize),
    Bias,
    DropStore,
    RootBank,
    PromoBank,
    StaticTable,
    StaticRevisionOnce,
    #[cfg(feature = "runtime-shader-compiler")]
    StaticRefusal,
    MissingStaticSlice,
    StaleGlobal,
    UnsettledOnce,
    AdmitStalePlaced(u64),
    PlacedMovedBeforeAdmission(u64),
    PlacedAfterAdmission(Placed, u64),
    PlacedMovedDuringCheck(u64),
    WithdrawnAfterAdmission(u32),
    WithdrawnDuringCheck(u32),
    LiveWordsMovedAfterEmission,
    WrongPassWord,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Placed {
    Moved,
    Remade,
    Lost,
}

#[cfg(test)]
fn broken(how: Break) -> bool {
    BREAK.get() == how
}

#[cfg(test)]
pub(super) fn change_after_admission(pass: &Pass<'_>, mut shown: impl Iterator<Item = u32>) {
    if let Break::WithdrawnAfterAdmission(index) = BREAK.get() {
        pass.pc.published().withdraw(index);
    }
    let Break::PlacedAfterAdmission(how, address) = BREAK.get() else { return };
    let index = shown.find(|&index| pass.host.placed_fresh(index, address)).expect("the draw admits the placed texture");
    drop(crate::pc_bindless::placed::PlacedCell::at(address).changing());
    match how {
        Placed::Moved => {}
        Placed::Remade => {
            pass.host.mirror(index, pass.pc.title_handle(index), true);
            assert!(pass.host.placed_fresh(index, address), "the slot is fresh again before the check");
        }
        Placed::Lost => {
            pass.host.test_seed_slot_state(index, 0, false, 0, 0, 0);
            pass.pc.published().withdraw(index);
        }
    }
}

#[cfg(test)]
pub(super) fn change_during_check(pass: &Pass<'_>) {
    match BREAK.get() {
        Break::PlacedMovedDuringCheck(address) => drop(crate::pc_bindless::placed::PlacedCell::at(address).changing()),
        Break::WithdrawnDuringCheck(index) => pass.pc.published().withdraw(index),
        _ => {}
    }
}

fn placed_admissible(host: &HostHeap, index: u32, address: u64) -> bool {
    #[cfg(test)]
    if matches!(BREAK.get(), Break::AdmitStalePlaced(_)) {
        return true;
    }
    host.placed_fresh(index, address)
}

#[derive(Clone, Copy)]
struct Source {
    objects: [usize; 3],
    nulls: [usize; 3],
    record_at: [usize; 3],
    first: u64,
    records: u64,
    owner: [u32; 3],
}

impl Source {
    fn of(words: &[usize; FLUSH_WORDS], pc: &IdentityHeap) -> Self {
        let owner = crate::pc_bindless::bound_material()
            .map_or([0; 3], |key| [key.allocation as u32, (key.allocation >> 32) as u32, key.generation]);
        Self {
            objects: [words[1], words[2], words[3]],
            nulls: [words[4], words[5], words[6]],
            record_at: [words[7], words[7], words[8]],
            first: pc.title_handle(0),
            records: u64::from(pc.title_records()),
            owner,
        }
    }

    #[inline]
    unsafe fn row(&self, class: usize, entry: u32) -> [u32; 8] {
        let constant = class == LAYOUT_COUNTS.len() - 1;
        let record = unsafe {
            let object = ((self.objects[class] + 8 * (entry & 0x7ff) as usize) as *const usize).read_unaligned();
            if object != 0 {
                ((object + self.record_at[class]) as *const u64).read_unaligned()
            } else {
                let null = match entry {
                    _ if constant => 0,
                    entry if (entry as i16) < 0 => 4,
                    entry => ((entry >> 12) & 3) as usize,
                };
                ((self.nulls[class] + 8 * null) as *const u64).read_unaligned()
            }
        };
        if record == 0 {
            return [0; 8];
        }
        let past = record.wrapping_sub(self.first);
        let index = past / TITLE_RECORD_BYTES;
        if !constant && past.is_multiple_of(TITLE_RECORD_BYTES) && index < self.records {
            let [low, high, generation] = self.owner;
            return [REFERENCE_TAG, index as u32, low, high, generation, 0, 0, 0];
        }
        unsafe { (record as *const [u32; 8]).read_unaligned() }
    }
}

struct Frozen {
    live: bool,
    paired: bool,
    unwritten: Cell<bool>,
    root: u32,
    handle: u64,
    space: u64,
    layout: u64,
    named: [u64; ORDINALS / 64],
    rows: Vec<[u32; 8]>,
}

impl Default for Frozen {
    fn default() -> Self {
        Self {
            live: false,
            paired: false,
            unwritten: Cell::new(false),
            root: 0,
            handle: 0,
            space: 0,
            layout: 0,
            named: [0; ORDINALS / 64],
            rows: Vec::new(),
        }
    }
}

impl Frozen {
    #[inline]
    fn row(&self, row: u32) -> Option<[u32; 8]> {
        let named = self.named.get(row as usize / 64)? >> (row % 64) & 1 != 0;
        named.then(|| self.rows[row as usize])
    }

    unsafe fn fill(&mut self, source: &Source, layout: usize) -> usize {
        let counts = LAYOUT_COUNTS.map(|offset| unsafe { (layout as *const u8).add(offset).read() as usize });
        let filled: usize = counts.iter().sum();
        let mut named = [0; ORDINALS / 64];
        let mut at = filled;
        for (class, count) in counts.into_iter().enumerate().rev() {
            for _ in 0..count {
                at -= 1;
                let entry = unsafe { ((layout + LAYOUT_ENTRIES) as *const u32).add(at).read_unaligned() };
                let row = (entry >> 16) as usize % ORDINALS;
                let (word, bit) = (row / 64, 1 << (row % 64));
                if named[word] & bit != 0 {
                    continue;
                }
                named[word] |= bit;
                if self.rows.len() <= row {
                    self.rows.resize(row + 1, [0; 8]);
                }
                self.rows[row] = unsafe { source.row(class, entry) };
            }
        }
        self.named = named;
        filled
    }

    fn write(&self) -> bool {
        if !self.unwritten.replace(false) {
            return false;
        }
        for (word, &named) in self.named.iter().enumerate() {
            let mut left = named;
            while left != 0 {
                let row = word * 64 + left.trailing_zeros() as usize;
                left &= left - 1;
                unsafe { (self.space as *mut [u32; 8]).add(row).write_unaligned(self.rows[row]) };
            }
        }
        true
    }

    fn forget(&mut self) {
        self.live = false;
        self.unwritten.set(false);
    }
}

#[derive(Default)]
pub(crate) struct FrozenTables {
    tables: [[Frozen; TABLES]; 2],
    table_epochs: [[u64; TABLES]; 2],
    other_epoch: [u64; 2],
    viewed: [u64; 2],
    owed: [Cell<bool>; 2],
    written: Cell<u64>,
}

impl FrozenTables {
    pub(crate) fn forget(&mut self) {
        self.tables.iter_mut().flatten().for_each(Frozen::forget);
        self.owed.iter().for_each(|owed| owed.set(false));
        for count in self.table_epochs.iter_mut().flatten().chain(&mut self.other_epoch).chain(&mut self.viewed) {
            *count += 1;
        }
    }

    #[inline]
    pub(crate) fn table_moved(&mut self, compute: bool, slot: usize) {
        let ci = usize::from(compute);
        *self.table_epochs[ci].get_mut(slot).unwrap_or(&mut self.other_epoch[ci]) += 1;
    }

    pub(in crate::draw) fn table_bound(&mut self, compute: bool, slot: usize, handle: u64, filled: Option<u64>, roots: &[Root]) {
        let ci = usize::from(compute);
        let Some(layout) = filled else {
            self.table_moved(compute, slot);
            return;
        };
        let mut paired = false;
        let mut invalidated = false;
        for frozen in self.tables[ci].iter_mut().filter(|frozen| frozen.live && frozen.handle == handle) {
            if std::mem::take(&mut frozen.paired) && frozen.layout == layout && frozen.root as usize == slot {
                paired = true;
            } else {
                frozen.forget();
                invalidated = true;
            }
        }
        if !paired || invalidated {
            self.table_moved(compute, slot);
            self.move_aliases(compute, roots, slot, handle);
        }
    }

    fn move_aliases(&mut self, compute: bool, roots: &[Root], target: usize, handle: u64) {
        for (slot, root) in roots.iter().enumerate() {
            if slot != target && *root == Root::Table(handle) {
                self.table_moved(compute, slot);
            }
        }
    }

    #[inline]
    pub(crate) fn view_moved(&mut self, compute: bool) {
        self.viewed[usize::from(compute)] += 1;
    }

    #[inline]
    pub(crate) fn write_owed(&self, compute: bool) {
        let ci = usize::from(compute);
        if self.owed[ci].get() {
            self.write_all(ci);
        }
    }

    #[cold]
    fn write_all(&self, ci: usize) {
        self.owed[ci].set(false);
        let written = self.tables[ci].iter().filter(|frozen| frozen.live && frozen.write()).count();
        self.written.set(self.written.get() + written as u64);
    }

    #[inline]
    fn at(&self, ci: usize, handle: u64) -> Option<&Frozen> {
        self.tables[ci].iter().find(|frozen| frozen.live && frozen.handle == handle)
    }
}

#[derive(Clone, Copy, Default)]
struct ViewUse {
    index: u32,
    record: u64,
    generation: u64,
    shows: Shows,
    texture: bool,
    stores: Option<bool>,
    unordered: bool,
    settled: bool,
}

#[derive(Clone, Copy)]
struct UsedCopy {
    owner: u64,
    address: u64,
    len: u64,
}

#[derive(Clone, Copy, Default)]
enum Shows {
    #[default]
    Itself,
    Placed(u64),
    Copied(UsedCopy),
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Confirmed {
    pub(super) record: u64,
    pub(super) owner: u64,
    pub(super) list: u64,
    pub(super) views: u32,
}

pub(super) struct ConfirmedCopies {
    entries: Box<[Confirmed; CONFIRMED]>,
    valid: [u64; CONFIRMED / 64],
}

impl Default for ConfirmedCopies {
    fn default() -> Self {
        Self { entries: Box::new([Confirmed::default(); CONFIRMED]), valid: [0; CONFIRMED / 64] }
    }
}

impl ConfirmedCopies {
    fn slot(record: u64) -> usize {
        (record.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize % CONFIRMED
    }

    #[inline(always)]
    pub(super) fn holds(&self, copy: Confirmed) -> bool {
        let at = Self::slot(copy.record);
        self.valid[at / 64] >> (at % 64) & 1 != 0 && self.entries[at] == copy
    }

    pub(super) fn note(&mut self, copy: Confirmed) {
        let at = Self::slot(copy.record);
        self.entries[at] = copy;
        self.valid[at / 64] |= 1 << (at % 64);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Nothing,
    Packet,
    Fell(Failure),
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct Key {
    pipeline: usize,
    link: [u8; 32],
    routing: [u8; 32],
}

enum StoreBinding {
    Table { slot: u8, can_store: bool },
    Root(u8),
}

struct PendingStore {
    address: u64,
    len: u64,
    binding: StoreBinding,
}

#[derive(PartialEq)]
struct Grouped<T> {
    group: u8,
    value: T,
}

#[derive(Clone, Copy, Default)]
struct Global {
    table: u32,
    published: u64,
    groups: u8,
}

#[repr(C, align(64))]
struct Point {
    block: Vec<u32>,
    record: Vec<u32>,
    key: Key,
    table_epochs: [u64; TABLES],
    other_epoch: u64,
    viewed: u64,
    globals: [Global; GLOBALS],
    revision: u64,
    arrivals: u64,
    ring_revision: Option<u64>,
    views: u32,
    asked: Stamps,
    outcome: Outcome,
    global_len: u8,
    group: u8,
    carded: u8,
    unsettled: u8,
    refusals: Option<probe::Observation>,
    heads: Vec<Head>,
    generations: Vec<u64>,
    spans: Vec<Grouped<(u64, u64)>>,
    held_tables: Vec<Grouped<HeldCopy>>,
    held_loose: Vec<HeldCopy>,
    uses: Vec<ViewUse>,
    used: Vec<u64>,
    told: Vec<u64>,
    declares: Vec<PendingStore>,
    wants: Vec<WantedCopy>,
    cards: Vec<CardCopy>,
    inline: [u32; INLINE_WORDS],
    emitted_block: Vec<u32>,
    emitted_record: Vec<u32>,
    words: Vec<u32>,
    layer: Vec<u32>,
    material_va: u64,
    banks: [u64; PcCbvBank::COUNT],
    pass_block: u64,
    pass_words: u64,
    pass_words_bytes: u32,
    layer_words: u64,
    rtas_epoch: Option<(u64, u64)>,
}

const _: () = {
    assert!(size_of::<Point>() <= 960);
    assert!(std::mem::align_of::<Point>() == 64);
    assert!(std::mem::offset_of!(Point, block) == 0);
    assert!(std::mem::offset_of!(Point, record) == 0x18);
    assert!(std::mem::offset_of!(Point, record) + size_of::<Vec<u32>>() == 0x30);
};

impl Default for Point {
    fn default() -> Self {
        Self {
            key: Key::default(),
            table_epochs: [0; TABLES],
            other_epoch: 0,
            viewed: 0,
            globals: [Global::default(); GLOBALS],
            revision: 0,
            arrivals: 0,
            ring_revision: None,
            views: 0,
            asked: Stamps::default(),
            outcome: Outcome::Nothing,
            global_len: 0,
            group: LOOSE as u8,
            carded: 0,
            unsettled: 0,
            refusals: None,
            heads: Vec::new(),
            generations: Vec::new(),
            spans: Vec::new(),
            held_tables: Vec::new(),
            held_loose: Vec::new(),
            uses: Vec::new(),
            used: Vec::new(),
            told: Vec::new(),
            declares: Vec::new(),
            wants: Vec::new(),
            cards: Vec::new(),
            inline: [0; INLINE_WORDS],
            block: Vec::new(),
            record: Vec::new(),
            emitted_block: Vec::new(),
            emitted_record: Vec::new(),
            words: Vec::new(),
            layer: Vec::new(),
            material_va: 0,
            banks: [0; PcCbvBank::COUNT],
            pass_block: 0,
            pass_words: 0,
            pass_words_bytes: 0,
            layer_words: 0,
            rtas_epoch: None,
        }
    }
}

impl Point {
    fn leave(&mut self) {
        self.outcome = Outcome::Nothing;
        self.refusals = None;
        self.ring_revision = None;
        self.wants.clear();
        self.declares.clear();
        self.used.clear();
        self.rtas_epoch = None;
        self.spans.clear();
        self.release_held();
        (self.carded, self.unsettled) = (0, 0);
        self.cards.clear();
        self.material_va = 0;
        self.pass_words_bytes = 0;
        (self.pass_block, self.pass_words, self.layer_words) = (0, 0, 0);
    }

    #[inline(always)]
    fn put(&mut self, binding: &PcPassBinding, bound: &Bound) {
        let mut word = |at: Option<PcBindingLocation>, word: u32| match at {
            Some(PcBindingLocation::InlineRoot { dword }) => self.inline[usize::from(dword)] = word,
            Some(PcBindingLocation::PassIdBlock(at)) => self.block[at.index as usize] = word,
            Some(PcBindingLocation::MaterialRow { dword }) => self.record[dword as usize] = word,
            None => {}
        };
        word(Some(binding.location), bound.id);
        word(binding.metadata.raw_bias, bound.raw_bias);
        word(binding.metadata.byte_length, bound.byte_length);
        word(binding.metadata.stride.map(PcBindingLocation::PassIdBlock), bound.stride);
        word(binding.metadata.validity_word.map(PcBindingLocation::PassIdBlock), u32::from(bound.valid));
    }

    fn renew(&mut self, pass: &Pass<'_>) {
        let meta = pass.meta;
        self.rtas_epoch = None;
        fn zeroed(words: &mut Vec<u32>, len: usize) {
            words.clear();
            words.resize(len, 0);
        }
        self.inline = [0; INLINE_WORDS];
        zeroed(&mut self.block, meta.pass_block_rows as usize * 4);
        zeroed(&mut self.record, material_dwords(meta));
        let header = meta.material.to_dwords();
        if let Some(at) = self.record.get_mut(..header.len()) {
            at.copy_from_slice(&header);
        }
        self.banks = [0; PcCbvBank::COUNT];
        (self.carded, self.unsettled) = (0, 0);
        let most = meta.bindings.len() + PcCbvBank::COUNT;
        fn emptied<T>(list: &mut Vec<T>, most: usize) {
            list.clear();
            list.reserve(most);
        }
        emptied(&mut self.spans, most);
        emptied(&mut self.held_tables, most);
        emptied(&mut self.held_loose, most);
        self.uses.resize(meta.bindings.len(), ViewUse::default());
        self.used.clear();
        self.used.resize(self.uses.len().div_ceil(64), 0);
        emptied(&mut self.told, self.used.len());
        emptied(&mut self.declares, most);
        emptied(&mut self.wants, most);
        emptied(&mut self.cards, PcCbvBank::COUNT);
    }

    fn clear_group(&mut self, group: usize) {
        self.spans.retain(|entry| entry.group != group as u8);
        if group == LOOSE {
            self.held_loose.clear();
        } else {
            self.held_tables.retain(|entry| entry.group != group as u8);
        }
        self.carded &= !(1 << group);
        self.unsettled &= !(1 << group);
    }

    #[inline]
    fn ring_stands(&mut self, pass: &Pass<'_>, dirty: u8) -> bool {
        let Some(previous) = self.ring_revision else { return true };
        let revision = crate::descriptor::ring_upload_revision();
        if revision == previous {
            return true;
        }
        let reads = &pass.meta.plan.reads;
        if self.heads.len() != reads.len() {
            return false;
        }
        let mut named = false;
        for (read, head) in reads.iter().zip(&self.heads) {
            if dirty >> table_group(read.table_slot) & 1 != 0 || !head.names_ring() {
                continue;
            }
            if !head.ring_live(pass.pc) {
                return false;
            }
            named = true;
        }
        self.ring_revision = named.then_some(revision);
        true
    }

    #[inline]
    fn note_ring(&mut self, reads: std::ops::Range<usize>) {
        if self.ring_revision.is_none() && self.heads[reads].iter().any(|head| head.names_ring()) {
            self.ring_revision = Some(crate::descriptor::ring_upload_revision());
        }
    }

    #[inline]
    fn spans_hold(&self, rec: &PcRecorder) -> bool {
        self.spans.iter().all(|entry| {
            let (address, len) = entry.value;
            rec.fed_spans.iter().flatten().any(|span| span.holds(address, len))
        })
    }

    fn globals_stand(&self) -> bool {
        self.globals[..usize::from(self.global_len)].iter().all(|global| {
            crate::tablefill::snapshot(global.table).is_some_and(|now| now.published == global.published)
        })
    }

    #[inline(always)]
    pub(super) fn note_generation(&mut self, read: usize, generation: u64) {
        if let Some(slot) = self.generations.get_mut(read) {
            *slot = generation;
        }
    }

    #[inline(always)]
    pub(super) fn generation_matches(&self, read: usize, generation: u64) -> bool {
        self.generations.get(read).copied() == Some(generation)
    }

    #[inline(always)]
    pub(super) fn capture_snapshot(
        &mut self, published: &PublishedViews, index: u32, record: u64, capture: Capture,
    ) -> Result<Option<Fact>, Failure> {
        match capture {
            Capture::None => Ok(published.get(index, record)),
            Capture::Own(read) => match published.snapshot(index, record) {
                PublishedSnapshot::Ready(fact, generation) => {
                    self.note_generation(read as usize, generation);
                    Ok(Some(fact))
                }
                PublishedSnapshot::Missing(generation) => {
                    self.note_generation(read as usize, generation);
                    Ok(None)
                }
                PublishedSnapshot::Raced => Err(Site::Recheck.into()),
            },
            Capture::Alias(read) => match published.snapshot(index, record) {
                PublishedSnapshot::Ready(fact, generation) => {
                    if !self.generation_matches(read as usize, generation) {
                        return Err(Site::Recheck.into());
                    }
                    Ok(Some(fact))
                }
                PublishedSnapshot::Missing(generation) => {
                    if !self.generation_matches(read as usize, generation) {
                        return Err(Site::Recheck.into());
                    }
                    Ok(None)
                }
                PublishedSnapshot::Raced => Err(Site::Recheck.into()),
            },
        }
    }

    #[inline(never)]
    fn heads_stand(&self, pass: &Pass<'_>, dirty: u8) -> bool {
        let reads = &pass.meta.plan.reads;
        debug_assert_eq!(self.heads.len(), reads.len());
        debug_assert_eq!(self.generations.len(), reads.len());
        if self.heads.len() != reads.len() || self.generations.len() != reads.len() {
            return false;
        }
        let published = pass.pc.published();
        reads.iter().zip(&self.heads).zip(&self.generations).all(|((read, head), &generation)| {
            let Some(index) = head.index().filter(|_| dirty >> table_group(read.table_slot) & 1 == 0) else { return true };
            if generation == UNCAPTURED {
                return false;
            }
            match published.ready_at(index, head.record, generation) {
                Some(true) => true,
                Some(false) => Head::view(crate::descriptor::read_record(pass.pc.title_handle(index))) == head.record
                    && published.checked_generation(index) == Some(generation),
                None => false,
            }
        })
    }

    fn note_span(&mut self, address: u64, len: u64) {
        let span = Grouped { group: self.group, value: (address, len) };
        if !self.spans.contains(&span) {
            self.spans.push(span);
        }
    }

    #[inline(always)]
    fn hold(&mut self, copy: HeldCopy) {
        if self.group == LOOSE as u8 {
            self.held_loose.push(copy);
        } else {
            self.held_tables.push(Grouped { group: self.group, value: copy });
        }
    }

    fn release_held(&mut self) {
        self.held_tables.clear();
        self.held_loose.clear();
    }

    #[inline(always)]
    fn ask_held(&self, pass: &Pass<'_>, slots: &mut ListSlots, stale: u8) {
        for held in &self.held_tables {
            held.value.ask(pass, slots, stale & (1 << held.group) != 0);
        }
        for held in &self.held_loose {
            held.ask(pass, slots, stale & (1 << LOOSE) != 0);
        }
    }

    fn note_use(&mut self, at: usize, used: ViewUse) {
        self.uses[at] = used;
        self.used[at / 64] |= 1 << (at % 64);
    }

    fn uses<'a>(uses: &'a [ViewUse], used: &'a [u64]) -> impl Iterator<Item = (usize, &'a ViewUse)> {
        used.iter().copied().enumerate().flat_map(move |(word, mut left)| {
            std::iter::from_fn(move || {
                if left == 0 {
                    return None;
                }
                let at = word * 64 + left.trailing_zeros() as usize;
                left &= left - 1;
                Some((at, &uses[at]))
            })
        })
    }
}

struct Pages {
    page: Option<EmitPage>,
    room: u32,
    used: u32,
    small: u32,
}

impl Default for Pages {
    fn default() -> Self {
        Self { page: None, room: PAGE_DWORDS[0], used: 0, small: 0 }
    }
}

impl Pages {
    fn open(&mut self, list: &HostList, pc: &IdentityHeap, least: u32) -> bool {
        self.turn();
        let least = least.next_power_of_two().max(PAGE_DWORDS[0]);
        let mut dwords = self.room.max(least);
        let (room, page) = loop {
            if let Some(opened) = pc.records().reserve_list(dwords) {
                break opened;
            }
            if dwords == least {
                return false;
            }
            dwords /= 2;
        };
        list.hold(Box::new(room));
        self.page = Some(page);
        true
    }

    fn grow(&mut self, tally: &mut Tally, pass: &Pass<'_>, dwords: u32) -> bool {
        tally.add(Count::EmitPageExhaustions, 1);
        self.room = (self.room * 2).min(PAGE_DWORDS[1]);
        self.open(pass.list, pass.pc, dwords + 2 * crate::pc_bindless::emit::CBV_DWORDS)
    }

    fn reserve(&mut self, tally: &mut Tally, pass: &Pass<'_>, dwords: u32) -> Result<(), Fallback> {
        let held = self.page.as_ref().is_some_and(|page| page.left() >= dwords);
        (held || self.grow(tally, pass, dwords)).then_some(()).ok_or(Fallback::CapPage)
    }

    fn turn(&mut self) {
        self.used += self.page.take().map_or(0, |page| page.used());
    }

    fn close(&mut self) {
        self.turn();
        let used = std::mem::take(&mut self.used);
        if used == 0 {
            return;
        }
        let wanted = (used + used / 4).next_power_of_two().clamp(PAGE_DWORDS[0], PAGE_DWORDS[1]);
        self.small = if wanted < self.room { self.small + 1 } else { 0 };
        if wanted > self.room {
            self.room = wanted;
        } else if self.small == SMALL_LISTS {
            (self.room, self.small) = (self.room / 2, 0);
        }
    }

    fn take<T>(
        &mut self, tally: &mut Tally, pass: &Pass<'_>, dwords: u32, take: impl Fn(&mut EmitPage) -> Option<T>,
    ) -> Result<(T, &EmitPage), Fallback> {
        let mut taken = self.page.as_mut().and_then(&take);
        if taken.is_none() && self.grow(tally, pass, dwords) {
            taken = self.page.as_mut().and_then(&take);
        }
        Ok((taken.ok_or(Fallback::CapPage)?, self.page.as_ref().ok_or(Fallback::CapPage)?))
    }

    unsafe fn constants(
        &mut self, tally: &mut Tally, pass: &Pass<'_>, from: *const u8, bytes: usize, dwords: u32,
    ) -> Result<u64, Fallback> {
        let ((start, gpu), page) = self.take(tally, pass, dwords, |page| page.take_cbv(dwords))?;
        unsafe { page.fill_cbv(start, from, bytes, dwords) };
        tally.add(Count::CbvSpans, 1);
        Ok(gpu)
    }

    fn constants_at_close(
        &mut self, tally: &mut Tally, pass: &Pass<'_>, address: u64, bytes: usize, dwords: u32,
    ) -> Result<u64, Fallback> {
        let ((start, gpu), page) = self.take(tally, pass, dwords, |page| page.take_cbv(dwords))?;
        let to = unsafe { page.clear_past(start, bytes, dwords) };
        pass.list.defer_fill(to, address as *const u8, bytes, crate::host::StepFrom::FillTable);
        if crate::perf_flags::pc_material_verify() {
            let from = crate::pieces::readable(address, bytes as u64, crate::pieces::Reader::Constants);
            crate::safecopy::copy_known(from as *const u8, to, bytes);
        }
        tally.add(Count::CbvSpans, 1);
        Ok(gpu)
    }

    fn words(
        &mut self, tally: &mut Tally, pass: &Pass<'_>, words: &[u32], bytes: u32,
    ) -> Result<u64, Fallback> {
        let dwords = (words.len() as u32).max(bytes.div_ceil(4));
        unsafe { self.constants(tally, pass, words.as_ptr().cast(), size_of_val(words), dwords) }
    }
}

use larp_shader_abi::pc::{PC_STATIC_VIEW_BUCKETS, PC_STATIC_VIEW_COUNT, PC_STATIC_VIEW_SRVS};

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct StaticSource {
    pub(super) index: u32,
    pub(super) record: u64,
    pub(super) generation: u64,
}

pub(super) type StaticTables = [Option<StaticTable>; PC_STATIC_VIEW_BUCKETS];

pub(super) struct StaticTable {
    key: [u8; 32],
    sources: [StaticSource; PC_STATIC_VIEW_COUNT],
    start: u32,
}

impl StaticTable {
    fn source(pass: &Pass<'_>, head: Head, kind: ViewKind, raw_bounds: Option<[u32; 2]>) -> Option<StaticSource> {
        if head.slot.is_some() {
            return None;
        }
        if head.record == 0 {
            return Some(StaticSource::default());
        }
        let index = head.index()?;
        let (fact, generation) = pass.pc.published().versioned(index, head.record)?;
        if fact.has(Fact::NULL | Fact::ENDED) {
            return Some(StaticSource::default());
        }
        let is_buffer = kind.shape() == crate::pc_bindless::ViewShape::Buffer;
        if fact.has(Fact::HALVED | Fact::CONSTANT | Fact::COUNTED | Fact::UNSIZED)
            || fact.has(Fact::UNORDERED) != kind.is_uav() || fact.has(Fact::BUFFER) != is_buffer
            || raw_bounds.is_some_and(|[bias, length]| {
                fact.has(Fact::TYPED) || pass.pc.shift(index) != bias || fact.byte_length != length
            })
            || fact.has(Fact::PLACED) && !pass.host.placed_fresh(index, fact.address)
        {
            return None;
        }
        Some(StaticSource { index, record: head.record, generation })
    }

    pub(super) fn raw_source(pass: &Pass<'_>, head: Head, [id, bias, length]: [u32; 3]) -> Option<StaticSource> {
        let kind = ViewKind::RawBuffer;
        if id == pass.pc.pool().nulls().null(kind) {
            return Some(StaticSource::default());
        }
        if pass.pc.holds(id) {
            return (head.index() == Some(id)).then(|| Self::source(pass, head, kind, Some([bias, length]))).flatten();
        }
        Some(StaticSource { index: id, ..StaticSource::default() })
    }

    fn fill(
        plan: &crate::pipeline::pc_root::PcStaticTablePlan,
        start: u32,
        mut copy: impl FnMut(usize, u32, Option<usize>, ViewKind) -> Option<()>,
    ) -> Option<()> {
        for (nth, route) in plan.slots.iter().enumerate() {
            let (binding, kind) = match route {
                Some((at, kind)) => (Some(*at), *kind),
                None if (nth as u32) < PC_STATIC_VIEW_SRVS => (None, ViewKind::Tex2D),
                None => (None, ViewKind::UavTex2D),
            };
            copy(nth, start + nth as u32, binding, kind)?;
        }
        Some(())
    }

    fn copy(pass: &Pass<'_>, dst: u32, source: StaticSource, kind: ViewKind) -> Option<()> {
        let StaticSource { index, record, generation } = source;
        if kind == ViewKind::RawBuffer && record == 0 && index != 0 {
            return pass.pc.copy_raw_to_static(dst, index);
        }
        pass.host.copy_static_view(pass.list, dst, (record != 0).then_some((index, record, generation)), kind)
    }

    fn pack(cache: &mut StaticTables, pass: &Pass<'_>, heads: &[Head], raw: impl Fn(usize) -> [u32; 3]) -> Result<u32, Failure> {
        let Some(plan) = &pass.meta.plan.static_table else { return Ok(0) };
        for _ in 0..8 {
            match Self::try_pack(cache, pass, plan, heads, &raw) {
                Err(why) if why == Site::Recheck.into() => std::hint::spin_loop(),
                result => return result,
            }
        }
        Err(Site::Recheck.into())
    }

    fn try_pack(
        cache: &mut StaticTables, pass: &Pass<'_>,
        plan: &crate::pipeline::pc_root::PcStaticTablePlan, heads: &[Head], raw: &impl Fn(usize) -> [u32; 3],
    ) -> Result<u32, Failure> {
        let key = pass.meta.routing_digest;
        let published = pass.pc.published();
        let revision = published.revision();
        let mut sources = [StaticSource::default(); PC_STATIC_VIEW_COUNT];
        let resolved = plan.slots.iter().zip(&mut sources).all(|(route, source)| {
            let Some((at, kind)) = *route else { return true };
            let read = pass.meta.plan.binding_reads[at] as usize;
            let found = heads.get(read).and_then(|&head| {
                if kind == ViewKind::RawBuffer {
                    Self::raw_source(pass, head, raw(at))
                } else {
                    Self::source(pass, head, kind, None)
                }
            });
            let Some(found) = found else { return false };
            *source = found;
            true
        });
        if revision != published.revision() {
            return Err(Site::Recheck.into());
        }
        if !resolved {
            return Err(Site::NoTitleIndex.into());
        }
        if let Some(made) = cache.iter().flatten().find(|made| made.key == key && made.sources == sources) {
            return Ok(made.start);
        }
        let slice = pass.pc.alloc_static_slice().ok_or(Fallback::CapPage)?;
        let start = slice.start();
        Self::fill(plan, start, |nth, dst, _, kind| Self::copy(pass, dst, sources[nth], kind)).ok_or(Site::Recheck)?;
        #[cfg(test)]
        if broken(Break::StaticRevisionOnce) {
            BREAK.set(Break::None);
            published.touch();
        }
        if revision != published.revision() {
            return Err(Site::Recheck.into());
        }
        pass.list.hold(Box::new(slice));
        let at = cache.iter().position(|slot| slot.as_ref().is_none_or(|made| made.key == key)).unwrap_or(0);
        cache[at] = Some(StaticTable { key, sources, start });
        Ok(start)
    }
}

pub(super) fn pack_legacy_static_table(rec: &mut PcRecorder, pass: &Pass<'_>, row: &Row) -> Result<u32, PackError> {
    let raw = |at: usize| binding_raw(&row.inline, &row.block, &row.record, &pass.meta.bindings[at]);
    match StaticTable::pack(&mut rec.static_tables, pass, &rec.heads, raw) {
        Ok(start) => return Ok(start),
        Err(why) if why.reason == Fallback::CapPage => return Err(PackError::StaticSlice),
        Err(_) => {}
    }
    let plan = pass.meta.plan.static_table.as_deref().ok_or(PackError::StaticSlice)?;
    let slice = pass.pc.alloc_static_slice().ok_or(PackError::StaticSlice)?;
    let start = slice.start();
    StaticTable::fill(plan, start, |_, dst, binding, kind| {
        let Some(at) = binding else { return StaticTable::copy(pass, dst, StaticSource::default(), kind) };
        let read = pass.meta.plan.binding_reads[at] as usize;
        let head = *rec.heads.get(read)?;
        let raw_bounds = if kind == ViewKind::RawBuffer {
            let words @ [id, bias, length] = raw(at);
            if !pass.pc.holds(id) {
                return StaticTable::copy(pass, dst, StaticTable::raw_source(pass, head, words)?, kind);
            }
            if head.index() == Some(id)
                && let Some(view) = head.resolve()
                && pass.host.copy_legacy_static_raw(pass.list, dst, (id, head.record), &view, [bias, length]).is_some()
            {
                return Some(());
            }
            Some([bias, length])
        } else {
            if let Some(source) = StaticTable::source(pass, head, kind, None)
                && StaticTable::copy(pass, dst, source, kind).is_some()
            {
                return Some(());
            }
            None
        };

        let head = head.viewed();
        let view = match head.resolve() {
            Some(view @ (View::Shader(..) | View::Placed(false, ..))) if !kind.is_uav() => view,
            Some(view @ (View::Unordered(..) | View::Placed(true, ..))) if kind.is_uav() => view,
            _ => return StaticTable::copy(pass, dst, StaticSource::default(), kind),
        };
        let binding = &pass.meta.bindings[at];
        let twin = (binding.key.shape == PcResourceShape::BufferTyped && binding.key.comp_type == PcComponentType::U32)
            .then(|| crate::halves::twin(&view)).flatten();
        let source = pass.meta.routes[at].0;
        let writes = kind.is_uav() && pass.stores_to(source, binding.key.array_element).unwrap_or_else(|| STORES.get());
        let backing = PcRecorder::backing(&mut rec.backings, rec.stamps.views, head.record, &view, writes);
        let copy = backing.as_ref().map(|(copy, ..)| &***copy);
        pass.pc.make_static_view(pass.list, &mut rec.slots, dst, kind, twin.as_ref().unwrap_or(&view), copy, raw_bounds).then_some(())
    }).ok_or(PackError::StaticSlice)?;
    pass.list.hold(Box::new(slice));
    Ok(start)
}

fn binding_raw(inline: &[u32], block: &[u32], record: &[u32], binding: &PcPassBinding) -> [u32; 3] {
    let word = |at| match at {
        Some(PcBindingLocation::InlineRoot { dword }) => inline[usize::from(dword)],
        Some(PcBindingLocation::PassIdBlock(at)) => block[at.index as usize],
        Some(PcBindingLocation::MaterialRow { dword }) => record[dword as usize],
        None => 0,
    };
    [word(Some(binding.location)), word(binding.metadata.raw_bias), word(binding.metadata.byte_length)]
}

#[derive(Default)]
pub(crate) struct NativeState {
    list: u64,
    heap: usize,
    points: [Option<Box<Point>>; 2],
    dense: Option<DenseUses>,
    confirmed: ConfirmedCopies,
    stamps: Stamps,
    scratch: Option<Box<Point>>,
    pages: Pages,
    fills: Fills,
    stores: Option<Arc<ListWrites>>,
    indirect: bool,
    mesh_parts: Vec<mesh::RunPart>,
    // Rebuilt for each packet. Keep transient copies out of the reusable Point.
    inline_cards: Vec<InlineCard>,
    checked: u64,
    tally: Tally,
    early_probes: [Option<probe::Early>; 2],
}

impl Drop for NativeState {
    fn drop(&mut self) {
        self.tally.flush();
    }
}

struct LiveHold(#[allow(dead_code)] crate::pc_bindless::LiveList);

pub(crate) fn native_view_tracker() -> &'static crate::pc_bindless::LiveTracker {
    static TRACKER: std::sync::OnceLock<crate::pc_bindless::LiveTracker> = std::sync::OnceLock::new();
    TRACKER.get_or_init(crate::pc_bindless::LiveTracker::new)
}

pub(crate) fn native_free_ticket() -> u64 {
    let ticket = native_view_tracker().retire_serial();
    if ticket != 0 {
        crate::pc_bindless::emit::note_ticketed();
    }
    ticket
}

pub(crate) fn native_free_horizon() -> u64 {
    native_view_tracker().horizon(&crate::pc_bindless::QueueFences::NONE)
}

fn declares_stores(used: &ViewUse) -> bool {
    used.unordered && used.stores.unwrap_or_else(|| STORES.get())
}

impl NativeState {
    fn verify_due(&self) -> bool {
        let stride = crate::perf_flags::pc_material_verify_stride();
        stride != 0 && self.checked.is_multiple_of(stride)
    }

    fn enter(&mut self, list: &HostList, pc: &IdentityHeap, stamps: Stamps) -> bool {
        let heap = pc.heap.as_raw() as usize;
        let old = std::mem::replace(&mut self.stamps, stamps);
        if (self.list, self.heap) == (list.id(), heap) && self.pages.page.is_some()
            && stamps.views >= old.views && stamps.refreshes >= old.refreshes && stamps.textures >= old.textures
        {
            return true;
        }
        self.leave_list();
        (self.list, self.heap) = (list.id(), heap);
        for point in &mut self.points {
            let point = point.get_or_insert_default();
            if point.generations.capacity() < INITIAL_READS {
                point.generations.reserve(INITIAL_READS);
            }
        }
        if self.dense.as_ref().is_none_or(|dense| dense.views() < pc.title_records() as usize) {
            self.dense = Some(DenseUses::new(pc.title_records()));
        }
        list.hold(Box::new(LiveHold(native_view_tracker().begin())));
        if crate::heapfeed::p3::records_gpu_writes() {
            self.open_stores(list);
        }
        self.pages.open(list, pc, 0)
    }

    fn open_stores(&mut self, list: &HostList) {
        let (writes, listed) = crate::heapfeed::p3::list_writes();
        list.after_signal(move |fence| listed.submitted(fence));
        self.stores = Some(writes);
    }

    fn declare_store(&mut self, list: &HostList, pipeline: &str, store: PendingStore) -> Result<(), Fallback> {
        let PendingStore { address, len, binding } = store;
        match binding {
            StoreBinding::Table { slot, can_store } => {
                let site = ConstantStoreSite::TableUav { writer: StoreWriter { pipeline, can_store }, slot };
                let is_whole_heap = heapfeed::card_buffer_ref().is_some_and(|(_, start, bytes)| (start, bytes) == (address, len));
                heapfeed::note_bounded_constant_store(site, address, len, is_whole_heap);
            }
            StoreBinding::Root(slot) => {
                let site = ConstantStoreSite::RootUav { pipeline, slot };
                if len != 0 {
                    heapfeed::note_bounded_constant_store(site, address, len, false);
                } else if let Some((_, start, bytes)) = heapfeed::card_buffer_ref() {
                    heapfeed::note_root_constant_store(site, address, (start, start + bytes));
                }
            }
        }
        if len == 0 || !heapfeed::p3::records_gpu_writes() {
            return Ok(());
        }
        let end = address.checked_add(len).ok_or(Fallback::P3Store)?;
        let (from, to) = (address as usize, end as usize);
        self.tally.add(Count::StoreSpans, 1);
        if self.stores.as_ref().is_some_and(|stores| stores.declare(from, to)) {
            return Ok(());
        }
        self.open_stores(list);
        self.stores.as_ref().is_some_and(|stores| stores.declare(from, to)).then_some(()).ok_or(Fallback::P3Store)
    }

    pub(crate) fn leave_list(&mut self) {
        self.list = 0;
        self.stores = None;
        self.pages.close();
        self.inline_cards.clear();
        self.confirmed.valid.fill(0);
        if let Some(dense) = &mut self.dense {
            let cleared = dense.leave();
            self.tally.add(Count::DenseLeaves, 1);
            self.tally.add(Count::DenseLateClears, u64::from(cleared));
        }
        self.points.iter_mut().flatten().for_each(|point| point.leave());
        self.tally.flush();
    }
}

#[cfg(test)]
#[test]
fn a_table_store_is_an_alias_only_over_the_whole_fed_heap() {
    crate::cardmem::isolated_gpu_test(concat!(module_path!(), "::a_table_store_is_an_alias_only_over_the_whole_fed_heap"), None, || {
        use crate::descriptor::host::rig::{TITLE_BUFFER_BYTES, title_buffer};
        let _tracking = heapfeed::p3::TestScope::enter(heapfeed::p3::Mode::Off);
        let fed = title_buffer(2);
        assert!(heapfeed::fill(&Shadow::fed_copy_for_test(fed, TITLE_BUFFER_BYTES).unwrap()));
        let pool = fed + 0x1000;
        heapfeed::publish_material_cpu_constants((pool, pool + 0x100));
        let list = crate::host::host().unwrap().new_list().unwrap();
        let mut native = NativeState::default();
        let mut declare = |address, len| {
            let store = PendingStore { address, len, binding: StoreBinding::Table { slot: 0, can_store: true } };
            native.declare_store(&list, "[compute 1c4b3c0547e3e6fa]", store).unwrap();
            (heapfeed::certified_alias_views(), heapfeed::certified_store_overlaps(), heapfeed::pool_decertified_mask())
        };
        assert_eq!(declare(fed, TITLE_BUFFER_BYTES), (1, 0, 0));
        assert_eq!(declare(pool, 0x100), (1, 1, 2), "covering the only pool published is not covering the heap");
        list.close();
        list.release();
    });
}

#[cfg(test)]
#[test]
fn mesh_g0_declare_store_decertifies_only_the_overlapped_pool() {
    crate::cardmem::isolated_gpu_test(concat!(module_path!(), "::mesh_g0_declare_store_decertifies_only_the_overlapped_pool"), None, || {
        let _tracking = heapfeed::p3::TestScope::enter(heapfeed::p3::Mode::Off);
        let [transient, material] = heapfeed::test_cpu_constant_pools(0x7fff_fedc_0000);
        let list = crate::host::host().unwrap().new_list().unwrap();
        let mut native = NativeState::default();
        for (address, len) in [(material - 8, 8), (material + 0x100, 8), (material + 8, 0), (material - 8, 16)] {
            let store = PendingStore { address, len, binding: StoreBinding::Table { slot: 3, can_store: true } };
            native.declare_store(&list, "test cs", store).unwrap();
        }
        assert_eq!(heapfeed::certified_alias_views(), 0);
        assert_eq!(heapfeed::certified_store_overlaps(), 1);
        assert_eq!(heapfeed::pool_decertified_mask(), 2);
        assert!(heapfeed::cpu_constants(transient, 0x100));
        assert!(!heapfeed::cpu_constants(material, 0x100));
        heapfeed::publish_material_cpu_constants((material, material + 0x100));
        assert!(!heapfeed::cpu_constants(material, 0x100));
        list.close();
        list.release();
    });
}

enum Rows<'a> {
    Unset,
    Frozen(&'a Frozen),
    Producer(&'a [DrawRow]),
    Global(crate::tablefill::Snapshot, u64),
    Title(u64),
}

impl State {
    fn native_pipeline_is_pc(&self) -> bool {
        #[cfg(test)]
        let bound = BOUND.get().or_else(|| crate::pipeline::host_pipeline(self.pipeline as This));
        #[cfg(not(test))]
        let bound = crate::pipeline::host_pipeline(self.pipeline as This);
        bound.is_some_and(|pipeline| pipeline.pc_meta().is_some())
    }

    pub(crate) unsafe fn native_flush(&mut self, words: &[usize; FLUSH_WORDS]) -> u8 {
        if !self.native_pipeline_is_pc() {
            return EMIT_REFUSED;
        }
        let Some((_, pc)) = self.pc_heap() else { return EMIT_REFUSED };
        let compute = words[0] & COMPUTE != 0;
        let ci = usize::from(compute);
        let verify = crate::perf_flags::pc_material_verify();
        let source = Source::of(words, pc);
        let mut frozen = self.frozen.take().unwrap_or_default();
        let tables = words[TABLES_AT..RUNS_AT].as_chunks::<4>().0;
        let mut filled = 0;
        for (at, &[head, layout, handle, space]) in tables.iter().enumerate() {
            if head >> 8 != TABLE_FILLED {
                continue;
            }
            let root = (head & 0xFF) as u32;
            let slot = root as usize;
            let roots = self.roots_raw(compute);
            let handle = handle as u64;
            let table = &frozen.tables[ci][at];
            let old = table.handle;
            if table.live {
                let bound_elsewhere = roots.iter().enumerate().any(|(i, bound)| i != slot && *bound == Root::Table(old));
                let kept_elsewhere = tables.iter().any(|&[head, _, handle, _]| {
                    matches!(head >> 8, TABLE_KEPT | TABLE_PERSISTENT) && handle as u64 == old
                });
                if (bound_elsewhere || kept_elsewhere) && table.write() {
                    frozen.written.set(frozen.written.get() + 1);
                }
                frozen.move_aliases(compute, roots, slot, old);
            }
            frozen.move_aliases(compute, roots, slot, handle);
            let table = &mut frozen.tables[ci][at];
            filled += unsafe { table.fill(&source, layout) };
            (table.live, table.paired, table.root) = (true, verify, root);
            (table.handle, table.space, table.layout) = (handle, space as u64, layout as u64);
            table.unwritten.set(!verify);
            frozen.owed[ci].set(!verify || frozen.owed[ci].get());
            frozen.table_moved(compute, slot);
        }
        self.frozen = Some(frozen);
        let native = self.native.get_or_insert_default();
        native.tally.add(Count::StagedFlushes, 1);
        native.tally.add(Count::SlotReads, filled as u64);
        if verify {
            return EMIT_VERIFIED;
        }
        for &[head, layout, handle, _] in tables {
            let (root, mode) = ((head & 0xFF) as u32, head >> 8);
            match mode {
                TABLE_KEPT | TABLE_PERSISTENT => self.set_table_noted(compute, root, handle as u64, None),
                TABLE_FILLED => self.set_table_staged(compute, root, handle as u64, layout as u64),
                _ => {}
            }
        }
        let run = |at: usize| (words[RUNS_AT + 3 * at] as u32, words[RUNS_AT + 3 * at + 1], words[RUNS_AT + 3 * at + 2]);
        unsafe { self.set_root_runs(compute, &[run(0), run(1), run(2)]) };
        EMIT_STAGED
    }

    fn set_table_staged(&mut self, compute: bool, slot: u32, handle: u64, layout: u64) {
        self.bind_table(compute, slot, handle, Some(layout));
    }

    pub(crate) unsafe fn set_root_runs(&mut self, compute: bool, runs: &[(u32, usize, usize); 3]) {
        for (kind, &(first, values, count)) in runs[..2].iter().enumerate() {
            for i in 0..count {
                let slot = first + i as u32;
                let address = unsafe { (values as *const u64).add(i).read_unaligned() };
                let size = crate::list::root_view_size(compute, kind == 1, slot, address);
                self.set_view(compute, slot, address, size);
            }
        }
        let (slot, words, count) = runs[2];
        if count != 0 {
            let values = unsafe { std::slice::from_raw_parts(words as *const u32, count) };
            self.set_constants(compute, slot, values, 0);
        }
    }

    pub(crate) fn native_indirect(&mut self, indirect: bool) {
        if indirect && crate::pc_bindless::native_emit() {
            self.native.get_or_insert_default().indirect = true;
        } else if let Some(native) = self.native.as_deref_mut() {
            native.indirect = false;
        }
    }

    fn native_rows(&self, compute: bool, slot: u8) -> Result<Rows<'_>, Fallback> {
        let at = usize::from(slot);
        let Some(&Root::Table(table)) = self.roots_raw(compute).get(at).filter(|root| **root != Root::Table(0)) else {
            return Ok(Rows::Unset);
        };
        let ci = usize::from(compute);
        if let Some(frozen) = self.frozen.as_deref().and_then(|frozen| frozen.at(ci, table)) {
            return Ok(Rows::Frozen(frozen));
        }
        match self.table_slots[ci].get(at).map(|slot| slot.described) {
            Some(Described::Transient(_)) => Ok(Rows::Title(table)),
            Some(Described::Persistent(global)) => {
                crate::tablefill::snapshot(global).map(|now| Rows::Global(now, table)).ok_or(Fallback::GlobalUncertified)
            }
            _ => Err(Fallback::GlobalUncertified),
        }
    }

    fn read_native_heads(
        &self, heads: &mut [Head], pass: &Pass<'_>, reads: &[crate::pipeline::pc_root::PcTableRead],
        producer: Option<Producer<'_>>, mut global: impl FnMut(u8, u32, u64) -> Result<(), Fallback>,
    ) -> Result<(), Fallback> {
        let mut last = None;
        for (head, read) in heads.iter_mut().zip(reads) {
            let rows = match last {
                Some((slot, ref rows)) if slot == read.table_slot => rows,
                _ => {
                    let rows = match producer {
                        Some(source) => source.rows(self, read.table_slot)?,
                        None => self.native_rows(pass.compute, read.table_slot)?,
                    };
                    &last.insert((read.table_slot, rows)).1
                }
            };
            let offset = u64::from(read.entry) * TITLE_RECORD_BYTES;
            let (at, record) = match *rows {
                Rows::Unset => {
                    *head = Head::default();
                    continue;
                }
                Rows::Producer(rows) => {
                    let row = rows.get(read.entry as usize).copied().filter(|r| r[0] != UNNAMED_ROW).unwrap_or_default();
                    *head = Head::of_row(pass.pc, 0, row);
                    continue;
                }
                Rows::Frozen(frozen) => (frozen.handle + offset, frozen.row(read.entry).ok_or(Fallback::Unlinked)?),
                Rows::Global(now, table) => (table + offset, now.row(read.entry).ok_or(Fallback::Unlinked)?),
                Rows::Title(table) => {
                    let at = table + offset;
                    (at, crate::descriptor::read_filled_record(at))
                }
            };
            *head = Head::of_row(pass.pc, at, record);
            if let Rows::Global(now, _) = *rows {
                let slot = usize::from(read.table_slot);
                if let Some(Described::Persistent(at)) =
                    self.table_slots[usize::from(pass.compute)].get(slot).map(|slot| slot.described)
                {
                    global(read.table_slot, at, now.published)?;
                }
                if !now.stands() {
                    return Err(Fallback::GlobalUncertified);
                }
            }
        }
        Ok(())
    }

    fn native_heads(
        &self, heads: &mut Vec<Head>, pass: &Pass<'_>, producer: Option<Producer<'_>>,
        global: impl FnMut(u8, u32, u64) -> Result<(), Fallback>,
    ) -> Result<(), Fallback> {
        heads.resize(pass.meta.plan.reads.len(), Head::default());
        self.read_native_heads(heads, pass, &pass.meta.plan.reads, producer, global)?;
        #[cfg(all(test, feature = "runtime-shader-compiler"))]
        if let Break::SwapSlots(one, other) = BREAK.get()
            && one.max(other) < heads.len()
        {
            heads.swap(one, other);
        }
        Ok(())
    }

    pub(super) fn pack_native(&mut self, rec: &mut PcRecorder, pass: &Pass<'_>) -> Option<Result<Packet, PackError>> {
        if !crate::pc_bindless::native_emit() {
            return None;
        }
        let mut native = self.native.take().unwrap_or_default();
        let ci = usize::from(pass.compute);
        native.tally.add(Count::TablesWritten, self.frozen.get_or_insert_default().written.take());
        let packed = match self.pack_entered(&mut native, rec, pass) {
            Ok(packet) => Some(Ok(packet)),
            Err(why) => {
                native.tally.fell(why.reason);
                native.tally.add(Count::LegacyPacks, 1);
                let owed = self.frozen.as_deref().is_some_and(|frozen| frozen.owed[ci].get());
                let staged = owed && self.native_heads(&mut rec.heads, pass, None, |_, _, _| Ok(())).is_ok();
                let packed = staged.then(|| self.pack_heads(rec, pass));
                native.tally.add(Count::StrandedDraws, u64::from(matches!(packed, Some(Err(_)))));
                packed
            }
        };
        self.native = Some(native);
        packed
    }

    fn pack_entered(
        &mut self, native: &mut NativeState, rec: &mut PcRecorder, pass: &Pass<'_>,
    ) -> Result<Packet, Failure> {
        #[cfg(all(test, feature = "runtime-shader-compiler"))]
        if broken(Break::StaticRefusal) {
            return Err(Fallback::CapPage.into());
        }
        #[cfg(test)]
        if broken(Break::MissingStaticSlice) {
            return Err(Fallback::CapPage.into());
        }
        let ci = usize::from(pass.compute);
        let refused = if pass.pipeline.uber.is_some() {
            Some(Fallback::UnsupportedRoute)
        } else if let Some(why) = *pass.pipeline.native_refusal.get_or_init(|| refusal(pass.meta)) {
            Some(why)
        } else if !native.enter(pass.list, pass.pc, rec.stamps) {
            native.tally.add(Count::EmitPageExhaustions, 1);
            Some(Fallback::CapPage)
        } else if native.points[ci].is_none() {
            Some(Fallback::CapOther)
        } else {
            None
        };
        if let Some(why) = refused {
            let failure = if why == Fallback::Shape { Site::MissingRoute.into() } else { why.into() };
            if crate::perf_flags::pc_native_telemetry() {
                self.probe_early(native, rec, pass, failure);
            }
            return Err(failure);
        }
        let mut point = native.points[ci].take().expect("native entry set up point");
        let packed = self.pack_point(native, &mut point, rec, pass, None);
        native.points[ci] = Some(point);
        packed
    }

    fn pack_point(
        &mut self, native: &mut NativeState, point: &mut Point, rec: &mut PcRecorder, pass: &Pass<'_>,
        producer: Option<Producer<'_>>,
    ) -> Result<Packet, Failure> {
        let ci = usize::from(pass.compute);
        let key = Key {
            pipeline: std::ptr::from_ref(pass.pipeline) as usize,
            link: pass.meta.link_hash,
            routing: pass.meta.routing_digest,
        };
        let (epochs, other, viewed) = self.frozen.as_deref().map_or(([0; TABLES], 0, 0), |frozen| {
            (frozen.table_epochs[ci], frozen.other_epoch[ci], frozen.viewed[ci])
        });
        let published = pass.pc.published();
        let now = (published.revision(), published.arrivals(), rec.stamps.views);
        let keyed = producer.is_none() && point.outcome != Outcome::Nothing && point.key == key;
        let changed = if !keyed || (point.table_epochs == epochs && point.other_epoch == other) {
            0
        } else {
            let mut changed = u8::from(point.other_epoch != other) << TABLES;
            for (slot, (last, now)) in point.table_epochs.into_iter().zip(epochs).enumerate() {
                changed |= u8::from(last != now) << slot;
            }
            changed
        };
        let link = &pass.pipeline.native_plan;
        #[cfg(not(test))]
        let linked = true;
        #[cfg(test)]
        let linked = pass.pipeline.pc_meta().is_some_and(|meta| std::ptr::eq(meta, pass.meta));
        let dirty = if linked { changed & link.reads_tables_mask } else { changed };
        let same = keyed && dirty == 0;
        #[cfg(test)]
        let stale = same && broken(Break::StaleGlobal);
        let steady = point.unsettled == 0 && (point.carded == 0 || point.asked == rec.stamps);
        let blocker = if dirty == 0 {
            None
        } else if dirty == link.reads_tables_mask {
            Some(Count::WholeAllTablesDirty)
        } else if dirty & ((1 << OTHER) | link.loose_tables_mask) != 0 {
            Some(Count::WholeHighOrRtas)
        } else if pass.meta.plan.static_table.is_some() {
            Some(Count::WholeStaticTable)
        } else if !linked || !link.partial || point.outcome != Outcome::Packet {
            Some(Count::WholePlanIneligible)
        } else if point.asked != rec.stamps {
            Some(Count::WholeStampsChanged)
        } else {
            None
        };
        let partial = dirty != 0 && blocker.is_none();
        let globals_stand = keyed && blocker.is_none() && point.globals_stand();
        let same = same && globals_stand;
        let stands = globals_stand
            && steady
            && point.views == now.2
            && point.ring_stands(pass, dirty)
            && match point.outcome {
                Outcome::Packet => point.spans_hold(rec),
                Outcome::Fell(why) => {
                    // An in-progress publication can finish without another invalidation.
                    why != Site::Recheck.into()
                        && !matches!(why.reason, Fallback::GlobalUncertified | Fallback::Rtas)
                        && (point.revision, point.arrivals) == (now.0, now.1)
                }
                Outcome::Nothing => false,
            };
        let moved = point.revision != now.0;
        let current = !moved || stands && point.heads_stand(pass, dirty);
        if moved && stands {
            native.tally.add(match (current, dirty) {
                (false, _) => Count::RevisionRealChange,
                (true, 0) => Count::RevisionRescuedClean,
                (true, _) => Count::RevisionRescuedPartial,
            }, 1);
        }
        let stands = stands && current;
        #[cfg(test)]
        let stands = stands || stale;
        let loose = (point.viewed != viewed && Self::native_reads_roots(pass.meta))
            || point.rtas_epoch.is_some_and(|old| moved || old != (pass.list.rt_write_epoch(), crate::rt::structure_epoch()));
        let clean = stands && !loose && dirty == 0;
        (point.table_epochs, point.other_epoch, point.viewed) = (epochs, other, viewed);
        if clean {
            point.revision = now.0;
        }
        if clean && let Outcome::Fell(why) = point.outcome {
            native.tally.add(Count::Refusal, 1);
            if let Some(refusals) = &point.refusals {
                refusals.replay(why);
            }
            return Err(why);
        }
        let mut planned = Ok(());
        let mut fresh_groups = 0;
        if !clean {
            let miss = if point.outcome == Outcome::Nothing {
                Count::ColdList
            } else if !keyed {
                Count::PipelineKey
            } else if dirty != 0 {
                Count::MovedTable
            } else if !same {
                Count::Globals
            } else if !steady {
                Count::Stamp
            } else if !current {
                Count::Revision
            } else if point.views != now.2 {
                Count::Stamp
            } else if matches!(point.outcome, Outcome::Fell(_)) {
                Count::Refusal
            } else if !stands {
                Count::ExpiredSpan
            } else {
                Count::LooseRoots
            };
            native.tally.add(miss, 1);
            native.tally.add(Count::Restages, u64::from(same && !stands));
            point.key = key;
            (point.revision, point.arrivals, point.views) = now;
            if partial && stands
                && self.plan_tables(native, point, rec, pass, dirty).is_ok()
                && (!loose || self.plan_loose(point, rec, pass).is_ok())
            {
                fresh_groups = dirty | (u8::from(loose) << LOOSE);
            } else if dirty == 0 && stands && point.outcome == Outcome::Packet {
                fresh_groups = 1 << LOOSE;
                native.tally.add(Count::LooseEmits, 1);
                planned = self.plan_loose(point, rec, pass);
            } else {
                if dirty != 0 {
                    let reason = blocker.unwrap_or(if stands { Count::WholePartialFailed } else { Count::WholeNotStanding });
                    native.tally.add(reason, 1);
                }
                fresh_groups = u8::MAX;
                planned = self.plan_whole(native, point, rec, pass, producer);
            }
        }
        native.inline_cards.clear();
        if planned.is_ok() && !pass.meta.plan.inline_sources.is_empty() {
            native.inline_cards.reserve(pass.meta.plan.inline_sources.len());
            planned = self.inline_rows(rec, pass, &point.heads, &mut point.block, &mut native.inline_cards);
        }
        let written = planned
            .and_then(|()| self.admit_native(native, point, rec, pass, fresh_groups))
            .and_then(|()| self.write_native(native, point, rec, pass, !clean, producer.is_some()));
        match written {
            Ok(()) => {
                point.outcome = if producer.is_some() { Outcome::Nothing } else { Outcome::Packet };
                let static_slice = StaticTable::pack(&mut rec.static_tables, pass, &point.heads, |at| {
                    binding_raw(&point.inline, &point.block, &point.record, &pass.meta.bindings[at])
                }).inspect_err(|_| native.tally.add(Count::Refusal, u64::from(clean)))?;
                let partial_reuse = dirty != 0 && fresh_groups != u8::MAX;
                if partial_reuse {
                    native.tally.add(Count::PartialTableReuses, 1);
                    native.tally.add(Count::PartialWithLooseReuses, u64::from(loose));
                }
                if clean && changed != 0 {
                    native.tally.add(Count::UnreadTableMoves, 1);
                }
                if pass.meta.draw_record.is_some() && crate::perf_flags::mesh_diag() {
                    let mut cbvs: ColorCbvs = [None; 4];
                    for &(bank, read) in &pass.meta.plan.table_banks {
                        if let Some(cbv) = cbvs.get_mut(bank) {
                            *cbv = table_constant(pass, point.heads[read]);
                        }
                    }
                    color_cbv_census(pass.meta, &cbvs);
                }
                Ok(self.consume_native(native, point, rec, pass, clean, static_slice))
            }
            Err(why) => {
                native.tally.add(Count::Refusal, u64::from(clean));
                if producer.is_none() {
                    self.note_refusal(native, point, rec, pass, why);
                } else {
                    point.outcome = Outcome::Nothing;
                }
                Err(why)
            }
        }
    }

    fn native_reads_roots(meta: &PcPassPipelineMeta) -> bool {
        !meta.plan.loose.is_empty()
            || meta.cbv_bank_sources.iter().any(|source| matches!(source, PcCbvBankSource::RootCbv { .. }))
    }

    fn plan_whole(
        &mut self, native: &mut NativeState, point: &mut Point, rec: &mut PcRecorder, pass: &Pass<'_>,
        producer: Option<Producer<'_>>,
    ) -> Result<(), Failure> {
        let mut heads = std::mem::take(&mut point.heads);
        point.global_len = 0;
        let read = self.native_heads(&mut heads, pass, producer, |slot, table, published| {
            Self::note_global(&mut native.tally, &mut point.globals, &mut point.global_len, slot, table, published)
        });
        point.heads = heads;
        read?;
        point.generations.clear();
        point.generations.resize(point.heads.len(), UNCAPTURED);
        point.ring_revision = None;
        point.note_ring(0..point.heads.len());
        let meta = pass.meta;
        let link = &pass.pipeline.native_plan;
        #[cfg(not(test))]
        let linked = true;
        #[cfg(test)]
        let linked = pass.pipeline.pc_meta().is_some_and(|linked| std::ptr::eq(linked, meta));
        point.renew(pass);
        for (at, binding) in meta.bindings.iter().enumerate() {
            let read = meta.plan.binding_reads[at];
            if read == PcPackPlan::NO_READ {
                continue;
            }
            let read = read as usize;
            point.group = table_group(meta.plan.reads[read].table_slot) as u8;
            let head = *point.heads.get(read).ok_or(Fallback::ExternalRoot)?;
            let capture = if !linked {
                Capture::None
            } else if link.binding_captures[at] {
                Capture::Own(read as u32)
            } else {
                Capture::Alias(read as u32)
            };
            let bound = self.native_bound(point, rec, pass, head, at, capture, Some(&mut native.confirmed))?;
            Self::native_put(point, binding, bound)?;
        }
        for &(bank, read) in &meta.plan.table_banks {
            point.group = table_group(meta.plan.reads[read].table_slot) as u8;
            let capture = if !linked {
                Capture::None
            } else if link.bank_captures[bank] {
                Capture::Own(read as u32)
            } else {
                Capture::Alias(read as u32)
            };
            self.plan_table_bank(point, rec, pass, bank, read, capture)?;
        }
        self.resolve_loose(point, rec, pass)
    }

    fn note_global(
        tally: &mut Tally, globals: &mut [Global; GLOBALS], len: &mut u8, slot: u8, table: u32, published: u64,
    ) -> Result<(), Fallback> {
        let group = 1 << table_group(slot);
        let at = usize::from(*len);
        if let Some(global) = globals[..at].iter_mut().find(|global| {
            (global.table, global.published) == (table, published)
        }) {
            global.groups |= group;
        } else {
            *globals.get_mut(at).ok_or(Fallback::CapGlobals)? = Global { table, published, groups: group };
            *len += 1;
            tally.add(Count::GlobalReads, 1);
        }
        Ok(())
    }

    fn plan_tables(
        &mut self, native: &mut NativeState, point: &mut Point, rec: &mut PcRecorder, pass: &Pass<'_>, mut dirty: u8,
    ) -> Result<(), Failure> {
        if point.generations.len() != point.heads.len() {
            return Err(Fallback::ExternalRoot.into());
        }
        let mut len = 0;
        for at in 0..usize::from(point.global_len) {
            let mut global = point.globals[at];
            global.groups &= !dirty;
            if global.groups != 0 {
                point.globals[len] = global;
                len += 1;
            }
        }
        point.global_len = len as u8;
        while dirty != 0 {
            let slot = dirty.trailing_zeros() as usize;
            dirty &= dirty - 1;
            let table = &pass.pipeline.native_plan.tables[slot];
            let reads = table.reads.clone();
            self.read_native_heads(&mut point.heads[reads.clone()], pass, &pass.meta.plan.reads[reads.clone()], None,
                |slot, table, published| {
                    Self::note_global(&mut native.tally, &mut point.globals, &mut point.global_len, slot, table, published)
                },
            )?;
            point.generations[reads.clone()].fill(UNCAPTURED);
            point.note_ring(reads);
            point.group = slot as u8;
            point.clear_group(slot);
            for &(at, read, owns) in &table.bindings {
                point.used[at / 64] &= !(1 << (at % 64));
                let head = point.heads[read];
                let capture = if owns { Capture::Own(read as u32) } else { Capture::Alias(read as u32) };
                let bound = self.native_bound(point, rec, pass, head, at, capture, Some(&mut native.confirmed))?;
                Self::native_put(point, &pass.meta.bindings[at], bound)?;
            }
            for &(bank, read, owns) in &table.banks {
                let capture = if owns { Capture::Own(read as u32) } else { Capture::Alias(read as u32) };
                self.plan_table_bank(point, rec, pass, bank, read, capture)?;
            }
        }
        Ok(())
    }

    #[inline]
    fn plan_table_bank(
        &mut self, point: &mut Point, rec: &mut PcRecorder, pass: &Pass<'_>, bank: usize, read: usize, capture: Capture,
    ) -> Result<(), Failure> {
        let head = *point.heads.get(read).ok_or(Fallback::ExternalRoot)?;
        let block = if let Some(index) = head.index()
            && let Some(fact) = point.capture_snapshot(pass.pc.published(), index, head.record, capture)?
            && fact.has(Fact::CONSTANT)
        {
            if fact.has(Fact::ENDED) { None } else { TitleCbv::new(fact.address, fact.byte_length) }
        } else if head.ring_exact() && head.exact_raw(pass.pc).is_none()
            || head.slot.filter(|slot| slot.owns_zero_tail())
                .is_some_and(|slot| Self::pc_slot_size(slot).is_some_and(|(bytes, _)| !slot.live(bytes)))
        {
            return Err(Fallback::OwnerChanged.into());
        } else {
            head.constant()
        };
        point.banks[bank] = self.native_bank(point, rec, pass, block, bank)?;
        Ok(())
    }

    #[inline(always)]
    fn native_put(
        point: &mut Point, binding: &PcPassBinding,
        #[cfg_attr(not(test), expect(unused_mut, reason = "only a test breaks the bias"))] mut bound: Bound,
    ) -> Result<(), Failure> {
        #[cfg(test)]
        if broken(Break::Bias) && bound.valid && binding.metadata.raw_bias.is_some() {
            bound.raw_bias += 16;
        }
        if bound.id > larp_shader_abi::pc::PC_MAX_VIEW_ID {
            return Err(Fallback::CapOther.into());
        }
        point.put(binding, &bound);
        Ok(())
    }

    fn plan_loose(&mut self, point: &mut Point, rec: &mut PcRecorder, pass: &Pass<'_>) -> Result<(), Failure> {
        point.clear_group(LOOSE);
        point.rtas_epoch = None;
        self.resolve_loose(point, rec, pass)
    }

    fn resolve_loose(&mut self, point: &mut Point, rec: &mut PcRecorder, pass: &Pass<'_>) -> Result<(), Failure> {
        let meta = pass.meta;
        point.group = LOOSE as u8;
        for &at in &meta.plan.loose {
            let bound = self.native_root(point, rec, pass, at as usize)?;
            Self::native_put(point, &meta.bindings[at as usize], bound)?;
        }
        for (bank, source) in meta.cbv_bank_sources.iter().enumerate() {
            if let PcCbvBankSource::RootCbv { slot } = *source {
                let block = self.pc_root_block(pass.compute, slot);
                point.banks[bank] = self.native_bank(point, rec, pass, block, bank)?;
                #[cfg(test)]
                if broken(Break::RootBank) {
                    point.banks[bank] += 256;
                }
            }
        }
        Ok(())
    }

    fn write_native(
        &mut self, native: &mut NativeState, point: &mut Point, rec: &mut PcRecorder, pass: &Pass<'_>, fresh: bool,
        producer: bool,
    ) -> Result<(), Failure> {
        let meta = pass.meta;
        let passed = meta.cbv_bank_sources.iter().position(|source| *source == PcCbvBankSource::PassUserData);
        let zero = meta.draw_record.is_some() && meta.pass_cbv_words.is_empty();
        if passed.is_some() && !zero {
            self.pc_emitted_pass_words(rec, pass);
            #[cfg(test)]
            if broken(Break::WrongPassWord) && let Some(word) = rec.words.last_mut() {
                *word ^= 1;
            }
        }
        let layer = meta.uses_hdr_layer_cbv.then(crate::tonemap::constants);
        let title_changed = self.pc_title_row(meta, &mut point.block);
        if fresh {
            let reach = passed.filter(|_| !zero).map_or(0, |bank| meta.cbv_banks[bank].byte_len.div_ceil(4));
            let block_words = if producer { 0 } else { point.block.len() };
            let words = [block_words, point.record.len(), layer.as_ref().map_or(0, |words| words.len())];
            let room = words.iter().map(|&len| page_room(len as u32)).sum::<u32>()
                + if reach == 0 { 0 } else { page_room(reach.max(rec.words.len() as u32)) }
                + point.wants.iter().map(WantedCopy::room).sum::<u32>();
            native.pages.reserve(&mut native.tally, pass, room)?;
            Self::write_wanted(native, point, rec, pass)?;
            Self::write_cards(native, point, rec, pass)?;
            if producer {
                point.pass_block = 0;
            } else {
                Self::write_block(native, point, rec, pass)?;
            }
            Self::native_record(native, point, pass)?;
        } else if title_changed || !meta.plan.inline_sources.is_empty() {
            Self::write_block(native, point, rec, pass)?;
        }
        if let Some(bank) = passed && zero {
            point.banks[bank] = zero_cb().ok_or(Fallback::CapPage)?.1;
        } else if let Some(bank) = passed {
            let reach = meta.cbv_banks[bank].byte_len;
            if point.pass_words == 0 || point.pass_words_bytes < reach || point.words != rec.words {
                point.pass_words = native.pages.words(&mut native.tally, pass, &rec.words, reach)?;
                point.pass_words_bytes = reach.max(1).next_multiple_of(4 * crate::pc_bindless::emit::CBV_DWORDS);
                point.words.clone_from(&rec.words);
            }
            point.banks[bank] = point.pass_words;
        }
        if let Some(words) = layer
            && (point.layer_words == 0 || point.layer != words)
        {
            point.layer_words = native.pages.words(&mut native.tally, pass, &words, 0)?;
            point.layer.clear();
            point.layer.extend_from_slice(&words);
        }
        Ok(())
    }

    fn write_wanted(
        native: &mut NativeState, point: &mut Point, rec: &PcRecorder, pass: &Pass<'_>,
    ) -> Result<(), Failure> {
        for nth in 0..point.wants.len() {
            let want = point.wants[nth];
            let gpu = native.copy_wanted(pass, rec.stamps, &want)?;
            match want.by {
                WantedBy::Bank(bank) => {
                    point.banks[bank] = gpu;
                    #[cfg(test)]
                    if broken(Break::RootBank) {
                        point.banks[bank] += 256;
                    }
                }
                WantedBy::Binding { at, byte_length } => {
                    let (window, raw_bias) = pass.pc.records_place(gpu).ok_or(Site::RootOrConst)?;
                    if pass.meta.plan.raw_srv_zero_tail[at] {
                        let end = u64::from(raw_bias) + u64::from(byte_length) + 16;
                        if end > window.bytes || want.dwords < byte_length.div_ceil(4) + 4 {
                            return Err(Fallback::Bounds.into());
                        }
                    }
                    Self::native_put(point, &pass.meta.bindings[at], Bound::pooled(window.handle, raw_bias, byte_length, 1))?;
                }
            }
        }
        point.wants.clear();
        Ok(())
    }

    fn write_cards(native: &mut NativeState, point: &mut Point, rec: &mut PcRecorder, pass: &Pass<'_>) -> Result<(), Failure> {
        for card in &point.cards {
            point.banks[card.bank] = card.make(&mut native.fills, rec, pass)?;
        }
        point.cards.clear();
        Ok(())
    }

    fn write_block(
        native: &mut NativeState, point: &mut Point, rec: &mut PcRecorder, pass: &Pass<'_>,
    ) -> Result<(), Failure> {
        if point.block.is_empty() {
            point.pass_block = 0;
        } else if !native.inline_cards.is_empty() {
            point.pass_block = card_record(rec, pass, &point.block, &native.inline_cards).ok_or(Site::BankUnreadable)?;
            point.emitted_block.clear();
            for card in &native.inline_cards {
                let slot = pass.meta.plan.reads[card.source.read as usize].table_slot;
                point.carded |= 1 << table_group(slot);
            }
        } else if point.pass_block == 0 || point.emitted_block != point.block {
            point.pass_block = native.pages.words(&mut native.tally, pass, &point.block, 0)?;
            point.emitted_block.clone_from(&point.block);
        }
        Ok(())
    }

    fn native_record(native: &mut NativeState, point: &mut Point, pass: &Pass<'_>) -> Result<(), Failure> {
        if point.record.is_empty() {
            point.material_va = 0;
            return Ok(());
        }
        if point.material_va != 0 && point.emitted_record == point.record {
            return Ok(());
        }
        point.material_va = native.pages.words(&mut native.tally, pass, &point.record, 0)?;
        point.emitted_record.clone_from(&point.record);
        native.tally.add(Count::MaterialWrites, 1);
        Ok(())
    }

    pub(in crate::draw) fn native_table_view(&self, compute: bool, slot: u8, dword: u32) -> Option<Option<View>> {
        let &Root::Table(table) = self.roots_raw(compute).get(usize::from(slot))? else { return None };
        let frozen = self.frozen.as_deref()?.at(usize::from(compute), table)?;
        let record = frozen.row(dword / 8).filter(|_| dword.is_multiple_of(8))?;
        let (_, pc) = self.pc_heap()?;
        let head = Head::of_row(pc, table + u64::from(dword) * 4, record);
        Some(if head.record == 0 && head.slot.is_none() { None } else { head.resolve() })
    }

    #[cfg(not(test))]
    const fn native_declares() -> bool {
        true
    }

    #[cfg(test)]
    fn native_declares() -> bool {
        !broken(Break::DropStore)
    }

    fn native_fed(
        rec: &mut PcRecorder, pass: &Pass<'_>, address: u64, len: u64, who: Who, site: Site,
    ) -> Result<&'static Arc<Shadow>, Failure> {
        let fed = crate::heapfeed::copy_holding(address, len).ok_or(site)?;
        if !rec.fed_spans.iter().flatten().any(|span| span.holds(address, len)) {
            let (_, start, _) = crate::heapfeed::card_buffer_ref().ok_or(site)?;
            if address < start || fed.buffer_offset(address) != address - start {
                return Err(site.into());
            }
            let span = crate::shadow::fed_span(address, len).ok_or(Fallback::OwnerChanged)?;
            rec.fed_spans[rec.fed_span_next] = Some(span);
            rec.fed_span_next = (rec.fed_span_next + 1) % FED_SPANS;
        }
        if crate::heapfeed::check_on() {
            fed.refresh(pass.list, address, len, Ask::sized(who, len));
        }
        if !rec.fed_held {
            pass.list.hold_copy(fed);
            rec.slots.keep(pass.list, &fed.buffer);
            rec.fed_held = true;
        }
        Ok(fed)
    }

    fn native_readable(
        &mut self, rec: &PcRecorder, pass: &Pass<'_>, dense: &mut DenseUses, used: &ViewUse,
    ) -> Result<bool, Failure> {
        let class = if used.unordered { ResourceType::Uav } else { ResourceType::Srv };
        let writer = Some(StoreWriter { pipeline: pass.pipeline.name, can_store: true });
        let steady = if let Shows::Copied(place) = used.shows {
            let copy = self.native_copy(used)?;
            debug_assert_eq!(rec.list, pass.list.id());
            readable_buffer(pass.list, class, &copy, place.address, place.len, used.stores, writer).1
        } else {
            let view = Head { record: used.record, ..Head::default() }.resolve().ok_or(Site::LegacyResolve)?;
            pass.readable_or_open(class, &view, used.stores, writer)
        };
        Ok(used.settled && !used.unordered && steady.is_some() && dense.hold(used.index, used.generation))
    }

    fn admit_native(
        &mut self, native: &mut NativeState, point: &mut Point, rec: &mut PcRecorder, pass: &Pass<'_>, fresh_groups: u8,
    ) -> Result<(), Failure> {
        #[cfg(test)]
        if let Break::AdmitStalePlaced(address) | Break::PlacedMovedBeforeAdmission(address) = BREAK.get() {
            drop(crate::pc_bindless::placed::PlacedCell::at(address).changing());
        }
        if native.verify_due() {
            let shown = point.heads.iter().filter_map(|head| Some((head.index()?, head.record, head.peek()?)));
            rec.admission.note_views(pass, shown.filter(|(.., view)| verify::names_its_texture(view)));
        }
        if !rec.fed_held || crate::heapfeed::check_on() {
            for entry in &point.spans {
                let (address, len) = entry.value;
                Self::native_fed(rec, pass, address, len, Who::TableSrv, Site::NoFedSpan)?;
            }
        }
        for (_, used) in Point::uses(&point.uses, &point.used) {
            if used.settled
                && (!pass.host.shows_record(used.index, used.record)
                    || matches!(used.shows, Shows::Placed(address) if !placed_admissible(pass.host, used.index, address)))
            {
                return Err(Site::Recheck.into());
            }
        }
        let dense = native.dense.as_mut().ok_or(Fallback::CapOther)?;
        dense.begin((pass.list.id(), [rec.stamps.views, rec.stamps.refreshes, rec.stamps.textures]), point.revision);
        point.told.clear();
        point.told.resize(point.used.len(), 0);
        for (at, used) in Point::uses(&point.uses, &point.used) {
            if used.unordered && !Self::native_declares() {
                continue;
            }
            point.told[at / 64] |= 1 << (at % 64);
            if (used.texture || matches!(used.shows, Shows::Copied(_)))
                && (used.unordered || !used.settled || !dense.holds(used.index, used.generation))
            {
                let renewed = self.native_readable(rec, pass, dense, used)?;
                native.tally.add(Count::HoldsRenewed, u64::from(renewed));
            }
        }
        let stale = if point.asked != rec.stamps { u8::MAX } else { fresh_groups };
        point.ask_held(pass, &mut rec.slots, stale);
        point.asked = rec.stamps;
        if fresh_groups != 0 {
            for store in point.declares.drain(..) {
                native.declare_store(pass.list, pass.pipeline.name, store)?;
            }
        }
        #[cfg(test)]
        change_after_admission(pass, Point::uses(&point.uses, &point.used).map(|(_, used)| used.index));
        Ok(())
    }

    fn consume_native(
        &self, native: &mut NativeState, point: &Point, rec: &PcRecorder, pass: &Pass<'_>, clean: bool, static_slice: u32,
    ) -> Packet {
        let layer = if pass.meta.uses_hdr_layer_cbv { point.layer_words } else { 0 };
        let mut inline = point.inline;
        inline[PC_INLINE_QUAD_MASK_DWORD as usize] = self.quad_bits;
        let material_va = if point.material_va == 0 { pass.pc.material_va(0) } else { point.material_va };
        let packet = Packet { banks: point.banks, inline, pass_block: point.pass_block, material_va, layer, static_slice };
        let family = match pass.pipeline {
            pipeline if pipeline.compute => Count::ComputeAdmitted,
            pipeline if pipeline.mesh || pipeline.rects == RectMode::MeshShader => {
                native.tally.add(if native.indirect { Count::MeshIndirectAdmitted } else { Count::MeshDirectAdmitted }, 1);
                Count::MeshAdmitted
            }
            _ => Count::RasterAdmitted,
        };
        native.tally.add(family, 1);
        native.tally.add(Count::CleanReuses, u64::from(clean));
        #[cfg(test)]
        if broken(Break::LiveWordsMovedAfterEmission) {
            crate::rr_sun::upscaled(true);
            crate::rr_sun::frame_posted(0);
            crate::set_window_night(crate::WINDOW_NIGHT.load(Ordering::Relaxed) + 1);
        }
        if crate::perf_flags::pc_material_verify() && (!rec.producer || native.inline_cards.is_empty()) {
            self.verify_native(native, point, rec, pass, &packet);
        }
        packet
    }

    #[cold]
    #[inline(never)]
    fn verify_native(
        &self, native: &mut NativeState, point: &Point, rec: &PcRecorder, pass: &Pass<'_>, packet: &Packet,
    ) {
        let due = native.verify_due();
        native.checked += 1;
        if !due {
            return;
        }
        native.tally.add(Count::VerifyChecked, 1);
        #[cfg(test)]
        let mut probe = *packet;
        #[cfg(test)]
        let packet = if broken(Break::PromoBank) {
            let bank = pass.meta.cbv_banks.iter().position(|span| span.promotion.is_some()).unwrap();
            probe.banks[bank] += 256;
            &probe
        } else if broken(Break::StaticTable) {
            probe.static_slice += 1;
            &probe
        } else {
            packet
        };
        let retained = |owner, address, len, id| {
            point.held_tables.iter().map(|held| &held.value).chain(&point.held_loose).any(|held| held.shows(owner, address, len, id))
        };
        let mut differences = if self.scratch.mesh_deferred {
            self.producer_differences(rec, pass, packet, &point.heads, &point.block)
        } else {
            self.native_differences(rec, pass, packet, &retained)
        };
        if let Some(plan) = &pass.meta.plan.static_table {
            let expected = rec.static_tables.iter().flatten().find(|made| {
                made.start == packet.static_slice && made.key == pass.meta.routing_digest
            });
            differences.extend(self.static_differences(pass, plan, expected.map(|made| &made.sources), |at| {
                binding_raw(&point.inline, &point.block, &point.record, &pass.meta.bindings[at])
            }));
        }
        for (at, used) in Point::uses(&point.uses, &point.used) {
            if point.told[at / 64] >> (at % 64) & 1 == 0 {
                differences.push(verify::Difference::undeclared(used.index));
            }
        }
        let (verdict, differences) = verify::judged(differences, &rec.admission, pass.list);
        native.tally.add(Count::VerifyRaced, u64::from(verdict == verify::Verdict::Raced));
        if verdict != verify::Verdict::Mismatched {
            return;
        }
        native.tally.add(Count::VerifyMismatches, 1);
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        if LOGGED.fetch_add(1, Ordering::Relaxed) < LOGGED_MISMATCHES {
            let link = pass.meta.link_hash;
            let link = u32::from_le_bytes([link[0], link[1], link[2], link[3]]);
            tracing::warn!(link = format_args!("{link:#x}"), ?differences, "pc material verify: a native draw differs from its resolved one");
        }
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(super) fn native_refusal_for_test(&mut self, rec: &mut PcRecorder, pass: &Pass<'_>) -> Fallback {
        let mut native = self.native.take().unwrap_or_default();
        let refused = match self.pack_entered(&mut native, rec, pass) {
            Ok(_) => panic!("the native path should refuse the point"),
            Err(why) => why.reason,
        };
        self.native = Some(native);
        refused
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(crate) fn native_tally(&self) -> Tally {
        let mut tally = self.native.as_deref().map_or_else(Tally::default, |native| native.tally);
        tally.add(Count::TablesWritten, self.frozen.as_deref().map_or(0, |frozen| frozen.written.get()));
        tally
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(super) fn group_spans(&self, group: u8) -> Vec<(u64, u64)> {
        let point = self.native.as_ref().unwrap().points[0].as_ref().unwrap();
        assert!(point.outcome == Outcome::Packet && point.declares.is_empty());
        assert_eq!(point.used, point.told);
        point.spans.iter().filter(|entry| entry.group == group).map(|entry| entry.value).collect()
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(super) fn assert_native_rollback(&self) {
        let point = self.native.as_ref().unwrap().points[0].as_ref().unwrap();
        assert!(matches!(point.outcome, Outcome::Fell(_)));
        assert!(point.declares.is_empty());
        assert!(point.spans.is_empty());
        assert!(point.wants.is_empty());
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(super) fn native_holds(&self, index: u32) -> (bool, bool) {
        let native = self.native.as_ref().unwrap();
        (native.dense.as_ref().unwrap().names(index), native.confirmed.valid != [0; CONFIRMED / 64])
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(super) fn native_id_for_test(&self, compute: bool, at: PcBindingLocation) -> u32 {
        let point = self.native.as_deref().and_then(|native| native.points[usize::from(compute)].as_deref()).expect("a native point");
        match at {
            PcBindingLocation::InlineRoot { dword } => point.inline[usize::from(dword)],
            PcBindingLocation::PassIdBlock(at) => point.block[at.index as usize],
            PcBindingLocation::MaterialRow { dword } => point.record[dword as usize],
        }
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(super) fn native_static_slice_for_test(&self, meta: &PcPassPipelineMeta) -> Option<u32> {
        self.pc.as_ref()?.static_tables.iter().flatten()
            .find(|table| table.key == meta.routing_digest).map(|table| table.start)
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(super) fn native_bank_for_test(&self, compute: bool, bank: usize) -> u64 {
        let point = self.native.as_deref().and_then(|native| native.points[usize::from(compute)].as_deref());
        point.expect("a native point").banks[bank]
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(crate) fn native_record_words(&self, compute: bool) -> Option<(u32, Vec<u32>)> {
        let native = self.native.as_deref()?;
        let point = native.points[usize::from(compute)].as_deref()?;
        let (_, pc) = self.pc_heap()?;
        let id = pc.records().dword_of(point.material_va)?;
        Some((id, pc.records().live_words_at(id, point.record.len()).into_vec()))
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(super) fn native_point_holds(&self, compute: bool) -> PointHolds {
        let point = self.native.as_deref().and_then(|native| native.points[usize::from(compute)].as_deref()).expect("a native point");
        PointHolds {
            ring_revision: point.ring_revision,
            exact_tables: point.held_tables.iter().map(|held| held.value.exact_id()).filter(|&id| id != 0).collect(),
            loose: point.held_loose.len(),
        }
    }

    #[cfg(test)]
    pub(crate) fn native_point_generations(&self, compute: bool) -> Option<(usize, Vec<u64>)> {
        let native = self.native.as_deref()?;
        let point = native.points[usize::from(compute)].as_deref()?;
        Some((point.generations.capacity(), point.generations.clone()))
    }
}

#[cfg(all(test, feature = "runtime-shader-compiler"))]
#[derive(Debug, PartialEq, Eq)]
pub(super) struct PointHolds {
    pub(super) ring_revision: Option<u64>,
    pub(super) exact_tables: Vec<u32>,
    pub(super) loose: usize,
}

#[cfg(all(test, feature = "runtime-shader-compiler"))]
pub(super) fn check_heads_stand_for_test(
    pass: &Pass<'_>, heads: Vec<(u64, u32)>, generations: Vec<u64>, dirty: u8,
) -> bool {
    let mut point = Point::default();
    point.heads = heads.into_iter().map(|(record, past_index)| Head { record, past_index, ..Head::default() }).collect();
    point.generations = generations;
    point.heads_stand(pass, dirty)
}

#[cfg(all(test, feature = "runtime-shader-compiler"))]
pub(super) fn ask_a_table_read_held_after_a_root_store(
    pass: &Pass<'_>, slots: &mut ListSlots, copy: &Arc<Shadow>, [table, root]: [(u64, u64); 2],
) {
    let mut point = Point::default();
    point.group = LOOSE as u8;
    point.hold(HeldCopy::new(copy, root.0, root.1, HeldUse::RootStore { writes: true }));
    point.group = 1;
    point.hold(HeldCopy::new(copy, table.0, table.1, HeldUse::TableRead));
    point.ask_held(pass, slots, u8::MAX);
}

pub(super) fn root_bytes(fed: &Shadow, address: u64, window: u64) -> u32 {
    let offset = fed.buffer_offset(address);
    let (_, raw_bias) = IdentityHeap::window_at(offset);
    raw_bytes(fed.left(address), offset, fed.resource_width()).min((window - u64::from(raw_bias)) as u32)
}

#[cfg(test)]
mod epoch_tests {
    use super::*;

    #[test]
    fn pc_native_point_layout() {
        println!("Point={} align={} block={} record={}", size_of::<Point>(), std::mem::align_of::<Point>(),
            std::mem::offset_of!(Point, block), std::mem::offset_of!(Point, record));
    }

    #[cfg(feature = "runtime-shader-compiler")]
    #[test]
    fn pc_native_holds_split_tables_from_roots_and_clear_each_alone() {
        use crate::descriptor::host::rig::{TITLE_BUFFER_BYTES, in_child, title_buffer};
        let test = "draw::pc_pass::native::epoch_tests::pc_native_holds_split_tables_from_roots_and_clear_each_alone";
        if in_child(test).is_some() {
            return;
        }
        let address = title_buffer(2);
        let copy = Shadow::fed_copy_for_test(address, TITLE_BUFFER_BYTES).unwrap();
        let read = || HeldCopy::new(&copy, address, 16, HeldUse::TableRead);
        let roots = || [HeldUse::RootStore { writes: true }, HeldUse::RootRead { size: 16 }]
            .map(|used| HeldCopy::new(&copy, address, 16, used));
        let mut point = Point::default();
        for group in [1, 2] {
            point.group = group;
            point.hold(read());
        }
        point.group = LOOSE as u8;
        roots().into_iter().for_each(|root| point.hold(root));
        let held = |point: &Point| (point.held_tables.iter().map(|held| held.group).collect::<Vec<_>>(), point.held_loose.len());
        assert_eq!(held(&point), (vec![1, 2], 2));
        point.clear_group(1);
        assert_eq!(held(&point), (vec![2], 2));
        point.group = 1;
        let ((), allocations) = crate::pacing::counting::allocations(|| point.hold(read()));
        assert_eq!(allocations, 0);
        assert_eq!(held(&point), (vec![2, 1], 2));
        point.clear_group(LOOSE);
        assert_eq!(held(&point), (vec![2, 1], 0));
        point.group = LOOSE as u8;
        let ((), allocations) = crate::pacing::counting::allocations(|| roots().into_iter().for_each(|root| point.hold(root)));
        assert_eq!(allocations, 0);
        assert_eq!(held(&point), (vec![2, 1], 2));
        point.clear_group(1);
        point.clear_group(LOOSE);
        assert_eq!(held(&point), (vec![2], 0));
        point.ring_revision = Some(7);
        point.leave();
        assert_eq!((held(&point), point.ring_revision), ((vec![], 0), None));
    }

    #[test]
    fn pc_native_aliased_capture_disagreement_fails_closed_without_overwriting() {
        let views = PublishedViews::new(4);
        let fact = Fact::bare(Fact::CONSTANT);
        views.publish(1, 55, fact);
        let mut point = Point::default();
        point.generations.resize(2, UNCAPTURED);
        assert_eq!(point.capture_snapshot(&views, 1, 55, Capture::Own(0)).unwrap(), Some(fact));
        assert_eq!(point.generations[0], 0);
        assert_eq!(point.capture_snapshot(&views, 1, 55, Capture::Alias(0)).unwrap(), Some(fact));
        views.altered(1);
        let moved = views.checked_generation(1).unwrap();
        assert!(moved > 0);
        assert_eq!(point.capture_snapshot(&views, 1, 55, Capture::Alias(0)), Err(Site::Recheck.into()));
        assert_eq!(point.generations[0], 0, "alias must never overwrite the earlier snapshot");
        assert_eq!(point.capture_snapshot(&views, 9, 55, Capture::Own(1)), Err(Site::Recheck.into()));
        assert_eq!(point.generations[1], UNCAPTURED, "out-of-bounds fails closed without writing 0");
    }

    #[test]
    fn table_epochs_follow_root_slots_aliases_and_resets() {
        let mut frozen = FrozenTables::default();
        let roots = [Root::Table(11), Root::Table(12), Root::Table(11), Root::Table(13), Root::Table(11)];
        frozen.table_bound(false, 0, 11, Some(1), &roots);
        frozen.table_bound(true, 1, 12, None, &roots);
        assert_eq!(frozen.table_epochs, [[1, 0, 1, 0], [0, 1, 0, 0]]);
        assert_eq!(frozen.other_epoch, [1, 0]);
        frozen.forget();
        assert_eq!(frozen.table_epochs, [[2, 1, 2, 1], [1, 2, 1, 1]]);
        assert_eq!(frozen.other_epoch, [2, 1]);
    }
}
