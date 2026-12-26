use super::super::direct::{HITS, PUBLISHES};
use super::super::native::{BOUND, BREAK, Break, Placed};
use super::*;
use crate::draw::mesh_contract::{MeshBindlessBatch, MeshBindlessItem, MeshSharedRoots, NO_ROOT, NO_ROWS};
use crate::pc_bindless::{SLOT_CONSTANT, SLOT_RAW, SLOT_TEXEL_SHIFT};
use crate::pc_bindless::emit::{Count, Fallback, Settled, eager_publishes, settled};

mod admission;
mod inline;
mod lifecycle;
mod shared;
mod settle;
mod structures;

const GPU: (&str, &str) = ("LARP_TEST_REQUIRE_GPU", "1");
const SLOTS: (&str, &str) = ("LARP_PC_DYNSLOTS", "1");
const NATIVE: (&str, &str) = ("LARP_PC_NATIVE_EMIT", "1");
const STAGED: [(&str, &str); 3] = [SLOTS, NATIVE, GPU];
const MEASURED: [(&str, &str); 4] = [SLOTS, NATIVE, ("LARP_PC_MATERIAL_VERIFY", "0"), GPU];
const VERIFIED: [(&str, &str); 4] = [SLOTS, NATIVE, ("LARP_PC_MATERIAL_VERIFY", "1"), GPU];
const SAMPLED: [(&str, &str); 4] = [SLOTS, NATIVE, ("LARP_PC_MATERIAL_VERIFY", "16"), GPU];
const LEGACY: [(&str, &str); 3] = [SLOTS, ("LARP_PC_NATIVE_EMIT", "0"), GPU];
const FAST_WRITES: [(&str, &str); 4] = [SLOTS, NATIVE, ("LARP_PLACED_BUFFER_FAST", "1"), GPU];

const REFUSED: u8 = 0;
const STAGED_FLUSH: u8 = 1;
const VERIFIED_FLUSH: u8 = 2;
const USED: u8 = 0b11;
const MATERIAL: usize = 1;
const SRV: usize = 0;
const UAV: usize = 1;
const CBV: usize = 2;

const ALLOCATION: u64 = 0x7000_1000;
const TYPED: [u32; 3] = [30, 31, 32];
const STRIDED: u32 = 33;
const RAW: u32 = 34;
const UNFED: u32 = 35;
const OUTS: usize = 40;
const PASS_RING: u32 = RECORDS;
const TYPED_WORDS: [u32; 3] = [0x1111_0001, 0x2222_0001, 0x2828_0001];
const UNFED_WORD: u32 = 0x2929_0001;
const STRIDED_WORD: u32 = 0x3333_0001;
const BLOCKS: [u32; 2] = [0x4444_0001, 0x4848_0001];
const UINT: Elements = Elements::Typed { format: DXGI_FORMAT_R32_UINT.0 as u32, bytes: 4 };

const BLOCKS_AT: [u64; 2] = [0x300, 0x400];
const STEP_BLOCKS: u64 = 0x500;
const STEP: u64 = 0x100;
const TYPED_AT: [u64; 3] = [0x8000, 0x8100, 0x8200];
const STRIDED_AT: u64 = 0x9000;
const RAW_AT: u64 = 0xB000;
const CONSTANTS_AT: u64 = 0xB100;
const OUT_AT: u64 = 0xC000;
const OUT_STEP: u64 = 0x40;
const ROW_ELEMENTS: [u32; 3] = [4, 5, 6];
const PICKED_WORD: u64 = PICKED_ELEMENT * TITLE_STRIDE as u64 + 8;
const PRESENT: u32 = 1 << 31;
const STEPS: usize = 20;

#[derive(Clone, Copy)]
enum From {
    Index(u32),
    Held(Record),
}

type Entry = (usize, u32, From);

fn same(one: &[Entry], other: &[Entry]) -> bool {
    let words = |entry: &Entry| match entry.2 {
        From::Index(index) => [index, 0, 0, 0, 0, 0, 0, 0],
        From::Held(record) => record.0,
    };
    one.len() == other.len() && one.iter().zip(other).all(|(one, other)| words(one) == words(other))
}

#[derive(Clone, Copy)]
struct Views {
    raw: From,
    typed: From,
    strided: From,
    out: usize,
    constants: From,
    block: From,
}

const TABLES: usize = 4;
const TABLE_ENTRIES: usize = 100;

struct Title {
    objects: Box<[[u64; 8]; TABLES * TABLE_ENTRIES]>,
    slots: Box<[[usize; TABLES * TABLE_ENTRIES]; 3]>,
    nulls: Box<[u64; 11]>,
    held: Box<[Record; TABLES * TABLE_ENTRIES]>,
    layouts: [Vec<u32>; TABLES],
    tables: FreshTables,
    fills: u32,
}

#[derive(Clone, Copy, Default)]
struct Runs<'a> {
    srvs: (u32, &'a [u64]),
    uavs: (u32, &'a [u64]),
    constants: (u32, &'a [u32]),
}

impl Runs<'_> {
    fn words(&self) -> [(u32, usize, usize); 3] {
        let views = |(first, run): (u32, &[u64])| (first, run.as_ptr() as usize, run.len());
        let (first, constants) = self.constants;
        [views(self.srvs), views(self.uavs), (first, constants.as_ptr() as usize, constants.len())]
    }
}

type Wanted<'a> = Option<(u32, &'a [Entry])>;

impl Title {
    fn new() -> Self {
        Self {
            objects: Box::new([[0; 8]; TABLES * TABLE_ENTRIES]),
            slots: Box::new([[0; TABLES * TABLE_ENTRIES]; 3]),
            nulls: Box::new([0; 11]),
            held: Box::new([Record([0; 8]); TABLES * TABLE_ENTRIES]),
            layouts: std::array::from_fn(|_| Vec::with_capacity(6 + TABLE_ENTRIES)),
            tables: FreshTables::new(4096),
            fills: 0,
        }
    }

    fn offer(&mut self, world: &TitleWorld, at: usize, root: u32, entries: &[Entry]) -> [usize; 4] {
        let counts = [SRV, UAV, CBV].map(|class| entries.iter().filter(|entry| entry.0 == class).count() as u8);
        let rows = entries.iter().map(|entry| entry.1 + 1).max().unwrap_or(0) as usize;
        let layout = &mut self.layouts[at];
        layout.clear();
        layout.extend([0, 0, rows as u32 | u32::from(counts[SRV]) << 24]);
        layout.extend([u32::from(counts[UAV]) << 8 | u32::from(counts[CBV]) << 24, 0, 0]);
        for (nth, &(class, ordinal, from)) in entries.iter().enumerate() {
            let place = at * TABLE_ENTRIES + nth;
            layout.push(place as u32 | ordinal << 16);
            let record = match from {
                From::Index(index) => world.handle(index),
                From::Held(record) => {
                    self.held[place] = record;
                    std::ptr::from_ref(&self.held[place]) as u64
                }
            };
            self.objects[place][if class == CBV { 7 } else { 3 }] = record;
            self.slots[class][place] = std::ptr::from_ref(&self.objects[place]) as usize;
        }
        let space = self.tables.room(rows);
        [root as usize | 3 << 8, self.layouts[at].as_ptr() as usize, space as usize, space as usize]
    }

    fn fill(&mut self, space: usize, entries: &[Entry]) {
        for &(_, ordinal, from) in entries {
            let record = match from {
                From::Index(index) => reference(index),
                From::Held(record) => record,
            };
            unsafe { (space as *mut Record).add(ordinal as usize).write(record) };
        }
    }

    fn flush(
        &mut self, world: &TitleWorld, state: &mut State, compute: bool, tables: [Wanted<'_>; TABLES], runs: Runs<'_>,
    ) -> u8 {
        let offered: [_; TABLES] = std::array::from_fn(|at| {
            tables[at].map_or([0xFF, 0, 0, 0], |(root, entries)| self.offer(world, at, root, entries))
        });
        let nulls = self.nulls.as_ptr() as usize;
        let mut words = [0; NATIVE_FLUSH_WORDS];
        words[0] = usize::from(compute);
        words[1..4].copy_from_slice(&self.slots.each_ref().map(|slots| slots.as_ptr() as usize));
        words[4..9].copy_from_slice(&[nulls, nulls + 40, nulls + 80, 0x18, 0x38]);
        words[9..25].copy_from_slice(offered.as_flattened());
        for (to, (first, run, count)) in words[25..].as_chunks_mut::<3>().0.iter_mut().zip(runs.words()) {
            *to = [first as usize, run, count];
        }
        let answer = unsafe { state.native_flush(&words) };
        if answer != STAGED_FLUSH {
            for ([_, layout, handle, space], (root, entries)) in offered.into_iter().zip(tables).filter_map(|(o, t)| Some((o, t?))) {
                self.fills += 1;
                self.fill(space, entries);
                state.set_table_noted(compute, root, handle as u64, Some(layout as u64));
            }
            unsafe { state.set_root_runs(compute, &runs.words()) };
        }
        answer
    }
}

fn slot(at: u64, kind: u32, bytes: u32, stride: u32, fed: u64) -> Record {
    let [step, _] = SLOT_WINDOWS;
    let (window, offset) = (((at - fed) / step) as u32, ((at - fed) % step) as u32);
    Record([SLOT_TAG, PRESENT | kind, window, offset, bytes, stride, at as u32, (at >> 32) as u32])
}

fn reference(index: u32) -> Record {
    let key = bound_material().expect("a bound material");
    Record([TABLE_REFERENCE_TAG, index, key.allocation as u32, (key.allocation >> 32) as u32, key.generation, 0, 0, 0])
}

fn block_word(step: usize) -> u32 {
    0x5151_0001 + step as u32
}

fn row_word(step: usize) -> u32 {
    0x6262_0001 + (step % ROW_ELEMENTS.len()) as u32
}

fn rows(fed: u64, step: usize) -> (u64, u32) {
    let bytes = ROW_ELEMENTS[step % ROW_ELEMENTS.len()] * TITLE_STRIDE;
    (fed + TITLE_BUFFER_BYTES - u64::from(bytes), bytes)
}

fn write_fed(fed: u64) {
    for (at, word) in BLOCKS_AT.into_iter().zip(BLOCKS) {
        write_title(fed + at, &[!word, 0, !word, word]);
    }
    for step in 0..=STEPS {
        let past = STEP * step as u64;
        write_title(fed + STEP_BLOCKS + past, &[!block_word(step), 0, !block_word(step), block_word(step)]);
    }
    for step in 0..ROW_ELEMENTS.len() {
        write_title(rows(fed, step).0 + PICKED_WORD, &[row_word(step)]);
    }
    for (at, word) in TYPED_AT.into_iter().zip(TYPED_WORDS) {
        write_title(fed + at, &std::array::from_fn::<_, 16, _>(|i| if i as u64 == PICKED_ELEMENT { word } else { !word }));
    }
    write_title(fed + STRIDED_AT + PICKED_WORD, &[STRIDED_WORD]);
    EnginePass { constants: fed + CONSTANTS_AT, raw: fed + RAW_AT, out: 0 }.write();
}

struct Rig {
    world: TitleWorld,
    pipeline: &'static HostPipeline,
    target: Target,
    title: Title,
    fed: u64,
    constants: Record,
    blocks: [Record; 2],
    last: Option<Views>,
    persistent: Option<u64>,
    indirect: bool,
    marked: u8,
}

fn fresh_pipeline() -> &'static HostPipeline {
    Box::leak(Box::new(graphics_pipeline(MATERIAL_PS)))
}

fn write_views(world: &TitleWorld, fed: u64, out_words: u32) {
    for (index, at) in TYPED.into_iter().zip(TYPED_AT) {
        world.buffer(world.handle(index), false, fed + at, 16, UINT);
    }
    world.buffer(world.handle(STRIDED), false, fed + STRIDED_AT, 4, Elements::Structured { stride: TITLE_STRIDE });
    world.buffer(world.handle(RAW), false, fed + RAW_AT, 4, Elements::Raw);
    world.buffer(world.handle(UNFED), false, world.memory + 0x100, 16, UINT);
    for out in 0..OUTS {
        world.buffer(world.handle(out_index(out)), true, out_at(fed, out), out_words, Elements::Raw);
    }
}

fn out_index(out: usize) -> u32 {
    let free = (8..TYPED[0]).chain(UNFED + 1..RECORDS);
    free.clone().nth(out % OUTS).expect("a record for every result")
}

fn out_at(fed: u64, out: usize) -> u64 {
    fed + OUT_AT + OUT_STEP * (out % OUTS) as u64
}

impl Rig {
    fn new() -> Option<Self> {
        Self::with_fed(TITLE_BUFFER_BYTES, write_fed, MATERIAL_PS, RESULTS as u32)
    }

    fn with_fed(bytes: u64, write: impl FnOnce(u64), ps: &'static [u8], out_words: u32) -> Option<Self> {
        let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
        let host = crate::host::host().unwrap();
        if !admitted(host) {
            return None;
        }
        crate::shader_replace::open().unwrap();
        world.heap.host().and_then(HostHeap::identity).expect("an identity heap before the title writes a view");
        let fed = crate::descriptor::host::rig::title_buffer_sized(2, bytes);
        write(fed);
        write_title(world.memory + 0x100, &std::array::from_fn::<_, 16, _>(|i| if i as u64 == PICKED_ELEMENT { UNFED_WORD } else { 0 }));
        let card = Shadow::fed_copy_for_test(fed, bytes).expect("a fed heap");
        assert!(crate::heapfeed::fill(&card));
        write_views(&world, fed, out_words);
        material_bound(ALLOCATION);
        let constant = |at: u64, bytes: u32, place: u32| {
            world.constants(world.handle(PASS_RING + place), fed + at, bytes);
            record_at(&world, PASS_RING + place)
        };
        let constants = constant(CONSTANTS_AT, 32, 0);
        let blocks = [constant(BLOCKS_AT[0], 16, 1), constant(BLOCKS_AT[1], 16, 2)];
        let pipeline = Box::leak(Box::new(graphics_pipeline(ps)));
        BOUND.set(Some(pipeline));
        Some(Self {
            pipeline,
            target: Target::new(&host.device),
            title: Title::new(),
            fed,
            constants,
            blocks,
            last: None,
            persistent: None,
            indirect: false,
            marked: 0,
            world,
        })
    }

    fn identity(&self) -> &IdentityHeap {
        self.world.heap.host().and_then(HostHeap::identity).expect("an identity heap")
    }

    fn list(&mut self) -> (HostList, Box<State>) {
        self.last = None;
        let list = crate::host::host().unwrap().new_list().unwrap();
        self.target.bind(&list);
        (list, state_over(&self.world))
    }

    fn pass<'a>(&'a self, list: &'a HostList) -> Pass<'a> {
        let (host, pc) = (self.world.heap.host().unwrap(), self.identity());
        Pass { list, host, pc, pipeline: self.pipeline, meta: self.pipeline.pc_meta().unwrap(), compute: false }
    }

    fn views(&self, typed: usize, out: usize) -> Views {
        Views {
            raw: From::Index(RAW),
            typed: From::Index(TYPED[typed]),
            strided: From::Index(STRIDED),
            out,
            constants: From::Held(self.constants),
            block: From::Held(self.blocks[0]),
        }
    }

    fn moved(&self, typed: usize, out: usize, step: usize) -> Views {
        let (at, bytes) = rows(self.fed, step);
        Views { strided: From::Held(slot(at, 0, bytes, TITLE_STRIDE, self.fed)), ..self.stepped(typed, out, step) }
    }

    fn stepped(&self, typed: usize, out: usize, step: usize) -> Views {
        let block = slot(self.fed + STEP_BLOCKS + STEP * step as u64, SLOT_CONSTANT, 16, 0, self.fed);
        Views { block: From::Held(block), ..self.views(typed, out) }
    }

    fn tables(views: &Views) -> [[Entry; 3]; 2] {
        [
            [(SRV, 1, views.raw), (UAV, 2, From::Index(out_index(views.out))), (CBV, 0, views.constants)],
            [(SRV, 0, views.typed), (SRV, 1, views.strided), (CBV, 2, views.block)],
        ]
    }

    fn flush(&mut self, state: &mut State, views: &Views) -> u8 {
        let marked = std::mem::take(&mut self.marked);
        let tables = Self::tables(views);
        let last = self.last.replace(*views).map(|last| Self::tables(&last));
        let mut wanted = [None; TABLES];
        for (at, table) in tables.iter().enumerate() {
            let dirty = marked & 1 << at != 0 || last.is_none_or(|last| !same(&last[at], table));
            match self.persistent.filter(|_| at == MATERIAL) {
                Some(table) if dirty => state.set_table_noted(false, at as u32, table, None),
                Some(_) => {}
                None => wanted[at] = dirty.then_some((at as u32, &table[..])),
            }
        }
        if wanted.iter().all(Option::is_none) {
            return STAGED_FLUSH;
        }
        self.title.flush(&self.world, state, false, wanted, Runs::default())
    }

    fn fill_tables(&mut self, state: &mut State, views: &Views) {
        for (at, table) in Self::tables(views).iter().enumerate() {
            let [_, layout, handle, space] = self.title.offer(&self.world, at, at as u32, table);
            self.title.fills += 1;
            self.title.fill(space, table);
            state.set_table_noted(false, at as u32, handle as u64, Some(layout as u64));
        }
    }

    fn draw(&mut self, list: &HostList, state: &mut State, views: &Views) -> u64 {
        self.flush(state, views);
        state.native_indirect(self.indirect);
        assert!(state.bind(list, self.pipeline, false));
        state.native_indirect(false);
        unsafe { list.list().DrawInstanced(3, 1, 0, 0) };
        out_at(self.fed, views.out)
    }

    fn run(&self, list: HostList, state: Box<State>) {
        let host = crate::host::host().unwrap();
        list.mark_work();
        list.close();
        host.execute(&[&list]);
        assert_eq!(host.log_messages(), None, "the draws are valid");
        drop(state);
    }

    fn expect(&self, draws: &[(u64, [u32; 3])]) {
        let host = crate::host::host().unwrap();
        let expected = draws.iter().map(|&(_, [typed, strided, block])| {
            vec![typed + 1, strided, block, EnginePass::RAW, EnginePass::DIRECT, EnginePass::BYTES]
        });
        let places: Vec<_> = draws.iter().map(|&(out, ..)| (out, RESULTS)).collect();
        assert_eq!(stored(host, &places), expected.collect::<Vec<_>>());
        assert_eq!(host.log_messages(), None, "the D3D12 debug layer reported an error");
    }
}

fn relayed(test: &str, modes: &[&[(&str, &str)]]) -> bool {
    let Some((first, rest)) = modes.split_first() else { return false };
    if !relay(in_child_with(test, first)) {
        return false;
    }
    for mode in rest {
        relay(in_child_with(test, mode));
    }
    true
}

fn counted(state: &State, counts: &[Count]) -> Vec<u64> {
    let tally = state.native_tally();
    counts.iter().map(|&count| tally.of(count)).collect()
}

fn reasons(state: &State) -> Vec<(Fallback, u64)> {
    const ALL: [Fallback; Fallback::COUNT] = [
        Fallback::Unlinked, Fallback::UnsupportedRoute, Fallback::Pending, Fallback::Nonfed, Fallback::OwnerChanged,
        Fallback::Bounds, Fallback::NoBias, Fallback::Shape, Fallback::Copyback, Fallback::Alias, Fallback::Rtas,
        Fallback::Sampler, Fallback::GlobalUncertified, Fallback::ExternalRoot, Fallback::CapSpans,
        Fallback::CapUses, Fallback::CapGlobals, Fallback::CapPage, Fallback::CapOther, Fallback::P3Store,
    ];
    let tally = state.native_tally();
    ALL.into_iter().map(|why| (why, tally.fallen(why))).filter(|(_, fell)| *fell != 0).collect()
}

fn checks(state: &State) -> [u64; 2] {
    let tally = state.native_tally();
    [tally.of(Count::VerifyChecked), tally.of(Count::VerifyMismatches)]
}

fn checked(draws: u64) -> [u64; 2] {
    let stride = crate::perf_flags::pc_material_verify_stride();
    [if stride == 0 { 0 } else { draws.div_ceil(stride) }, 0]
}

fn untouched_by_tables(state: &State) {
    let rec = state.pc.as_deref().unwrap();
    assert_eq!((rec.mat[HITS], rec.mat[PUBLISHES], rec.directs.iter().flatten().count()), (0, 0, 0), "no direct binding");
    assert_eq!((rec.work[PACK_HIT], rec.work[PACK_MISS]), (0, 0), "no row is packed");
    assert!(rec.seen.is_empty() && rec.rows.iter().all(Option::is_none), "no entry is resolved from a table");
}

#[test]
fn pc_native_fed_window_respects_shrinking_logical_lengths() {
    let test = "draw::pc_pass::tests::native::pc_native_fed_window_respects_shrinking_logical_lengths";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    fed_window_prefixes(false);
}

#[test]
fn pc_native_fed_window_reads_each_partial_vector_prefix() {
    let test = "draw::pc_pass::tests::native::pc_native_fed_window_reads_each_partial_vector_prefix";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    fed_window_prefixes(true);
}

#[test]
fn pc_native_ring_slot_reuses_a_fed_zero_tail_without_transient_descriptors() {
    let test = "draw::pc_pass::tests::native::pc_native_ring_slot_reuses_a_fed_zero_tail_without_transient_descriptors";
    if relayed(test, &[&VERIFIED]) {
        return;
    }

    const AT: u64 = 0xe00c;
    const STRIDE: u64 = 0x100;
    const TOKEN: u64 = 4;
    const WORDS: [u32; 4] = [0x7373_0111, 0x7373_0222, 0x7373_0333, 0x7373_0444];
    let ps = include_bytes!("../../../../../larp-shader/tests/pc-fixtures/material-vector-ps.dxbc");
    let Some(mut rig) = Rig::with_fed(TITLE_BUFFER_BYTES, |fed| {
        write_fed(fed);
        for live in 0..=4 {
            let mut words = [0xa1a1_a1a1; 9];
            words[..live].copy_from_slice(&WORDS[..live]);
            words[live..live + 4].fill(0);
            write_title(fed + AT + STRIDE * live as u64 + PICKED_WORD, &words);
        }
    }, ps, 9) else { return };

    let mut pipeline = graphics_pipeline(ps);
    let meta = Arc::make_mut(pipeline.pc_meta.as_mut().unwrap());
    let at = meta.bindings.iter().zip(&meta.plan.binding_reads).position(|(binding, &read)| {
        meta.plan.reads.get(read as usize).is_some_and(|read| read.table_slot == MATERIAL as u8
            && read.entry == 1 && binding.metadata.byte_length.is_some())
    }).unwrap();
    meta.plan.raw_srv_zero_tail[at] = true;
    meta.plan.raw_srv_min[at] = 0;
    rig.pipeline = Box::leak(Box::new(pipeline));
    BOUND.set(Some(rig.pipeline));
    crate::pc_bindless::use_tail_validation(|_, bytes, constant, token| !constant && token == TOKEN
        && (PICKED_WORD as u32..=PICKED_WORD as u32 + 16).contains(&bytes));

    let (list, mut state) = rig.list();
    let mut places = Vec::new();
    let mut expected = Vec::new();
    for live in 0..=4 {
        let address = rig.fed + AT + STRIDE * live as u64;
        let kind = PRESENT | SLOT_RAW | (1 << 28) | (4 << SLOT_TEXEL_SHIFT) | DXGI_FORMAT_R32_TYPELESS.0 as u32;
        let record = Record([SLOT_TAG, kind, TOKEN as u32, 0, PICKED_WORD as u32 + 4 * live as u32,
            0, address as u32, (address >> 32) as u32]);
        let views = Views { strided: From::Held(record), ..rig.views(0, live) };
        rig.draw(&list, &mut state, &views);
        places.push((out_at(rig.fed, live), 9));
        let words: [u32; 4] = std::array::from_fn(|at| if at < live { WORDS[at] } else { 0 });
        let mut row = vec![TYPED_WORDS[0] + 1, words[0], BLOCKS[0], EnginePass::RAW, EnginePass::DIRECT, EnginePass::BYTES];
        row.extend_from_slice(&words[1..]);
        expected.push(row);
    }

    assert_eq!(checks(&state), checked(5));
    assert!(reasons(&state).is_empty());
    let rec = state.pc.as_deref().unwrap();
    assert_eq!(rec.work[Z1_OWNED_TAIL], 5);
    assert_eq!(rec.work[Z1_TRANSIENT_CREATES], 0);
    let before = counted(&state, &[Count::Restages, Count::CleanReuses]);
    crate::descriptor::retire_ring_descriptors(0);
    assert!(state.bind(&list, rig.pipeline, false));
    assert_eq!(counted(&state, &[Count::Restages, Count::CleanReuses]), [before[0], before[1] + 1]);
    assert_eq!(checks(&state), checked(6));
    rig.run(list, state);
    assert_eq!(stored(crate::host::host().unwrap(), &places), expected);
}

#[test]
fn pc_native_rotating_zero_tail_ranges_make_no_descriptors_and_an_interior_slice_stays_bounded() {
    let test = "draw::pc_pass::tests::native::pc_native_rotating_zero_tail_ranges_make_no_descriptors_and_an_interior_slice_stays_bounded";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }

    const AT: u64 = 0xe00c;
    const STRIDE: u64 = 0x100;
    const FRAMES: usize = 6;
    const LIVE: u32 = 0xa1a1_a1a1;
    let word = |frame: usize| 0x7373_0100 + frame as u32;
    let ps = include_bytes!("../../../../../larp-shader/tests/pc-fixtures/material-vector-ps.dxbc");
    let Some(mut rig) = Rig::with_fed(TITLE_BUFFER_BYTES, |fed| {
        write_fed(fed);
        for frame in 0..FRAMES {
            write_title(fed + AT + STRIDE * frame as u64 + PICKED_WORD, &[word(frame), 0, 0, 0, 0, LIVE, LIVE, LIVE, LIVE]);
        }
        write_title(fed + AT + STRIDE * FRAMES as u64 + PICKED_WORD, &[word(FRAMES), LIVE, LIVE, LIVE, LIVE, LIVE]);
    }, ps, 9) else { return };

    let mut pipeline = graphics_pipeline(ps);
    let meta = Arc::make_mut(pipeline.pc_meta.as_mut().unwrap());
    let at = meta.bindings.iter().zip(&meta.plan.binding_reads).position(|(binding, &read)| {
        meta.plan.reads.get(read as usize).is_some_and(|read| read.table_slot == MATERIAL as u8
            && read.entry == 1 && binding.metadata.byte_length.is_some())
    }).unwrap();
    meta.plan.raw_srv_zero_tail[at] = true;
    meta.plan.raw_srv_min[at] = 0;
    rig.pipeline = Box::leak(Box::new(pipeline));
    BOUND.set(Some(rig.pipeline));
    static FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    crate::pc_bindless::use_tail_validation(|_, bytes, constant, generation| {
        !constant && bytes == PICKED_WORD as u32 + 4 && generation == FRAME.load(Ordering::Relaxed)
    });
    crate::descriptor::use_range_sources(|_, _| 3);
    let counts = || (crate::descriptor::host::exact_producer_counts(), crate::descriptor::host::raw_record_counts());

    let bytes = PICKED_WORD as u32 + 4;
    let address = |frame: usize| rig.fed + AT + STRIDE * frame as u64;
    let addresses: [u64; FRAMES + 1] = std::array::from_fn(address);
    let before = counts();
    let (list, mut state) = rig.list();
    let mut places = Vec::new();
    let mut expected = Vec::new();
    let mut show = |rig: &mut Rig, state: &mut State, step: usize, record: Record| {
        let views = Views { strided: From::Held(record), ..rig.views(0, step) };
        rig.draw(&list, state, &views);
        places.push((out_at(rig.fed, step), 9));
        expected.push(vec![TYPED_WORDS[0] + 1, word(step), BLOCKS[0], EnginePass::RAW, EnginePass::DIRECT, EnginePass::BYTES, 0, 0, 0]);
    };
    for (frame, &address) in addresses[..FRAMES].iter().enumerate() {
        let generation = 1 + frame as u32;
        FRAME.store(u64::from(generation), Ordering::Relaxed);
        crate::descriptor::retire_ring_descriptors(0);
        let kind = PRESENT | SLOT_RAW | (1 << 28) | (4 << SLOT_TEXEL_SHIFT) | DXGI_FORMAT_R32_TYPELESS.0 as u32;
        let record = Record([SLOT_TAG, kind, generation, 0, bytes, 0, address as u32, (address >> 32) as u32]);
        show(&mut rig, &mut state, frame, record);
    }
    assert_eq!(counts(), before);
    {
        let rec = state.pc.as_deref().unwrap();
        assert_eq!((rec.work[Z1_OWNED_TAIL], rec.work[Z1_TRANSIENT_CREATES]), (FRAMES as u64, 0));
    }

    let ((), steady) = crate::pacing::counting::allocations(|| {
        for _ in 0..8 {
            crate::descriptor::retire_ring_descriptors(0);
            assert!(state.bind(&list, rig.pipeline, false));
        }
    });
    assert_eq!(counts(), before);
    assert!(crate::perf_flags::pc_material_verify() || steady == 0, "{steady} allocations");

    let slice = addresses[FRAMES];
    let fed = crate::heapfeed::copy_holding(slice, u64::from(bytes)).unwrap();
    let mut words = Box::new([0u32; 8]);
    rig.world.buffer(words.as_mut_ptr() as u64, false, slice, bytes / 4, Elements::Raw);
    let (id, bias, tag) = rig.identity().exact_raw_record(fed, slice, u64::from(bytes)).unwrap();
    words[3..].copy_from_slice(&crate::descriptor::raw_record_words(
        id, bias, fed.id(), tag, crate::descriptor::EXACT_RAW_RECORD, rig.identity().raw_identity(),
    ).unwrap());
    show(&mut rig, &mut state, FRAMES, Record(*words));
    assert_eq!(checks(&state), checked(FRAMES as u64 + 9));
    assert!(reasons(&state).is_empty());

    let ([_, creates], [_, evictions, ..]) = counts();
    let pc = rig.identity();
    for step in 0..2 * FRAMES {
        pc.exact_raw_record_with_cap(fed, addresses[step % FRAMES], u64::from(bytes), 2).unwrap();
    }
    let ([_, now], [_, evicted, ..]) = counts();
    assert_eq!((now - creates, evicted - evictions), (2 * FRAMES as u64, 2 * FRAMES as u64 - 1));
    assert_eq!(crate::descriptor::host::stable_sources()[3], now);
    let [hits, _] = crate::descriptor::host::stable_hits();
    pc.exact_raw_record_with_cap(fed, addresses[FRAMES - 1], u64::from(bytes), 2).unwrap();
    assert_eq!(crate::descriptor::host::stable_hits()[0], hits + 1);
    assert_eq!(counts().0[1], now);
    rig.run(list, state);
    assert_eq!(stored(crate::host::host().unwrap(), &places), expected);
}

#[test]
fn pc_native_card_lists_read_zero_past_their_end_beside_live_neighbours() {
    let test = "draw::pc_pass::tests::native::pc_native_card_lists_read_zero_past_their_end_beside_live_neighbours";
    if !relayed(test, &[&VERIFIED, &STAGED]) {
        card_lists_read_zero_past_their_end::<0x100, 6>();
    }
}

#[test]
fn pc_native_cascade_slices_read_zero_past_their_end_and_leave_the_next_slice_alone() {
    let test = "draw::pc_pass::tests::native::pc_native_cascade_slices_read_zero_past_their_end_and_leave_the_next_slice_alone";
    if !relayed(test, &[&VERIFIED, &STAGED]) {
        card_lists_read_zero_past_their_end::<{ PICKED_WORD + 4 + 16 }, 4>();
    }
}

fn card_lists_read_zero_past_their_end<const STRIDE: u64, const LISTS: usize>() {
    const AT: u64 = 0xe00c;
    const FED: u64 = 2 * TITLE_BUFFER_BYTES;
    const LIVE: u32 = 0xa1a1_a1a1;
    let word = |list: usize| 0x7373_0100 + list as u32;
    let ps = include_bytes!("../../../../../larp-shader/tests/pc-fixtures/material-vector-ps.dxbc");
    let Some(mut rig) = Rig::with_fed(FED, |fed| {
        write_fed(fed);
        write_title(fed + AT, &vec![LIVE; (STRIDE * LISTS as u64 / 4) as usize]);
        for list in 0..LISTS {
            write_title(fed + AT + STRIDE * list as u64 + PICKED_WORD, &[word(list), LIVE, LIVE, LIVE, LIVE, LIVE, LIVE, LIVE, LIVE]);
        }
    }, ps, 9) else { return };

    let mut pipeline = graphics_pipeline(ps);
    let meta = Arc::make_mut(pipeline.pc_meta.as_mut().unwrap());
    let at = meta.bindings.iter().zip(&meta.plan.binding_reads).position(|(binding, &read)| {
        meta.plan.reads.get(read as usize).is_some_and(|read| read.table_slot == MATERIAL as u8
            && read.entry == 1 && binding.metadata.byte_length.is_some())
    }).unwrap();
    meta.plan.raw_srv_zero_tail[at] = true;
    meta.plan.raw_srv_min[at] = 0;
    rig.pipeline = Box::leak(Box::new(pipeline));
    BOUND.set(Some(rig.pipeline));
    crate::pc_bindless::use_tail_validation(|_, bytes, constant, generation| {
        !constant && bytes == PICKED_WORD as u32 + 4 && generation == 1
    });
    let own = (rig.fed + AT) as usize;
    crate::heapfeed::cards_own(&[(own, own + STRIDE as usize * LISTS)]);

    let bytes = PICKED_WORD as u32 + 4;
    let whole = (rig.fed + AT, ((STRIDE * (LISTS as u64 - 1) + PICKED_WORD) / 4) as usize + 9);
    let mut kept: Vec<u32> = (0..whole.1).map(|word| unsafe { ((whole.0 + 4 * word as u64) as *const u32).read() }).collect();
    let (list, mut state) = rig.list();
    let (mut places, mut expected) = (Vec::new(), Vec::new());
    for step in 0..LISTS {
        let address = rig.fed + AT + STRIDE * step as u64;
        assert!(crate::heapfeed::clear_tail(address + u64::from(bytes)));
        kept[(address - whole.0) as usize / 4 + bytes as usize / 4..][..4].fill(0);
        let kind = PRESENT | SLOT_RAW | (1 << 28) | (4 << SLOT_TEXEL_SHIFT) | DXGI_FORMAT_R32_TYPELESS.0 as u32;
        let record = Record([SLOT_TAG, kind, 1, 0, bytes, 0, address as u32, (address >> 32) as u32]);
        let views = Views { strided: From::Held(record), ..rig.views(0, step) };
        rig.draw(&list, &mut state, &views);
        places.push((out_at(rig.fed, step), 9));
        expected.push(vec![TYPED_WORDS[0] + 1, word(step), BLOCKS[0], EnginePass::RAW, EnginePass::DIRECT, EnginePass::BYTES, 0, 0, 0]);
    }
    assert!(!crate::heapfeed::clear_tail(rig.fed + FED - 8));
    assert_eq!(checks(&state), checked(LISTS as u64));
    assert!(reasons(&state).is_empty());
    let rec = state.pc.as_deref().unwrap();
    assert_eq!((rec.work[Z1_OWNED_TAIL], rec.work[Z1_TRANSIENT_CREATES]), (LISTS as u64, 0));
    rig.run(list, state);
    let host = crate::host::host().unwrap();
    assert_eq!(stored(host, &places), expected);
    assert!(stored(host, &[whole]) == [&kept[..]], "a word other than a tail changed");
    for (list, slice) in kept.chunks(STRIDE as usize / 4).enumerate().take(if STRIDE > PICKED_WORD { LISTS } else { 0 }) {
        assert_eq!(slice[PICKED_WORD as usize / 4], word(list));
        assert!(slice[..PICKED_WORD as usize / 4].iter().all(|&word| word == LIVE), "slice {list} lost live words");
    }
}

fn fed_window_prefixes(vector: bool) {
    const AT: u64 = 0xe00c;
    const WORDS: [u32; 4] = [0x7373_0111, 0x7373_0222, 0x7373_0333, 0x7373_0444];
    let (ps, widths, cases): (_, _, &[_]) = if vector {
        (include_bytes!("../../../../../larp-shader/tests/pc-fixtures/material-vector-ps.dxbc").as_slice(),
            9, &[4, 1, 2, 0, 3, 4])
    } else {
        (MATERIAL_PS, RESULTS as u32, &[4, 3, 4])
    };
    let Some(mut rig) = Rig::with_fed(SLOT_WINDOWS[1], |fed| {
        write_fed(fed);
        write_title(fed + AT + PICKED_WORD, &WORDS);
    }, ps, widths) else { return };
    let window = rig.identity().fed_window(0).unwrap();
    assert_eq!(window.bytes, 128 << 20);
    let verify = crate::perf_flags::pc_material_verify();
    let meta = rig.pipeline.pc_meta().unwrap();
    let binding = meta.bindings.iter().zip(&meta.plan.binding_reads).find_map(|(binding, &read)| {
        let read = meta.plan.reads.get(read as usize)?;
        (read.table_slot == MATERIAL as u8 && read.entry == 1 && binding.metadata.byte_length.is_some())
            .then_some(binding)
    }).unwrap();
    let at = meta.bindings.iter().position(|candidate| std::ptr::eq(candidate, binding)).unwrap();
    let min = meta.plan.raw_srv_min[at];
    let exact = larp_shader_abi::pc::pc_exact_raw_dword_bounds();
    assert_eq!(min, if exact { PICKED_WORD as u32 + if vector { 16 } else { 4 } } else { 0 });
    let length = binding.metadata.byte_length.unwrap();
    let bias = binding.metadata.raw_bias.unwrap();
    assert!(!matches!(length, PcBindingLocation::PassIdBlock(_)));
    let (list, mut state) = rig.list();
    let draw = |rig: &mut Rig, state: &mut State, step: usize, live: u32| {
        let (kind, bytes, stride) = if vector {
            (SLOT_RAW | 4 << SLOT_TEXEL_SHIFT | DXGI_FORMAT_R32_TYPELESS.0 as u32, PICKED_WORD as u32 + live * 4, 0)
        } else {
            (0, live * TITLE_STRIDE, TITLE_STRIDE)
        };
        let strided = From::Held(slot(rig.fed + AT, kind, bytes, stride, rig.fed));
        let views = Views { strided, ..rig.views(0, step) };
        let flush = rig.flush(state, &views);
        assert_eq!(flush, if verify { VERIFIED_FLUSH } else { STAGED_FLUSH });
        assert!(state.bind(&list, rig.pipeline, false));
        if verify {
            let words_at = |place| {
                let (ordinal, dword) = match place {
                    PcBindingLocation::MaterialRow { dword } => (PcRootOrdinal::MaterialIdCbv, dword),
                    PcBindingLocation::PassIdBlock(at) => (PcRootOrdinal::PassIdBlockCbv, at.index),
                    _ => panic!("expected a length or bias in a CBV"),
                };
                let pc = rig.identity();
                let gpu = state.sent.current_cbv(&list, false, ordinal.as_u32()).unwrap();
                let start = pc.records().dword_of(gpu).unwrap();
                pc.records().live_words_at(start + dword, 1)[0]
            };
            let raw_bias = if bytes >= min { AT as u32 } else { (AT % 16) as u32 };
            assert_eq!((words_at(bias), words_at(length)), (raw_bias, bytes));
        }
        unsafe { list.list().DrawInstanced(3, 1, 0, 0) };
    };
    draw(&mut rig, &mut state, cases.len(), cases[0]);
    let heap = std::ptr::from_ref(rig.identity()) as usize;
    let costs = |state: &State| {
        let rec = state.pc.as_deref().unwrap();
        (rec.slots.raw_creates, rec.work[SLOT_EXACT], rec.work[SHORT_SRV_EXACT])
    };
    for (step, &live) in cases.iter().enumerate() {
        let short = exact && live < 4;
        let before = costs(&state);
        let mut run = || draw(&mut rig, &mut state, step, live);
        if short || verify {
            run();
        } else {
            let ((), allocations) = unblocked_by(
                move || unsafe { &*(heap as *const IdentityHeap) }.hold_shared_locks(),
                || crate::pacing::counting::allocations(run),
            );
            assert_eq!(allocations, 0, "warmed flush and draw allocations at step {step}");
        }
        let after = costs(&state);
        if short {
            assert!(after.2 > before.2, "short SRV at step {step}");
        } else {
            assert_eq!(after, before, "windowed SRV at step {step}");
        }
    }
    assert!(reasons(&state).is_empty());
    assert_eq!(counted(&state, &[Count::LegacyPacks]), [0]);
    assert_eq!(checks(&state), checked(cases.len() as u64 + 1));
    untouched_by_tables(&state);
    let rec = state.pc.as_deref().unwrap();
    assert_eq!(rec.work[SHORT_SRV_EXACT] > 0, exact);
    assert!(rec.work[SLOT_WINDOW_SRV] > 0);
    let places: Vec<_> = (0..cases.len()).map(|step| (out_at(rig.fed, step), widths as usize)).collect();
    let expected: Vec<_> = cases.iter().map(|&live| {
        let count = if vector { live } else { u32::from(u64::from(live) > PICKED_ELEMENT) };
        let words: [u32; 4] = std::array::from_fn(|k| if k < count as usize { WORDS[k] } else { 0 });
        let mut result = vec![TYPED_WORDS[0] + 1, words[0], BLOCKS[0], EnginePass::RAW, EnginePass::DIRECT, EnginePass::BYTES];
        if vector {
            result.extend_from_slice(&words[1..]);
        }
        result
    }).collect();
    rig.run(list, state);
    assert_eq!(stored(crate::host::host().unwrap(), &places), expected);
    println!("PASS SM 6.6 128 MiB window, vector={vector}, verify={verify}, exact endpoints for shortened views and zero legacy packs or VERIFY mismatches");
}

#[test]
fn pc_native_packets_follow_slots_that_move_through_direct_and_indirect_mesh_draws() {
    let test = "draw::pc_pass::tests::native::pc_native_packets_follow_slots_that_move_through_direct_and_indirect_mesh_draws";
    if relayed(test, &[&VERIFIED, &STAGED, &SAMPLED, &FAST_WRITES]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    let mut drawn = Vec::new();
    let eager = eager_publishes();
    for (mesh, indirect) in [(true, false), (true, true), (false, false)] {
        let mut pipeline = graphics_pipeline(MATERIAL_PS);
        pipeline.mesh = mesh;
        rig.pipeline = Box::leak(Box::new(pipeline));
        BOUND.set(Some(rig.pipeline));
        rig.indirect = indirect;
        let (list, mut state) = rig.list();
        for step in 0..STEPS {
            let typed = step % 3;
            let views = rig.moved(typed, drawn.len(), step);
            drawn.push((rig.draw(&list, &mut state, &views), [TYPED_WORDS[typed], row_word(step), block_word(step)]));
        }
        let draws = STEPS as u64;
        assert_eq!((reasons(&state), counted(&state, &[Count::LegacyPacks])), (vec![], vec![0]));
        let families = [Count::MeshAdmitted, Count::MeshDirectAdmitted, Count::MeshIndirectAdmitted, Count::RasterAdmitted];
        let wanted = match (mesh, indirect) {
            (true, false) => [draws, draws, 0, 0],
            (true, true) => [draws, 0, draws, 0],
            _ => [0, 0, 0, draws],
        };
        assert_eq!(counted(&state, &families), wanted);
        assert_eq!(checks(&state), checked(draws));
        untouched_by_tables(&state);
        assert_eq!(list.fills_deferred(), 0, "no constants are filled later");
        rig.run(list, state);
    }
    assert_eq!(eager_publishes(), eager, "no view is made by a draw");
    assert!(rig.title.fills == 0 || crate::perf_flags::pc_material_verify(), "only verify fills a table");
    rig.expect(&drawn);
    println!("PASS SM 6.6 native packets with slots that move");
}

#[test]
fn pc_native_b6_records_across_direct_indirect_rect_and_direct() {
    use crate::pipeline::pc_root::pc_rect_mesh_command_signature_args;

    let test = "draw::pc_pass::tests::native::pc_native_b6_records_across_direct_indirect_rect_and_direct";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    const ITEM: u64 = 0x200;
    const HEAP: u64 = 0x220;
    const RECT: u64 = 0x240;
    let Some(mut rig) = Rig::with_fed(TITLE_BUFFER_BYTES, |fed| {
        write_fed(fed);
        write_title(fed + ITEM, &[3, 1, 0, 0]);
        write_title(fed + HEAP, &[3, 1, 0, 0]);
        write_title(fed + RECT, &[2, 0, 0, 1, 3, 1, 0, 0]);
    }, MATERIAL_PS, RESULTS as u32) else { return };
    let host = crate::host::host().unwrap();
    let (buffer, start, _) = crate::heapfeed::card_buffer_ref().unwrap();
    let base = rig.fed - start;
    let root = crate::pipeline::pc_root::universal_pc_root(&host.device).unwrap();
    let ordinary = host_signature_made(0, 16).unwrap();
    let mut args = pc_rect_mesh_command_signature_args();
    let rect_param = unsafe { args[0].Anonymous.Constant.RootParameterIndex };
    let material_param = PcRootOrdinal::MaterialIdCbv.as_u32();
    assert_eq!((rect_param, material_param), (7, 9));
    assert_eq!(args[1].Type, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH);
    // Use the rect signature's root-constant argument with the raster fixture's work opcode.
    args[1].Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW;
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: 32,
        NumArgumentDescs: args.len() as u32,
        pArgumentDescs: args.as_ptr(),
        NodeMask: 0,
    };
    let mut rect = None;
    unsafe { host.device.CreateCommandSignature(&desc, &root, &mut rect) }.unwrap();
    let rect: ID3D12CommandSignature = rect.unwrap();
    let (list, mut state) = rig.list();
    let mut records = Vec::new();
    let mut expected = Vec::new();
    let sent_rect = [1, 0, 0, 1];
    for (step, command) in [None, Some(ITEM), Some(HEAP), Some(RECT), None].into_iter().enumerate() {
        let typed = step % TYPED.len();
        let views = rig.stepped(typed, step, step);
        assert_eq!(rig.flush(&mut state, &views), VERIFIED_FLUSH);
        assert!(state.bind(&list, rig.pipeline, false));
        let (dword, words) = state.native_record_words(false).expect("a fresh b6 record");
        let material = rig.identity().material_va(dword);
        assert_eq!(state.sent.current_cbv(&list, false, material_param), Some(material));
        assert_eq!(material % 256, 0);
        let room = words.len().next_multiple_of(crate::pc_bindless::emit::CBV_DWORDS as usize);
        let live = rig.identity().records().live_words_at(dword, room);
        assert!(live[words.len()..].iter().all(|&word| word == 0));
        assert!(records.iter().all(|(old, payload)| (old != &dword) && (payload != &words)));
        records.push((dword, words));
        unsafe {
            match command {
                Some(RECT) => {
                    assert!(state.sent.emit_constants(&list, false, rect_param, &sent_rect));
                    assert!(!state.sent.emit_constants(&list, false, rect_param, &sent_rect));
                    list.list().ExecuteIndirect(&rect, 1, buffer, base + RECT, None, 0);
                    state.sent.forget(false, rect_param);
                    assert!(state.sent.emit_constants(&list, false, rect_param, &sent_rect));
                    assert_eq!(state.sent.current_cbv(&list, false, material_param), Some(material));
                }
                Some(offset) => list.list().ExecuteIndirect(&ordinary, 1, buffer, base + offset, None, 0),
                None => list.list().DrawInstanced(3, 1, 0, 0),
            }
        }
        expected.push((out_at(rig.fed, step), [TYPED_WORDS[typed], STRIDED_WORD, block_word(step)]));
    }
    for (dword, words) in records {
        assert_eq!(&*rig.identity().records().live_words_at(dword, words.len()), words);
    }
    let empty = HostPipeline::new(
        &[crate::pipeline::shader("vertex", VS)],
        Some(&GraphicsState::single_target(DXGI_FORMAT_R32G32B32A32_FLOAT)),
        false,
    ).unwrap();
    assert_eq!(material_dwords(empty.pc_meta().unwrap()), 0);
    assert!(state.bind(&list, &empty, false));
    assert_eq!(state.sent.current_cbv(&list, false, material_param), Some(rig.identity().material_va(0)));
    assert_eq!(checks(&state), [6, 0]);
    assert!(reasons(&state).is_empty());
    untouched_by_tables(&state);
    rig.run(list, state);
    rig.expect(&expected);
    println!("PASS SM 6.6 direct -> item indirect -> heap indirect -> rect argument -> direct, five b6 records, zero ordinal 9 and 7 staleness, six VERIFY checks");
}

#[test]
fn pc_native_packets_admit_every_mix_of_views_slots_and_constants() {
    let test = "draw::pc_pass::tests::native::pc_native_packets_admit_every_mix_of_views_slots_and_constants";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    let mut mixes = Vec::new();
    for typed in 0..3 {
        for slotted_rows in [false, true] {
            for block in 0..3 {
                mixes.push((typed, slotted_rows, block));
            }
        }
    }
    let (list, mut state) = rig.list();
    let mut drawn = Vec::new();
    for (at, &(typed, slotted_rows, block)) in mixes.iter().enumerate() {
        let moved = rig.moved(typed, at, at);
        let mut views = rig.views(typed, at);
        let mut words = [TYPED_WORDS[typed], STRIDED_WORD, BLOCKS[block.min(1)]];
        if slotted_rows {
            (views.strided, words[1]) = (moved.strided, row_word(at));
        }
        match block {
            2 => (views.block, words[2]) = (moved.block, block_word(at)),
            block => views.block = From::Held(rig.blocks[block]),
        }
        for _ in 0..2 {
            drawn.push((rig.draw(&list, &mut state, &views), words));
        }
    }
    let draws = 2 * mixes.len() as u64;
    assert_eq!((reasons(&state), counted(&state, &[Count::RasterAdmitted, Count::LegacyPacks])), (vec![], vec![draws, 0]));
    assert_eq!(counted(&state, &[Count::CleanReuses]), [draws / 2], "the second draw of each mix reads the packet of the first");
    assert_eq!(checks(&state), checked(draws));
    untouched_by_tables(&state);
    rig.run(list, state);
    rig.expect(&drawn);
    println!("PASS SM 6.6 native packets of {} mixes", mixes.len());
}

#[test]
fn pc_native_open_textures_follow_the_views_of_admitted_packets_on_every_list() {
    use super::inline_views::{placed_texture, unmakeable_texture_at_an_object};
    let test = "draw::pc_pass::tests::native::pc_native_open_textures_follow_the_views_of_admitted_packets_on_every_list";
    if relayed(test, &[&STAGED]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    unmakeable_texture_at_an_object(title_buffer(4), rig.world.handle(TYPED[1]));
    placed_texture(crate::mips::HANDLE | 0x100_0012, false, rig.world.handle(TYPED[2]));
    placed_texture(title_buffer(5), true, rig.world.handle(out_index(1)));
    let cases = [
        ("buffers", 0, 0, false),
        ("placed where no texture can be made", 1, 0, true),
        ("mip handle", 2, 0, false),
        ("stored placed texture, null on the host", 0, 1, false),
    ];
    for (name, typed, out, open) in cases {
        for nth in 0..2 {
            let (list, mut state) = rig.list();
            let views = rig.views(typed, out);
            rig.flush(&mut state, &views);
            assert!(state.bind(&list, rig.pipeline, false));
            let packed = (reasons(&state), counted(&state, &[Count::RasterAdmitted, Count::LegacyPacks]));
            assert_eq!(packed, (vec![], vec![1, 0]), "{name} on list {nth}");
            list.close();
            assert_eq!(list.texture_touch_for_test().0, open, "{name} on list {nth}");
        }
    }
    let stored = out_index(1);
    let fact = rig.identity().published().get(stored, identity_of(record_at(&rig.world, stored))).unwrap();
    assert!(fact.has(crate::pc_bindless::emit::Fact::NULL) && !rig.world.heap.host().unwrap().keeps(stored));
    println!("PASS SM 6.6 native packets keep open textures");
}

#[test]
fn pc_native_packets_are_read_again_until_what_they_read_changes() {
    let test = "draw::pc_pass::tests::native::pc_native_packets_are_read_again_until_what_they_read_changes";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    const WATCHED: [Count; 6] =
        [Count::RasterAdmitted, Count::CleanReuses, Count::MaterialWrites, Count::StagedFlushes, Count::Restages, Count::LegacyPacks];
    let (list, mut state) = rig.list();
    let first = rig.views(0, 0);
    let mut drawn = vec![(rig.draw(&list, &mut state, &first), [TYPED_WORDS[0], STRIDED_WORD, BLOCKS[0]])];
    assert_eq!(counted(&state, &WATCHED), [1, 0, 1, 0, 0, 0]);
    let record = state.native_record_words(false).expect("a record of the list's own");
    assert!(list.holds(|room: &Arc<RecordRoom>| room.contains(record.0, record.1.len() as u32)));

    rig.draw(&list, &mut state, &first);
    assert_eq!(counted(&state, &WATCHED), [2, 1, 1, 0, 0, 0], "nothing dirty: the packet and its record are read again");
    assert_eq!(state.native_record_words(false), Some(record.clone()));

    rig.marked = 1 << MATERIAL;
    rig.draw(&list, &mut state, &first);
    assert_eq!(counted(&state, &WATCHED), [3, 1, 1, 1, 0, 0], "a refill moves the epoch but keeps identical material words");
    assert_eq!(state.native_record_words(false), Some(record.clone()));

    let second = rig.views(1, 0);
    rig.draw(&list, &mut state, &second);
    assert_eq!(counted(&state, &WATCHED), [4, 1, 2, 2, 0, 0], "another view is another record");
    let other = state.native_record_words(false).unwrap();
    assert!(other.0 != record.0 && other.1 != record.1);
    assert_eq!(*rig.identity().records().live_words_at(record.0, record.1.len()), *record.1, "the first is not written over");

    rig.world.buffer(rig.world.handle(TYPED[1]), false, rig.fed + TYPED_AT[2], 16, UINT);
    drawn.push((rig.draw(&list, &mut state, &second), [TYPED_WORDS[2], STRIDED_WORD, BLOCKS[0]]));
    assert_eq!(counted(&state, &WATCHED), [5, 1, 2, 2, 1, 0], "a view written again is read again with no dirty table");
    drawn[0].1 = [TYPED_WORDS[2], STRIDED_WORD, BLOCKS[0]];

    rig.pipeline = fresh_pipeline();
    BOUND.set(Some(rig.pipeline));
    let third = rig.views(0, 1);
    drawn.push((rig.draw(&list, &mut state, &third), [TYPED_WORDS[0], STRIDED_WORD, BLOCKS[0]]));
    assert_eq!(counted(&state, &WATCHED), [6, 1, 3, 3, 1, 0], "another pipeline reads every slot for itself");
    assert_eq!(state.native_tally().fallbacks(), 0);
    let misses = counted(&state, &[
        Count::ColdList, Count::PipelineKey, Count::MovedTable, Count::LooseRoots, Count::Globals,
        Count::Revision, Count::Stamp, Count::ExpiredSpan, Count::Refusal,
    ]);
    assert_eq!(&misses[..5], &[1, 1, 2, 0, 0]);
    assert_eq!(misses[5] + misses[6], 1);
    assert_eq!(misses.iter().sum::<u64>(), 5);
    assert_eq!(checks(&state), checked(6));
    untouched_by_tables(&state);
    rig.run(list, state);

    let (list, mut state) = rig.list();
    drawn.push((rig.draw(&list, &mut state, &rig.views(2, 2)), [TYPED_WORDS[2], STRIDED_WORD, BLOCKS[0]]));
    assert_eq!(counted(&state, &WATCHED), [1, 0, 1, 0, 0, 0], "a new list stages for itself");
    rig.run(list, state);
    drawn.remove(0);
    rig.expect(&drawn);
    println!("PASS SM 6.6 native packets read again");
}

#[test]
fn pc_native_table_epochs_follow_rows_and_keep_new_backing() {
    let test = "draw::pc_pass::tests::native::pc_native_table_epochs_follow_rows_and_keep_new_backing";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    let (list, mut state) = rig.list();
    let initial = rig.views(0, 0);
    rig.draw(&list, &mut state, &initial);
    let Root::Table(old) = state.roots_ref(false)[1] else { panic!("missing material table") };

    rig.marked = 1 << MATERIAL;
    rig.draw(&list, &mut state, &initial);
    let Root::Table(fresh) = state.roots_raw(false)[1] else { panic!("missing material table") };
    assert_ne!(old, fresh);
    if !crate::perf_flags::pc_material_verify() {
        assert_eq!(read_record::<8>(fresh), [0; 8]);
    }
    state.roots_ref(false);
    assert_eq!(read_record::<8>(fresh), read_record::<8>(old));

    let unused = [(SRV, 0, From::Index(TYPED[2]))];
    rig.title.flush(&rig.world, &mut state, false, [None, None, Some((2, &unused)), None], Runs::default());
    rig.draw(&list, &mut state, &initial);
    let next = rig.views(1, 0);
    let out = rig.draw(&list, &mut state, &next);
    assert_eq!(counted(&state, &[
        Count::ColdList, Count::CleanReuses, Count::UnreadTableMoves, Count::MovedTable, Count::PartialTableReuses,
    ]), [1, 1, 1, 2, 2]);
    assert_eq!((reasons(&state), checks(&state)), (vec![], checked(4)));
    let Root::Table(changed) = state.roots_ref(false)[1] else { panic!("missing material table") };
    let prior = read_record::<8>(fresh);
    let latest = read_record::<8>(changed);
    assert_eq!(prior.into_iter().zip(latest).filter(|(old, new)| old != new).count(), 1);
    rig.run(list, state);
    rig.expect(&[(out, [TYPED_WORDS[1], STRIDED_WORD, BLOCKS[0]])]);
}

#[test]
fn pc_native_displaced_backing_stays_readable_through_an_alias() {
    let test = "draw::pc_pass::tests::native::pc_native_displaced_backing_stays_readable_through_an_alias";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let mut rig = Rig::new().unwrap();
    let (list, mut state) = rig.list();
    rig.flush(&mut state, &rig.views(0, 0));
    let Root::Table(old) = state.roots_raw(false)[1] else { panic!("material") };
    state.set_table_noted(false, 2, old, None);
    if !crate::perf_flags::pc_material_verify() {
        assert_eq!(read_record::<8>(old), [0; 8]);
    }
    rig.flush(&mut state, &rig.views(1, 0));
    assert!(state.roots_raw(false)[2] == Root::Table(old));
    assert!(state.roots_raw(false)[1] != Root::Table(old));
    assert_eq!(read_record::<8>(old), reference(TYPED[0]).0);
    let Root::Table(new) = state.roots_ref(false)[1] else { panic!("material") };
    assert_eq!(read_record::<8>(new), reference(TYPED[1]).0);
    list.close();
}

fn remap_test_tables(pipeline: &mut HostPipeline, remap: impl Fn(u8) -> u8) {
    let meta = Arc::make_mut(pipeline.pc_meta.as_mut().unwrap());
    for read in &mut meta.plan.reads {
        read.table_slot = remap(read.table_slot);
    }
    for (source, _) in &mut meta.routes {
        match source {
            PcBindingSourceDesc::TableEntry { table_slot, .. }
            | PcBindingSourceDesc::TableEntryRawAlias { table_slot, .. }
            | PcBindingSourceDesc::TableDynamicArray { table_slot, .. } => *table_slot = remap(*table_slot),
            _ => {}
        }
    }
    for source in &mut meta.cbv_bank_sources {
        if let PcCbvBankSource::TableCbv { table_slot, .. } = source {
            *table_slot = remap(*table_slot);
        }
    }
    pipeline.native_plan = crate::pipeline::native_plan::NativePlan::new(meta);
}

#[test]
fn pc_native_table_increment_replaces_the_changed_uav_and_declares_its_span() {
    let test = "draw::pc_pass::tests::native::pc_native_table_increment_replaces_the_changed_uav_and_declares_its_span";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    let mut pipeline = graphics_pipeline(MATERIAL_PS);
    remap_test_tables(&mut pipeline, |slot| slot ^ 1);
    rig.pipeline = Box::leak(Box::new(pipeline));
    BOUND.set(Some(rig.pipeline));

    let tracked = crate::heapfeed::p3::TestScope::enter(crate::heapfeed::p3::Mode::WholeAux);
    let (list, mut state) = rig.list();
    let mut expected = Vec::new();
    for output in 0..2 {
        let [pass, material] = Rig::tables(&rig.views(0, output));
        rig.title.flush(&rig.world, &mut state, false, [
            (output == 0).then_some((0, &material[..])), Some((1, &pass)), None, None,
        ], Runs::default());
        assert!(state.bind(&list, rig.pipeline, false));
        unsafe { list.list().DrawInstanced(3, 1, 0, 0) };
        expected.push((out_at(rig.fed, output), [TYPED_WORDS[0], STRIDED_WORD, BLOCKS[0]]));
    }
    let spans = expected.iter().map(|&(out, _)| {
        let at = out as usize;
        (at, at + 4 * RESULTS)
    }).collect::<Vec<_>>();
    assert_eq!(tracked.tracked_spans(rig.fed as usize, rig.fed as usize + TITLE_BUFFER_BYTES as usize), spans);
    assert_eq!(counted(&state, &[Count::PartialTableReuses, Count::StoreSpans]), [1, 2]);
    assert_eq!((reasons(&state), checks(&state)), (vec![], checked(2)));
    rig.run(list, state);
    rig.expect(&expected);
}

#[test]
fn pc_native_draws_with_no_flush_of_their_own_read_the_staged_tables_and_none_is_dropped() {
    let test = "draw::pc_pass::tests::native::pc_native_draws_with_no_flush_of_their_own_read_the_staged_tables_and_none_is_dropped";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let verified = crate::perf_flags::pc_material_verify();
    let Some(mut rig) = Rig::new() else { return };
    let (list, mut state) = rig.list();
    let views = rig.views(1, 0);
    rig.draw(&list, &mut state, &views);
    state.native = None;
    for pipeline in [rig.pipeline, fresh_pipeline()] {
        assert!(state.bind(&list, pipeline, false), "a draw with no flush of its own");
        unsafe { list.list().DrawInstanced(3, 1, 0, 0) };
    }
    assert_eq!(counted(&state, &[Count::RasterAdmitted, Count::StagedFlushes, Count::TablesWritten]), [2, 0, 0]);

    let unfilled = |state: &State| {
        state.roots_raw(false).iter().filter(|root| {
            let Root::Table(table) = **root else { panic!("a root that is no table") };
            (0..3).all(|row| read_record::<8>(table + 32 * row) == [0; 8])
        }).count()
    };
    assert_eq!(unfilled(&state), if verified { 0 } else { 2 }, "nothing has read the tables themselves");
    let tables: Vec<u64> = state.roots_ref(false).iter().map(|root| if let Root::Table(table) = root { *table } else { 0 }).collect();
    assert_eq!(unfilled(&state), 0, "whatever reads a table by its address finds it filled");
    assert_eq!(counted(&state, &[Count::TablesWritten]), [if verified { 0 } else { 2 }]);
    let wanted = |from: From| match from {
        From::Index(index) => reference(index).0,
        From::Held(record) => record.0,
    };
    for (table, entries) in tables.into_iter().zip(Rig::tables(&views)) {
        for (_, ordinal, from) in entries {
            assert_eq!(read_record::<8>(table + 32 * u64::from(ordinal)), wanted(from), "the row a fill writes");
        }
    }

    let mut rec = state.pc.take().unwrap();
    rec.begin(&list, rig.identity());
    assert!(state.pack_pc(&mut rec, &rig.pass(&list)).is_ok(), "a pack from the tables");
    state.pc = Some(rec);
    let refused = state.pc.as_deref().unwrap().counts[2];
    assert_eq!((refused, counted(&state, &[Count::StrandedDraws])), (0, vec![0]));
    rig.run(list, state);
    rig.expect(&[(out_at(rig.fed, 0), [TYPED_WORDS[1], STRIDED_WORD, BLOCKS[0]])]);
    println!("PASS SM 6.6 native draws with no flush of their own");
}

#[test]
fn pc_native_draw_reads_the_table_the_title_binds_itself_after_a_staged_flush() {
    let test = "draw::pc_pass::tests::native::pc_native_draw_reads_the_table_the_title_binds_itself_after_a_staged_flush";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    let (list, mut state) = rig.list();
    let mut drawn = Vec::new();
    for step in 0..4 {
        let staged = rig.views(0, step);
        if step % 2 == 0 {
            rig.draw(&list, &mut state, &staged);
        } else {
            rig.flush(&mut state, &staged);
        }
        let own = Rig::tables(&rig.views(1 + step % 2, step))[MATERIAL];
        let [_, layout, handle, space] = rig.title.offer(&rig.world, MATERIAL, 1, &own);
        rig.title.fill(space, &own);
        crate::tablefill::filled(handle as u64, layout as u64);
        state.set_table(false, MATERIAL as u32, handle as u64);
        assert!(state.bind(&list, rig.pipeline, false));
        unsafe { list.list().DrawInstanced(3, 1, 0, 0) };
        drawn.push((out_at(rig.fed, step), [TYPED_WORDS[1 + step % 2], STRIDED_WORD, BLOCKS[0]]));
        rig.marked = USED;
    }
    assert_eq!((reasons(&state), counted(&state, &[Count::RasterAdmitted])), (vec![], vec![6]));
    assert_eq!(checks(&state), checked(6));

    let views = rig.views(0, 4);
    rig.flush(&mut state, &views);
    let Root::Table(staged) = state.roots_raw(false)[MATERIAL] else { panic!("no material table") };
    let own = Rig::tables(&rig.views(2, 4))[MATERIAL];
    rig.title.fill(staged as usize, &own);
    state.set_table_noted(false, MATERIAL as u32, staged, Some(rig.title.layouts[MATERIAL].as_ptr() as u64));
    assert!(state.bind(&list, rig.pipeline, false));
    unsafe { list.list().DrawInstanced(3, 1, 0, 0) };
    drawn.push((out_at(rig.fed, 4), [TYPED_WORDS[2], STRIDED_WORD, BLOCKS[0]]));
    assert_eq!((reasons(&state), checks(&state)), (vec![], checked(7)), "a fill in the staged table's own room");
    rig.run(list, state);
    rig.expect(&drawn);
    println!("PASS SM 6.6 native draws over tables the title binds itself");
}

#[test]
fn pc_native_views_of_the_fed_heap_are_published_as_the_title_writes_them() {
    let test = "draw::pc_pass::tests::native::pc_native_views_of_the_fed_heap_are_published_as_the_title_writes_them";
    if relayed(test, &[&STAGED, &FAST_WRITES, &LEGACY]) {
        return;
    }
    let on = crate::pc_bindless::native_emit();
    let before = eager_publishes();
    let Some(mut rig) = Rig::new() else { return };
    let key = |rig: &Rig, index: u32| identity_of(record_at(&rig.world, index));
    let fact = |rig: &Rig, index: u32| rig.identity().published().get(index, key(rig, index));
    let fed = [TYPED[0], TYPED[1], TYPED[2], STRIDED, RAW, out_index(0), out_index(OUTS - 1)];
    if !on {
        assert!(fed.into_iter().chain([UNFED]).all(|index| fact(&rig, index).is_none()));
        assert_eq!((eager_publishes(), crate::sga_bridge::emits()), (before, false));
        let (list, mut state) = rig.list();
        let views = rig.views(0, 0);
        rig.fill_tables(&mut state, &views);
        assert!(state.bind(&list, rig.pipeline, false));
        unsafe { list.list().DrawInstanced(3, 1, 0, 0) };
        assert!(state.native.is_none() && state.pc.as_deref().unwrap().work[PACK_MISS] == 1);
        rig.run(list, state);
        rig.expect(&[(out_at(rig.fed, 0), [TYPED_WORDS[0], STRIDED_WORD, BLOCKS[0]])]);
        println!("PASS SM 6.6 native emit off");
        return;
    }
    use crate::pc_bindless::emit::Fact;
    assert_eq!(eager_publishes() - before, (6 + OUTS) as u64, "each view of a copy that stands is made when it is written");
    for index in fed {
        let fact = fact(&rig, index).expect("a view published before any draw");
        assert!(fact.has(Fact::BUFFER) && fact.has(Fact::FED), "{index}");
        assert_eq!(fact.has(Fact::UNORDERED), index == out_index(0) || index == out_index(OUTS - 1));
    }
    let owned = fact(&rig, UNFED).expect("a buffer outside the fed heap whose copy stands");
    assert!(owned.has(Fact::BUFFER) && !owned.has(Fact::FED) && owned.owner != 0 && owned.raw.known());
    let untouched = crate::descriptor::host::rig::title_memory(TITLE_BUFFER_BYTES);
    let copied = out_index(OUTS - 2);
    rig.world.buffer(rig.world.handle(copied), false, untouched, 16, UINT);
    assert_eq!(fact(&rig, copied), None, "memory with no copy waits for its draw");
    let before = eager_publishes() - (5 + OUTS) as u64;

    let revision = rig.identity().published().revision();
    crate::descriptor::copy_simple(std::ptr::null_mut(), 1, rig.world.handle(copied), rig.world.handle(TYPED[2]), 0);
    assert_eq!(eager_publishes() - before, (6 + OUTS) as u64, "a record copied over a slot is made there too");
    assert!(fact(&rig, copied).is_some_and(|fact| fact.has(Fact::FED)));
    assert_eq!(rig.identity().published().revision(), revision, "a slot that held nothing withdraws nothing");
    rig.world.buffer(rig.world.handle(copied), false, untouched, 16, UINT);
    assert_eq!(fact(&rig, copied), None, "what was published is withdrawn with the view");
    assert!(rig.identity().published().revision() > revision);
    let sampled = TYPED[2];
    assert!(fact(&rig, sampled).is_some());
    let made = eager_publishes();
    crate::descriptor::create_sampler(std::ptr::null_mut(), &[0; 13], rig.world.handle(sampled));
    assert_eq!((fact(&rig, sampled), eager_publishes()), (None, made), "a sampler is no view to publish");

    BOUND.set(None);
    let (list, mut state) = rig.list();
    let views = rig.views(1, 0);
    assert_eq!(rig.flush(&mut state, &views), REFUSED, "a pipeline with no PC build is refused at the flush");
    assert!(state.bind(&list, rig.pipeline, false));
    unsafe { list.list().DrawInstanced(3, 1, 0, 0) };
    assert_eq!((reasons(&state), counted(&state, &[Count::RasterAdmitted])), (vec![], vec![1]), "its filled tables are read natively");
    rig.run(list, state);
    rig.expect(&[(out_at(rig.fed, 0), [TYPED_WORDS[1], STRIDED_WORD, BLOCKS[0]])]);
    println!("PASS SM 6.6 native views published");
}

#[test]
fn pc_native_packets_fall_back_whole_and_counted_over_the_rows_of_their_own_flush() {
    let test = "draw::pc_pass::tests::native::pc_native_packets_fall_back_whole_and_counted_over_the_rows_of_their_own_flush";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    let (list, mut state) = rig.list();
    let mut drawn = vec![(rig.draw(&list, &mut state, &rig.views(0, 0)), [TYPED_WORDS[0], STRIDED_WORD, BLOCKS[0]])];

    let untouched = crate::descriptor::host::rig::title_memory(TITLE_BUFFER_BYTES);
    write_title(untouched, &std::array::from_fn::<_, 16, _>(|i| if i as u64 == PICKED_ELEMENT { UNFED_WORD } else { 0 }));
    rig.world.buffer(rig.world.handle(UNFED), false, untouched, 16, UINT);
    crate::shadow::register(6, untouched, TITLE_BUFFER_BYTES);
    let unfed = |rig: &Rig, out: usize| Views { typed: From::Index(UNFED), ..rig.views(0, out) };
    drawn.push((rig.draw(&list, &mut state, &unfed(&rig, 1)), [UNFED_WORD, STRIDED_WORD, BLOCKS[0]]));
    assert_eq!((reasons(&state), settled(Settled::Made)), (vec![], 1), "a view written before its memory had a copy is made at its draw");
    assert_eq!(counted(&state, &[Count::RasterAdmitted, Count::LegacyPacks]), [2, 0]);
    let at = rig.world.memory + 0x400;
    write_title(at + PICKED_WORD, &[UNFED_WORD]);
    let bytes = 4 * TITLE_STRIDE;
    let windowless = From::Held(Record([SLOT_TAG, PRESENT, crate::pc_bindless::dynslot::SLOT_NO_WINDOW, 0, bytes, TITLE_STRIDE, at as u32, (at >> 32) as u32]));
    drawn.push((rig.draw(&list, &mut state, &Views { strided: windowless, ..rig.views(0, 2) }), [TYPED_WORDS[0], UNFED_WORD, BLOCKS[0]]));
    assert_eq!(reasons(&state), [(Fallback::Nonfed, 1)], "a slot of no fed window");
    assert_eq!(counted(&state, &[Count::RasterAdmitted, Count::LegacyPacks]), [2, 1]);

    let swapped = From::Index(out_index(OUTS - 1));
    rig.world.buffer(rig.world.handle(out_index(OUTS - 1)), true, rig.fed + TYPED_AT[1], 16, UINT);
    drawn.push((rig.draw(&list, &mut state, &rig.views(1, 3)), [TYPED_WORDS[1], STRIDED_WORD, BLOCKS[0]]));
    rig.flush(&mut state, &Views { typed: swapped, ..rig.views(1, 4) });
    let mut rec = state.pc.take().unwrap();
    rec.begin(&list, rig.identity());
    assert!(state.pack_native(&mut rec, &rig.pass(&list)).is_some_and(|packed| packed.is_ok()));
    state.pc = Some(rec);
    assert_eq!(reasons(&state), [(Fallback::Nonfed, 1)], "a store view where the shader loads names the slot's own handle");
    assert_eq!(counted(&state, &[Count::RasterAdmitted, Count::VerifyMismatches]), [4, 0]);

    let unnamed = rig.title.tables.fill(&[Record([0; 8]); 3]);
    crate::tablefill::noted(unnamed);
    state.set_table_noted(false, MATERIAL as u32, unnamed, None);
    let mut rec = state.pc.take().unwrap();
    rec.begin(&list, rig.identity());
    assert!(state.pack_native(&mut rec, &rig.pass(&list)).is_none(), "a pack from the tables themselves is left to do");
    state.pc = Some(rec);
    assert_eq!(state.native_tally().fallen(Fallback::GlobalUncertified), 1, "a table nothing describes");

    rig.marked = USED;
    drawn.push((rig.draw(&list, &mut state, &rig.views(2, 5)), [TYPED_WORDS[2], STRIDED_WORD, BLOCKS[0]]));
    assert_eq!(counted(&state, &[Count::RasterAdmitted, Count::VerifyMismatches, Count::StrandedDraws]), [5, 0, 0]);
    rig.run(list, state);
    rig.expect(&drawn);
    println!("PASS SM 6.6 native packets falling back");
}

#[test]
fn pc_native_refusal_probe_counts_every_refusal_of_one_point() {
    let test = "draw::pc_pass::tests::native::pc_native_refusal_probe_counts_every_refusal_of_one_point";
    let probe = [SLOTS, NATIVE, GPU, ("LARP_PC_NATIVE_TELEMETRY", "1")];
    if relayed(test, &[&probe]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    let (list, mut state) = rig.list();
    let at = rig.world.memory + 0x200;

    let slot = Record([SLOT_TAG, PRESENT | SLOT_RAW | 4 << SLOT_TEXEL_SHIFT | DXGI_FORMAT_R32_TYPELESS.0 as u32,
        crate::pc_bindless::dynslot::SLOT_NO_WINDOW, 0, 16, 0, at as u32, (at >> 32) as u32]);
    let mut misplaced = self::slot(rig.fed + RAW_AT, SLOT_RAW | 4 << SLOT_TEXEL_SHIFT | DXGI_FORMAT_R32_TYPELESS.0 as u32, 16, 0, rig.fed);
    misplaced.0[3] += 4;
    rig.flush(&mut state, &Views { strided: From::Held(slot), raw: From::Held(misplaced), ..rig.views(0, 0) });
    let mut rec = state.pc.take().unwrap_or_default();
    rec.begin(&list, rig.identity());
    let mask = (1 << Fallback::Nonfed as u8) | (1 << Fallback::OwnerChanged as u8);
    let before = telemetry::draws_for(mask);
    let scans = telemetry::scans_for_test();
    let first = state.native_refusal_for_test(&mut rec, &rig.pass(&list));
    assert!(matches!(first, Fallback::Nonfed | Fallback::OwnerChanged));
    assert_eq!(telemetry::draws_for(mask), before + 1);

    // A cached refusal still adds both bits to the draw-weighted histogram.
    assert_eq!(state.native_refusal_for_test(&mut rec, &rig.pass(&list)), first);
    assert_eq!(telemetry::draws_for(mask), before + 2);
    assert_eq!(telemetry::scans_for_test(), scans + 1);
}

#[test]
fn pc_native_short_fed_typed_uav_uses_an_exact_raw_alias() {
    let test = "draw::pc_pass::tests::native::pc_native_short_fed_typed_uav_uses_an_exact_raw_alias";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    const WRITTEN: u32 = 4;
    const SENTINEL: u32 = 0x7474_7474;
    let Some(mut rig) = Rig::with_fed(SLOT_WINDOWS[1], |fed| {
        write_fed(fed);
        write_title(out_at(fed, 0), &[SENTINEL; RESULTS]);
    }, MATERIAL_PS, RESULTS as u32) else { return };
    let (list, mut state) = rig.list();
    let out = out_at(rig.fed, 0);
    rig.world.buffer(rig.world.handle(out_index(0)), true, out, WRITTEN, UINT);
    let (window, bias) = IdentityHeap::window_at(out - rig.fed);
    let window = rig.identity().store_window(window).unwrap();
    assert_eq!(window.bytes, 128 << 20);
    let bytes = u64::from(4 * WRITTEN);
    assert!(u64::from(bias) + bytes < window.bytes);

    rig.draw(&list, &mut state, &rig.views(0, 0));
    assert_eq!(reasons(&state), []);
    assert_eq!(counted(&state, &[Count::LegacyPacks, Count::RasterAdmitted]), [0, 1]);
    let fact = rig.identity().published().get(out_index(0), identity_of(record_at(&rig.world, out_index(0)))).unwrap();
    let (exact, exact_bias) = fact.raw.at(true).unwrap();
    assert_eq!((u64::from(fact.byte_length), exact_bias), (bytes, 0));
    assert_ne!(exact, window.handle.index());
    rig.run(list, state);
    assert_eq!(stored(crate::host::host().unwrap(), &[(out, RESULTS)]), [
        vec![TYPED_WORDS[0] + 1, STRIDED_WORD, BLOCKS[0], EnginePass::RAW, SENTINEL, SENTINEL],
    ]);
    println!("PASS SM 6.6 short typed UAV aliases use the exact view made with them");
}

#[test]
fn pc_native_typed_uav_to_the_windows_end_past_the_shaders_bias_uses_an_exact_view() {
    let test = "draw::pc_pass::tests::native::pc_native_typed_uav_to_the_windows_end_past_the_shaders_bias_uses_an_exact_view";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    const BIAS: u64 = 256;
    const SENTINEL: u32 = 0x7575_7575;
    let Some(mut rig) = Rig::with_fed(TITLE_BUFFER_BYTES, |fed| {
        write_fed(fed);
        write_title(fed, &[SENTINEL; RESULTS]);
    }, MATERIAL_PS, RESULTS as u32) else { return };
    let (list, mut state) = rig.list();
    let out = rig.fed + BIAS;
    let bytes = TITLE_BUFFER_BYTES - BIAS;
    rig.world.buffer(rig.world.handle(out_index(0)), true, out, (bytes / 4) as u32, UINT);
    let window = rig.identity().store_window(0).unwrap();
    assert_eq!((IdentityHeap::window_at(BIAS), window.bytes), ((0, BIAS as u32), BIAS + bytes), "the view ends with the window");

    rig.draw(&list, &mut state, &rig.views(0, 0));
    assert_eq!(reasons(&state), []);
    assert_eq!(counted(&state, &[Count::LegacyPacks, Count::RasterAdmitted]), [0, 1]);
    let fact = rig.identity().published().get(out_index(0), identity_of(record_at(&rig.world, out_index(0)))).unwrap();
    assert_eq!((u64::from(fact.byte_length), fact.raw.at(true).unwrap().1), (bytes, 0));
    rig.run(list, state);
    let words = [TYPED_WORDS[0] + 1, STRIDED_WORD, BLOCKS[0], EnginePass::RAW, EnginePass::DIRECT, EnginePass::BYTES];
    assert_eq!(stored(crate::host::host().unwrap(), &[(out, RESULTS), (rig.fed, RESULTS)]), [words.to_vec(), vec![SENTINEL; RESULTS]]);
    println!("PASS SM 6.6 typed UAV aliases past the store bias use an exact view");
}

const SPAN_STEP: u64 = 0x40;

fn summing_code(views: u32) -> Vec<u32> {
    const VIEW: u32 = 8;
    let v_add = |to: u32, one: u32, other: u32| 0x25 << 25 | to << 17 | other << 9 | 256 + one;
    let mut code = vec![s_zero(u32::from(TABLE_SGPR) + 1), v_set(1, 0)];
    for entry in 0..views {
        code.extend(s_load_entry(VIEW, entry));
        code.push(LGKMCNT_0);
        code.extend(buffer_op(BufferOp::LoadDword, Addressing::Offset, [2, 0, VIEW], 0));
        code.extend([VMCNT_0, v_add(1, 2, 1)]);
    }
    code.extend(s_load_entry(VIEW, views));
    code.push(LGKMCNT_0);
    code.extend(buffer_op(BufferOp::StoreDword, Addressing::Offset, [1, 0, VIEW], 0));
    code.push(S_ENDPGM);
    code
}

fn sum_spans(views: u32) -> (Vec<(Fallback, u64)>, Vec<u64>) {
    const FIRST: u32 = 8;
    const LAST: u32 = RECORDS - 1;
    let shown = |view: u32| if view < WRITTEN_ENTRY { view } else { WRITTEN_ENTRY + (view - WRITTEN_ENTRY) % 40 };
    let word = |view: u32| 0x101 * (shown(view) + 1);
    let code: &'static [u8] = Box::leak(with_code(CS, &summing_code(views)).into_boxed_slice());
    let (mut scene, pipeline) = Dispatches::new(code, |fed| {
        for view in 0..views {
            write_title(fed + SPAN_STEP * u64::from(view), &[word(view); 4]);
        }
    }).unwrap();
    let mut entries = Vec::new();
    for view in 0..views {
        let at = scene.fed + SPAN_STEP * u64::from(shown(view));
        let written = view >= WRITTEN_ENTRY;
        scene.world.buffer(scene.world.handle(FIRST + shown(view)), written, at, 4, Elements::Raw);
        entries.push((if written { UAV } else { SRV }, view, From::Index(FIRST + shown(view))));
    }
    let out = scene.fed + OUT_AT;
    scene.world.buffer(scene.world.handle(LAST), true, out, 4, Elements::Raw);
    entries.push((UAV, views, From::Index(LAST)));
    let (list, mut state) = scene.list();
    scene.dispatch(&list, &mut state, pipeline, (2, &entries), Runs::default());
    let told = (reasons(&state), counted(&state, &[Count::ComputeAdmitted, Count::LegacyPacks, Count::VerifyMismatches]));
    scene.run(list, state);
    assert_eq!(stored(crate::host::host().unwrap(), &[(out, 1)]), [vec![(0..views).map(word).sum::<u32>()]]);
    told
}

#[test]
fn pc_native_points_hold_every_span_of_a_wide_table() {
    let test = "draw::pc_pass::tests::native::pc_native_points_hold_every_span_of_a_wide_table";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    assert_eq!(sum_spans(31), (vec![], vec![1, 0, 0]), "31 loads and a store fill the 32 spans");
    println!("PASS SM 6.6 native packets of 32 spans");
}

#[test]
fn pc_native_points_grow_past_64_uses_and_32_spans() {
    let test = "draw::pc_pass::tests::native::pc_native_points_grow_past_64_uses_and_32_spans";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    assert_eq!(sum_spans(90), (vec![], vec![1, 0, 0]), "every use past the first 64 is told of and verified");
    println!("PASS SM 6.6 native packets of 91 uses");
}

#[test]
fn pc_native_stores_into_the_tracked_heap_are_excluded_without_a_lock_until_their_list_ends() {
    let test = "draw::pc_pass::tests::native::pc_native_stores_into_the_tracked_heap_are_excluded_without_a_lock_until_their_list_ends";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    let tracked = crate::heapfeed::p3::TestScope::enter(crate::heapfeed::p3::Mode::WholeAux);
    let whole = (rig.fed as usize, (rig.fed + TITLE_BUFFER_BYTES) as usize);
    let span = |rig: &Rig, out: usize| {
        let at = out_at(rig.fed, out) as usize;
        (at, at + 4 * RESULTS)
    };
    let spans = || tracked.tracked_spans(whole.0, whole.1);

    let (list, mut state) = rig.list();
    rig.draw(&list, &mut state, &rig.views(0, 0));
    assert_eq!(spans(), [span(&rig, 0)], "declared before the draw is recorded");
    let views = rig.views(1, 1);
    rig.flush(&mut state, &views);
    let mut rec = state.pc.take().unwrap();
    rec.begin(&list, rig.identity());
    let packed = unblocked_by(crate::heapfeed::p3::hold_for_test, || state.pack_native(&mut rec, &rig.pass(&list)));
    assert!(packed.is_some_and(|packed| packed.is_ok()), "a store is declared while another thread holds the tracker's lock");
    state.pc = Some(rec);
    assert_eq!(spans(), [span(&rig, 0), span(&rig, 1)]);
    assert_eq!(counted(&state, &[Count::RasterAdmitted, Count::StoreSpans]), [2, 2]);
    assert_eq!(state.native_tally().fallbacks(), 0);
    list.close();
    drop(state);
    drop(list);
    assert_eq!(spans(), [], "an abandoned list excludes nothing");

    let (list, mut state) = rig.list();
    let out = rig.draw(&list, &mut state, &rig.views(2, 2));
    rig.run(list, state);
    let after = spans();
    assert!(after.is_empty() || after == [span(&rig, 2)], "a submitted store is excluded by its fence: {after:x?}");
    rig.expect(&[(out, [TYPED_WORDS[2], STRIDED_WORD, BLOCKS[0]])]);

    let (list, mut state) = rig.list();
    for out in 0..OUTS {
        rig.draw(&list, &mut state, &rig.views(0, out));
    }
    let every: usize = spans().iter().map(|(from, to)| to - from).sum();
    assert_eq!(every, OUTS * 4 * RESULTS);
    assert_eq!(state.native_tally().fallen(Fallback::P3Store), 0);
    list.close();
    drop(state);
    drop(tracked);
    println!("PASS SM 6.6 native stores into the tracked heap");
}

const GLOBAL: u32 = 56;

fn make_global(rig: &Rig) -> u64 {
    let table = rig.world.handle(GLOBAL);
    write_global(rig, 0, 0);
    let layout: &'static [u32; 9] = Box::leak(Box::new([0, 0, 3 | 2 << 24, 1 << 24, 0, 0, 0, 1 | 1 << 16, 2 << 16]));
    let object: &'static [u64; 3] = Box::leak(Box::new([0, layout.as_ptr() as u64, table]));
    let array: &'static [usize; 1] = Box::leak(Box::new([object.as_ptr() as usize]));
    let made: &'static u8 = Box::leak(Box::new(1));
    crate::tablefill::persistent_tables(array.as_ptr() as usize, 1, std::ptr::from_ref(made) as usize, 8, 16);
    table
}

fn write_global(rig: &Rig, typed: usize, block: u32) {
    for (row, from) in [TYPED[typed], STRIDED, PASS_RING + 1 + block].into_iter().enumerate() {
        let (to, from) = (rig.world.handle(GLOBAL + row as u32), rig.world.handle(from));
        crate::descriptor::copy_simple(std::ptr::null_mut(), 1, to, from, 0);
    }
}

#[test]
fn pc_native_packets_read_persistent_tables_from_their_last_whole_snapshot() {
    let test = "draw::pc_pass::tests::native::pc_native_packets_read_persistent_tables_from_their_last_whole_snapshot";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    rig.persistent = Some(make_global(&rig));
    const WATCHED: [Count; 4] = [Count::RasterAdmitted, Count::CleanReuses, Count::GlobalReads, Count::LegacyPacks];
    let (list, mut state) = rig.list();
    rig.draw(&list, &mut state, &rig.views(0, 0));
    assert_eq!((reasons(&state), counted(&state, &WATCHED)), (vec![], vec![1, 0, 1, 0]));
    rig.draw(&list, &mut state, &rig.views(0, 0));
    assert_eq!(counted(&state, &WATCHED), [2, 1, 1, 0], "the same snapshot stands");
    let record = state.native_record_words(false).unwrap();

    write_global(&rig, 1, 1);
    rig.draw(&list, &mut state, &rig.views(0, 0));
    let mut drawn = Vec::new();
    assert_eq!(counted(&state, &WATCHED), [3, 1, 2, 0], "a patched table is another snapshot");
    assert_ne!(state.native_record_words(false).unwrap(), record);

    let rewriting = crate::tablefill::rewriting();
    write_global(&rig, 2, 0);
    assert!(crate::tablefill::snapshot(0).is_none(), "a table in the middle of its rewrite has no snapshot");
    rig.marked = USED;
    drawn.push((rig.draw(&list, &mut state, &rig.views(0, 1)), [TYPED_WORDS[2], STRIDED_WORD, BLOCKS[0]]));
    assert_eq!(reasons(&state), [(Fallback::GlobalUncertified, 1)]);
    drop(rewriting);
    assert!(crate::tablefill::snapshot(0).is_some());
    rig.draw(&list, &mut state, &rig.views(0, 1));
    assert_eq!(reasons(&state), [(Fallback::GlobalUncertified, 1)]);
    assert_eq!(counted(&state, &WATCHED), [4, 1, 3, 1], "recovers once it is whole, even without a flush");

    let held = crate::tablefill::snapshot(0).unwrap();
    write_global(&rig, 2, 0);
    assert!(!held.stands(), "a snapshot does not outlive the write after it");
    let draws = counted(&state, &[Count::RasterAdmitted])[0];
    assert_eq!(checks(&state), checked(draws));
    rig.run(list, state);
    rig.expect(&drawn);
    println!("PASS SM 6.6 native packets over persistent tables");
}

struct Dispatches {
    world: TitleWorld,
    fed: u64,
    title: Title,
}

const COMPUTE: [&str; 2] = ["compute table and constants", "compute roots"];

impl Dispatches {
    fn new(code: &'static [u8], write: impl FnOnce(u64)) -> Option<(Self, &'static HostPipeline)> {
        larp_core::logging::init();
        let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
        if !admitted(crate::host::host().expect("a D3D12 device")) {
            return None;
        }
        crate::shader_replace::open().unwrap();
        world.heap.host().and_then(HostHeap::identity).expect("an identity heap before the title writes a view");
        let fed = title_buffer(2);
        write(fed);
        feed(fed);
        material_bound(ALLOCATION);
        let pipeline: &'static HostPipeline = Box::leak(Box::new(compute_pipeline(code)));
        BOUND.set(Some(pipeline));
        Some((Self { world, fed, title: Title::new() }, pipeline))
    }

    fn list(&self) -> (HostList, Box<State>) {
        (crate::host::host().unwrap().new_list().unwrap(), state_over(&self.world))
    }

    fn constant(&self, place: u32, at: u64, bytes: u32) -> From {
        self.world.constants(self.world.handle(PASS_RING + place), at, bytes);
        From::Held(record_at(&self.world, PASS_RING + place))
    }

    fn dispatch(
        &mut self, list: &HostList, state: &mut State, pipeline: &HostPipeline, table: (u32, &[Entry]), runs: Runs<'_>,
    ) -> u8 {
        let answer = self.title.flush(&self.world, state, true, [Some(table), None, None, None], runs);
        assert!(state.bind(list, pipeline, true));
        unsafe { list.list().Dispatch(1, 1, 1) };
        answer
    }

    fn run(&self, list: HostList, state: Box<State>) {
        self.run_on(crate::queues::GRAPHICS, list, state);
    }

    fn run_on(&self, queue: usize, list: HostList, state: Box<State>) {
        let host = crate::host::host().unwrap();
        list.mark_work();
        list.close();
        if queue == crate::queues::COMPUTE {
            let (sent_queue, fence, _) = host.submit_t4_cross_test(&[&list], queue, false);
            host.wait_for_fence_test(sent_queue, fence, 0);
            crate::host::test_finish_in_flight(crate::host::started());
        } else {
            host.execute(&[&list]);
        }
        assert_eq!(host.log_messages(), None, "the dispatches are valid");
        drop(state);
    }
}

fn certify_below_outputs(fed: u64) {
    crate::heapfeed::publish_material_cpu_constants((fed, fed + OUT_AT));
}

fn compute_scene() -> Option<(Dispatches, &'static HostPipeline, [Inputs; 2])> {
    let mut inputs = None;
    let (scene, pipeline) = Dispatches::new(CS, |fed| {
        let made = [Inputs::at(fed, 0x11), Inputs { constants: fed + 0xA000, ..Inputs::at(fed, 0x11) }];
        made[0].write();
        let [.., direct, raw] = made[1].words();
        write_title(made[1].constants, &[!direct, direct, !raw, raw]);
        inputs = Some(made);
    })?;
    certify_below_outputs(scene.fed);
    Some((scene, pipeline, inputs.unwrap()))
}

fn compute_entries(scene: &Dispatches, inputs: &Inputs, step: u32) -> ([Entry; 4], u64) {
    let table = 8 + 3 * (step % 6);
    let out = scene.fed + 0xC000 + 0x40 * u64::from(step);
    let view = |at: u32| scene.world.handle(table + at);
    scene.world.buffer(view(0), false, inputs.typed[0], 16, Inputs::UINT);
    scene.world.buffer(view(1), false, inputs.strided[0], 4, Inputs::STRIDED);
    scene.world.buffer(view(2), true, out, RESULTS as u32, Elements::Raw);
    scene.world.buffer(scene.world.handle(PICKED[0]), false, inputs.typed[1], 16, Inputs::UINT);
    scene.world.buffer(scene.world.handle(PICKED[1]), false, inputs.strided[1], 4, Inputs::STRIDED);
    let constants = scene.constant(step % 6, inputs.constants, 16);
    let index = |at: u32| From::Index(table + at);
    ([(SRV, 1, index(0)), (SRV, 2, index(1)), (UAV, 3, index(2)), (CBV, 0, constants)], out)
}

#[test]
fn pc_native_compute_packets_read_tables_and_constants_at_the_flush() {
    let test = "draw::pc_pass::tests::native::pc_native_compute_packets_read_tables_and_constants_at_the_flush";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let Some((mut scene, pipeline, inputs)) = compute_scene() else { return };
    for (queue, first) in [(crate::queues::GRAPHICS, 0), (crate::queues::COMPUTE, 6)] {
        let (list, mut state) = scene.list();
        let mut places = Vec::new();
        for step in first..first + 6 {
            let inputs = &inputs[step as usize % 2];
            let (entries, out) = compute_entries(&scene, inputs, step);
            let runs = Runs { constants: (1, &PICKED), ..Runs::default() };
            let answer = scene.dispatch(&list, &mut state, pipeline, (2, &entries), runs);
            assert_eq!(answer, if crate::perf_flags::pc_material_verify() { VERIFIED_FLUSH } else { STAGED_FLUSH });
            places.push((out, RESULTS));
        }
        assert_eq!((reasons(&state), counted(&state, &[Count::ComputeAdmitted, Count::LegacyPacks])), (vec![], vec![6, 0]));
        assert_eq!((checks(&state), list.fills_deferred()), (checked(6), 0));
        assert_eq!(counted(&state, &[Count::CbvCopyBytes]), [16], "a block off 256 bytes is copied once a list");
        untouched_by_tables(&state);
        scene.run_on(queue, list, state);
        let host = crate::host::host().unwrap();
        assert_eq!(stored(host, &places), vec![inputs[0].expected().to_vec(); 6]);
    }
    println!("PASS SM 6.6 native {}", COMPUTE[0]);
}

#[test]
fn pc_native_table_zero_only_ignores_a_move_of_root_two() {
    let test = "draw::pc_pass::tests::native::pc_native_table_zero_only_ignores_a_move_of_root_two";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let Some((mut scene, _, inputs)) = compute_scene() else { return };
    let mut pipeline = compute_pipeline(CS);
    remap_test_tables(&mut pipeline, |_| 0);
    let pipeline = Box::leak(Box::new(pipeline));
    assert_eq!(pipeline.native_plan.reads_tables_mask, 1);
    BOUND.set(Some(pipeline));
    let (list, mut state) = scene.list();
    let (entries, out) = compute_entries(&scene, &inputs[0], 0);
    let runs = Runs { constants: (1, &PICKED), ..Runs::default() };
    assert_ne!(scene.dispatch(&list, &mut state, pipeline, (0, &entries), runs), REFUSED);
    let unrelated = [(SRV, 0, From::Index(TYPED[1]))];
    scene.title.flush(&scene.world, &mut state, true, [None, None, Some((2, &unrelated)), None], Runs::default());
    assert!(state.bind(&list, pipeline, true));
    unsafe { list.list().Dispatch(1, 1, 1) };
    assert_eq!(counted(&state, &[Count::CleanReuses, Count::UnreadTableMoves, Count::MovedTable]), [1, 1, 0]);
    assert_eq!((reasons(&state), checks(&state)), (vec![], checked(2)));
    scene.run(list, state);
    assert_eq!(stored(crate::host::host().unwrap(), &[(out, RESULTS)]), [inputs[0].expected().to_vec()]);
}

#[test]
fn pc_native_compute_and_graphics_points_of_one_list_keep_their_own_packets() {
    let test = "draw::pc_pass::tests::native::pc_native_compute_and_graphics_points_of_one_list_keep_their_own_packets";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    let compute: &'static HostPipeline = Box::leak(Box::new(compute_pipeline(CS)));
    let mut title = Title::new();
    let (list, mut state) = rig.list();
    let mut drawn = Vec::new();
    for step in 0..4 {
        BOUND.set(Some(rig.pipeline));
        let views = rig.views(1, 0);
        drawn.push((rig.draw(&list, &mut state, &views), [TYPED_WORDS[1], STRIDED_WORD, BLOCKS[0]]));
        BOUND.set(Some(compute));
        if step == 0 {
            let entries =
                [(SRV, 1, From::Index(TYPED[0])), (SRV, 2, From::Index(STRIDED)), (UAV, 3, From::Index(out_index(9))), (CBV, 0, From::Held(rig.blocks[0]))];
            let runs = Runs { constants: (1, &[TYPED[1], STRIDED]), ..Runs::default() };
            assert_ne!(title.flush(&rig.world, &mut state, true, [Some((2, &entries)), None, None, None], runs), REFUSED);
        }
        assert!(state.bind(&list, compute, true));
        unsafe { list.list().Dispatch(1, 1, 1) };
    }
    assert_eq!(reasons(&state), []);
    let admitted = [Count::RasterAdmitted, Count::ComputeAdmitted, Count::CleanReuses, Count::MaterialWrites];
    let [raster, dispatched, clean, records] = counted(&state, &admitted)[..] else { unreachable!() };
    assert_eq!((raster, dispatched, clean), (4, 4, 6), "neither point ends the other's packet");
    assert!(records >= 1 && checks(&state) == checked(8));
    rig.run(list, state);
    rig.expect(&drawn[3..]);
    let host = crate::host::host().unwrap();
    let words = stored(host, &[(out_at(rig.fed, 9), RESULTS)]);
    assert_eq!(words[0][..4], [TYPED_WORDS[0] + 1, STRIDED_WORD, TYPED_WORDS[1], STRIDED_WORD]);
    println!("PASS SM 6.6 native compute among draws");
}

const ROOT_WORDS: usize = 64;

fn root_scene() -> Option<(Dispatches, &'static HostPipeline)> {
    Dispatches::new(MOVING_ROOTS_CS, |fed| {
        for step in 0..8u64 {
            write_title(fed + 0x400 * step, &[step as u32 + 1; 2 * ROOT_WORDS]);
        }
    })
}

#[test]
fn pc_native_root_constants_are_bound_in_place_or_copied_once_into_the_lists_page() {
    let test = "draw::pc_pass::tests::native::pc_native_root_constants_are_bound_in_place_or_copied_once_into_the_lists_page";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let Some((mut scene, pipeline)) = root_scene() else { return };
    certify_below_outputs(scene.fed);
    let (list, mut state) = scene.list();
    let uploaded = scene.world.memory + 0x2000;
    write_title(uploaded, &[9; 2 * ROOT_WORDS]);
    state.upload_block(uploaded, 0x200);
    let mut places = Vec::new();
    let mut expected = Vec::new();
    let mut copied = Vec::new();
    for step in 0..6u32 {
        let out = scene.fed + 0xC000 + 0x40 * u64::from(step);
        scene.world.buffer(scene.world.handle(20 + step), true, out, 8, Elements::Raw);
        let (at, word) = match step {
            5 => (uploaded, 9),
            step => (scene.fed + 0x400 * u64::from(step) + if step % 2 == 1 { 0x40 } else { 0 }, step + 1),
        };
        let demoted = if step == 5 { scene.fed + 0x400 * 5 } else { at };
        let views = [at, at, at, demoted];
        for (slot, &view) in views.iter().enumerate() {
            state.set_view(true, slot as u32, view, 256);
        }
        let entries = [(UAV, 0, From::Index(20 + step))];
        let runs = Runs { constants: (4, &[0]), ..Runs::default() };
        scene.dispatch(&list, &mut state, pipeline, (MovingRoots::TABLE_SLOT, &entries), runs);
        places.push((out, 1));
        expected.push(vec![if step == 5 { 3 * 9 + 2 * 6 } else { 5 * word }]);
        copied.push(counted(&state, &[Count::CbvCopyBytes])[0]);
    }
    assert_eq!((reasons(&state), counted(&state, &[Count::ComputeAdmitted])), (vec![], vec![6]));
    assert_eq!((checks(&state), list.fills_deferred()), (checked(6), 0));
    let steps: Vec<_> = copied.windows(2).map(|two| two[1] > two[0]).collect();
    assert_eq!((copied[0], steps), (0, vec![true, false, true, false, true]), "only blocks off 256 bytes or outside the fed heap");

    let before = counted(&state, &[Count::CleanReuses, Count::LooseEmits]);
    assert!(state.bind(&list, pipeline, true));
    state.set_view(true, 0, scene.fed, 256);
    assert!(state.bind(&list, pipeline, true));
    let after = counted(&state, &[Count::CleanReuses, Count::LooseEmits]);
    assert_eq!([after[0] - before[0], after[1] - before[1]], [1, 1], "a moved root view is read again without its tables");
    scene.run(list, state);
    let host = crate::host::host().unwrap();
    assert_eq!(stored(host, &places), expected);
    println!("PASS SM 6.6 native {}", COMPUTE[1]);
}

#[test]
fn pc_native_root_views_read_and_store_through_the_fed_windows() {
    let test = "draw::pc_pass::tests::native::pc_native_root_views_read_and_store_through_the_fed_windows";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    const SHARED: u32 = 5;
    const LOADED: u32 = 0x0300_0000;
    let Some((scene, pipeline)) = Dispatches::new(FAR_ROOT_VIEW_CS, |fed| {
        for step in 0..6u32 {
            write_title(fed + 0x1000 + 0x10 * u64::from(step) + 100, &[LOADED + step]);
            write_title(fed + 0xC000 + 0x100 * u64::from(step), &[SHARED, 0, 0, 0]);
        }
    }) else { return };
    let (list, mut state) = scene.list();
    let mut places = Vec::new();
    for step in 0..6u64 {
        let out = scene.fed + 0xC000 + 0x100 * step;
        state.set_view(true, 0, out, 0);
        state.set_view(true, 1, scene.fed + 0x1000 + 0x10 * step, if step % 2 == 0 { 0 } else { 256 });
        assert!(state.bind(&list, pipeline, true));
        unsafe { list.list().Dispatch(1, 1, 1) };
        places.push((out, 1));
    }
    assert_eq!((reasons(&state), counted(&state, &[Count::ComputeAdmitted, Count::LegacyPacks])), (vec![], vec![6, 0]));
    assert_eq!((checks(&state), list.fills_deferred()), (checked(6), 0));
    scene.run(list, state);
    let host = crate::host::host().unwrap();
    let expected: Vec<_> = (0..6).map(|step| vec![2 * SHARED + LOADED + step]).collect();
    assert_eq!(stored(host, &places), expected);
    println!("PASS SM 6.6 native root views");
}

#[test]
fn pc_native_draws_and_dispatches_over_warmed_lists_allocate_lock_and_make_nothing() {
    let test = "draw::pc_pass::tests::native::pc_native_draws_and_dispatches_over_warmed_lists_allocate_lock_and_make_nothing";
    if relayed(test, &[&MEASURED]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    certify_below_outputs(rig.fed);
    let compute: &'static HostPipeline = Box::leak(Box::new(compute_pipeline(CS)));
    let mut title = Title::new();
    let unaligned = {
        rig.world.constants(rig.world.handle(PASS_RING + 3), rig.fed + BLOCKS_AT[0] + 16, 16);
        record_at(&rig.world, PASS_RING + 3)
    };
    let mut lists = Vec::new();
    let mut kept = None;
    let mut rec = Box::<PcRecorder>::default();
    for warmed in [false, true] {
        let (list, fresh) = rig.list();
        let mut state = kept.take().unwrap_or(fresh);
        let entries =
            [(SRV, 1, From::Index(TYPED[0])), (SRV, 2, From::Index(STRIDED)), (UAV, 3, From::Index(out_index(9))), (CBV, 0, From::Held(unaligned))];
        let mut flushes = |rig: &mut Rig, state: &mut State, rec: &mut PcRecorder, steps: std::ops::Range<usize>| {
            for step in steps {
                let moved = rig.moved(0, 0, step);
                BOUND.set(Some(rig.pipeline));
                for _ in 0..2 {
                    assert_eq!(rig.flush(state, &moved), STAGED_FLUSH);
                    let pass = rig.pass(&list);
                    rec.begin(&list, pass.pc);
                    let packet = state.pack_native(rec, &pass).expect("a native packet").expect("an admitted packet");
                    std::hint::black_box(packet);
                }
                BOUND.set(Some(compute));
                let picked = [TYPED[1], STRIDED + (step % 2) as u32];
                let runs = Runs { constants: (1, &picked), ..Runs::default() };
                let tables = [Some((2, &entries[..])), None, None, None];
                assert_eq!(title.flush(&rig.world, state, true, tables, runs), STAGED_FLUSH);
                let pass = Pass { pipeline: compute, meta: compute.pc_meta().unwrap(), compute: true, ..rig.pass(&list) };
                std::hint::black_box(state.pack_native(rec, &pass).expect("a native packet").expect("an admitted packet"));
            }
        };
        flushes(&mut rig, &mut state, &mut rec, 0..2);
        let views = rig.identity().pool().stats();
        let before = state.native_tally();
        let ((), allocations) = crate::pacing::counting::allocations(|| flushes(&mut rig, &mut state, &mut rec, 2..10));
        let pc = rig.world.heap.host().and_then(HostHeap::identity).unwrap();
        let held = std::ptr::from_ref(pc) as usize;
        let mut rest = || flushes(&mut rig, &mut state, &mut rec, 10..STEPS);
        if warmed {
            unblocked_by(move || unsafe { &*(held as *const IdentityHeap) }.hold_shared_locks(), rest);
        } else {
            rest();
        }
        let after = state.native_tally();
        let steps = STEPS as u64 - 2;
        assert!(!warmed || allocations == 0, "{allocations} allocations over warmed lists");
        assert_eq!(rig.identity().pool().stats(), views, "no view is made");
        let past = |count: Count| after.of(count) - before.of(count);
        assert_eq!([Count::RasterAdmitted, Count::ComputeAdmitted, Count::CleanReuses].map(past),
            [2 * steps, steps, steps], "only the unflushed graphics packet stays clean");
        assert!(past(Count::CbvSpans) >= steps, "constants are written into the list's page");
        assert_eq!((after.fallbacks(), after.of(Count::LegacyPacks)), (0, 0));
        assert!(!warmed || after.of(Count::EmitPageExhaustions) == 0, "a warmed list's page holds all it emits");
        assert_eq!(list.fills_deferred(), 0);
        state.pc = Some(std::mem::take(&mut rec));
        untouched_by_tables(&state);
        rec = state.pc.take().unwrap();
        list.close();
        lists.push(list);
        state.clear();
        state.set_heaps(&[std::ptr::from_ref::<crate::descriptor::Heap>(&rig.world.heap).cast_mut().cast()]);
        kept = Some(state);
    }

    let (list, mut state) = rig.list();
    let views = rig.views(0, 1);
    rig.fill_tables(&mut state, &views);
    let mut rec = PcRecorder::default();
    let pass = rig.pass(&list);
    rec.begin(&list, pass.pc);
    let (packed, allocations) = crate::pacing::counting::allocations(|| state.pack_pc(&mut rec, &pass).is_ok());
    assert!(packed && allocations > 0, "the meter counts what a pack from tables allocates");
    list.close();
    println!("PASS SM 6.6 native draws and dispatches over warmed lists");
}

#[test]
fn pc_native_pages_turn_without_moving_what_a_packet_names() {
    let test = "draw::pc_pass::tests::native::pc_native_pages_turn_without_moving_what_a_packet_names";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    const DRAWS: usize = 900;
    let Some(mut rig) = Rig::new() else { return };
    let (list, mut state) = rig.list();
    rig.draw(&list, &mut state, &rig.views(0, 0));
    let first = state.native_record_words(false).unwrap();
    let draws = |rig: &mut Rig, list: &HostList, state: &mut State| {
        for step in 0..DRAWS {
            rig.draw(list, state, &rig.moved(step % 3, step, step % STEPS));
        }
        counted(state, &[Count::EmitPageExhaustions])[0]
    };
    assert!(draws(&mut rig, &list, &mut state) > 0, "a cold list runs out of aligned spans");
    assert_eq!(*rig.identity().records().live_words_at(first.0, first.1.len()), *first.1);
    assert_eq!((reasons(&state), counted(&state, &[Count::VerifyMismatches])), (vec![], vec![0]));
    list.close();
    state.clear();

    let (next, fresh) = rig.list();
    drop(fresh);
    state.set_heaps(&[std::ptr::from_ref::<crate::descriptor::Heap>(&rig.world.heap).cast_mut().cast()]);
    assert_eq!(draws(&mut rig, &next, &mut state), 0, "the next list's page holds what the last one emitted");
    assert_eq!((reasons(&state), counted(&state, &[Count::VerifyMismatches])), (vec![], vec![0]));
    next.close();
    println!("PASS SM 6.6 native pages");
}

fn mismatches_of(rig: &mut Rig, how: Break, views: fn(&Rig, usize, usize, usize) -> Views) -> [u64; 2] {
    let (list, mut state) = rig.list();
    for step in 0..2 {
        rig.draw(&list, &mut state, &views(rig, 0, step, step));
    }
    assert_eq!(checks(&state), [2, 0], "the draws agree until one is broken");
    BREAK.set(how);
    rig.draw(&list, &mut state, &views(rig, 0, 2, 2));
    BREAK.set(Break::None);
    let broken = state.native_tally();
    rig.draw(&list, &mut state, &views(rig, 0, 3, 3));
    assert_eq!(state.native_tally().of(Count::VerifyMismatches), broken.of(Count::VerifyMismatches), "and agree again after");
    let found = [broken.of(Count::VerifyChecked) - 2, broken.of(Count::VerifyMismatches)];
    assert_eq!((broken.of(Count::RasterAdmitted), broken.fallbacks()), (3, 0), "the broken draw is a native one");
    list.close();
    drop(state);
    found
}

fn meta_binding(pipeline: &HostPipeline, table: u8, entry: u32) -> &PcPassBinding {
    let meta = pipeline.pc_meta().unwrap();
    let read = read_at(pipeline, table, entry);
    let at = meta.plan.binding_reads.iter().position(|&at| at == read as u32).unwrap();
    &meta.bindings[at]
}

fn read_at(pipeline: &HostPipeline, table: u8, entry: u32) -> usize {
    let reads = &pipeline.pc_meta().unwrap().plan.reads;
    reads.iter().position(|read| (read.table_slot, read.entry) == (table, entry)).unwrap()
}

#[test]
fn pc_native_packet_that_reads_another_slot_is_a_verify_mismatch() {
    let test = "draw::pc_pass::tests::native::pc_native_packet_that_reads_another_slot_is_a_verify_mismatch";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    let swapped = Break::SwapSlots(read_at(rig.pipeline, 0, 1), read_at(rig.pipeline, 1, 1));
    assert_eq!(mismatches_of(&mut rig, swapped, Rig::stepped), [1, 1]);
    println!("PASS SM 6.6 native packet with a swapped slot");
}

#[test]
fn pc_native_packet_with_a_wrong_bias_is_a_verify_mismatch() {
    let test = "draw::pc_pass::tests::native::pc_native_packet_with_a_wrong_bias_is_a_verify_mismatch";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    assert_eq!(mismatches_of(&mut rig, Break::Bias, Rig::moved), [1, 1]);
    println!("PASS SM 6.6 native packet with a wrong bias");
}

#[test]
fn pc_native_packet_that_drops_a_store_is_a_verify_mismatch() {
    let test = "draw::pc_pass::tests::native::pc_native_packet_that_drops_a_store_is_a_verify_mismatch";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    assert_eq!(mismatches_of(&mut rig, Break::DropStore, Rig::moved), [1, 1]);
    println!("PASS SM 6.6 native packet with a dropped store");
}

#[test]
fn pc_native_packet_over_a_stale_persistent_table_is_a_verify_mismatch() {
    let test = "draw::pc_pass::tests::native::pc_native_packet_over_a_stale_persistent_table_is_a_verify_mismatch";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    rig.persistent = Some(make_global(&rig));
    let (list, mut state) = rig.list();
    let views = rig.views(0, 0);
    rig.draw(&list, &mut state, &views);
    for how in [Break::StaleGlobal, Break::None] {
        write_global(&rig, 0, u32::from(how == Break::StaleGlobal));
        let before = checks(&state);
        BREAK.set(how);
        rig.draw(&list, &mut state, &views);
        BREAK.set(Break::None);
        let after = checks(&state);
        assert_eq!([after[0] - before[0], after[1] - before[1]], [1, u64::from(how == Break::StaleGlobal)], "{how:?}");
    }
    assert_eq!(state.native_tally().fallbacks(), 0);
    list.close();
    println!("PASS SM 6.6 native packet over a stale persistent table");
}

#[test]
fn pc_native_compute_packet_that_reads_another_slot_is_a_verify_mismatch() {
    let test = "draw::pc_pass::tests::native::pc_native_compute_packet_that_reads_another_slot_is_a_verify_mismatch";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    let Some((mut scene, pipeline, inputs)) = compute_scene() else { return };
    let (list, mut state) = scene.list();
    let pipeline = if larp_shader_abi::pc::pc_exact_raw_dword_bounds() {
        pipeline
    } else {
        let read = read_at(pipeline, 2, 2) as u32;
        let mut pipeline = compute_pipeline(CS);
        let meta = Arc::make_mut(pipeline.pc_meta.as_mut().unwrap());
        let at = meta.plan.binding_reads.iter().position(|&at| at == read).unwrap();
        meta.plan.raw_srv_min[at] = 6144;
        let pipeline: &'static HostPipeline = Box::leak(Box::new(pipeline));
        BOUND.set(Some(pipeline));
        pipeline
    };
    let swapped = Break::SwapSlots(read_at(pipeline, 2, 1), read_at(pipeline, 2, 2));
    for (step, how) in [Break::None, swapped, Break::None].into_iter().enumerate() {
        let (entries, _) = compute_entries(&scene, &inputs[0], step as u32);
        BREAK.set(how);
        let runs = Runs { constants: (1, &PICKED), ..Runs::default() };
        scene.dispatch(&list, &mut state, pipeline, (2, &entries), runs);
        BREAK.set(Break::None);
        assert_eq!(checks(&state), [step as u64 + 1, u64::from(step > 0)]);
        let rec = state.pc.as_deref().unwrap();
        assert_eq!((rec.work[SHORT_SRV_KEPT], rec.work[SHORT_SRV_EXACT]), (u64::from(step > 0), 0));
    }
    assert_eq!(state.native_tally().fallbacks(), 0);
    list.close();
    println!("PASS SM 6.6 native compute packet with a swapped slot");
}

#[test]
fn pc_native_root_constants_at_a_wrong_offset_are_a_verify_mismatch() {
    let test = "draw::pc_pass::tests::native::pc_native_root_constants_at_a_wrong_offset_are_a_verify_mismatch";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    let Some((mut scene, pipeline)) = root_scene() else { return };
    let (list, mut state) = scene.list();
    scene.world.buffer(scene.world.handle(20), true, scene.fed + 0xC000, 8, Elements::Raw);
    let entries = [(UAV, 0, From::Index(20))];
    for (step, how) in [Break::None, Break::RootBank, Break::None].into_iter().enumerate() {
        for slot in 0..=MovingRoots::DEMOTED_SLOT {
            state.set_view(true, slot, scene.fed + 0x400 * step as u64, 256);
        }
        BREAK.set(how);
        let runs = Runs { constants: (4, &[0]), ..Runs::default() };
        scene.dispatch(&list, &mut state, pipeline, (MovingRoots::TABLE_SLOT, &entries), runs);
        BREAK.set(Break::None);
        assert_eq!(checks(&state), [step as u64 + 1, u64::from(step > 0)]);
    }
    assert_eq!(state.native_tally().fallbacks(), 0);
    list.close();
    println!("PASS SM 6.6 native root constants at a wrong offset");
}

#[test]
fn pc_native_tables_with_two_entries_for_one_row_keep_the_last_as_a_fill_does() {
    let test = "draw::pc_pass::tests::native::pc_native_tables_with_two_entries_for_one_row_keep_the_last_as_a_fill_does";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    let (list, mut state) = rig.list();
    let views = rig.views(2, 0);
    let [pass, material] = Rig::tables(&views);
    let twice = [(SRV, 0, From::Index(TYPED[0])), (SRV, 0, views.typed), material[1], material[2]];
    rig.title.flush(&rig.world, &mut state, false, [Some((0, &pass)), Some((1, &twice)), None, None], Runs::default());
    assert!(state.bind(&list, rig.pipeline, false));
    unsafe { list.list().DrawInstanced(3, 1, 0, 0) };
    assert_eq!((reasons(&state), checks(&state)), (vec![], checked(1)));
    let Root::Table(table) = state.roots_ref(false)[MATERIAL] else { panic!("no material table") };
    assert_eq!(read_record::<8>(table), reference(TYPED[2]).0);
    rig.run(list, state);
    rig.expect(&[(out_at(rig.fed, 0), [TYPED_WORDS[2], STRIDED_WORD, BLOCKS[0]])]);
    println!("PASS SM 6.6 native tables with two entries for one row");
}

#[test]
fn pc_native_pass_words_and_the_hdr_layer_are_written_once_into_the_lists_page() {
    let test = "draw::pc_pass::tests::native::pc_native_pass_words_and_the_hdr_layer_are_written_once_into_the_lists_page";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let Some((mut scene, _, inputs)) = compute_scene() else { return };
    let mut pipeline = compute_pipeline(CS);
    let meta = Arc::make_mut(pipeline.pc_meta.as_mut().unwrap());
    assert!(meta.cbv_bank_sources.contains(&PcCbvBankSource::PassUserData) && !meta.uses_hdr_layer_cbv);
    meta.uses_hdr_layer_cbv = true;
    let pipeline: &'static HostPipeline = Box::leak(Box::new(pipeline));
    BOUND.set(Some(pipeline));

    let (list, mut state) = scene.list();
    let mut places = Vec::new();
    let mut spans = Vec::new();
    for step in 0..4u32 {
        let (entries, out) = compute_entries(&scene, &inputs[0], step);
        let picked = if step < 2 { PICKED } else { [PICKED[0], 8 + 3 * step + 1] };
        let runs = Runs { constants: (1, &picked), ..Runs::default() };
        let before = counted(&state, &[Count::CbvSpans])[0];
        scene.dispatch(&list, &mut state, pipeline, (2, &entries), runs);
        assert!(state.bind(&list, pipeline, true));
        spans.push(counted(&state, &[Count::CbvSpans])[0] - before);
        places.push((out, RESULTS));
    }
    assert_eq!((reasons(&state), counted(&state, &[Count::ComputeAdmitted, Count::LegacyPacks])), (vec![], vec![8, 0]));
    assert_eq!((checks(&state), list.fills_deferred()), (checked(8), 0));
    let output = meta_binding(pipeline, 2, 3);
    let changed_block = u64::from(matches!(output.location, PcBindingLocation::PassIdBlock(_)));
    assert_eq!(spans, [4, changed_block, 1 + changed_block, 1 + changed_block],
        "first bind writes the block, words, layer and constants; subsequent binds write changing planes");
    scene.run(list, state);
    let read = stored(crate::host::host().unwrap(), &places);
    assert!(read[..2].iter().all(|words| *words == inputs[0].expected()), "the card reads the picked slots");
    println!("PASS SM 6.6 native pass words and the HDR layer");
}

#[test]
fn pc_native_pass_words_grow_across_pipelines_with_the_same_data() {
    let test = "draw::pc_pass::tests::native::pc_native_pass_words_grow_across_pipelines_with_the_same_data";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    let Some((mut scene, _, inputs)) = compute_scene() else { return };
    let (list, mut state) = scene.list();
    let (entries, out) = compute_entries(&scene, &inputs[0], 0);
    let runs = Runs { constants: (1, &PICKED), ..Runs::default() };
    let mut previous = None;
    for bytes in [256, 512] {
        let mut pipeline = compute_pipeline(CS);
        let meta = Arc::make_mut(pipeline.pc_meta.as_mut().unwrap());
        let bank = meta.cbv_bank_sources.iter().position(|&source| source == PcCbvBankSource::PassUserData).unwrap();
        let ordinal = meta.cbv_banks[bank].bank.ordinal().as_u32();
        meta.cbv_banks[bank].byte_len = bytes;
        let pipeline: &'static HostPipeline = Box::leak(Box::new(pipeline));
        BOUND.set(Some(pipeline));
        scene.dispatch(&list, &mut state, pipeline, (2, &entries), runs);

        let rec = state.pc.as_deref().unwrap();
        let gpu = state.sent.current_cbv(&list, true, ordinal).unwrap();
        let pc = scene.world.heap.host().and_then(HostHeap::identity).unwrap();
        let dword = pc.records().dword_of(gpu).unwrap();
        let live = pc.records().live_words_at(dword, bytes as usize / 4);
        assert_eq!(&live[..rec.words.len()], rec.words);
        assert!(live[rec.words.len()..].iter().all(|&word| word == 0));
        if let Some((old, words)) = previous.take() {
            assert_ne!(old, gpu, "a larger bank needs a new span");
            assert_eq!(words, rec.words, "the logical words did not change");
        }
        previous = Some((gpu, rec.words.clone()));
    }
    assert_eq!(checks(&state), [2, 0]);
    assert!(reasons(&state).is_empty());
    scene.run(list, state);
    assert_eq!(stored(crate::host::host().unwrap(), &[(out, RESULTS)]), [Vec::from(inputs[0].expected())]);
    println!("PASS SM 6.6 unchanged pass words grow from a 256-byte to a 512-byte span with zero padding");
}

fn seen_by_the_title(at: u64, words: usize) -> Vec<u32> {
    unsafe { std::slice::from_raw_parts(at as *const u32, words) }.to_vec()
}

#[test]
fn pc_native_root_constants_outside_the_fed_heap_are_filled_when_the_list_is_submitted() {
    let test = "draw::pc_pass::tests::native::pc_native_root_constants_outside_the_fed_heap_are_filled_when_the_list_is_submitted";
    if relayed(test, &[&VERIFIED, &STAGED, &LEGACY]) {
        return;
    }
    let Some((mut scene, pipeline)) = root_scene() else { return };
    let (list, mut state) = scene.list();
    let mut places = Vec::new();
    let blocks: [u64; 4] = std::array::from_fn(|step| scene.world.memory + 0x1000 + 0x400 * step as u64 + 0x10 * (step as u64 % 2));
    for (step, &at) in blocks.iter().enumerate() {
        write_title(at, &[step as u32 + 1; 2 * ROOT_WORDS]);
        let out = scene.fed + 0xC000 + 0x40 * step as u64;
        scene.world.buffer(scene.world.handle(20 + step as u32), true, out, 8, Elements::Raw);
        for slot in 0..=MovingRoots::DEMOTED_SLOT {
            state.set_view(true, slot, at, 256);
        }
        let entries = [(UAV, 0, From::Index(20 + step as u32))];
        let runs = Runs { constants: (4, &[0]), ..Runs::default() };
        if crate::pc_bindless::native_emit() {
            scene.dispatch(&list, &mut state, pipeline, (MovingRoots::TABLE_SLOT, &entries), runs);
        } else {
            let [_, layout, handle, space] = scene.title.offer(&scene.world, 0, MovingRoots::TABLE_SLOT, &entries);
            scene.title.fill(space, &entries);
            state.set_table_noted(true, MovingRoots::TABLE_SLOT, handle as u64, Some(layout as u64));
            state.set_constants(true, 4, &[0], 0);
            assert!(state.bind(&list, pipeline, true));
            unsafe { list.list().Dispatch(1, 1, 1) };
        }
        places.push((out, 1));
    }
    if crate::pc_bindless::native_emit() {
        assert_eq!((reasons(&state), counted(&state, &[Count::ComputeAdmitted, Count::LegacyPacks])), (vec![], vec![4, 0]));
        assert_eq!(checks(&state), checked(4));
        assert!(list.fills_deferred() >= 4, "each block is read when its list is done");
    }
    write_title(blocks[2], &[0x70; 2 * ROOT_WORDS]);
    scene.run(list, state);
    let expected: Vec<_> = [1, 2, 0x70, 4].map(|word| vec![5 * word]).into();
    assert_eq!(stored(crate::host::host().unwrap(), &places), expected, "a write before the submission is seen");
    println!("PASS SM 6.6 root constants outside the fed heap");
}

#[test]
fn pc_native_root_views_outside_the_fed_heap_read_and_store_through_their_copies() {
    let test = "draw::pc_pass::tests::native::pc_native_root_views_outside_the_fed_heap_read_and_store_through_their_copies";
    if relayed(test, &[&VERIFIED, &STAGED, &LEGACY]) {
        return;
    }
    const SHARED: u32 = 5;
    const LOADED: u32 = 0x0300_0000;
    let Some((scene, pipeline)) = Dispatches::new(FAR_ROOT_VIEW_CS, |_| ()) else { return };
    let (loads, stores) = (scene.world.memory + 0x4000, crate::descriptor::host::rig::title_buffer(5));
    let (list, mut state) = scene.list();
    let mut places = Vec::new();
    let mut made = Vec::new();
    for step in 0..6u64 {
        let (load, store) = (loads + 0x10 * step, stores + 0x100 * step);
        write_title(load + 100, &[LOADED + step as u32]);
        write_title(store, &[SHARED, 0, 0, 0]);
        state.set_view(true, 0, store, 0);
        state.set_view(true, 1, load, 0);
        assert!(state.bind(&list, pipeline, true));
        unsafe { list.list().Dispatch(1, 1, 1) };
        places.push((store, 1));
        made.push(scene.world.heap.host().and_then(HostHeap::identity).unwrap().pool().stats());
    }
    if crate::pc_bindless::native_emit() {
        assert_eq!((reasons(&state), counted(&state, &[Count::ComputeAdmitted, Count::LegacyPacks])), (vec![], vec![6, 0]));
        assert_eq!(checks(&state), checked(6));
        assert!(made[1..].iter().all(|stats| *stats == made[1]), "the views of a copy are made at most once");
    }
    scene.run(list, state);
    let expected: Vec<_> = (0..6).map(|step| vec![2 * SHARED + LOADED + step]).collect();
    assert_eq!(stored(crate::host::host().unwrap(), &places), expected);
    let written: Vec<_> = places.iter().map(|&(at, words)| seen_by_the_title(at, words)).collect();
    assert_eq!(written, expected, "what a root store writes comes back to title memory");
    println!("PASS SM 6.6 root views outside the fed heap");
}

#[test]
fn pc_native_stores_through_tables_outside_the_fed_heap_come_back_to_title_memory() {
    let test = "draw::pc_pass::tests::native::pc_native_stores_through_tables_outside_the_fed_heap_come_back_to_title_memory";
    if relayed(test, &[&VERIFIED, &STAGED, &LEGACY]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    let results = crate::descriptor::host::rig::title_buffer(5);
    let shapes = [(Elements::Raw, RESULTS as u32), (UINT, RESULTS as u32), (UINT, 4)];
    for (out, &(elements, count)) in shapes.iter().enumerate() {
        write_title(results + 0x100 * out as u64, &[0x7777_7777; RESULTS]);
        rig.world.buffer(rig.world.handle(out_index(out)), true, results + 0x100 * out as u64, count, elements);
    }
    let (list, mut state) = rig.list();
    for out in 0..shapes.len() {
        let views = Views { typed: From::Index(UNFED), ..rig.views(0, out) };
        if crate::pc_bindless::native_emit() {
            rig.draw(&list, &mut state, &views);
        } else {
            rig.fill_tables(&mut state, &views);
            assert!(state.bind(&list, rig.pipeline, false));
            unsafe { list.list().DrawInstanced(3, 1, 0, 0) };
        }
    }
    if crate::pc_bindless::native_emit() {
        assert_eq!((reasons(&state), counted(&state, &[Count::RasterAdmitted, Count::LegacyPacks])), (vec![], vec![3, 0]));
        assert_eq!(checks(&state), checked(3));
    }
    rig.run(list, state);
    let words = [UNFED_WORD + 1, STRIDED_WORD, BLOCKS[0], EnginePass::RAW, EnginePass::DIRECT, EnginePass::BYTES];
    let short = [words[0], words[1], words[2], words[3], 0x7777_7777, 0x7777_7777];
    let places: Vec<_> = (0..3).map(|out| (results + 0x100 * out, RESULTS)).collect();
    let written: Vec<_> = places.iter().map(|&(at, words)| seen_by_the_title(at, words)).collect();
    assert_eq!(written, [words, words, short], "a store past the end of its view is dropped");
    println!("PASS SM 6.6 table stores outside the fed heap");
}

#[test]
fn pc_native_root_stores_are_excluded_from_the_dirty_writeback_or_left_to_the_other_packer() {
    let test = "draw::pc_pass::tests::native::pc_native_root_stores_are_excluded_from_the_dirty_writeback_or_left_to_the_other_packer";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let Some((scene, pipeline)) = Dispatches::new(FAR_ROOT_VIEW_CS, |_| ()) else { return };
    let whole = (scene.fed as usize, (scene.fed + TITLE_BUFFER_BYTES) as usize);
    let (out, load) = (scene.fed + 0xC000, scene.fed + 0x1000);
    let (list, mut state) = scene.list();
    let dispatch = |state: &mut State, out: u64, size: u64| {
        state.set_view(true, 0, out, size);
        state.set_view(true, 1, load, 0);
        assert!(state.bind(&list, pipeline, true));
        (reasons(state), counted(state, &[Count::ComputeAdmitted, Count::LegacyPacks, Count::StoreSpans]))
    };
    assert_eq!(dispatch(&mut state, out, 0), (vec![], vec![1, 0, 0]), "nothing records the stores");
    let tracked = crate::heapfeed::p3::TestScope::enter(crate::heapfeed::p3::Mode::WholeAux);
    let spans = || tracked.tracked_spans(whole.0, whole.1);
    let sized = out + 0x100;
    assert_eq!(dispatch(&mut state, sized, 0x80), (vec![], vec![2, 0, 1]));
    assert_eq!(spans(), [(sized as usize, sized as usize + 0x80)], "a store of a known size is declared before its dispatch");
    let sizeless = out + 0x200;
    assert_eq!(dispatch(&mut state, sizeless, 0), (vec![(Fallback::P3Store, 1)], vec![2, 1, 1]), "one of no size is not admitted");
    list.close();
    drop(state);
    drop(tracked);
    println!("PASS SM 6.6 root stores under the dirty writeback");
}

#[test]
fn pc_native_refused_points_copy_no_constants() {
    let test = "draw::pc_pass::tests::native::pc_native_refused_points_copy_no_constants";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    const COPIES: [Count; 4] = [Count::CbvSpans, Count::CbvCopyBytes, Count::ComputeAdmitted, Count::LegacyPacks];
    let Some((mut scene, pipeline)) = root_scene() else { return };
    let tracked = crate::heapfeed::p3::TestScope::enter(crate::heapfeed::p3::Mode::WholeAux);
    let (list, mut state) = scene.list();
    scene.world.buffer(scene.world.handle(20), true, scene.fed + 0xC000, 8, Elements::Raw);
    let entries = [(UAV, 0, From::Index(20))];
    let written = scene.fed + 0xC000;
    let mut dispatch = |state: &mut State, blocks: u64, last: u64| {
        for slot in 0..=MovingRoots::DEMOTED_SLOT {
            let at = if slot == 2 { last } else { blocks + 0x400 * u64::from(slot) + 0x40 };
            state.set_view(true, slot, at, 256);
        }
        let runs = Runs { constants: (4, &[0]), ..Runs::default() };
        scene.dispatch(&list, state, pipeline, (MovingRoots::TABLE_SLOT, &entries), runs);
        counted(state, &COPIES)
    };
    let blocks = [written - 0xC000, written - 0xA000, written - 0x8000];
    let first = dispatch(&mut state, blocks[0], blocks[0] + 0xE40);
    assert!(first[0] > 0 && first[1] >= 3 * 256, "three banks off 256 bytes are copied: {first:?}");
    assert_eq!(first[2..], [1, 0]);
    let refused = dispatch(&mut state, blocks[1], written - 0xC0);
    assert_eq!(refused, [first[0], first[1], 1, 1], "a block the card writes refuses the point before anything is copied");
    let after = dispatch(&mut state, blocks[2], blocks[2] + 0xE40);
    assert!(after[1] >= first[1] + 3 * 256 && after[2..] == [2, 1], "and the next point is a native one: {after:?}");
    list.close();
    drop(state);
    drop(tracked);
    println!("PASS SM 6.6 refused points copy nothing");
}

#[test]
fn pc_native_draws_over_memory_outside_the_fed_heap_allocate_lock_and_make_nothing_once_warmed() {
    let test = "draw::pc_pass::tests::native::pc_native_draws_over_memory_outside_the_fed_heap_allocate_lock_and_make_nothing_once_warmed";
    if relayed(test, &[&MEASURED]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    let results = crate::descriptor::host::rig::title_buffer(5);
    rig.world.buffer(rig.world.handle(out_index(0)), true, results, RESULTS as u32, UINT);
    let blocks: [Record; 3] = std::array::from_fn(|place| {
        let index = PASS_RING + 3 + place as u32;
        rig.world.constants(rig.world.handle(index), rig.world.memory + 0x2010 + 0x100 * place as u64, 16);
        record_at(&rig.world, index)
    });
    let (list, mut state) = rig.list();
    let mut rec = Box::<PcRecorder>::default();
    let mut draws = |rig: &mut Rig, state: &mut State, steps: std::ops::Range<usize>| {
        for step in steps {
            let views = Views { typed: From::Index(UNFED), block: From::Held(blocks[step % 3]), ..rig.moved(0, 0, step) };
            assert_eq!(rig.flush(state, &views), STAGED_FLUSH);
            let pass = rig.pass(&list);
            rec.begin(&list, pass.pc);
            std::hint::black_box(state.pack_native(&mut rec, &pass).expect("a native packet").expect("an admitted packet"));
        }
    };
    for _ in 0..2 {
        draws(&mut rig, &mut state, 0..STEPS);
    }
    let (views, before) = (rig.identity().pool().stats(), state.native_tally());
    let ((), allocations) = crate::pacing::counting::allocations(|| draws(&mut rig, &mut state, 0..10));
    let held = std::ptr::from_ref(rig.identity()) as usize;
    unblocked_by(move || unsafe { &*(held as *const IdentityHeap) }.hold_shared_locks(), || draws(&mut rig, &mut state, 10..18));
    let after = state.native_tally();
    assert_eq!((allocations, rig.identity().pool().stats()), (0, views));
    assert_eq!(after.of(Count::RasterAdmitted) - before.of(Count::RasterAdmitted), 18);
    assert_eq!((after.fallbacks(), after.of(Count::CbvCopyBytes) - before.of(Count::CbvCopyBytes)), (0, 0), "each block is copied once a list");
    list.close();
    println!("PASS SM 6.6 warmed native draws outside the fed heap");
}

fn mesh_meta(pipeline: &HostPipeline) -> crate::pipeline::pc_root::PcPassPipelineMeta {
    use larp_shader_abi::pc::{PcDrawRecord, PcPassBlockAddr, PcPipelineFamily};
    let mut meta = pipeline.pc_meta().unwrap().clone();
    meta.family = PcPipelineFamily::Mesh;
    meta.material = Default::default();
    meta.inline_id_count = 0;
    let mut next = 4;
    let mut field = || {
        let addr = PcPassBlockAddr::from_index(next).unwrap();
        next += 1;
        addr
    };
    for binding in &mut meta.bindings {
        binding.location = PcBindingLocation::PassIdBlock(field());
        let m = &mut binding.metadata;
        m.byte_length = m.byte_length.map(|_| PcBindingLocation::PassIdBlock(field()));
        m.raw_bias = m.raw_bias.map(|_| PcBindingLocation::PassIdBlock(field()));
        m.stride = m.stride.map(|_| field());
        m.validity_word = m.validity_word.map(|_| field());
    }
    meta.pass_block_dwords = next;
    meta.pass_block_rows = next.div_ceil(4);
    meta.draw_record = Some(PcDrawRecord { stride_bytes: meta.pass_block_rows * 16, title_constant_slot: 3, inline_first_row: 0, inline_rows: 0 });
    meta
}

const MESH_ROOTS: MeshSharedRoots = MeshSharedRoots {
    persistent: [0; 4], srvs: [0; 8], constants: [0; 16], table_roots: [0, 1, NO_ROOT, NO_ROOT],
    srv_root: NO_ROOT, srv_count: 0, constant_root: 3, constant_count: 4,
};

fn mesh_item(constants: [u32; 4]) -> MeshBindlessItem {
    MeshBindlessItem { flags: 0, sequence: 0, arg_offset_or_groups_x: 1,
        groups_y_or_stride: 1, groups_z_or_ring: 1, draw_view_va: 0, constants,
        tables: [0, 3, NO_ROWS, NO_ROWS], table_rows: [3, 3, 0, 0] }
}

fn mesh_rows(views: &Views) -> [[u32; 8]; 6] {
    let mut rows = [[0; 8]; 6];
    for (table, entries) in Rig::tables(views).iter().enumerate() {
        for &(_, i, from) in entries {
            rows[table * 3 + i as usize] = match from {
                From::Index(index) => [TABLE_REFERENCE_TAG, index, 0, 0, 0, 0, 0, 0],
                From::Held(record) => record.0,
            };
        }
    }
    rows
}

#[test]
fn mesh_producer_zero_owner_rows_pack_the_same_record_as_frozen_tables() {
    let test = "draw::pc_pass::tests::native::mesh_producer_zero_owner_rows_pack_the_same_record_as_frozen_tables";
    if relayed(test, &[&STAGED]) {
        return;
    }
    let Some(mut rig) = Rig::new() else { return };
    let (list, mut state) = rig.list();
    let mut rec = Box::<PcRecorder>::default();
    crate::heapfeed::publish_material_cpu_constants((rig.fed + STEP_BLOCKS, rig.fed + STEP_BLOCKS + 3 * STEP));
    let meta = inline::inlined(mesh_meta(rig.pipeline), &[((MATERIAL as u8, 2), &[(0, 1)])]);
    let mut previous = Vec::new();
    for step in 0..3 {
        let views = rig.moved(step, step, step);
        assert_eq!(rig.flush(&mut state, &views), STAGED_FLUSH);
        let rows = mesh_rows(&views);
        let constants = [step as u32, 2, 3, 4];
        state.set_constants(false, 3, &constants, 0);
        let items = [mesh_item(constants)];
        let batch = MeshBindlessBatch { command_list: 0, arg_resource: 0, roots: &MESH_ROOTS, items: &items, rows: &rows };
        let pass = Pass { meta: &meta, ..rig.pass(&list) };
        rec.begin(&list, pass.pc);
        let frozen = state.mesh_pack_for_test(&mut rec, &pass, None);
        let producer = state.mesh_pack_for_test(&mut rec, &pass, Some(&batch));
        assert_eq!(&producer[..4], &constants);
        let word = block_word(step);
        assert_eq!(producer[producer.len() - 4..], [!word, 0, !word, word]);
        assert_eq!(producer, frozen);
        assert_ne!(&producer[4..], previous);
        previous = producer[4..].to_vec();
    }
    list.close();
}

#[test]
fn mesh_producer_slots_shorter_than_the_shader_reads_pack_the_same_record_as_frozen_tables() {
    let test = "draw::pc_pass::tests::native::mesh_producer_slots_shorter_than_the_shader_reads_pack_the_same_record_as_frozen_tables";
    if relayed(test, &[&STAGED, &VERIFIED]) {
        return;
    }
    const LEAST: u32 = 8 * TITLE_STRIDE;
    const DRAWS: usize = 2;
    let Some(mut rig) = Rig::new() else { return };
    let mut pipeline = graphics_pipeline(MATERIAL_PS);
    let mut meta = mesh_meta(&pipeline);
    let read = read_at(rig.pipeline, MATERIAL as u8, 1) as u32;
    let at = meta.plan.binding_reads.iter().position(|&at| at == read).unwrap();
    meta.plan.raw_srv_min[at] = LEAST;
    let words = meta.pass_block_rows as usize * 4;
    let padded = words.next_multiple_of(64);
    pipeline.pc_meta = Some(Arc::new(meta));
    let pipeline: &'static HostPipeline = Box::leak(Box::new(pipeline));

    let (list, mut state) = rig.list();
    let warm = rig.moved(0, 0, 0);
    rig.flush(&mut state, &warm);
    assert!(state.bind(&list, rig.pipeline, false));
    let verify = crate::perf_flags::pc_material_verify();
    let views_made = |state: &State| {
        let rec = state.pc.as_deref().unwrap();
        (rec.slots.raw_creates, rec.slots.raw_hits)
    };
    let one_record = |rig: &Rig, state: &mut State, batch: Option<&MeshBindlessBatch<'_>>| {
        let mut rec = state.pc.take().unwrap();
        let pass = Pass { pipeline, meta: pipeline.pc_meta().unwrap(), ..rig.pass(&list) };
        rec.begin(&list, pass.pc);
        let record = state.mesh_pack_for_test(&mut rec, &pass, batch);
        state.pc = Some(rec);
        record
    };
    let producer_records = |rig: &Rig, state: &mut State, batch: &MeshBindlessBatch<'_>| {
        let (mut stats, mut refused, mut runs) = (MeshRunStats::default(), Vec::new(), Vec::new());
        let sites = MeshRunStats::DETAILS - telemetry::Site::ALL.len();
        let checked = checks(state)[0];
        state.scratch.mesh_deferred = true;
        let packed = state.pack_mesh_runs(&list, pipeline, batch, true, &mut stats,
            Some(|detail: usize| refused.extend(detail.checked_sub(sites).map(|site| telemetry::Site::ALL[site].name()))),
            |_, range, records| { runs.push((range, records)); Ok(()) });
        state.scratch.mesh_deferred = false;
        assert!(packed.is_ok());
        assert_eq!((stats.legacy, refused), (0, vec![]), "producer draws the native packer refused");
        assert_eq!((stats.fixed_records, stats.record_bytes), (DRAWS as u64, 4 * (DRAWS * padded) as u64));
        assert_eq!(runs.len(), 1);
        let (range, places) = runs.remove(0);
        assert_eq!(range, 0..DRAWS);
        assert_eq!(checks(state), [checked + if verify { DRAWS as u64 } else { 0 }, 0]);
        let records = rig.identity().records();
        let block = state.sent.current_cbv(&list, false, PcRootOrdinal::PassIdBlockCbv.as_u32()).unwrap();
        (0..DRAWS).flat_map(|draw| {
            let at = places.at(draw);
            assert_eq!(at, block + 4 * (draw * padded) as u64);
            let mut record = records.live_words_at(records.dword_of(at).unwrap(), padded).into_vec();
            assert!(at.is_multiple_of(256) && record[words..].iter().all(|&word| word == 0));
            record.truncate(words);
            record
        }).collect::<Vec<_>>()
    };
    for step in 0..ROW_ELEMENTS.len() {
        let views = rig.moved(step, step, step);
        rig.flush(&mut state, &views);
        assert!(rows(rig.fed, step).1 < LEAST);
        let constants = [step as u32, 2, 3, 4];
        state.set_constants(false, 3, &constants, 0);
        let (items, rows) = ([mesh_item(constants); DRAWS], mesh_rows(&views));
        let batch = MeshBindlessBatch { command_list: 0, arg_resource: 0, roots: &MESH_ROOTS, items: &items, rows: &rows };
        let (creates, _) = views_made(&state);
        let (frozen, producer) = if step % 2 == 0 {
            let producer = producer_records(&rig, &mut state, &batch);
            (one_record(&rig, &mut state, None), producer)
        } else {
            (one_record(&rig, &mut state, None), producer_records(&rig, &mut state, &batch))
        };
        assert_eq!(producer, frozen.repeat(DRAWS), "step {step}");
        let (made, hits) = views_made(&state);
        assert_eq!(made, creates + 1, "both row sources share one exact view");
        assert_eq!(producer_records(&rig, &mut state, &batch), producer);
        assert_eq!(views_made(&state), (made, hits + DRAWS as u64), "a warm batch only looks its view up");
        if !verify {
            assert_eq!(one_record(&rig, &mut state, Some(&batch)), frozen);
            assert_eq!(views_made(&state).0, made);
        }
    }
    assert_eq!((reasons(&state), counted(&state, &[Count::LegacyPacks])), (vec![], vec![0]));
    assert_eq!(checks(&state)[1], 0);
    list.close();
    println!("PASS SM 6.6 mesh producer slots shorter than the shader reads");
}
