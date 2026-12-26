use super::super::direct::{CHECKED, FALLBACKS, Fallback, HEADERS_SKIPPED, HITS, MISMATCHES, PUBLISHES, RACED, counts};
use super::super::native::{BREAK, Break, Placed};
use super::super::verify::{Verdict, fields};
use super::*;
use crate::pc_bindless::direct::DirectBinding;
use crate::pc_bindless::records::LIVE_READS;
use crate::pc_bindless::watch::{self, Watched};

pub(super) mod reuse;
mod slots;

const TYPED: [u32; 3] = [30, 31, 32];
const STRIDED: u32 = 33;
const RAW: u32 = 34;
const PASS_TABLE: u32 = RECORDS;
const MATERIAL_TABLE: u32 = RECORDS + 4;
const TYPED_WORDS: [u32; 3] = [0x1111_0001, 0x2222_0001, 0x2828_0001];
const ALLOCATION: u64 = 0x7000_1000;
const ENGINE: u64 = 0x7100_1000;
const UINT: Elements = Elements::Typed { format: DXGI_FORMAT_R32_UINT.0 as u32, bytes: 4 };

struct Scene {
    world: TitleWorld,
    pipeline: HostPipeline,
    target: Target,
    tables: FreshTables,
    typed_at: [u64; 3],
    blocks: [u64; 2],
    out: u64,
    engine: [u64; 2],
    draws: u64,
}

impl Scene {
    fn new() -> Option<Self> {
        Self::with_extra_blocks(&[])
    }

    fn with_extra_blocks(extra: &[u32]) -> Option<Self> {
        Self::with_fed(|fed| {
            for (at, &word) in extra.iter().enumerate() {
                write_title(fed + 0x400 + 0x100 * (at as u64 + 1), &[!word, 0, !word, word]);
            }
        })
    }

    fn with_fed(write: impl FnOnce(u64)) -> Option<Self> {
        Self::with_fed_size(TITLE_BUFFER_BYTES, false, write)
    }

    fn with_fed_size(bytes: u64, engine_on_fed: bool, write: impl FnOnce(u64)) -> Option<Self> {
        let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
        let host = crate::host::host().unwrap();
        if !admitted(host) {
            return None;
        }
        crate::shader_replace::open().unwrap();
        let fed = crate::descriptor::host::rig::title_buffer_sized(2, bytes);
        let (memory, out) = (world.memory, title_buffer(3));
        let instance = Instance {
            allocation: ALLOCATION,
            block: fed + 0x300,
            typed: [memory + 0x100, memory + 0x200],
            strided: memory + 0x1000 + 2044 + 4,
        };
        instance.write();
        write_title(fed + 0x400, &[!Self::BLOCKS[1], 0, !Self::BLOCKS[1], Self::BLOCKS[1]]);
        write(fed);
        let third = memory + 0x300;
        write_title(third, &std::array::from_fn::<_, 16, _>(|i| if i as u64 == PICKED_ELEMENT { TYPED_WORDS[2] } else { 0 }));
        let constants = if engine_on_fed { fed + 0x710 } else { memory + 0x410 };
        let engine = EnginePass { constants, raw: memory + 0x500, out };
        engine.write();
        let card = Shadow::fed_copy_for_test(fed, bytes).expect("a fed heap");
        assert!(crate::heapfeed::fill(&card));
        let typed_at = [instance.typed[0], instance.typed[1], third];
        for (index, at) in TYPED.into_iter().zip(typed_at) {
            world.buffer(world.handle(index), false, at, 16, UINT);
        }
        world.buffer(world.handle(STRIDED), false, instance.strided, 4, Elements::Structured { stride: TITLE_STRIDE });
        world.buffer(world.handle(RAW), false, engine.raw, 4, Elements::Raw);
        Some(Self {
            pipeline: graphics_pipeline(MATERIAL_PS),
            target: Target::new(&host.device),
            tables: FreshTables::new(4096),
            typed_at,
            blocks: [fed + 0x300, fed + 0x400],
            out,
            engine: [engine.constants, engine.raw],
            world,
            draws: 0,
        })
    }

    const BLOCKS: [u32; 2] = [Instance::BLOCK, 0x4848_0001];

    fn identity(&self) -> &IdentityHeap {
        self.world.heap.host().and_then(HostHeap::identity).expect("an identity heap")
    }

    fn list(&self) -> (HostList, Box<State>) {
        let list = crate::host::host().unwrap().new_list().unwrap();
        self.target.bind(&list);
        (list, state_over(&self.world))
    }

    fn material(&self, typed: u32, block: usize) -> [Record; 3] {
        let world = &self.world;
        material_bound(ALLOCATION);
        for (entry, index) in [typed, STRIDED].into_iter().enumerate() {
            refer(world.handle(MATERIAL_TABLE + entry as u32), index);
        }
        world.constants(world.handle(MATERIAL_TABLE + 2), self.blocks[block], 16);
        let mut records: [Record; 3] = std::array::from_fn(|entry| record_at(world, MATERIAL_TABLE + entry as u32));
        for record in &mut records[..2] {
            record.0[5..].copy_from_slice(&[typed, STRIDED, 1]);
        }
        records
    }

    fn set_tables(&mut self, state: &mut State, material: &[Record; 3]) -> u64 {
        self.set_tables_with_words(state, material, RESULTS as u32)
    }

    fn set_tables_with_words(&mut self, state: &mut State, material: &[Record; 3], words: u32) -> u64 {
        let out = self.out + 0x40 * self.draws;
        self.draws += 1;
        let [constants, raw] = self.engine;
        material_bound(ENGINE);
        EnginePass { constants, raw, out }.table_with_words(&self.world, PASS_TABLE, RAW, words);
        let pass: [Record; 3] = std::array::from_fn(|entry| record_at(&self.world, PASS_TABLE + entry as u32));
        for (slot, records) in [&pass, material].into_iter().enumerate() {
            state.set_table(false, slot as u32, self.tables.fill(records));
        }
        out
    }

    fn pass<'a>(&'a self, list: &'a HostList) -> Pass<'a> {
        let (host, pc) = (self.world.heap.host().unwrap(), self.identity());
        Pass { list, host, pc, pipeline: &self.pipeline, meta: self.pipeline.pc_meta().unwrap(), compute: false }
    }

    fn draw(&mut self, list: &HostList, state: &mut State, material: &[Record; 3]) -> u64 {
        let out = self.set_tables(state, material);
        assert!(state.bind(list, &self.pipeline, false));
        unsafe { list.list().DrawInstanced(3, 1, 0, 0) };
        out
    }

    fn run(&self, list: HostList, state: Box<State>) {
        let host = crate::host::host().unwrap();
        list.mark_work();
        list.close();
        host.execute(&[&list]);
        assert_eq!(host.log_messages(), None, "the draws are valid");
        drop(state);
    }

    fn expect(&self, draws: &[(u64, u32, u32)]) {
        self.expect_words(&draws.iter().map(|&(out, typed, block)| (out, [typed, Instance::STRIDED, block])).collect::<Vec<_>>());
    }

    fn expect_words(&self, draws: &[(u64, [u32; 3])]) {
        let host = crate::host::host().unwrap();
        let expected = draws.iter().map(|&(_, [typed, strided, block])| {
            vec![typed + 1, strided, block, EnginePass::RAW, EnginePass::DIRECT, EnginePass::BYTES]
        });
        let places: Vec<_> = draws.iter().map(|&(out, ..)| (out, RESULTS)).collect();
        assert_eq!(stored(host, &places), expected.collect::<Vec<_>>());
        assert_eq!(host.log_messages(), None, "the D3D12 debug layer reported an error");
    }
}

fn mat(state: &State) -> [u64; FALLBACKS + 9] {
    state.pc.as_deref().unwrap().mat
}

fn fell_back(state: &State, why: Fallback) -> u64 {
    mat(state)[FALLBACKS + why as usize]
}

fn bound_id(state: &State) -> u32 {
    let recorder = state.pc.as_deref().unwrap();
    let used = recorder.directs.iter().flatten().last().expect("a direct binding");
    used.material_id().unwrap()
}

#[test]
fn pc_direct_materials_repeat_by_record_id_without_decoding_their_records() {
    if relay(in_child("draw::pc_pass::tests::direct::pc_direct_materials_repeat_by_record_id_without_decoding_their_records")) {
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let tables = [scene.material(TYPED[0], 0), scene.material(TYPED[1], 1)];
    let (list, mut state) = scene.list();
    let mut drawn = Vec::new();
    for table in &tables {
        drawn.push(scene.draw(&list, &mut state, table));
    }
    let published = scene.identity().book().published();
    assert_eq!((mat(&state)[HITS], mat(&state)[PUBLISHES], published), (0, 2, 2));
    assert_eq!([Fallback::FirstPublish, Fallback::DirtyOrDynamic].map(|why| fell_back(&state, why)), [1, 1]);
    let resolved: Vec<_> = state.pc.as_deref().unwrap().records.values().map(|(_, record)| record.material_id()).collect();
    let mut bound = Vec::new();
    for table in &tables {
        drawn.push(scene.draw(&list, &mut state, table));
        bound.push(bound_id(&state));
    }
    assert_eq!((mat(&state)[HITS], mat(&state)[HEADERS_SKIPPED]), (2, 2));
    assert!(bound[0] != bound[1] && bound.iter().all(|id| resolved.contains(id)), "each binds its published record");
    let recorder = state.pc.as_deref().unwrap();
    let plan = &scene.pipeline.pc_meta().unwrap().plan;
    assert!(plan.material_reads.iter().all(|&read| recorder.heads[read as usize] == Head::default()));
    let row = recorder.rows[recorder.last_row].as_deref().unwrap();
    assert!(row.record_id.is_none() && row.key.material.is_none(), "no material record is rebuilt");
    scene.run(list, state);

    let (list, mut state) = scene.list();
    for table in &tables {
        drawn.push(scene.draw(&list, &mut state, table));
    }
    assert_eq!((mat(&state)[HITS], mat(&state)[PUBLISHES]), (2, 0), "bindings outlive the list that made them");
    let recorder = state.pc.as_deref().unwrap();
    assert!(recorder.records.is_empty() && recorder.versions.is_empty());
    let shown = recorder.seen.keys().map(|(index, _)| *index);
    assert_eq!(shown.filter(|index| (u64::from(TYPED[0])..=u64::from(STRIDED)).contains(index)).count(), 0);
    assert_eq!(scene.identity().book().published(), published);
    let mut recorder = state.pc.take().unwrap();
    let pass = scene.pass(&list);
    state.pack_pc(&mut recorder, &pass).unwrap();
    let (_, allocations) = crate::pacing::counting::allocations(|| {
        for _ in 0..64 {
            std::hint::black_box(state.pc_direct(&mut recorder, &pass).unwrap());
        }
    });
    assert_eq!((allocations, recorder.mat[HITS]), (0, 67));
    state.pc = Some(recorder);
    scene.run(list, state);
    let of = |at: usize| (TYPED_WORDS[at % 2], Scene::BLOCKS[at % 2]);
    let draws: Vec<_> = drawn.iter().enumerate().map(|(at, &out)| (out, of(at).0, of(at).1)).collect();
    scene.expect(&draws);
}

#[test]
fn pc_direct_material_ends_with_its_material_and_its_record_with_the_lists_that_read_it() {
    if relay(in_child("draw::pc_pass::tests::direct::pc_direct_material_ends_with_its_material_and_its_record_with_the_lists_that_read_it")) {
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let table = scene.material(TYPED[0], 0);
    let (warm, mut state) = scene.list();
    scene.draw(&warm, &mut state, &table);
    scene.run(warm, state);
    crate::host::test_finish_in_flight(crate::host::started());

    let (list, mut state) = scene.list();
    let before = scene.draw(&list, &mut state, &table);
    assert_eq!(mat(&state)[HITS], 1);
    let first = bound_id(&state);
    let ended = crate::pc_bindless::direct::invalidations();
    material_destroyed(ALLOCATION);
    let book = scene.identity().book();
    assert_eq!((book.len(), book.direct().len()), (0, 0));
    assert_eq!(crate::pc_bindless::direct::invalidations(), ended + 1);
    let live = scene.identity().records().live_dwords();
    assert!(live > 0, "the list still to run owns the record its draw reads");

    scene.draw(&list, &mut state, &table);
    assert_eq!((mat(&state)[HITS], fell_back(&state, Fallback::Invalidated)), (1, 1), "a table of the ended material");
    assert_eq!(scene.identity().book().direct().len(), 0, "publishes nothing");
    let again = scene.material(TYPED[1], 1);
    let after = [scene.draw(&list, &mut state, &again), scene.draw(&list, &mut state, &again)];
    assert_eq!((mat(&state)[HITS], fell_back(&state, Fallback::FirstPublish)), (2, 1));
    assert_ne!(bound_id(&state), first, "the record of the ended material is not written over in flight");
    scene.run(list, state);
    let new = (TYPED_WORDS[1], Scene::BLOCKS[1]);
    scene.expect(&[(before, TYPED_WORDS[0], Scene::BLOCKS[0]), (after[0], new.0, new.1), (after[1], new.0, new.1)]);
    crate::host::test_finish_in_flight(crate::host::started());
    let left = scene.identity().records().live_dwords();
    material_destroyed(ALLOCATION);
    assert!(left < live + 8 && scene.identity().records().live_dwords() < left);
    assert_eq!(scene.identity().records().live_dwords(), 0, "every record went with its last list");
}

#[test]
fn pc_direct_material_follows_records_tables_and_constants_changed_in_place() {
    if relay(in_child("draw::pc_pass::tests::direct::pc_direct_material_follows_records_tables_and_constants_changed_in_place")) {
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let mut table = scene.material(TYPED[0], 0);
    let (list, mut state) = scene.list();
    let mut drawn = Vec::new();
    for _ in 0..2 {
        drawn.push((scene.draw(&list, &mut state, &table), TYPED_WORDS[0], Scene::BLOCKS[0]));
    }
    assert_eq!(mat(&state)[HITS], 1);
    scene.run(list, state);

    let handle = scene.world.handle(TYPED[0]);
    let spare = scene.world.handle(MATERIAL_TABLE);
    crate::descriptor::copy_simple(std::ptr::null(), 1, spare, handle, 0);
    let unmoved = watch::changes();
    crate::descriptor::copy_simple(std::ptr::null(), 1, handle, spare, 0);
    assert_eq!(watch::changes(), unmoved, "the same view written again changes nothing");
    scene.world.buffer(handle, false, scene.typed_at[2], 16, UINT);
    let (list, mut state) = scene.list();
    drawn.push((scene.draw(&list, &mut state, &table), TYPED_WORDS[2], Scene::BLOCKS[0]));
    assert_eq!((mat(&state)[HITS], fell_back(&state, Fallback::Invalidated), mat(&state)[PUBLISHES]), (0, 1, 1));
    drawn.push((scene.draw(&list, &mut state, &table), TYPED_WORDS[2], Scene::BLOCKS[0]));
    assert_eq!(mat(&state)[HITS], 1);

    let other = scene.material(TYPED[1], 0);
    table[2] = scene.material(TYPED[0], 1)[2];
    for (table, typed, block) in [(&other, 1, 0), (&table, 2, 1)] {
        let dirty = fell_back(&state, Fallback::DirtyOrDynamic);
        for _ in 0..2 {
            drawn.push((scene.draw(&list, &mut state, table), TYPED_WORDS[typed], Scene::BLOCKS[block]));
        }
        assert_eq!(fell_back(&state, Fallback::DirtyOrDynamic), dirty + u64::from(typed == 1));
    }
    assert_eq!(mat(&state)[HITS], 4);
    let mut unsigned = other;
    unsigned[0].0[5..].fill(0);
    drawn.push((scene.draw(&list, &mut state, &unsigned), TYPED_WORDS[1], Scene::BLOCKS[0]));
    assert_eq!((mat(&state)[HITS], fell_back(&state, Fallback::FirstPublish)), (4, 1));

    let recorder = state.pc.as_deref().unwrap();
    let binding = recorder.directs.iter().flatten().find(|used| used.binding.signs[0][0] == TYPED[1]).unwrap();
    let binding = Arc::clone(&binding.binding);
    assert!(binding.stands());
    drop(watch::evicting(scene.typed_at[1]));
    assert!(binding.stands(), "no texture is placed at a buffer's address");
    drop(watch::changing_at(scene.world.handle(TYPED[1])));
    assert!(!binding.stands(), "the record changed");
    scene.run(list, state);
    let (list, mut state) = scene.list();
    for _ in 0..2 {
        drawn.push((scene.draw(&list, &mut state, &other), TYPED_WORDS[1], Scene::BLOCKS[0]));
    }
    assert_eq!((mat(&state)[HITS], fell_back(&state, Fallback::Invalidated)), (1, 1));
    let recorder = state.pc.as_deref().unwrap();
    let binding = recorder.directs.iter().flatten().find(|used| used.binding.signs[0][0] == TYPED[1]).unwrap();
    let binding = Arc::clone(&binding.binding);
    assert!(binding.stands());
    crate::descriptor::invalidate_record(scene.world.handle(TYPED[1]));
    assert!(!binding.stands(), "a freed record ends what was bound of it");
    scene.run(list, state);
    scene.expect(&drawn);
}

#[test]
fn pc_direct_material_shares_one_binding_and_rebinds_live_constants_across_draws() {
    let test = "draw::pc_pass::tests::direct::pc_direct_material_shares_one_binding_and_rebinds_live_constants_across_draws";
    if relay(in_child_with(test, &[("LARP_PC_MATERIAL_VERIFY", "1"), ("LARP_TEST_REQUIRE_GPU", "1")])) {
        return;
    }
    let fed_values: [u32; 9] = std::array::from_fn(|at| 0x5151_0001 + at as u32);
    let Some(mut scene) = Scene::with_extra_blocks(&fed_values) else { return };
    let upload = scene.world.memory + 0x640;
    let uploaded = 0x5151_000a;
    write_title(upload, &[!uploaded, 0, !uploaded, uploaded]);
    let mut blocks = vec![(scene.material(TYPED[0], 0), Scene::BLOCKS[0])];
    let sources = fed_values.into_iter().enumerate()
        .map(|(at, word)| (scene.blocks[1] + 0x100 * (at as u64 + 1), word))
        .chain([(upload, uploaded)]);
    for (va, expected) in sources {
        let mut table = blocks[0].0;
        scene.world.constants(scene.world.handle(MATERIAL_TABLE + 2), va, 16);
        table[2] = record_at(&scene.world, MATERIAL_TABLE + 2);
        blocks.push((table, expected));
    }

    let mut drawn = Vec::new();
    for list_index in 0..2 {
        let (list, mut state) = scene.list();
        let mut shared = None;
        let order = (0..blocks.len()).chain([10, 1, 0, 10]);
        for (draw, block) in order.clone().enumerate() {
            let (table, expected) = &blocks[block];
            drawn.push((scene.draw(&list, &mut state, table), TYPED_WORDS[0], *expected));
            if list_index == 0 && draw == 0 {
                continue;
            }
            let rec = state.pc.as_deref().unwrap();
            let used = rec.directs[0].as_ref().unwrap();
            assert_eq!(rec.directs.len(), 1);
            assert!(used.binding.record.shared().is_some());
            assert_eq!(used.active_live, block != 0);
            let id = used.material_id().unwrap();
            if block == 0 {
                assert_eq!(*shared.get_or_insert(id), id, "the first constant's record serves each of its draws");
            }
        }
        let hits = order.count() as u64 - u64::from(list_index == 0);
        let counts = mat(&state);
        assert_eq!([counts[PUBLISHES], counts[HITS], counts[CHECKED], counts[MISMATCHES]], [u64::from(list_index == 0), hits, hits, 0]);
        for why in [Fallback::BookRefused, Fallback::VariantEvicted, Fallback::DirtyOrDynamic] {
            assert_eq!(fell_back(&state, why), 0, "{why:?}");
        }
        assert_eq!(scene.identity().book().direct().len(), 1);
        if list_index == 1 {
            let used = state.pc.as_deref().unwrap().directs[0].as_ref().unwrap();
            let meta = scene.pipeline.pc_meta().unwrap();
            let block = used.binding.live_blocks.iter().find(|block| {
                let read = meta.plan.reads[block.read as usize];
                (read.table_slot, read.entry) == (1, 2)
            }).unwrap();
            let binding = &meta.bindings[block.binding as usize];
            let PcBindingLocation::MaterialRow { dword } = binding.location else { unreachable!() };
            let word = used.material_id().unwrap() + dword;
            scene.identity().records().test_flip(word);
            assert!(state.bind(&list, &scene.pipeline, false));
            scene.identity().records().test_flip(word);
            assert_eq!([mat(&state)[CHECKED], mat(&state)[MISMATCHES]], [hits + 1, 1]);
        }
        scene.run(list, state);
    }
    scene.expect(&drawn);
    println!("PASS SM 6.6 direct material blocks share a binding across draws and lists");
}

#[test]
fn pc_direct_material_over_a_released_resource_reads_its_null() {
    if relay(in_child("draw::pc_pass::tests::direct::pc_direct_material_over_a_released_resource_reads_its_null")) {
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let memory = scene.world.memory;
    let width = TITLE_BUFFER_BYTES as u32;
    let object = crate::resource::addressed_for_paging_test(memory, &[1, 0, 0, 0, width, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0]);
    let first = ((scene.typed_at[1] - memory) / 4) as u32;
    let uint = [DXGI_FORMAT_R32_UINT.0 as u32, 1, 0x1688, 0, first, 0, 16, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null_mut(), object, &uint, scene.world.handle(TYPED[0]));
    let table = scene.material(TYPED[0], 0);
    let (list, mut state) = scene.list();
    let mut drawn: Vec<_> = (0..2).map(|_| (scene.draw(&list, &mut state, &table), TYPED_WORDS[1], Scene::BLOCKS[0])).collect();
    assert_eq!(mat(&state)[HITS], 1);
    scene.run(list, state);
    crate::host::test_finish_in_flight(crate::host::started());

    crate::resource::release_paging_test_texture(object);
    let (list, mut state) = scene.list();
    for _ in 0..2 {
        drawn.push((scene.draw(&list, &mut state, &table), 0, Scene::BLOCKS[0]));
    }
    assert_eq!((mat(&state)[HITS], fell_back(&state, Fallback::Invalidated)), (0, 1));
    assert_eq!(scene.identity().book().direct().len(), 0, "a view of nothing is never bound directly");
    scene.run(list, state);
    scene.expect(&drawn);
}

#[test]
fn pc_direct_verify_passes_clean_draws_and_catches_every_draw_of_an_uncounted_rewrite() {
    let flags = [("LARP_PC_MATERIAL_VERIFY", "1")];
    let test = "draw::pc_pass::tests::direct::pc_direct_verify_passes_clean_draws_and_catches_every_draw_of_an_uncounted_rewrite";
    if let Some(log) = in_child_with(test, &flags) {
        if !log.contains("SKIP SM 6.6") {
            assert!(log.contains("mat_direct_publishes=2 mat_direct_hits=22 mat_verify_checked=22 mat_verify_mismatches=0"), "{log}");
            assert_eq!(log.matches("differs from its resolved one").count(), 3, "{log}");
            for line in log.lines().filter(|line| line.starts_with("mat_direct_publishes=")) {
                println!("{line}");
            }
        }
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let tables = [scene.material(TYPED[0], 0), scene.material(TYPED[1], 1)];
    let mut drawn = Vec::new();
    for _ in 0..3 {
        let (list, mut state) = scene.list();
        for draw in 0..8 {
            let out = scene.draw(&list, &mut state, &tables[draw % 2]);
            drawn.push((out, TYPED_WORDS[draw % 2], Scene::BLOCKS[draw % 2]));
        }
        scene.run(list, state);
    }
    let clean = counts();
    assert_eq!([clean[PUBLISHES], clean[HITS], clean[CHECKED], clean[MISMATCHES]], [2, 22, 22, 0]);
    assert_eq!(scene.identity().book().direct().len(), 2, "the book holds both published material versions");
    println!("mat_direct_publishes={} mat_direct_hits={} mat_verify_checked={} mat_verify_mismatches={}",
        clean[PUBLISHES], clean[HITS], clean[CHECKED], clean[MISMATCHES]);
    scene.expect(&drawn);

    let other = record_at(&scene.world, TYPED[2]);
    write_title(scene.world.handle(TYPED[0]), &other.0);
    let (list, mut state) = scene.list();
    for _ in 0..3 {
        scene.draw(&list, &mut state, &tables[0]);
    }
    scene.run(list, state);
    let [checked, mismatches] = [CHECKED, MISMATCHES].map(|count| counts()[count] - clean[count]);
    assert_eq!((checked, mismatches), (3, 3), "nothing brings the slot up to date for the draws after the first");
}

#[track_caller]
fn drawn_direct(scene: &mut Scene, table: &[Record; 3]) -> Arc<DirectBinding> {
    let (list, mut state) = scene.list();
    for _ in 0..2 {
        scene.draw(&list, &mut state, table);
    }
    assert_eq!(mat(&state)[HITS], 1, "{:?}", mat(&state));
    let recorder = state.pc.as_deref().unwrap();
    let binding = Arc::clone(&recorder.directs.iter().flatten().last().unwrap().binding);
    scene.run(list, state);
    crate::host::test_finish_in_flight(crate::host::started());
    binding
}

fn misses_a_change_in_flight<G>(
    scene: &mut Scene, table: &[Record; 3], binding: &DirectBinding, hold: impl FnOnce() -> G, change: impl FnOnce() + Send,
) {
    let handle = scene.world.handle(TYPED[0]);
    let before = crate::descriptor::read_filled_record::<8>(handle);
    let (list, mut state) = scene.list();
    scene.set_tables(&mut state, table);
    let pass = scene.pass(&list);
    let mut recorder = PcRecorder::default();
    recorder.begin(&list, pass.pc);
    assert!(state.pc_direct(&mut recorder, &pass).is_some());
    let mut fresh = PcRecorder::default();
    fresh.begin(&list, pass.pc);
    std::thread::scope(|scope| {
        let held = hold();
        let changing = scope.spawn(change);
        let end = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while binding.stands() && std::time::Instant::now() < end {
            std::thread::yield_now();
        }
        assert!(!binding.stands(), "a change counts from before its first write");
        assert!(!changing.is_finished(), "it still waits for what is held here");
        assert_eq!(crate::descriptor::read_filled_record::<8>(handle), before, "nothing is written yet");
        for recorder in [&mut recorder, &mut fresh] {
            assert!(state.pc_direct(recorder, &pass).is_none(), "no draw binds what is about to change");
        }
        drop(held);
        changing.join().unwrap();
    });
    assert!(!binding.stands());
}

#[test]
fn pc_direct_lookup_never_accepts_a_record_whose_clear_or_rewrite_has_begun() {
    if relay(in_child("draw::pc_pass::tests::direct::pc_direct_lookup_never_accepts_a_record_whose_clear_or_rewrite_has_begun")) {
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let handle = scene.world.handle(TYPED[0]);
    let stripe = || crate::descriptor::writing(handle);
    let width = TITLE_BUFFER_BYTES as u32;
    let object = [1, 0, 0, 0, width, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
    let object = crate::resource::addressed_for_paging_test(title_buffer(4), &object);
    let uint = [DXGI_FORMAT_R32_UINT.0 as u32, 1, 0x1688, 0, 64, 0, 16, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null_mut(), object, &uint, handle);
    let mut table = scene.material(TYPED[0], 0);
    let binding = drawn_direct(&mut scene, &table);
    let object = object as usize;
    misses_a_change_in_flight(&mut scene, &table, &binding, crate::descriptor::test_hold_views, move || {
        crate::resource::release_paging_test_texture(object as This);
    });

    scene.world.buffer(handle, false, scene.typed_at[0], 16, UINT);
    table = scene.material(TYPED[0], 0);
    let binding = drawn_direct(&mut scene, &table);
    let other = scene.world.handle(TYPED[1]);
    misses_a_change_in_flight(&mut scene, &table, &binding, stripe, || {
        crate::descriptor::copy_simple(std::ptr::null(), 1, handle, other, 0);
    });

    table = scene.material(TYPED[0], 0);
    let binding = drawn_direct(&mut scene, &table);
    misses_a_change_in_flight(&mut scene, &table, &binding, stripe, || crate::descriptor::invalidate_record(handle));
    assert_eq!(crate::descriptor::read_filled_record::<1>(handle), [0]);

    let (list, mut state) = scene.list();
    let out = scene.draw(&list, &mut state, &table);
    assert_eq!(mat(&state)[HITS], 0);
    scene.run(list, state);
    scene.expect(&[(out, 0, Scene::BLOCKS[0])]);
}

#[test]
fn pc_direct_watch_moves_before_a_host_slot_stops_showing_its_record() {
    if relay(in_child("draw::pc_pass::tests::direct::pc_direct_watch_moves_before_a_host_slot_stops_showing_its_record")) {
        return;
    }
    let Some(scene) = Scene::new() else { return };
    let (index, handle) = (TYPED[0], scene.world.handle(TYPED[0]));
    let host = scene.world.heap.host().unwrap();
    let record = crate::descriptor::view_key(crate::descriptor::read_record::<3>(handle));
    let Some(View::Placed(unordered, resource, desc)) = crate::descriptor::view(handle) else { panic!("a placed view") };
    let done = std::sync::atomic::AtomicBool::new(false);
    let ended = std::thread::scope(|scope| {
        let ended = scope.spawn(|| {
            let mut ended = 0;
            while !done.load(Ordering::Relaxed) {
                let Some(watched) = Watched::record(index) else { continue };
                if !host.shows_record(index, record) || !watch::all_stand(&[watched]) {
                    continue;
                }
                while host.shows_record(index, record) && !done.load(Ordering::Relaxed) {
                    std::hint::spin_loop();
                }
                if !done.load(Ordering::Relaxed) {
                    assert!(!watched.stands(), "the slot went before its count moved");
                    ended += 1;
                }
            }
            ended
        });
        for _ in 0..20_000 {
            assert!(host.mirror(index, handle, true).is_some());
            assert!(host.shows_record(index, record));
            host.note_placed_buffer_write(index, handle, unordered, &resource, &desc, false);
            if ended.is_finished() {
                break;
            }
        }
        done.store(true, Ordering::Relaxed);
        ended.join().unwrap()
    });
    assert!(ended > 0, "the reader met the changes");
}

#[test]
fn pc_direct_verify_counts_a_missing_hold_or_mirror_and_repairs_neither() {
    let test = "draw::pc_pass::tests::direct::pc_direct_verify_counts_a_missing_hold_or_mirror_and_repairs_neither";
    if let Some(log) = in_child_with(test, &[("LARP_PC_MATERIAL_VERIFY", "1")]) {
        let missing = ["version_held", "buffer_held", "constant_held", "view_mirrored", "use_declared"];
        assert!(log.contains("SKIP SM 6.6") || missing.iter().all(|field| log.contains(field)), "{log}");
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let table = scene.material(TYPED[0], 0);
    let binding = drawn_direct(&mut scene, &table);
    let [(list, mut state), (other, _)] = [scene.list(), scene.list()];
    scene.set_tables(&mut state, &table);
    let (pass, elsewhere) = (scene.pass(&list), scene.pass(&other));
    let mut recorder = PcRecorder::default();
    recorder.begin(&list, pass.pc);
    let at = state.pc_direct(&mut recorder, &pass).unwrap();
    let checked = |recorder: &PcRecorder| [recorder.mat[CHECKED], recorder.mat[MISMATCHES]];
    state.pack_direct(&mut recorder, &pass, at).unwrap();
    assert_eq!(checked(&recorder), [1, 0]);

    let (copy, address, bytes) = buffer_copy(binding.views[0].view.as_ref().unwrap()).unwrap();
    let held = |list: &HostList| {
        let version = list.holds(|held: &Arc<Mutex<Vec<Arc<MaterialVersion>>>>| {
            held.lock().unwrap().iter().any(|held| Arc::ptr_eq(held, binding.record.shared().unwrap()))
        });
        [version, copy.refresh_asked(list, address, bytes)]
    };
    assert_eq!([held(&list), held(&other)], [[true; 2], [false; 2]]);
    for draw in 1..=2 {
        state.pack_direct(&mut recorder, &elsewhere, at).unwrap();
        assert_eq!(checked(&recorder), [1 + draw, draw], "the list of the draw holds nothing the draw reads");
        assert_eq!(held(&other), [false; 2], "and the comparison adds nothing");
    }

    let slot = |made: Option<u64>| {
        let (was, stride, _, null_kind, slot_null_kind, _) = pass.host.test_slot_state(TYPED[0]);
        if let Some(made) = made {
            pass.host.test_seed_slot_state(TYPED[0], made, false, stride, null_kind, slot_null_kind);
        }
        was
    };
    let made = slot(Some(0));
    assert!(made != 0 && binding.stands(), "nothing tells the direct path");
    for draw in 3..=4 {
        state.pack_direct(&mut recorder, &pass, at).unwrap();
        assert_eq!(checked(&recorder), [1 + draw, draw], "the slot shows nothing");
        assert_eq!(slot(None), 0, "and the comparison does not make it");
    }
    slot(Some(made));
    let used = recorder.uses.remove(&TYPED[0]).unwrap();
    state.pack_direct(&mut recorder, &pass, at).unwrap();
    assert_eq!(checked(&recorder), [6, 5]);
    assert!(!recorder.uses.contains_key(&TYPED[0]));
    recorder.uses.insert(TYPED[0], used);
    state.pack_direct(&mut recorder, &pass, at).unwrap();
    assert_eq!(checked(&recorder), [7, 5], "all there again");
}

#[test]
fn pc_direct_verify_counts_a_texture_its_list_does_not_name() {
    let test = "draw::pc_pass::tests::direct::pc_direct_verify_counts_a_texture_its_list_does_not_name";
    if let Some(log) = in_child_with(test, &[("LARP_PC_MATERIAL_VERIFY", "1")]) {
        assert!(log.contains("SKIP SM 6.6") || log.contains("texture_held"), "{log}");
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let format = DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32;
    let texture = crate::resource::texture_at_address_for_test(title_buffer(4), format, 0, [16, 16]);
    crate::descriptor::create_srv(std::ptr::null_mut(), texture, &[format, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0], scene.world.handle(TYPED[0]));
    let table = scene.material(TYPED[0], 0);
    let [(list, mut state), (other, _)] = [scene.list(), scene.list()];
    for _ in 0..3 {
        scene.draw(&list, &mut state, &table);
    }
    assert_eq!([HITS, CHECKED, MISMATCHES].map(|count| mat(&state)[count]), [2, 2, 0]);
    scene.set_tables(&mut state, &table);
    let (pass, elsewhere) = (scene.pass(&list), scene.pass(&other));
    let shown = pass.host.kept_by(TYPED[0]).expect("the slot shows the texture");
    assert!(list.names(&shown) && !other.names(&shown));
    let mut recorder = PcRecorder::default();
    recorder.begin(&list, pass.pc);
    let at = state.pc_direct(&mut recorder, &pass).unwrap();
    state.pack_direct(&mut recorder, &elsewhere, at).unwrap();
    assert_eq!([recorder.mat[CHECKED], recorder.mat[MISMATCHES]], [1, 1]);
    assert!(!other.names(&shown), "the comparison does not declare it");
}

#[test]
fn pc_direct_placed_slot_remade_after_admission_is_never_a_clean_check() {
    let test = "draw::pc_pass::tests::direct::pc_direct_placed_slot_remade_after_admission_is_never_a_clean_check";
    if let Some(log) = in_child_with(test, &[("LARP_PC_MATERIAL_VERIFY", "1")]) {
        let told = format!("view_epoch_replaced {{ descriptor: {}, admitted (epoch, cell): (", TYPED[0]);
        for part in [told.as_str(), "list=", "admitted_after_submits=[", "checked_after_submits=["] {
            assert!(log.contains("SKIP SM 6.6") || log.contains(part), "{part}: {log}");
        }
        relay(Some(log));
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let [stored, read] = [DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP].map(|format| format.0 as u32);
    let address = title_buffer(4);
    let made = || {
        let texture = crate::resource::texture_at_address_for_test(address, stored, 4, [16, 16]);
        assert!(crate::resource::host_copy(texture).is_some());
        texture
    };
    let first = made();
    super::inline_views::placed_texture_of(address, false, [read; 2], scene.world.handle(TYPED[0]));
    let table = scene.material(TYPED[0], 0);
    let (list, mut state) = scene.list();
    for _ in 0..3 {
        scene.draw(&list, &mut state, &table);
    }
    let verified = [CHECKED, MISMATCHES, RACED];
    assert_eq!(verified.map(|count| mat(&state)[count]), [2, 0, 0]);
    scene.set_tables(&mut state, &table);
    let pass = scene.pass(&list);
    let mut recorder = PcRecorder::default();
    recorder.begin(&list, pass.pc);
    let at = state.pc_direct(&mut recorder, &pass).unwrap();
    let mut raced = 0;
    for (how, field) in [(Placed::Moved, "view_epoch_moved"), (Placed::Remade, "view_epoch_replaced")] {
        pass.host.mirror(TYPED[0], pass.pc.title_handle(TYPED[0]), true);
        BREAK.set(Break::PlacedAfterAdmission(how, address));
        state.pack_direct(&mut recorder, &pass, at).unwrap();
        BREAK.set(Break::None);
        raced += 1;
        assert_eq!(verified.map(|count| recorder.mat[count]), [raced, 0, raced], "{how:?}");
        assert_eq!(fields()[field], 1);
    }

    pass.host.mirror(TYPED[0], pass.pc.title_handle(TYPED[0]), true);
    let packet = state.pack_direct(&mut recorder, &pass, at).unwrap();
    assert_eq!(verified.map(|count| recorder.mat[count]), [raced + 1, 0, raced], "admitted as it is now");
    assert_eq!(state.verify_direct(&recorder, &pass, at, &packet), Verdict::Clean);
    let old = pass.host.kept_by(TYPED[0]).unwrap();
    crate::resource::release_paging_test_texture(first);
    let second = made();
    let view = pass.host.mirror(TYPED[0], pass.pc.title_handle(TYPED[0]), true).unwrap();
    let new = pass.host.kept_by(TYPED[0]).unwrap();
    assert!(new != old && list.names(&old) && !list.names(&new) && pass.host.placed_fresh(TYPED[0], address));
    assert_eq!(state.verify_direct(&recorder, &pass, at, &packet), Verdict::Mismatched, "the list lacks the new texture");
    pass.readable_or_open(ResourceType::Srv, &view, None, None);
    assert!(list.names(&old) && list.names(&new));
    assert_eq!(state.verify_direct(&recorder, &pass, at, &packet), Verdict::Raced, "the list holds both textures");
    assert_eq!((fields()["view_epoch_replaced"], fields()["texture_held"]), (3, 1));
    crate::resource::release_paging_test_texture(second);
    println!("PASS SM 6.6 direct placed slot remade after admission");
}

#[test]
fn pc_direct_placed_texture_that_moves_during_its_check_is_raced() {
    let test = "draw::pc_pass::tests::direct::pc_direct_placed_texture_that_moves_during_its_check_is_raced";
    if let Some(log) = in_child_with(test, &[("LARP_PC_MATERIAL_VERIFY", "1")]) {
        let told = format!("view_epoch_moved {{ descriptor: {}, admitted (epoch, cell): (", TYPED[0]);
        for part in [told.as_str(), "list=", "admitted_after_submits=[", "checked_after_submits=["] {
            assert!(log.contains("SKIP SM 6.6") || log.contains(part), "{part}: {log}");
        }
        relay(Some(log));
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let [stored, read] = [DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP].map(|format| format.0 as u32);
    let address = title_buffer(4);
    let texture = crate::resource::texture_at_address_for_test(address, stored, 4, [16, 16]);
    assert!(crate::resource::host_copy(texture).is_some());
    super::inline_views::placed_texture_of(address, false, [read; 2], scene.world.handle(TYPED[0]));
    let table = scene.material(TYPED[0], 0);
    let (list, mut state) = scene.list();
    for _ in 0..3 {
        scene.draw(&list, &mut state, &table);
    }
    scene.set_tables(&mut state, &table);
    let pass = scene.pass(&list);
    let mut recorder = PcRecorder::default();
    recorder.begin(&list, pass.pc);
    let at = state.pc_direct(&mut recorder, &pass).unwrap();
    let verified = |recorder: &PcRecorder| [CHECKED, MISMATCHES, RACED].map(|count| recorder.mat[count]);
    let packet = state.pack_direct(&mut recorder, &pass, at).unwrap();
    assert_eq!(verified(&recorder), [1, 0, 0]);
    BREAK.set(Break::PlacedMovedDuringCheck(address));
    state.pack_direct(&mut recorder, &pass, at).unwrap();
    BREAK.set(Break::None);
    assert_eq!(verified(&recorder), [2, 0, 1]);
    assert_eq!(fields(), [("view_epoch_moved", 1)].into());

    pass.host.mirror(TYPED[0], pass.pc.title_handle(TYPED[0]), true);
    state.pack_direct(&mut recorder, &pass, at).unwrap();
    assert_eq!(verified(&recorder), [3, 0, 1], "admitted as it is now");
    let mut stale = packet;
    stale.inline[0] ^= 1;
    BREAK.set(Break::PlacedMovedDuringCheck(address));
    let verdict = state.verify_direct(&recorder, &pass, at, &stale);
    BREAK.set(Break::None);
    assert_eq!(verdict, Verdict::Mismatched, "a move forgives nothing else");
    assert_eq!(fields()["view_epoch_moved"], 2);
    crate::resource::release_paging_test_texture(texture);
    println!("PASS SM 6.6 direct placed texture that moves during its check");
}

#[test]
fn pc_direct_verify_never_forgives_a_packet_or_record_that_differs() {
    let test = "draw::pc_pass::tests::direct::pc_direct_verify_never_forgives_a_packet_or_record_that_differs";
    if relay(in_child_with(test, &[("LARP_PC_MATERIAL_VERIFY", "1")])) {
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let table = scene.material(TYPED[0], 0);
    let binding = drawn_direct(&mut scene, &table);
    let (list, mut state) = scene.list();
    scene.set_tables(&mut state, &table);
    let pass = scene.pass(&list);
    let mut recorder = PcRecorder::default();
    recorder.begin(&list, pass.pc);
    let at = state.pc_direct(&mut recorder, &pass).unwrap();
    let packet = state.pack_direct(&mut recorder, &pass, at).unwrap();
    assert_eq!(state.verify_direct(&recorder, &pass, at, &packet), Verdict::Clean);
    for word in 0..INLINE_WORDS {
        let mut stale = packet;
        stale.inline[word] ^= 1;
        assert_eq!(state.verify_direct(&recorder, &pass, at, &stale), Verdict::Mismatched, "inline DWORD {word}");
    }
    for bank in 0..PcCbvBank::COUNT {
        let mut stale = packet;
        stale.banks[bank] += 256;
        assert_eq!(state.verify_direct(&recorder, &pass, at, &stale), Verdict::Mismatched, "bank {bank}");
    }
    for stale in [Packet { pass_block: packet.pass_block + 256, ..packet }, Packet { layer: packet.layer + 256, ..packet }] {
        assert_eq!(state.verify_direct(&recorder, &pass, at, &stale), Verdict::Mismatched);
    }

    let clean = recorder.mat[CHECKED];
    assert_eq!((clean, recorder.mat[MISMATCHES]), (1, 0));
    let row = recorder.last_row;
    let bound = pass.meta.bindings.iter().zip(&pass.meta.plan.binding_reads).find_map(|(binding, &read)| {
        let PcBindingLocation::InlineRoot { dword } = binding.location else { return None };
        (read != PcPackPlan::NO_READ).then_some(usize::from(dword))
    });
    let place = pass.meta.bindings.iter().find_map(|binding| match binding.location {
        PcBindingLocation::PassIdBlock(at) => Some(at.index as usize),
        _ => None,
    });
    assert!(bound.is_some() || place.is_some(), "the pass binds a view beside its material");
    for draw in 1..=2 {
        let stale = recorder.rows[row].as_deref_mut().unwrap();
        if draw == 1 {
            if let Some(dword) = bound {
                stale.inline[dword] ^= 1;
            }
            if let Some(word) = place {
                stale.block[word] ^= 1;
                stale.pass_block = 0;
            }
        }
        state.pack_direct(&mut recorder, &pass, at).unwrap();
        assert_eq!([recorder.mat[CHECKED], recorder.mat[MISMATCHES]], [clean + draw, draw], "a stale row, draw {draw}");
    }
    recorder.forget_rows();
    let packet = state.pack_direct(&mut recorder, &pass, at).unwrap();
    assert_eq!([recorder.mat[CHECKED], recorder.mat[MISMATCHES]], [clean + 3, 2], "packed afresh");

    let (id, words) = (binding.record.shared().unwrap().record.as_ref().unwrap().material_id(), binding.record.shared().unwrap().record.as_ref().unwrap().words().len() as u32);
    for word in id..id + words {
        pass.pc.records().test_flip(word);
        assert_eq!(state.verify_direct(&recorder, &pass, at, &packet), Verdict::Mismatched, "the record shaders read, DWORD {}", word - id);
        pass.pc.records().test_flip(word);
    }
    assert_eq!(state.verify_direct(&recorder, &pass, at, &packet), Verdict::Clean);
}

#[test]
fn pc_direct_verify_reads_only_what_the_draw_owns_and_what_shaders_read() {
    let test = "draw::pc_pass::tests::direct::pc_direct_verify_reads_only_what_the_draw_owns_and_what_shaders_read";
    if relay(in_child_with(test, &[("LARP_PC_MATERIAL_VERIFY", "1")])) {
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let other = scene.material(TYPED[1], 1);
    let foreign = drawn_direct(&mut scene, &other).record.shared().unwrap().record.as_ref().unwrap().material_id();
    let table = scene.material(TYPED[0], 0);
    let own = drawn_direct(&mut scene, &table).record.shared().unwrap().record.as_ref().unwrap().material_id();
    assert_ne!(own, foreign);
    let (list, mut state) = scene.list();
    scene.set_tables(&mut state, &table);
    let pass = scene.pass(&list);
    let mut recorder = PcRecorder::default();
    recorder.begin(&list, pass.pc);
    let at = state.pc_direct(&mut recorder, &pass).unwrap();
    let packet = state.pack_direct(&mut recorder, &pass, at).unwrap();
    let differs = |packet: &Packet| -> (Vec<_>, Vec<u32>) {
        LIVE_READS.take();
        let used = recorder.directs[at].as_ref().unwrap();
        let differences = state.direct_differences(&recorder, &pass, used, packet);
        (differences.iter().map(|difference| difference.field).collect(), LIVE_READS.take())
    };
    assert_eq!(differs(&packet), (vec![], vec![own]), "the draw's own record is read");
    for id in [foreign, own + 1, 0, u32::MAX] {
        let mut stale = packet;
        stale.material_va = scene.identity().material_va(0) + u64::from(id) * 4;
        assert_eq!(differs(&stale), (vec!["material_address", "record_owned"], vec![]), "record {id} is not the draw's to read");
    }

    for (side, field) in ["side_shift", "side_stride"].into_iter().enumerate() {
        let shadow = pass.pc.side_words(STRIDED);
        pass.pc.test_flip_mapped_side_word(STRIDED, side);
        assert_eq!(pass.pc.side_words(STRIDED), shadow, "only what shaders read moved");
        assert_eq!(differs(&packet).0, [field]);
        pass.pc.test_flip_mapped_side_word(STRIDED, side);
        assert!(differs(&packet).0.is_empty());
    }

    let sources = pass.meta.cbv_bank_sources.iter().zip(&pass.meta.plan.bank_reads);
    let read = sources.filter(|(source, _)| matches!(source, PcCbvBankSource::TableCbv { .. })).map(|(_, &read)| read).next();
    let read = pass.meta.plan.reads[read.expect("a bank from a table") as usize];
    let entry = state.pc_table(false, read.table_slot).unwrap() + u64::from(read.entry) * TITLE_RECORD_BYTES;
    let bound = crate::descriptor::read_filled_record::<8>(entry);
    assert!(ZERO_CB.get().is_none());
    write_title(entry, &[0; 8]);
    for _ in 0..2 {
        assert_eq!(differs(&packet).0, ["pass_block", "pass_block", "cbv_bank_made", "cbv_bank"]);
        assert!(ZERO_CB.get().is_none(), "the comparison makes no buffer");
    }
    zero_cb().unwrap();
    assert_eq!(differs(&packet).0, ["pass_block", "pass_block", "cbv_bank"], "the buffer of zeros is not what the draw bound");
    write_title(entry, &bound);
    assert!(differs(&packet).0.is_empty());
}

#[test]
fn pc_direct_materials_off_resolve_every_draw_as_before() {
    let test = "draw::pc_pass::tests::direct::pc_direct_materials_off_resolve_every_draw_as_before";
    if relay(in_child_with(test, &[("LARP_PC_MATERIAL_CUT3", "0"), ("LARP_PC_MATERIAL_VERIFY", "1")])) {
        return;
    }
    assert!(!crate::pc_bindless::signs_tables());
    let Some(mut scene) = Scene::new() else { return };
    let tables = [scene.material(TYPED[0], 0), scene.material(TYPED[1], 1)];
    let (list, mut state) = scene.list();
    let mut drawn = Vec::new();
    for draw in 0..6 {
        let out = scene.draw(&list, &mut state, &tables[draw % 2]);
        drawn.push((out, TYPED_WORDS[draw % 2], Scene::BLOCKS[draw % 2]));
    }
    let recorder = state.pc.as_deref().unwrap();
    assert!(recorder.directs.is_empty() && recorder.last_record.is_some());
    assert_eq!((fell_back(&state, Fallback::Off), mat(&state).iter().sum::<u64>()), (6, 6));
    assert_eq!((scene.identity().book().direct().len(), scene.identity().book().published()), (0, 2));
    assert_eq!(watch::watched_record(scene.world.handle(TYPED[0])), None, "nothing is counted");
    scene.run(list, state);
    scene.expect(&drawn);
}

#[test]
fn pc_direct_ref_constant_replays_windows_and_uploads_after_record_changes() {
    let test = "draw::pc_pass::tests::direct::pc_direct_ref_constant_replays_windows_and_uploads_after_record_changes";
    if relay(in_child_with(test, &[("LARP_PC_MATERIAL_VERIFY", "1"), ("LARP_TEST_REQUIRE_GPU", "1")])) {
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    const CBV: u32 = 35;
    const UPLOADED: u32 = 0x4949_0001;
    let upload = scene.world.memory + 0x640;
    write_title(upload, &[!UPLOADED, 0, !UPLOADED, UPLOADED]);
    scene.world.constants(scene.world.handle(CBV), scene.blocks[0], 16);
    let mut table = scene.material(TYPED[0], 0);
    refer(scene.world.handle(MATERIAL_TABLE + 2), CBV);
    table[2] = record_at(&scene.world, MATERIAL_TABLE + 2);

    let mut draws = Vec::new();
    for (block, expected) in [(scene.blocks[0], Scene::BLOCKS[0]), (upload, UPLOADED)] {
        scene.world.constants(scene.world.handle(CBV), block, 16);
        for list_index in 0..2 {
            let (list, mut state) = scene.list();
            for _ in 0..2 {
                draws.push((scene.draw(&list, &mut state, &table), TYPED_WORDS[0], expected));
            }
            let counts = mat(&state);
            assert_eq!((counts[HITS], counts[CHECKED], counts[MISMATCHES]), (1 + list_index, 1 + list_index, 0));
            let used = state.pc.as_ref().unwrap().directs.iter().flatten().last().unwrap();
            assert_eq!(used.binding.record.shared().is_some(), block != upload);
            scene.run(list, state);
        }
    }
    scene.expect(&draws);
    println!("PASS SM 6.6 direct reference constants, windows, uploads and watched rewrites");
}

#[test]
fn pc_direct_inline_and_unsigned_material_headers_distinguish_nulls_and_new_views() {
    let test = "draw::pc_pass::tests::direct::pc_direct_inline_and_unsigned_material_headers_distinguish_nulls_and_new_views";
    if relay(in_child_with(test, &[("LARP_PC_MATERIAL_VERIFY", "1"), ("LARP_TEST_REQUIRE_GPU", "1")])) {
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let mut reference = scene.material(TYPED[0], 0);
    for entry in &mut reference[..2] {
        entry.0[5..].fill(0);
    }
    let mut cases = [reference, reference, reference];
    cases[1][0] = record_at(&scene.world, TYPED[1]);
    cases[2][0].0.fill(0);

    let mut draws = Vec::new();
    for (case, typed) in cases.iter().zip([TYPED_WORDS[0], TYPED_WORDS[1], 0]) {
        for list_index in 0..2 {
            let (list, mut state) = scene.list();
            for _ in 0..2 {
                draws.push((scene.draw(&list, &mut state, case), typed, Scene::BLOCKS[0]));
            }
            let counts = mat(&state);
            assert_eq!((counts[HITS], counts[CHECKED], counts[MISMATCHES]), (1 + list_index, 1 + list_index, 0));
            scene.run(list, state);
        }
    }
    scene.expect(&draws);
    println!("PASS SM 6.6 unsigned references, inline transient views and explicit nulls");
}

#[test]
fn pc_direct_material_rebinds_typed_raw_alias_and_pass_metadata_after_a_watched_rewrite() {
    let test = "draw::pc_pass::tests::direct::pc_direct_material_rebinds_typed_raw_alias_and_pass_metadata_after_a_watched_rewrite";
    if relay(in_child_with(test, &[("LARP_PC_MATERIAL_VERIFY", "1"), ("LARP_TEST_REQUIRE_GPU", "1")])) {
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let table = scene.material(TYPED[0], 0);
    let mut meta = scene.pipeline.pc_meta().unwrap().clone();
    let at = meta.plan.material_ranks.iter().position(|&rank| rank == 0).unwrap();
    meta.routes[at].1 = Some(ViewKind::RawBuffer);
    let word = |i| larp_shader_abi::pc::PcPassBlockAddr::from_index(meta.pass_block_rows * 4 + i).unwrap();
    let (length, stride, valid) = (word(0), word(1), word(2));
    meta.pass_block_rows += 1;
    let metadata = &mut meta.bindings[at].metadata;
    (metadata.byte_length, metadata.stride, metadata.validity_word) = (Some(PcBindingLocation::PassIdBlock(length)), Some(stride), Some(valid));
    let mut earlier = None;
    for elements in [16, 8] {
        scene.world.buffer(scene.world.handle(TYPED[0]), false, scene.typed_at[0], elements, UINT);
        for list_index in 0..2 {
            let (list, mut state) = scene.list();
            scene.set_tables(&mut state, &table);
            let pass = Pass { meta: &meta, ..scene.pass(&list) };
            let mut rec = PcRecorder::default();
            rec.begin(&list, pass.pc);
            state.pack_pc(&mut rec, &pass).unwrap();
            let packet = state.pack_pc(&mut rec, &pass).unwrap();
            assert_eq!([rec.mat[HITS], rec.mat[CHECKED], rec.mat[MISMATCHES]], [1 + list_index, 1 + list_index, 0]);
            let used = rec.directs.iter().flatten().last().unwrap();
            assert!(used.binding.record.shared().is_none());
            assert_eq!(rec.pass_rows.sent_at(packet.pass_block).unwrap()[length.index as usize..][..3], [elements * 4, 4, 1]);
            let id = used.material_id().unwrap();
            let words = used.record_words(&rec).unwrap().len() as u32;
            let owns = |id: u32| list.holds(|room: &Arc<RecordRoom>| room.contains(id, words));
            assert!(owns(id));
            if list_index == 0 {
                earlier = Some((id, Arc::clone(&used.binding), list));
            } else {
                let (other, binding, earlier_list) = earlier.take().unwrap();
                assert!(Arc::ptr_eq(&binding, &used.binding), "the recipe survives the list that first bound it");
                assert!(other != id && !owns(other), "each list owns its material record");
                drop(earlier_list);
            }
        }
    }
    println!("PASS SM 6.6 typed raw material alias and pass metadata");
}

#[test]
fn pc_direct_publication_recovers_a_deduplicated_record_for_a_second_layout() {
    let test = "draw::pc_pass::tests::direct::pc_direct_publication_recovers_a_deduplicated_record_for_a_second_layout";
    if relay(in_child_with(test, &[("LARP_PC_MATERIAL_VERIFY", "1"), ("LARP_TEST_REQUIRE_GPU", "1")])) {
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let table = scene.material(TYPED[0], 0);
    let (list, mut state) = scene.list();
    scene.set_tables(&mut state, &table);
    let pass = scene.pass(&list);
    let mut rec = PcRecorder::default();
    rec.begin(&list, pass.pc);
    state.pack_pc(&mut rec, &pass).unwrap();
    let mut meta = pass.meta.clone();
    meta.link_hash[0] ^= 1;
    meta.direct_layout_key = crate::pc_bindless::direct::layout_key(&meta.link_hash, &meta.routing_digest);
    let alternate = Pass { meta: &meta, ..pass };
    state.pack_pc(&mut rec, &alternate).unwrap();
    assert_eq!(rec.versions.len(), 2);
    assert_eq!(rec.records.len(), 1, "Wave 2 reused the original record");
    state.pack_pc(&mut rec, &alternate).unwrap();
    assert_eq!([rec.mat[PUBLISHES], rec.mat[HITS], rec.mat[CHECKED], rec.mat[MISMATCHES]], [2, 1, 1, 0]);
    println!("PASS SM 6.6 direct material with identical Wave 2 records across layouts");
}

#[test]
fn pc_direct_material_rebinds_inline_fed_raw_constants_outside_the_block_plan() {
    let test = "draw::pc_pass::tests::direct::pc_direct_material_rebinds_inline_fed_raw_constants_outside_the_block_plan";
    if relay(in_child_with(test, &[("LARP_PC_MATERIAL_VERIFY", "1"), ("LARP_TEST_REQUIRE_GPU", "1")])) {
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let mut meta = scene.pipeline.pc_meta().unwrap().clone();
    let read = meta.plan.reads.iter().position(|read| (read.table_slot, read.entry) == (1, 2)).unwrap() as u32;
    let at = meta.plan.binding_reads.iter().zip(&meta.plan.material_ranks)
        .position(|(&index, &rank)| index == read && rank != PcPackPlan::NO_READ).unwrap();
    assert!(meta.plan.material_blocks.contains(&read));
    meta.plan.material_blocks = meta.plan.material_blocks.iter().copied().filter(|&block| block != read).collect();
    meta.bindings[at].metadata.raw_bias = None;
    for block in 0..2 {
        let mut table = scene.material(TYPED[0], block);
        // The signed fill covers copied constants even when linkage does not classify them as blocks.
        for reference in &mut table[..2] {
            reference.0[7] = 1 + block as u32;
        }
        for list_index in 0..2 {
            let (list, mut state) = scene.list();
            scene.set_tables(&mut state, &table);
            let pass = Pass { meta: &meta, ..scene.pass(&list) };
            let mut rec = PcRecorder::default();
            rec.begin(&list, pass.pc);
            state.pack_pc(&mut rec, &pass).unwrap();
            if list_index == 0 {
                let rank = meta.plan.material_ranks[at] as usize;
                let row = rec.rows[rec.last_row].as_ref().unwrap();
                assert_eq!(row.record_listed[rank], Some(Listed::CbvRaw),
                    "block {block}, binding {:?}, view {:?}, counts {:?}, rows {:?}",
                    meta.bindings[at], rec.heads[read as usize].peek(), rec.mat, row.record_listed);
            }
            state.pack_pc(&mut rec, &pass).unwrap();
            assert_eq!([rec.mat[HITS], rec.mat[CHECKED], rec.mat[MISMATCHES]], [1 + list_index, 1 + list_index, 0]);
        }
    }
    println!("PASS SM 6.6 inline fed raw constant variants outside the material-block plan");
}

#[test]
fn pc_direct_material_rebinds_the_unsigned_twin_after_its_placed_view_changes() {
    let test = "draw::pc_pass::tests::direct::pc_direct_material_rebinds_the_unsigned_twin_after_its_placed_view_changes";
    if relay(in_child_with(test, &[("LARP_PC_MATERIAL_VERIFY", "1"), ("LARP_TEST_REQUIRE_GPU", "1")])) {
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let table = scene.material(TYPED[0], 0);
    let mut meta = scene.pipeline.pc_meta().unwrap().clone();
    let at = meta.plan.material_ranks.iter().position(|&rank| rank == 0).unwrap();
    meta.bindings[at].key.shape = PcResourceShape::BufferTyped;
    meta.bindings[at].key.comp_type = PcComponentType::U32;
    meta.routes[at].1 = Some(ViewKind::TypedBufferUint);
    let format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16_FLOAT.0 as u32;
    let mut older: Option<Arc<DirectBinding>> = None;
    for address in [scene.typed_at[0], scene.typed_at[1]] {
        scene.world.buffer(scene.world.handle(TYPED[0]), false, address, 16, Elements::Typed { format, bytes: 2 });
        if let Some(older) = older.take() {
            assert!(!older.stands());
        }
        let (list, mut state) = scene.list();
        scene.set_tables(&mut state, &table);
        let pass = Pass { meta: &meta, ..scene.pass(&list) };
        let mut rec = PcRecorder::default();
        rec.begin(&list, pass.pc);
        state.pack_pc(&mut rec, &pass).unwrap();
        let row = rec.rows[rec.last_row].as_ref().unwrap();
        assert_eq!(row.record_listed[0], Some(Listed::HalfTwin),
            "view {:?}, counts {:?}", rec.heads[meta.plan.binding_reads[at] as usize].peek(), rec.mat);
        state.pack_pc(&mut rec, &pass).unwrap();
        assert_eq!([rec.mat[HITS], rec.mat[CHECKED], rec.mat[MISMATCHES]], [1, 1, 0]);
        older = Some(Arc::clone(&rec.directs.iter().flatten().last().unwrap().binding));
    }
    println!("PASS SM 6.6 unsigned material twins and watched placed-view rewrites");
}
