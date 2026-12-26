use super::*;
use crate::draw::mesh_batch::inline_totals;
use crate::draw::{RootEvent, root_events_during};
use crate::draw::pc_pass::{InlineCard, copy_inline_rows, table_constant};
use crate::heapfeed::{ConstantStoreSite, cpu_constants, note_bounded_constant_store, publish_material_cpu_constants};
use crate::inlinecheck::late_writes;
use crate::mini_pix::{OpKind, list_ops_during};
use crate::pipeline::pc_root::{InlineCopy, InlineSource, PcPassPipelineMeta};
use larp_shader_abi::pc::{PcInlineCbv, PcStage};

const LEGACY_VERIFIED: [(&str, &str); 4] = [SLOTS, ("LARP_PC_NATIVE_EMIT", "0"), ("LARP_PC_MATERIAL_VERIFY", "1"), GPU];
const FIRST: (u8, u32) = (0, 0);
const SECOND: (u8, u32) = (1, 2);
const FIRST_AT: u64 = 0x4000;
const SECOND_AT: u64 = 0x4400;
const UNCERTIFIED_AT: u64 = 0x6000;
const POOL: (u64, u64) = (0x4000, 0x5000);
const OUTSIDE: u64 = 0x3000;
const HELD: u32 = 72;
const FIRST_SPANS: [(u16, u16); 1] = [(0, 2)];
const SECOND_SPANS: [(u16, u16); 2] = [(1, 1), (3, 3)];
const INLINED_ROWS: usize = 6;

pub(super) fn inlined(mut meta: PcPassPipelineMeta, sources: &[((u8, u32), &[(u16, u16)])]) -> PcPassPipelineMeta {
    let mut record = meta.draw_record.unwrap();
    record.inline_first_row = meta.pass_block_rows as u16;
    let mut dst_row = record.inline_first_row;
    let (mut spans, mut plan) = (Vec::new(), Vec::new());
    for &((table_slot, entry), rows) in sources {
        let read = meta.plan.reads.iter().position(|read| (read.table_slot, read.entry) == (table_slot, entry)).unwrap() as u32;
        plan.push(InlineSource { read, first: spans.len() as u16, count: rows.len() as u16 });
        for &(src_row, rows) in rows {
            let stages = 1 << PcStage::Ms as u8;
            spans.push(PcInlineCbv { table_slot, entry_idx: entry as u16, src_row, rows, dst_row, stages });
            dst_row += rows;
        }
    }
    let is_inlined = |read: usize| plan.iter().any(|source: &InlineSource| source.read as usize == read);
    let dropped: Vec<_> = meta.plan.table_banks.iter().filter(|&&(_, read)| is_inlined(read)).map(|&(bank, _)| bank).collect();
    for &bank in &dropped {
        meta.cbv_bank_sources[bank] = PcCbvBankSource::Unused;
        meta.plan.bank_reads[bank] = PcPackPlan::NO_READ;
    }
    meta.plan.table_banks = meta.plan.table_banks.iter().copied().filter(|&(_, read)| !is_inlined(read)).collect();
    meta.plan.occupied_banks = meta.plan.occupied_banks.iter().copied().filter(|bank| !dropped.contains(&bank.as_usize())).collect();
    meta.plan.inline_sources = plan.into();
    meta.plan.inline_copies = spans.iter().map(|span| InlineCopy {
        src_byte: 16 * u32::from(span.src_row), dst_dword: 4 * u32::from(span.dst_row), dwords: 4 * u32::from(span.rows),
    }).collect();
    meta.inline_cbvs = spans;
    record.inline_rows = dst_row - record.inline_first_row;
    meta.pass_block_rows = u32::from(dst_row);
    meta.pass_block_dwords = 4 * meta.pass_block_rows;
    record.stride_bytes = 16 * meta.pass_block_rows;
    meta.draw_record = Some(record);
    meta
}

fn produced(seed: u32) -> [u32; HELD as usize / 4] {
    std::array::from_fn(|at| seed << 16 | at as u32 + 1)
}

fn rows_of(first: Option<u32>, second: Option<u32>) -> Vec<u32> {
    let mut rows = Vec::new();
    for (seed, spans) in [(first, &FIRST_SPANS[..]), (second, &SECOND_SPANS[..])] {
        for dword in spans.iter().flat_map(|&(row, count)| 4 * usize::from(row)..4 * usize::from(row + count)) {
            rows.push(seed.and_then(|seed| produced(seed).get(dword).copied()).unwrap_or(0));
        }
    }
    rows
}

type Runs = Vec<(std::ops::Range<usize>, u64)>;

struct Scene {
    rig: Rig,
    meta: PcPassPipelineMeta,
    list: HostList,
    state: Box<State>,
    rec: Box<PcRecorder>,
    made: u32,
}

impl Scene {
    fn new() -> Option<Self> {
        let write = |fed| {
            write_fed(fed);
            for (seed, at) in (1..).zip([FIRST_AT, SECOND_AT, UNCERTIFIED_AT]) {
                write_title(fed + at, &produced(seed));
            }
        };
        let mut rig = Rig::with_fed(TITLE_BUFFER_BYTES, write, MATERIAL_PS, RESULTS as u32)?;
        let meta = inlined(mesh_meta(rig.pipeline), &[(FIRST, &FIRST_SPANS), (SECOND, &SECOND_SPANS)]);
        let (list, state) = rig.list();
        Some(Self { rig, meta, list, state, rec: Box::default(), made: 0 })
    }

    fn certify(&self) {
        publish_material_cpu_constants((self.rig.fed + POOL.0, self.rig.fed + POOL.1));
    }

    fn constants(&mut self, at: u64, bytes: u32) -> From {
        let index = PASS_RING + 3 + self.made;
        self.made += 1;
        self.rig.world.constants(self.rig.world.handle(index), at, bytes);
        From::Held(record_at(&self.rig.world, index))
    }

    fn views(&mut self, first: u64, second: u64) -> Views {
        Views { constants: self.constants(first, HELD), block: self.constants(second, HELD), ..self.rig.views(0, 0) }
    }

    fn fed_views(&mut self) -> Views {
        self.views(self.rig.fed + FIRST_AT, self.rig.fed + SECOND_AT)
    }

    fn native(&mut self, views: &Views) -> Packet {
        assert_ne!(self.rig.flush(&mut self.state, views), REFUSED);
        self.packed(|state, rec, pass| state.pack_native(rec, pass).expect("native packs are on"))
    }

    fn legacy(&mut self) -> Packet {
        self.packed(|state, rec, pass| {
            state.pc_heads(rec, pass);
            state.pack_heads(rec, pass)
        })
    }

    fn packed(&mut self, pack: impl FnOnce(&mut State, &mut PcRecorder, &Pass<'_>) -> Result<Packet, PackError>) -> Packet {
        let pass = Pass { meta: &self.meta, ..self.rig.pass(&self.list) };
        self.rec.begin(&self.list, pass.pc);
        pack(&mut self.state, &mut self.rec, &pass).expect("a packed draw")
    }

    fn card_work<T>(&mut self, record: impl FnOnce(&mut Self) -> T) -> (T, [usize; 2]) {
        let mut recorded = None;
        let ops = list_ops_during(self.list.id(), || recorded = Some(record(self)));
        let copies = ops.iter().filter(|op| matches!(op, OpKind::Copy { site: "card_constants", .. })).count();
        let barriers = ops.iter().filter(|op| {
            matches!(op, OpKind::Barrier { site: "card_copy_before" | "card_copy_after", .. })
        }).count();
        (recorded.unwrap(), [copies, barriers])
    }

    fn bind_for_batches(&mut self, views: &Views) {
        assert_ne!(self.rig.flush(&mut self.state, views), REFUSED);
        assert!(self.state.bind(&self.list, self.rig.pipeline, false));
    }

    fn batch(&mut self, views: &[Views], draws: &[usize]) -> (Runs, u64) {
        let mut pipeline = graphics_pipeline(MATERIAL_PS);
        pipeline.pc_meta = Some(Arc::new(self.meta.clone()));
        let rows: Vec<_> = views.iter().flat_map(mesh_rows).collect();
        let items: Vec<_> = draws.iter().enumerate().map(|(nth, &at)| {
            let item = mesh_item([nth as u32, 2, 3, 4]);
            let tables = item.tables.map(|start| if start == NO_ROWS { start } else { start + 6 * at as u32 });
            MeshBindlessItem { tables, ..item }
        }).collect();
        let batch = MeshBindlessBatch { command_list: 0, arg_resource: 0, roots: &MESH_ROOTS, items: &items, rows: &rows };
        let (mut stats, mut runs) = (MeshRunStats::default(), Runs::with_capacity(draws.len()));
        let (list, state) = (&self.list, &mut self.state);
        state.scratch.mesh_deferred = true;
        let (packed, allocations) = crate::pacing::counting::allocations(|| {
            state.pack_mesh_runs(list, &pipeline, &batch, true, &mut stats, None::<fn(usize)>, |state, range, _| {
                runs.push((range, state.sent.current_cbv(list, false, PcRootOrdinal::PassIdBlockCbv.as_u32()).unwrap()));
                Ok(())
            })
        });
        state.scratch.mesh_deferred = false;
        assert!(packed.is_ok());
        assert_eq!(stats.legacy, 0);
        (runs, allocations)
    }

    fn stride(&self) -> u64 {
        (16 * u64::from(self.meta.pass_block_rows)).next_multiple_of(256)
    }

    fn emitted(&self, gpu: u64) -> Vec<u32> {
        let records = self.rig.identity().records();
        records.live_words_at(records.dword_of(gpu).expect("a page of the list"), 4 * self.meta.pass_block_rows as usize).into_vec()
    }

    fn inline_of(&self, record: &[u32]) -> Vec<u32> {
        record[record.len() - 4 * INLINED_ROWS..].to_vec()
    }

    fn differences(&self, packet: &Packet) -> Vec<&'static str> {
        let pass = Pass { meta: &self.meta, ..self.rig.pass(&self.list) };
        let mut fields: Vec<_> = self.state.native_differences(&self.rec, &pass, packet, &|_, _, _, _| false).iter().map(|difference| difference.field).collect();
        fields.dedup();
        fields
    }

    fn finish(self, records: &[u64], before_submission: impl FnOnce()) -> Vec<Vec<u32>> {
        self.list.mark_work();
        self.list.close();
        before_submission();
        self.submitted(&[&self.list], records)
    }

    fn submitted(&self, lists: &[&HostList], records: &[u64]) -> Vec<Vec<u32>> {
        let host = crate::host::host().unwrap();
        let words = 4 * self.meta.pass_block_rows as usize;
        let places: Vec<_> = records.iter().map(|&gpu| self.list.upload_at(gpu).expect("a record of the list")).collect();
        host.execute(lists);
        assert_eq!(host.log_messages(), None, "the record copies are valid");
        let copies = host.new_list().unwrap();
        let read_back = host.read_back_buffer(Pool::ReadBack, (4 * words * records.len()) as u64).unwrap();
        for (nth, (buffer, at)) in places.iter().enumerate() {
            unsafe { copies.list().CopyBufferRegion(&read_back, (4 * words * nth) as u64, buffer, *at, 4 * words as u64) };
        }
        copies.mark_work();
        copies.close();
        host.execute(&[&copies]);
        assert_eq!(host.log_messages(), None, "the records are read back");
        read(&read_back, words * records.len()).chunks(words).map(<[u32]>::to_vec).collect()
    }

    fn write_on_card(&self, at: u64, words: &[u32]) {
        write_on_card(&self.list, crate::heapfeed::copy_holding(at, size_of_val(words) as u64).unwrap(), at, words);
    }
}

fn write_on_card(list: &HostList, copy: &Arc<Shadow>, at: u64, words: &[u32]) {
    let bytes = size_of_val(words) as u64;
    let (scratch, from, _, data) = list.scratch_view(bytes).unwrap();
    unsafe {
        std::ptr::copy_nonoverlapping(words.as_ptr(), data.cast(), words.len());
        list.list().CopyBufferRegion(&copy.buffer, copy.buffer_offset(at), &*scratch, from, bytes);
    }
    copy.gpu_writes(list, at, bytes);
}

fn writer_list(at: u64, words: &[u32]) -> HostList {
    let list = crate::host::host().unwrap().new_list().unwrap();
    write_on_card(&list, crate::heapfeed::copy_holding(at, size_of_val(words) as u64).unwrap(), at, words);
    list.mark_work();
    list.close();
    list
}

#[test]
fn inline_rows_end_with_their_producer_beside_a_page_that_faults() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
    };
    const PAGE: usize = 4096;
    const UNTOUCHED: u32 = 0xDEAD_BEEF;
    let pages = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
    assert!(!pages.is_null());
    for at in 0..PAGE {
        unsafe { pages.add(at).write((at % 251) as u8 + 1) };
    }
    let mut old = 0;
    assert_ne!(unsafe { VirtualProtect(pages.add(PAGE).cast(), PAGE, PAGE_NOACCESS, &mut old) }, 0);
    let end = unsafe { pages.add(PAGE) };
    assert!(crate::safecopy::copy_known(unsafe { end.sub(16) }, [0u8; 16].as_mut_ptr(), 16));
    assert!(!crate::safecopy::copy_known(unsafe { end.sub(16) }, [0u8; 17].as_mut_ptr(), 17), "the page past the producer faults");

    let shapes: [&[(u32, u32)]; 5] = [&[(0, 1)], &[(0, 3)], &[(2, 1)], &[(0, 1), (2, 2)], &[(1, 2), (5, 1), (7, 4)]];
    let mut checked = 0;
    for shape in shapes {
        let mut dst = 8;
        let copies: Vec<_> = shape.iter().map(|&(row, rows)| {
            let copy = InlineCopy { src_byte: 16 * row, dst_dword: dst, dwords: 4 * rows };
            dst += 4 * rows;
            copy
        }).collect();
        let exact = shape.last().map_or(0, |&(row, rows)| 16 * (row + rows));
        for bytes in [0, 1, 16, exact - 4, exact, exact + 16] {
            let from = unsafe { end.sub(bytes as usize) };
            let mut block = vec![UNTOUCHED; dst as usize + 4];
            unsafe { copy_inline_rows(&mut block, &copies, from as u64, bytes) };
            let mut wanted = vec![UNTOUCHED; dst as usize + 4];
            for copy in &copies {
                for dword in 0..copy.dwords {
                    wanted[(copy.dst_dword + dword) as usize] = u32::from_le_bytes(std::array::from_fn(|byte| {
                        let at = copy.src_byte + 4 * dword + byte as u32;
                        if at < bytes { unsafe { from.add(at as usize).read() } } else { 0 }
                    }));
                }
            }
            assert_eq!(block, wanted, "{shape:?} of {bytes} bytes");
            checked += 1;
        }
    }
    assert_eq!(checked, 30);
    assert_ne!(unsafe { VirtualFree(pages.cast(), 0, MEM_RELEASE) }, 0);
}

#[test]
fn certified_rows_are_packed_again_when_only_their_bytes_changed() {
    let test = "draw::pc_pass::tests::native::inline::certified_rows_are_packed_again_when_only_their_bytes_changed";
    if relayed(test, &[&STAGED, &VERIFIED, &LEGACY_VERIFIED]) {
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    scene.certify();
    let views = scene.fed_views();
    let native = crate::pc_bindless::native_emit();
    let second = scene.rig.fed + SECOND_AT;
    if !native {
        scene.rig.fill_tables(&mut scene.state, &views);
    }
    let draw = |scene: &mut Scene| {
        let packet = if native { scene.native(&views) } else { scene.legacy() };
        let record = if native { scene.emitted(packet.pass_block) } else { scene.rec.pass_rows.sent_at(packet.pass_block).unwrap() };
        (packet, scene.inline_of(&record))
    };
    let (first, rows) = draw(&mut scene);
    assert_eq!(rows, rows_of(Some(1), Some(2)));
    let (again, rows) = draw(&mut scene);
    assert_eq!((again, rows), (first, rows_of(Some(1), Some(2))), "unchanged constants reuse the record");
    write_title(second, &produced(3));
    let (moved, rows) = draw(&mut scene);
    assert_eq!(rows, rows_of(Some(1), Some(3)), "the same table record and address, other bytes");
    assert_ne!(moved.pass_block, first.pass_block);
    assert_eq!(Packet { pass_block: first.pass_block, ..moved }, first, "nothing else of the draw moved");
    if native {
        assert_eq!(scene.inline_of(&scene.emitted(first.pass_block)), rows_of(Some(1), Some(2)), "the earlier draw keeps its record");
        assert_eq!(counted(&scene.state, &[Count::RasterAdmitted, Count::CleanReuses, Count::LegacyPacks]), [3, 2, 0]);
        if !crate::perf_flags::pc_material_verify() {
            for seed in 4..8 {
                write_title(second, &produced(seed));
                let (_, allocations) = crate::pacing::counting::allocations(|| std::hint::black_box(scene.native(&views)));
                assert_eq!(allocations, 0, "a clean draw with other constants allocates nothing");
            }
        }
        assert_eq!(checks(&scene.state)[1], 0);
    }
    assert_eq!(inline_totals()[2..], [0; 4]);
    scene.list.close();
    println!("PASS SM 6.6 inline rows follow their bytes");
}

#[test]
fn uncertified_rows_come_from_the_card_and_certifying_them_reads_stale_bytes() {
    let test = "draw::pc_pass::tests::native::inline::uncertified_rows_come_from_the_card_and_certifying_them_reads_stale_bytes";
    if relayed(test, &[&STAGED, &VERIFIED, &LEGACY_VERIFIED]) {
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let views = scene.fed_views();
    let native = crate::pc_bindless::native_emit();
    let at = scene.rig.fed + SECOND_AT;
    if !native {
        scene.rig.fill_tables(&mut scene.state, &views);
    }
    let draw = |scene: &mut Scene| if native { scene.native(&views) } else { scene.legacy() };
    let [built, rebuilt] = [9, 10].map(|seed| {
        scene.write_on_card(at, &produced(seed));
        let (packet, [copies, barriers]) = scene.card_work(draw);
        assert!(copies != 0 && barriers != 0, "the list wrote the rows before the draw");
        packet
    });
    assert_ne!(rebuilt.pass_block, built.pass_block);
    let differences = native.then(|| scene.differences(&rebuilt));
    scene.certify();
    assert!(cpu_constants(at, u64::from(HELD)));
    let stale = draw(&mut scene);
    let stale = if native { scene.emitted(stale.pass_block) } else { scene.rec.pass_rows.sent_at(stale.pass_block).unwrap() };
    assert_eq!(scene.inline_of(&stale), rows_of(Some(1), Some(2)), "a whitelisted range reads the CPU's older bytes");
    if crate::perf_flags::pc_material_verify() {
        assert_eq!(differences.unwrap_or_default(), Vec::<&str>::new());
        assert_eq!(checks(&scene.state)[1], 0);
    }
    assert_eq!(inline_totals(), [2, 0, 4, 0, 0, 0]);
    let head = stale[..stale.len() - 4 * INLINED_ROWS].to_vec();
    let records = scene.finish(&[built.pass_block, rebuilt.pass_block], || {});
    for (record, seed) in records.iter().zip([9, 10]) {
        assert_eq!(record[..head.len()], head);
        assert_eq!(record[head.len()..], rows_of(Some(1), Some(seed)), "the record holds what the card wrote");
    }
    println!("PASS SM 6.6 inline rows from the card");
}

#[test]
fn rows_outside_the_fed_heap_are_filled_after_the_list_closes_beside_rows_from_the_card() {
    let test = "draw::pc_pass::tests::native::inline::rows_outside_the_fed_heap_are_filled_after_the_list_closes_beside_rows_from_the_card";
    if relayed(test, &[&STAGED, &VERIFIED]) {
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let outside = scene.rig.world.memory + 0x3000;
    write_title(outside, &produced(4));
    let mixed = scene.views(scene.rig.fed + FIRST_AT, outside);
    let mixed = scene.native(&mixed).pass_block;
    scene.certify();
    let closed = scene.views(scene.rig.fed + FIRST_AT, outside);
    let closed = scene.native(&closed).pass_block;
    assert_eq!(inline_totals(), [1, 0, 1, 0, 2, 0]);
    assert_eq!(counted(&scene.state, &[Count::LegacyPacks]), [0]);
    assert_eq!(checks(&scene.state)[1], 0);
    let records = scene.finish(&[mixed, closed], || write_title(outside, &produced(5)));
    for record in records {
        assert_eq!(record[record.len() - 4 * INLINED_ROWS..], rows_of(Some(1), Some(5)), "filled as the list is submitted");
    }
    println!("PASS SM 6.6 inline rows filled at close");
}

#[test]
fn constants_the_card_may_have_written_are_never_copied_from_the_title() {
    let test = "draw::pc_pass::tests::native::inline::constants_the_card_may_have_written_are_never_copied_from_the_title";
    if relayed(test, &[&STAGED, &VERIFIED]) {
        return;
    }
    const ON_CARD: u32 = 0x0700_0001;
    const BYTES: u64 = 256;
    let Some((mut scene, pipeline)) = root_scene() else { return };
    assert!(!crate::heapfeed::p3::tracks_gpu_writes());
    let blocks = [scene.fed + 0x440, scene.fed + 0x840];
    let (list, mut state) = scene.list();
    write_on_card(&list, crate::heapfeed::copy_holding(blocks[0], BYTES).unwrap(), blocks[0], &[ON_CARD; BYTES as usize / 4]);
    let mut places = Vec::new();
    let mut dispatch = |scene: &mut Dispatches, state: &mut State, step: u32| {
        let out = scene.fed + OUT_AT + OUT_STEP * u64::from(step);
        scene.world.buffer(scene.world.handle(20 + step), true, out, 8, Elements::Raw);
        (0..=MovingRoots::DEMOTED_SLOT).for_each(|slot| state.set_view(true, slot, blocks[step as usize], BYTES));
        let entries = [(UAV, 0, From::Index(20 + step))];
        let runs = super::Runs { constants: (4, &[0]), ..super::Runs::default() };
        scene.dispatch(&list, state, pipeline, (MovingRoots::TABLE_SLOT, &entries), runs);
        places.push((out, 1));
        let copied = counted(state, &[Count::ComputeAdmitted, Count::LegacyPacks, Count::CbvCopyBytes]);
        (copied, crate::heapfeed::uncertified_fed_snapshots())
    };
    assert_eq!(dispatch(&mut scene, &mut state, 0), (vec![0, 1, 0], 1), "no byte is copied from the title");
    certify_below_outputs(scene.fed);
    let (certified, uncertified) = dispatch(&mut scene, &mut state, 1);
    assert_eq!((&certified[..2], uncertified), (&[1, 1][..], 1));
    assert!(certified[2] >= BYTES);
    scene.run(list, state);
    let titled = unsafe { (blocks[1] as *const u32).read() };
    assert_eq!(stored(crate::host::host().unwrap(), &places), [[5 * ON_CARD], [5 * titled]]);
    println!("PASS SM 6.6 constants of the card");
}

#[test]
fn only_whole_blocks_of_a_certified_pool_are_read_on_the_cpu() {
    let test = "draw::pc_pass::tests::native::inline::only_whole_blocks_of_a_certified_pool_are_read_on_the_cpu";
    if relayed(test, &[&STAGED]) {
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let (from, to) = (scene.rig.fed + POOL.0, scene.rig.fed + POOL.1);
    let read = scene.meta.plan.inline_sources[0].read as usize;
    scene.meta.plan.reads[read].table_slot = 2;
    let blocks = [
        (from, 16, true), (to - 16, 16, true), (from, 4096, true),
        (from - 16, 16, false), (to, 16, false), (from - 16, 32, false), (to - 16, 32, false), (from, 4112, false),
    ];
    let cards = |scene: &mut Scene, at: u64, bytes: u32| {
        scene.made = 0;
        let From::Held(record) = scene.constants(at, bytes) else { unreachable!() };
        scene.packed(|state, rec, pass| {
            let mut heads = vec![Head::default(); pass.meta.plan.reads.len()];
            let source = pass.meta.plan.inline_sources[0];
            heads[source.read as usize] = Head::of_row(pass.pc, std::ptr::from_ref(&record) as u64, record.0);
            let mut block = vec![!0; 4 * pass.meta.pass_block_rows as usize];
            let mut cards = Vec::<InlineCard>::new();
            state.inline_rows(rec, pass, &heads, &mut block, &mut cards).unwrap();
            let on_cpu = cards.is_empty();
            assert!(cards.iter().all(|card| card.copy.as_ref().is_some_and(|copy| copy.fed()) && card.block.va() == at));
            let first = 4 * usize::from(pass.meta.draw_record.unwrap().inline_first_row);
            let held = if on_cpu { bytes as usize / 4 } else { 0 }.min(8);
            let title = unsafe { std::slice::from_raw_parts(at as *const u32, held) };
            assert_eq!(block[first..first + held], *title);
            assert!(block[first + held..].iter().all(|&word| word == 0));
            Ok(Packet { banks: [0; PcCbvBank::COUNT], inline: [0; INLINE_WORDS], pass_block: on_cpu.into(), material_va: 0, layer: 0, static_slice: 0 })
        }).pass_block != 0
    };
    for (at, bytes, _) in blocks {
        assert!(!cards(&mut scene, at, bytes), "no pool is published");
    }
    scene.certify();
    for (at, bytes, certified) in blocks {
        assert_eq!(cards(&mut scene, at, bytes), certified, "{:#x}+{bytes}", at - scene.rig.fed);
    }
    for (at, len) in [(from, 1), (to - 1, 1)] {
        assert!(cpu_constants(at, len));
    }
    for (at, len) in [(from - 1, 1), (to, 1), (from - 1, 2), (to - 1, 2), (from, 0), (from, u64::MAX), (u64::MAX - 8, 16)] {
        assert!(!cpu_constants(at, len));
    }
    note_bounded_constant_store(ConstantStoreSite::ShadowWrite { writer: None }, to - 4, 64, false);
    for (at, bytes, _) in blocks {
        assert!(!cards(&mut scene, at, bytes), "a store into the pool withdraws it");
    }
    assert_eq!(inline_totals(), [0, 3, 0, 21, 0, 0]);
    scene.list.close();
    println!("PASS SM 6.6 inline pool bounds");
}

#[test]
fn each_draw_inlines_its_own_sources_and_zeros_for_unset_or_short_ones() {
    let test = "draw::pc_pass::tests::native::inline::each_draw_inlines_its_own_sources_and_zeros_for_unset_or_short_ones";
    if relayed(test, &[&STAGED, &VERIFIED]) {
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    scene.certify();
    let views = scene.fed_views();
    let whole = scene.native(&views).pass_block;
    let null = From::Held(record_at(&scene.rig.world, NULL_CONSTANT));
    let unset = scene.native(&Views { block: null, ..views }).pass_block;
    assert_eq!(scene.inline_of(&scene.emitted(whole)), rows_of(Some(1), Some(2)));
    assert_eq!(scene.inline_of(&scene.emitted(unset)), rows_of(Some(1), None));
    let short = scene.constants(scene.rig.fed + SECOND_AT, 16);
    let short = scene.native(&Views { block: short, ..views }).pass_block;
    assert_eq!(scene.inline_of(&scene.emitted(short)), rows_of(Some(1), None), "a block that ends before its first inlined row");
    let back = scene.native(&views).pass_block;
    let carded = scene.constants(scene.rig.fed + UNCERTIFIED_AT, HELD);
    scene.native(&Views { block: carded, ..views });
    let again = scene.native(&views).pass_block;
    for gpu in [back, again] {
        assert_eq!(scene.emitted(gpu), scene.emitted(whole), "the first draw's constants after another's");
    }
    assert_eq!(inline_totals(), [9, 0, 1, 0, 0, 0]);
    assert_eq!((checks(&scene.state)[1], counted(&scene.state, &[Count::LegacyPacks])), (0, vec![0]));
    scene.list.close();
    println!("PASS SM 6.6 inline zeros");
}

#[test]
fn verification_reports_stale_rows_wrong_copies_and_late_writes() {
    let test = "draw::pc_pass::tests::native::inline::verification_reports_stale_rows_wrong_copies_and_late_writes";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    let at = scene.rig.fed + SECOND_AT;
    let views = scene.fed_views();
    let built = scene.native(&views);
    assert_eq!(scene.differences(&built), [""; 0]);
    type Tamper = fn(&mut Vec<crate::inlinecheck::RecordCopy>);
    let tampers: [(Tamper, &str); 5] = [
        (|copies| copies[1].at += 16, "inline_span"),
        (|copies| copies[1].len -= 4, "inline_span"),
        (|copies| copies[1].address += 16, "inline_span"),
        (|copies| copies[1].source.as_mut().unwrap().1 += 16, "inline_source"),
        (|copies| copies.truncate(1), "inline_copies"),
    ];
    for (tamper, field) in tampers {
        let kept = scene.list.with_inline_check(|check| {
            let copies = &mut check.records.last_mut().unwrap().copies;
            let kept = copies.clone();
            tamper(copies);
            kept
        });
        assert_eq!(scene.differences(&built), [field]);
        scene.list.with_inline_check(|check| check.records.last_mut().unwrap().copies = kept);
    }
    scene.certify();
    let packet = scene.native(&views);
    assert_eq!(scene.differences(&packet), [""; 0]);
    write_title(at + 16, &[!0]);
    assert_eq!(scene.differences(&packet), ["pass_block"]);
    assert_eq!((checks(&scene.state)[1], late_writes()), (0, 0));
    scene.list.close();
    assert_eq!(late_writes(), 1, "one span changed before the list closed");
    println!("PASS SM 6.6 inline verification");
}

#[test]
fn records_refuse_parts_past_their_copy() {
    let test = "draw::pc_pass::tests::native::inline::records_refuse_parts_past_their_copy";
    if relayed(test, &[&STAGED]) {
        return;
    }
    let Some(scene) = Scene::new() else { return };
    let fed = crate::heapfeed::copy_holding(scene.rig.fed, 16).unwrap();
    let end = scene.rig.fed + TITLE_BUFFER_BYTES;
    let block = [0; 64];
    let made = |address, len| scene.list.card_record(&block, [crate::host::RecordPart { copy: Some(fed), address, at: 16, len }].into_iter());
    assert!(made(end - 32, 32).is_some());
    for (address, len) in [(end - 32, 33), (end, 1), (scene.rig.fed - 16, 16)] {
        assert_eq!(made(address, len), None);
    }
    scene.list.close();
}

#[test]
fn heads_of_nothing_name_no_constants_and_ask_no_view() {
    let test = "draw::pc_pass::tests::native::inline::heads_of_nothing_name_no_constants_and_ask_no_view";
    if relayed(test, &[&STAGED]) {
        return;
    }
    let Some(scene) = Scene::new() else { return };
    let pass = scene.rig.pass(&scene.list);
    let ended = Head { record: 7 << 32 | 9, past_index: UNFED + 1, ..Head::default() };
    pass.pc.published().publish(UNFED, ended.record, Fact::bare(Fact::ENDED));
    let named = unblocked_by(crate::descriptor::hold_views_for_test, || {
        [Head::default(), ended].map(|head| table_constant(&pass, head).is_some())
    });
    assert_eq!(named, [false; 2]);
    scene.list.close();
}

#[test]
fn producer_batches_keep_draws_with_uncertified_rows_in_one_run() {
    let test = "draw::pc_pass::tests::native::inline::producer_batches_keep_draws_with_uncertified_rows_in_one_run";
    if relayed(test, &[&STAGED, &VERIFIED]) {
        return;
    }
    const DRAWS: [usize; 6] = [0, 1, 2, 3, 1, 4];
    let verify = crate::perf_flags::pc_material_verify();
    let Some(mut scene) = Scene::new() else { return };
    if !verify {
        let block = scene.meta.plan.inline_sources[1].read;
        for read in scene.meta.plan.binding_reads.iter_mut().filter(|read| **read == block) {
            *read = PcPackPlan::NO_READ;
        }
    }
    scene.certify();
    let fed = scene.rig.fed;
    let outside = scene.rig.world.memory + OUTSIDE;
    let blocks = [fed + UNCERTIFIED_AT, fed + UNCERTIFIED_AT + 0x100, fed + UNCERTIFIED_AT + 0x200, outside, fed + SECOND_AT];
    for (seed, &at) in (3..7).zip(&blocks) {
        write_title(at, &produced(seed));
        if at != outside {
            crate::host::host().unwrap().execute(&[&writer_list(at, &produced(seed))]);
        }
    }
    let views = blocks.map(|at| scene.views(fed + FIRST_AT, at));
    let alone = scene.native(&views[1]).pass_block;
    scene.bind_for_batches(&views[0]);
    let (before, checked) = (inline_totals(), checks(&scene.state)[0]);
    let ((runs, _), work) = scene.card_work(|scene| scene.batch(&views, &DRAWS));
    assert_eq!(work, [4 * 3 + 1, 4], "one block of copies for every carded draw of the run");
    assert_eq!(runs.iter().map(|(range, _)| range.clone()).collect::<Vec<_>>(), [0..DRAWS.len()]);
    let counts: Vec<_> = inline_totals().iter().zip(before).map(|(now, before)| now - before).collect();
    assert_eq!(counts, [7, 0, 4, 0, 1, 0]);
    assert_eq!(checks(&scene.state), [checked + if verify { DRAWS.len() as u64 } else { 0 }, 0]);
    let stride = scene.stride();
    let mut records: Vec<_> = (0..).map(|draw| runs[0].1 + draw * stride).take(DRAWS.len()).collect();
    let mut wanted: Vec<_> = DRAWS.into_iter().enumerate().collect();
    for at in [0, 1, 0] {
        let (runs, _) = scene.batch(&views, &[at; 2]);
        assert_eq!(runs.len(), 1);
        assert!(!records.contains(&runs[0].1), "a record another run is filled into");
        records.extend([runs[0].1, runs[0].1 + stride]);
        wanted.extend([(0, at), (1, at)]);
    }
    let certified = scene.batch(&views, &[4]).0;
    assert_eq!(scene.inline_of(&scene.emitted(certified[0].1)), rows_of(Some(1), Some(2)), "a run after a carded one copies nothing");
    scene.write_on_card(blocks[2], &produced(9));
    let ((late, _), [copies, barriers]) = scene.card_work(|scene| scene.batch(&views, &[0, 2, 3]));
    assert_eq!(late.iter().map(|(range, _)| range.clone()).collect::<Vec<_>>(), [0..3]);
    assert_eq!((copies, barriers), (2 * 3 + 1, 4), "one block copied beside what the list wrote");
    if !verify {
        let mut allocating = |batches: usize| (0..batches).filter(|_| scene.batch(&views, &[0, 1, 0, 1]).1 != 0).count();
        allocating(8);
        let grown = allocating(8);
        assert!(grown <= 2, "{grown} of 8 warm batches allocated, not just the list's reads as they double");
    }
    assert_eq!(checks(&scene.state)[1], 0);
    let seeds = [3, 4, 5, 8, 2];
    let carded = records.len();
    records.extend((0..3).map(|draw| late[0].1 + draw * stride));
    records.push(alone);
    let read = scene.finish(&records, || write_title(outside, &produced(8)));
    let head = read[0].len() - 4 * INLINED_ROWS;
    for (nth, (record, &(draw, at))) in read.iter().zip(&wanted).enumerate() {
        assert_eq!(record[..4], [draw as u32, 2, 3, 4], "record {nth}");
        assert!(verify || record[4..head] == read[0][4..head], "record {nth} differs before its inlined rows");
        assert_eq!(record[head..], rows_of(Some(1), Some(seeds[at])), "record {nth}");
    }
    for (record, seed) in read[carded..].iter().zip([3, 9, 8, 4]) {
        assert_eq!(record[head..], rows_of(Some(1), Some(seed)));
    }
    assert_eq!(read[carded + 3][4..], read[1][4..], "a producer draw and an ordinary draw build one record");
    println!("PASS SM 6.6 producer runs of card rows");
}

#[test]
fn a_run_ends_before_more_sources_than_one_record_copies_from() {
    let test = "draw::pc_pass::tests::native::inline::a_run_ends_before_more_sources_than_one_record_copies_from";
    if relayed(test, &[&STAGED, &VERIFIED]) {
        return;
    }
    let Some(mut scene) = Scene::new() else { return };
    scene.certify();
    let held = [6, 7, 8, 9].map(|resource| {
        let at = crate::descriptor::host::rig::title_buffer(resource);
        assert!(crate::regions::take(at as usize, TITLE_BUFFER_BYTES as usize));
        let copy = crate::shadow::find(at, u64::from(HELD)).unwrap();
        assert!(copy.owned());
        write_on_card(&scene.list, &copy, at, &produced(resource as u32));
        at
    });
    let views = held.map(|at| scene.views(scene.rig.fed + FIRST_AT, at));
    scene.bind_for_batches(&scene.rig.views(0, 0));
    let ((runs, _), work) = scene.card_work(|scene| scene.batch(&views, &[0, 1, 2, 0, 3, 1]));
    assert_eq!(runs.iter().map(|(range, _)| range.clone()).collect::<Vec<_>>(), [0..4, 4..6]);
    assert_eq!(work, [(4 * 3 + 1) + (2 * 3 + 1), (3 + 4) + (1 + 2 + 3)], "a block of copies for each run");
    assert_eq!(checks(&scene.state)[1], 0);
    let stride = scene.stride();
    let records: Vec<_> = runs.iter().flat_map(|(range, gpu)| (0..range.len() as u64).map(move |draw| gpu + draw * stride)).collect();
    for (record, seed) in scene.finish(&records, || {}).iter().zip([6, 7, 8, 6, 9, 7]) {
        assert_eq!(record[record.len() - 4 * INLINED_ROWS..], rows_of(Some(1), Some(seed)));
    }
    println!("PASS SM 6.6 producer runs of many sources");
}

struct SentMesh {
    record: u64,
    inline: [u32; INLINE_WORDS],
}

fn sent_meshes(events: &[RootEvent]) -> Vec<SentMesh> {
    let (mut record, mut inline, mut meshes) = (None, [None; INLINE_WORDS], Vec::new());
    for event in events {
        match event {
            RootEvent::Cbv(param, gpu) if *param == PcRootOrdinal::PassIdBlockCbv.as_u32() => record = Some(*gpu),
            RootEvent::Constants(param, start, words) if *param == PcRootOrdinal::InlineConstants.as_u32() => {
                inline[*start..start + words.len()].iter_mut().zip(words).for_each(|(to, &word)| *to = Some(word));
            }
            RootEvent::Mesh => meshes.push(SentMesh { record: record.unwrap(), inline: inline.map(Option::unwrap) }),
            _ => {}
        }
    }
    meshes
}

#[test]
fn every_mesh_draw_reads_its_own_record_across_batches_title_draws_and_list_resets() {
    let test = "draw::pc_pass::tests::native::inline::every_mesh_draw_reads_its_own_record_across_batches_title_draws_and_list_resets";
    if relayed(test, &[&STAGED]) {
        return;
    }
    const MS: &[u8] = include_bytes!("../../../../../../larp-shader/tests/mesh-fp16-io/ms-flat-mixed16.bin");
    const PS: &[u8] = include_bytes!("../../../../../../larp-shader/tests/mesh-fp16-io/ps-flat-mixed16.bin");
    const FIRST_BATCH: [usize; 3] = [0, 0, 1];
    const TITLE: [usize; 2] = [2, 1];
    const LAST_BATCH: [usize; 3] = [1, 1, 0];
    let Some(mut scene) = Scene::new() else { return };
    scene.certify();
    let views = scene.fed_views();
    let views = [0, 1, 2].map(|out| Views { out, ..views });
    let read = read_at(scene.rig.pipeline, 0, 2) as u32;
    let binding = scene.meta.plan.binding_reads.iter().position(|&at| at == read).unwrap();
    let PcBindingLocation::PassIdBlock(word) = scene.meta.bindings[binding].location else { unreachable!() };
    let ids = views.each_ref().map(|views| {
        let packet = scene.native(views);
        scene.emitted(packet.pass_block)[word.index as usize]
    });
    assert!(ids[0] != ids[1] && ids[1] != ids[2] && !ids.contains(&0), "{ids:?}");
    scene.meta.bindings[binding].location = PcBindingLocation::InlineRoot { dword: 0 };
    scene.meta.inline_id_count = 1;
    scene.meta.access_summary.writes_uav = false;
    scene.meta.link_hash[0] ^= 1;

    let host = crate::host::host().unwrap();
    let has_mesh_shaders = host.mesh_shaders();
    let shaders = vec![crate::pipeline::shader("mesh", MS), crate::pipeline::shader("pixel", PS)];
    let mut made = if has_mesh_shaders {
        HostPipeline::new(&shaders, Some(&GraphicsState::single_target(DXGI_FORMAT_R32G32B32A32_FLOAT)), false).unwrap()
    } else {
        graphics_pipeline(MATERIAL_PS)
    };
    made.mesh = true;
    made.pc_meta = Some(Arc::new(scene.meta.clone()));
    let pipeline = crate::pipeline::test_pipeline(shaders, made);
    let rows: Vec<_> = views.iter().flat_map(mesh_rows).collect();
    for pass in 0..3 {
        let constants = |draw: usize| [(pass * 100 + draw) as u32 + 1, 2, 3, 4];
        let batch = |scene: &mut Scene, first: usize, outs: &[usize]| {
            let items: Vec<_> = outs.iter().enumerate().map(|(nth, &out)| {
                let item = mesh_item(constants(first + nth));
                let tables = item.tables.map(|start| if start == NO_ROWS { start } else { start + 6 * out as u32 });
                MeshBindlessItem { tables, ..item }
            }).collect();
            let batch = MeshBindlessBatch { command_list: 0, arg_resource: 0, roots: &MESH_ROOTS, items: &items, rows: &rows };
            assert!(scene.state.draw_bindless_batch(&scene.list, &batch));
        };
        scene.state.pipeline = pipeline.as_this() as usize;
        let events = root_events_during(|| {
            batch(&mut scene, 0, &FIRST_BATCH);
            for (nth, out) in TITLE.into_iter().enumerate() {
                assert_ne!(scene.rig.flush(&mut scene.state, &views[out]), REFUSED);
                scene.state.set_constants(false, 3, &constants(FIRST_BATCH.len() + nth), 0);
                scene.state.dispatch_mesh(&scene.list, [1, 1, 1]);
            }
            batch(&mut scene, FIRST_BATCH.len() + TITLE.len(), &LAST_BATCH);
        });
        let meshes = sent_meshes(&events);
        let outs: Vec<_> = FIRST_BATCH.into_iter().chain(TITLE).chain(LAST_BATCH).collect();
        assert_eq!(meshes.len(), outs.len());
        let whole = scene.stride() as usize / 4;
        let records = scene.rig.identity().records();
        let mut held = std::collections::BTreeSet::new();
        for (draw, (mesh, out)) in meshes.iter().zip(outs).enumerate() {
            assert!(mesh.record.is_multiple_of(256) && held.insert(mesh.record), "draw {draw} binds a record of its own");
            let record = records.live_words_at(records.dword_of(mesh.record).unwrap(), whole).into_vec();
            assert_eq!(record[..4], constants(draw), "pass {pass} draw {draw}");
            let used = 4 * scene.meta.pass_block_rows as usize;
            assert_eq!(record[used - 4 * INLINED_ROWS..used], rows_of(Some(1), Some(2)));
            let mut inline = [0; INLINE_WORDS];
            inline[0] = ids[out];
            assert_eq!(mesh.inline, inline, "pass {pass} draw {draw}");
        }
        for run in [0..2, 5..7] {
            assert_eq!(meshes[run.start + 1].record, meshes[run.start].record + scene.stride());
        }
        assert_eq!(counted(&scene.state, &[Count::LegacyPacks]), [0]);
        scene.list.mark_work();
        scene.list.close();
        if has_mesh_shaders {
            host.execute(&[&scene.list]);
            assert_eq!(host.log_messages(), None, "the draws are valid");
        }
        scene.list.reset();
        scene.rig.target.bind(&scene.list);
        scene.rig.last = None;
        scene.state = state_over(&scene.rig.world);
    }
    scene.list.close();
    println!("PASS SM 6.6 fixed records of batched and title mesh draws");
}
