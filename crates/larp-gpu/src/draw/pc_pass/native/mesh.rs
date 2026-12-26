use super::*;
use crate::barriers::CARD_COPY_SOURCES;
use crate::host::RecordPart;
use crate::inlinecheck::{BuiltRecord, RecordCopy};
use larp_shader_abi::pc::{PC_CBV_ALIGNMENT_BYTES, PC_INLINE_ID_SLOTS};
use std::ops::Range;

pub(in crate::draw::pc_pass) type ColorCbvs = [Option<TitleCbv>; 4];

pub(in crate::draw::pc_pass) fn color_cbv_census(meta: &PcPassPipelineMeta, cbvs: &ColorCbvs) {
    use larp_shader_abi::pc::PcStage::{Ms, Ps};
    if meta.draw_record.is_some() && matches!(meta.stages.as_slice(), [Ms, Ps] | [Ps, Ms]) {
        crate::draw::mesh_batch::note_color_cbvs(&meta.cbv_bank_sources, cbvs);
    }
}

#[derive(Clone, Copy)]
pub(super) struct Producer<'a> {
    pub(super) batch: &'a MeshBindlessBatch<'a>,
    pub(super) item: &'a MeshBindlessItem,
}

impl<'a> Producer<'a> {
    pub(super) fn rows(self, state: &'a State, slot: u8) -> Result<Rows<'a>, Fallback> {
        let Some(table) = self.batch.roots.table_roots.iter().position(|&s| s == slot && s != NO_ROOT) else {
            return Ok(Rows::Unset);
        };
        let start = self.item.tables[table];
        if start == NO_ROWS {
            return if self.batch.roots.persistent[table] == 0 {
                Ok(Rows::Unset)
            } else {
                state.native_rows(false, slot)
            };
        }
        let start = start as usize;
        let end = start + usize::from(self.item.table_rows[table]);
        self.batch.rows.get(start..end).map(Rows::Producer).ok_or(Fallback::Unlinked)
    }

    fn install(self, state: &mut State) {
        let roots = self.batch.roots;
        if roots.srv_root != NO_ROOT && roots.srv_count != 0 {
            state.set_view(false, u32::from(roots.srv_root), self.item.draw_view_va, 0);
        }
        if roots.constant_root != NO_ROOT && roots.constant_count != 0 {
            state.set_constants(false, u32::from(roots.constant_root), &self.item.constants, 0);
        }
    }

    fn fallback(self, state: &State, rec: &mut PcRecorder, pass: &Pass<'_>) {
        rec.heads.clear();
        for read in &pass.meta.plan.reads {
            let row = match self.rows(state, read.table_slot) {
                Ok(Rows::Producer(rows)) => {
                    let row = rows.get(read.entry as usize).copied().filter(|r| r[0] != UNNAMED_ROW).unwrap_or_default();
                    Head::of_row(pass.pc, 0, row)
                }
                Ok(Rows::Unset) => Head::default(),
                _ => {
                    let table = state.pc_table(false, read.table_slot).unwrap_or_default();
                    if table == 0 {
                        Head::default()
                    } else {
                        let at = table + u64::from(read.entry) * TITLE_RECORD_BYTES;
                        Head::of_row(pass.pc, at, crate::descriptor::read_record(at))
                    }
                }
            };
            rec.heads.push(row);
        }
    }
}

#[derive(Default)]
pub(in crate::draw) struct MeshRunStats {
    pub(in crate::draw) banks: [u64; PcCbvBank::COUNT],
    pub(in crate::draw) b2: u64,
    pub(in crate::draw) inline_t0: u64,
    pub(in crate::draw) inline: u64,
    pub(in crate::draw) layer: u64,
    pub(in crate::draw) legacy: u64,
    pub(in crate::draw) without_b3: u64,
    pub(in crate::draw) fixed_records: u64,
    pub(in crate::draw) record_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::draw) struct RunRecords {
    first: u64,
    stride: u32,
}

impl RunRecords {
    pub(in crate::draw) fn at(self, draw: usize) -> u64 {
        self.first + draw as u64 * u64::from(self.stride)
    }
}

const B0: usize = 1;
const B1: usize = 2;
const OTHER_BANK: usize = 4;
const B3: usize = 8;
const BANKS: usize = B0 | B1 | OTHER_BANK | B3;
const MATERIAL: usize = 16;
const INLINE_T0: usize = 32;
const INLINE: usize = 64;
const LAYER: usize = 128;
const UNBATCHABLE: usize = 256;
const LEGACY: usize = 512;
const MASKS: usize = LEGACY * 2;
const PREFLIGHT: usize = MASKS + Fallback::COUNT;
const SITES: usize = PREFLIGHT + Fallback::COUNT;

impl MeshRunStats {
    pub(in crate::draw) const DETAILS: usize = SITES + Site::ALL.len();

    fn failure(why: Failure, preflight: bool) -> usize {
        if preflight {
            PREFLIGHT + why.reason as usize
        } else if let Some(site) = why.site {
            SITES + site as usize
        } else {
            MASKS + why.reason as usize
        }
    }

    fn split(&mut self, first: &Packet, next: &Packet, mut mask: usize) -> usize {
        let comparable = mask & (LEGACY | UNBATCHABLE) == 0;
        for (i, (left, right)) in first.banks.iter().zip(next.banks).enumerate() {
            if *left != right {
                if comparable {
                    if i == PcCbvBank::PassB2.as_usize() {
                        self.b2 += 1;
                    } else {
                        self.banks[i] += 1;
                    }
                }
                mask |= match i { 0 => B0, 1 => B1, 3 => B3, _ => OTHER_BANK };
            }
        }
        let inline_t0 = first.inline[..PC_INLINE_ID_SLOTS] != next.inline[..PC_INLINE_ID_SLOTS];
        let inline = first.inline[PC_INLINE_ID_SLOTS..] != next.inline[PC_INLINE_ID_SLOTS..];
        let layer = first.layer != next.layer;
        if comparable {
            self.inline_t0 += u64::from(inline_t0);
            self.inline += u64::from(inline);
            self.layer += u64::from(layer);
        }
        mask | usize::from(inline_t0) * INLINE_T0 | usize::from(inline) * INLINE | usize::from(layer) * LAYER
            | usize::from(first.material_va != next.material_va) * MATERIAL
    }

    pub(in crate::draw) fn log(details: &[u64], runs: u64, without_b3: u64) {
        let masks = &details[..MASKS];
        let sum = |predicate: fn(usize) -> bool| masks.iter().enumerate()
            .filter_map(|(mask, &count)| predicate(mask).then_some(count)).sum::<u64>();
        tracing::info!(
            runs, without_b3, saved_without_b3 = runs.saturating_sub(without_b3),
            joined = masks[0], bank_only = sum(|m| m != 0 && m & !BANKS == 0),
            inline_t0 = sum(|m| m & INLINE_T0 != 0),
            b3_only = masks[B3], b3_with_other_bank = sum(|m| m & B3 != 0 && m & (BANKS ^ B3) != 0),
            b0_only = masks[B0], b1_only = masks[B1], material_va = sum(|m| m & MATERIAL != 0),
            unbatchable = sum(|m| m & UNBATCHABLE != 0), legacy_neighbor = sum(|m| m & LEGACY != 0),
            "mesh adjacent split intersections"
        );
        for (mask, &count) in masks.iter().enumerate().skip(1).filter(|&(_, &v)| v != 0) {
            tracing::info!(mask, count, b0 = mask & B0 != 0, b1 = mask & B1 != 0, b3 = mask & B3 != 0,
                other_bank = mask & OTHER_BANK != 0, inline_t0 = mask & INLINE_T0 != 0, material_va = mask & MATERIAL != 0,
                inline = mask & INLINE != 0, layer = mask & LAYER != 0,
                unbatchable = mask & UNBATCHABLE != 0, legacy_neighbor = mask & LEGACY != 0,
                "mesh adjacent split mask");
        }
        for (i, &count) in details.iter().enumerate().skip(MASKS).filter(|&(_, &v)| v != 0) {
            let (reason, site) = if i >= SITES {
                let site = Site::ALL[i - SITES];
                (site.family() as usize, site.name())
            } else if i >= PREFLIGHT {
                (i - PREFLIGHT, "preflight")
            } else {
                (i - MASKS, "pack_point")
            };
            tracing::info!(reason = telemetry::REASONS[reason], site, count, "mesh producer first legacy refusal");
        }
    }
}

#[derive(Default)]
struct WithoutB3 {
    is_open: bool,
    runs: u64,
}

impl WithoutB3 {
    fn push(&mut self, mask: usize) {
        self.runs += u64::from(!self.is_open || mask & !B3 != 0);
        self.is_open = true;
    }
}

pub(super) struct RunPart {
    source: Option<u8>,
    address: u64,
    at: u32,
    len: u32,
}

struct Run<'a> {
    first: Option<Packet>,
    start: usize,
    stride: u32,
    words: &'a mut Vec<u32>,
    parts: &'a mut Vec<RunPart>,
    sources: [Option<Arc<Shadow>>; CARD_COPY_SOURCES],
}

impl Run<'_> {
    fn bytes(&self) -> u32 {
        size_of_val(self.words.as_slice()) as u32
    }

    fn has_room(&self, cards: &[InlineCard]) -> bool {
        let is_carded = !self.parts.is_empty() || !cards.is_empty();
        if is_carded && u64::from(self.bytes() + self.stride) > crate::host::BIND_CHUNK {
            return false;
        }
        let is_among = |copy: &Arc<Shadow>, cards: &[InlineCard]| {
            cards.iter().filter_map(|card| card.copy.as_ref()).any(|earlier| Arc::ptr_eq(earlier, copy))
        };
        let joining = cards.iter().enumerate().filter(|&(nth, card)| card.copy.as_ref().is_some_and(|copy| {
            !self.sources.iter().flatten().any(|held| Arc::ptr_eq(held, copy)) && !is_among(copy, &cards[..nth])
        }));
        joining.count() <= self.sources.iter().filter(|source| source.is_none()).count()
    }

    fn source_of(&mut self, copy: &Arc<Shadow>) -> Result<u8, PackError> {
        let is_place = |held: &Option<Arc<Shadow>>| held.as_ref().is_none_or(|held| Arc::ptr_eq(held, copy));
        let at = self.sources.iter().position(is_place).ok_or(PackError::Upload)?;
        self.sources[at].get_or_insert_with(|| Arc::clone(copy));
        Ok(at as u8)
    }

    fn push(&mut self, plan: &PcPackPlan, point: &Point, cards: &[InlineCard]) -> Result<(), PackError> {
        let draw = self.bytes();
        self.words.extend_from_slice(&point.block);
        self.words.resize((draw + self.stride) as usize / 4, 0);
        for RecordPart { copy, address, at, len } in record_parts(plan, cards) {
            let source = copy.map(|copy| self.source_of(copy)).transpose()?;
            self.parts.push(RunPart { source, address, at: draw + at, len });
        }
        Ok(())
    }

    fn source(&self, part: &RunPart) -> Option<&Arc<Shadow>> {
        part.source.and_then(|at| self.sources[usize::from(at)].as_ref())
    }

    fn card_record(&self, rec: &mut PcRecorder, list: &HostList) -> Option<u64> {
        let parts = self.parts.iter().map(|part| {
            RecordPart { copy: self.source(part), address: part.address, at: part.at, len: part.len }
        });
        for RecordPart { copy, address, len, .. } in parts.clone() {
            if let Some(copy) = copy {
                copy.refresh(list, address, u64::from(len), Ask::sized(Who::TableCbv, u64::from(len)));
            }
        }
        for source in self.sources.iter().flatten() {
            rec.slots.keep(list, &source.buffer);
        }
        list.card_record(self.words, parts)
    }

    fn last_draw(&self, block: &[u32], gpu: u64) -> BuiltRecord {
        let draw = self.bytes() - self.stride;
        let copies = self.parts.iter().filter(|part| part.at >= draw).map(|part| RecordCopy {
            source: self.source(part).map(|copy| (copy.buffer.as_raw() as usize, copy.buffer_offset(part.address))),
            address: part.address, at: part.at - draw, len: part.len,
        });
        BuiltRecord { gpu, block: block.to_vec(), copies: copies.collect() }
    }

    fn finish(
        &mut self, end: usize, state: &mut State, native: &mut NativeState, rec: &mut PcRecorder,
        pass: &Pass<'_>, stats: &mut MeshRunStats, emit: &mut impl FnMut(&mut State, Range<usize>, RunRecords) -> Result<(), PackError>,
    ) -> Result<(), PackError> {
        let Some(mut packet) = self.first.take() else { return Ok(()) };
        if !self.words.is_empty() {
            debug_assert_eq!(self.bytes() as usize, (end - self.start) * self.stride as usize);
            packet.pass_block = if self.parts.is_empty() {
                native.pages.words(&mut native.tally, pass, self.words, 0)
                    .or_else(|_| rec.pass_rows.of(pass.list, self.words, 0))?
            } else {
                self.card_record(rec, pass.list).ok_or(PackError::Upload)?
            };
            stats.fixed_records += (end - self.start) as u64;
            stats.record_bytes += u64::from(self.bytes());
            self.words.clear();
            self.parts.clear();
            self.sources = Default::default();
        }
        state.send_pc(pass.list, pass.pc, pass.meta, false, &packet);
        emit(state, self.start..end, RunRecords { first: packet.pass_block, stride: self.stride })?;
        self.start = end;
        Ok(())
    }
}

impl State {
    pub(in crate::draw) fn pack_mesh_runs(
        &mut self, list: &HostList, pipeline: &HostPipeline, batch: &MeshBindlessBatch<'_>, batchable: bool,
        stats: &mut MeshRunStats, mut note: Option<impl FnMut(usize)>,
        mut emit: impl FnMut(&mut State, Range<usize>, RunRecords) -> Result<(), PackError>,
    ) -> Result<(), PackError> {
        let (host, pc) = self.pc_heap().ok_or(PackError::NoIdentityHeap)?;
        let meta = pipeline.pc_meta().ok_or(PackError::Record)?;
        let pass = Pass { list, pipeline, meta, host, pc, compute: false };
        let stride = meta.draw_record.ok_or(PackError::Record)?.stride_bytes.next_multiple_of(PC_CBV_ALIGNMENT_BYTES);
        let mut rec = self.pc.take().unwrap_or_default();
        rec.begin(list, pc);
        rec.point = Some(false);
        rec.producer = true;
        rec.slots.unread_words = (SIDE_SHIFT | SIDE_STRIDE) & !pass.side_words();
        let mut native = self.native.take().unwrap_or_default();
        let entered = native.enter(list, pc, rec.stamps);
        native.indirect = batch.arg_resource != 0;
        let mut point = native.points[0].take().unwrap_or_default();
        let mut words = std::mem::take(&mut self.scratch.words);
        words.clear();
        words.reserve(batch.items.len() * (stride as usize / 4));
        let mut parts = std::mem::take(&mut native.mesh_parts);
        parts.clear();
        point.heads.clear();
        rec.heads.clear();
        point.heads.reserve(meta.plan.reads.len());
        rec.heads.reserve(meta.plan.reads.len());
        point.renew(&pass);
        native.inline_cards.clear();
        native.inline_cards.reserve(meta.plan.inline_sources.len());
        let words_len = meta.pass_cbv_words.last().map_or(0, |word| word.index as usize + 1);
        if point.words.capacity() < words_len {
            point.words.reserve(words_len);
        }
        rec.words.clear();
        rec.words.reserve(words_len);
        let blocked = *pipeline.native_refusal.get_or_init(|| refusal(meta));
        let mut run = Run { first: None, start: 0, stride, words: &mut words, parts: &mut parts, sources: Default::default() };
        let mut forced = None;
        let mut was_legacy = false;
        let mut without_b3 = WithoutB3::default();
        STORES.set(meta.access_summary.writes_uav);
        let result = (|| {
            for (i, item) in batch.items.iter().enumerate() {
                let source = Producer { batch, item };
                source.install(self);
                let packed = if let Some(reason) = blocked {
                    Err(reason.into())
                } else if !entered || pipeline.uber.is_some() {
                    Err(Fallback::UnsupportedRoute.into())
                } else {
                    self.pack_point(&mut native, &mut point, &mut rec, &pass, Some(source))
                };
                let legacy = packed.is_err();
                let previous = run.first.or(forced.take());
                let is_crowded = !legacy && !run.has_room(&native.inline_cards);
                let packet = match packed {
                    Ok(packet) => packet,
                    Err(why) => {
                        run.finish(i, self, &mut native, &mut rec, &pass, stats, &mut emit)?;
                        native.tally.fell(why.reason);
                        native.tally.add(Count::LegacyPacks, 1);
                        stats.legacy += 1;
                        if let Some(note) = &mut note {
                            note(MeshRunStats::failure(why, blocked.is_some() || !entered || pipeline.uber.is_some()));
                        }
                        source.fallback(self, &mut rec, &pass);
                        self.pack_heads(&mut rec, &pass)?
                    }
                };
                let mut mask = 0;
                if let Some(first) = previous {
                    let flags = usize::from(!batchable || is_crowded) * UNBATCHABLE
                        | usize::from(legacy || was_legacy) * LEGACY;
                    mask = stats.split(&first, &packet, flags);
                    if let Some(note) = &mut note {
                        note(mask);
                    }
                    if mask != 0 && run.first.is_some() {
                        run.finish(i, self, &mut native, &mut rec, &pass, stats, &mut emit)?;
                    }
                }
                if note.is_some() {
                    without_b3.push(mask);
                }
                run.first.get_or_insert(packet);
                if !legacy {
                    run.push(&meta.plan, &point, &native.inline_cards)?;
                    if !native.inline_cards.is_empty() && crate::perf_flags::pc_material_verify() {
                        list.with_inline_check(|check| check.records.push(run.last_draw(&point.block, packet.pass_block)));
                        self.verify_native(&mut native, &point, &rec, &pass, &packet);
                        list.with_inline_check(|check| check.records.pop());
                    }
                }
                if legacy || !batchable {
                    if note.is_some() {
                        forced = Some(packet);
                    }
                    run.finish(i + 1, self, &mut native, &mut rec, &pass, stats, &mut emit)?;
                }
                was_legacy = legacy;
                rec.counts[0] += 1;
            }
            run.finish(batch.items.len(), self, &mut native, &mut rec, &pass, stats, &mut emit)
        })();
        stats.without_b3 = without_b3.runs;
        STORES.set(true);
        point.outcome = Outcome::Nothing;
        native.points[0] = Some(point);
        native.indirect = false;
        native.mesh_parts = parts;
        self.native = Some(native);
        rec.producer = false;
        self.pc = Some(rec);
        self.scratch.words = words;
        if let Err(why) = &result {
            self.pc_refused(why);
        }
        result
    }
}

#[cfg(test)]
#[test]
fn mesh_runs_split_at_changed_shared_roots() {
    let mut stats = MeshRunStats::default();
    let first = Packet { banks: [0; PcCbvBank::COUNT], inline: [0; INLINE_WORDS], pass_block: 0,
        material_va: 0, layer: 0, static_slice: 0 };
    assert_eq!(stats.split(&first, &first, 0), 0);
    for bank in 0..PcCbvBank::COUNT {
        let mut next = first;
        next.banks[bank] = 256;
        assert_ne!(stats.split(&first, &next, 0), 0);
    }
    for field in [9, 10] {
        let mut next = first;
        next.inline[field] = 1;
        assert_eq!(stats.split(&first, &next, 0), INLINE);
    }
    assert_eq!(stats.split(&first, &Packet { layer: 256, ..first }, 0), LAYER);
    assert_eq!((stats.b2, stats.inline, stats.inline_t0, stats.layer), (1, 2, 0, 1));
    assert_eq!(stats.banks, std::array::from_fn(|bank| u64::from(bank != 2)));
}

#[cfg(test)]
#[test]
fn mesh_runs_split_when_one_engine_table_id_differs() {
    let first = Packet { banks: [0; PcCbvBank::COUNT], inline: [7; INLINE_WORDS], pass_block: 0,
        material_va: 0, layer: 0, static_slice: 0 };
    for dword in 0..PC_INLINE_ID_SLOTS {
        let mut stats = MeshRunStats::default();
        let mut next = first;
        next.inline[dword] += 1;
        assert_eq!(stats.split(&first, &next, 0), INLINE_T0, "inline[{dword}]");
        assert_eq!((stats.inline_t0, stats.inline), (1, 0));
        assert_eq!(stats.split(&next, &next, 0), 0);
    }
}

#[cfg(test)]
#[test]
fn mesh_masks_keep_overlaps_and_count_runs_without_b3() {
    let mut stats = MeshRunStats::default();
    let first = Packet { banks: [0; PcCbvBank::COUNT], inline: [0; INLINE_WORDS], pass_block: 0,
        material_va: 0, layer: 0, static_slice: 0 };
    let mut next = first;
    next.banks[3] = 256;
    assert_eq!(stats.split(&first, &next, UNBATCHABLE), B3 | UNBATCHABLE);
    next.banks[1] = 512;
    next.material_va = 64;
    assert_eq!(stats.split(&first, &next, 0), B1 | B3 | MATERIAL);
    assert_eq!(stats.split(&first, &first, LEGACY | UNBATCHABLE), LEGACY | UNBATCHABLE);
    let mut replay = WithoutB3::default();
    for mask in [0, B3, 0, 0, B3 | INLINE_T0, LEGACY, LEGACY, B3] {
        replay.push(mask);
    }
    assert_eq!(replay.runs, 4);
    let mut seen = [false; MeshRunStats::DETAILS];
    for site in [Site::ProducerShort, Site::ProducerTail, Site::ProducerShortTail, Site::ProducerAlias,
                 Site::NoTitleIndex, Site::CopiedSrv, Site::NoFact] {
        let at = MeshRunStats::failure(site.into(), false);
        assert!(!std::mem::replace(&mut seen[at], true));
    }
    for reason in [Fallback::Rtas, Fallback::Pending, Fallback::NoBias] {
        for preflight in [false, true] {
            let at = MeshRunStats::failure(reason.into(), preflight);
            assert!(!std::mem::replace(&mut seen[at], true));
        }
    }
}

#[cfg(all(test, feature = "runtime-shader-compiler"))]
impl State {
    pub(in crate::draw::pc_pass) fn mesh_pack_for_test(
        &mut self, rec: &mut PcRecorder, pass: &Pass<'_>, batch: Option<&MeshBindlessBatch<'_>>,
    ) -> Vec<u32> {
        let mut native = self.native.take().unwrap_or_default();
        assert!(native.enter(pass.list, pass.pc, rec.stamps));
        let mut point = native.points[0].take().unwrap();
        point.outcome = Outcome::Nothing;
        let source = batch.map(|batch| Producer { batch, item: &batch.items[0] });
        rec.producer = batch.is_some();
        self.pack_point(&mut native, &mut point, rec, pass, source).unwrap();
        let words = point.block.clone();
        if let Some(producer) = source {
            let ((), allocations) = crate::pacing::counting::allocations(|| {
                producer.install(self);
                self.pack_point(&mut native, &mut point, rec, pass, Some(producer)).unwrap();
            });
            assert_eq!(allocations, 0);
            assert_eq!(point.block, words);
        } else {
            let slot = pass.meta.draw_record.unwrap().title_constant_slot;
            self.set_constants(false, u32::from(slot), &[777], 0);
            let packet = self.pack_point(&mut native, &mut point, rec, pass, None).unwrap();
            let start = pass.pc.records().dword_of(packet.pass_block).unwrap();
            let actual = pass.pc.records().live_words_at(start, words.len());
            assert_eq!(actual[0], 777);
            assert_eq!(&actual[1..], &words[1..]);
            self.set_constants(false, u32::from(slot), &words[..4], 0);
        }
        native.points[0] = Some(point);
        self.native = Some(native);
        rec.producer = false;
        words
    }
}

#[cfg(test)]
#[test]
fn mesh_run_records_start_and_end_on_constant_buffer_boundaries() {
    for (rows, stride) in [(4u32, 256u32), (16, 256), (17, 512), (37, 768)] {
        let (mut words, mut parts) = (Vec::new(), Vec::new());
        let mut run = Run { first: None, start: 0, stride, words: &mut words, parts: &mut parts, sources: Default::default() };
        let block = |draw: u32| (0..4 * rows).map(|word| draw << 16 | word + 1).collect::<Vec<_>>();
        for draw in 0..3u32 {
            let point = Point { block: block(draw), ..Point::default() };
            run.push(&PcPackPlan::default(), &point, &[]).unwrap();
            let card = 16 * (rows - 1);
            run.parts.push(RunPart { source: None, address: 0x1000 + u64::from(draw), at: draw * stride + card, len: 16 });
            let built = run.last_draw(&point.block, 0x40_0000);
            let parts: Vec<_> = built.copies.iter().map(|copy| (copy.address, copy.at, copy.len)).collect();
            assert_eq!(parts, [(0x1000 + u64::from(draw), card, 16)], "{rows} rows, draw {draw}");
            assert_eq!((built.gpu, built.block), (0x40_0000, point.block));
        }
        assert_eq!(run.bytes(), 3 * stride);
        let records = RunRecords { first: 0x1_0000, stride };
        for draw in 0..3 {
            assert!(records.at(draw).is_multiple_of(u64::from(PC_CBV_ALIGNMENT_BYTES)));
            let record = &run.words[(records.at(draw) - records.first) as usize / 4..][..stride as usize / 4];
            let (held, padding) = record.split_at(4 * rows as usize);
            assert_eq!(held, block(draw as u32));
            assert!(padding.iter().all(|&word| word == 0));
        }
    }
}

#[cfg(test)]
#[test]
fn mesh_runs_of_card_rows_end_before_a_whole_constant_slab() {
    let chunk = crate::host::BIND_CHUNK as usize / 4;
    let stride = 256;
    let part = || RunPart { source: None, address: 0, at: 0, len: 16 };
    for (held, is_carded, has_room) in [
        (chunk - 128, true, true), (chunk - 64, true, true), (chunk, true, false), (chunk, false, true),
    ] {
        let mut words = vec![0; held];
        let mut parts = if is_carded { vec![part()] } else { Vec::new() };
        let run = Run { first: None, start: 0, stride, words: &mut words, parts: &mut parts, sources: Default::default() };
        assert_eq!(run.has_room(&[]), has_room, "{held} words");
    }
}
