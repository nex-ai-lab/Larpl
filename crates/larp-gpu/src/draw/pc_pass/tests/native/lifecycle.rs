use super::*;
use super::settle::fact_of;
use super::shared::with_moving_root;
use super::super::super::native::PointHolds;
use super::shared::{RESCUES, overwrite_other};
use crate::descriptor::{EXACT_RAW_RECORD, RING_RAW_RECORD, raw_record_words, retire_ring_descriptors};
use std::sync::atomic::AtomicU64;

const LISTS_AT: u64 = 0xe000;
const LIST_STEP: u64 = 0x100;
const LIST_BYTES: u64 = PICKED_WORD + 16;
const OUT_WORDS: u32 = 9;
const ROOTS_AT: [u64; 2] = [0x200, 0x300];
const ROOT_READS: [u32; 2] = [0x8181_0001, 0x8282_0001];
const VECTOR_PS: &[u8] = include_bytes!("../../../../../../larp-shader/tests/pc-fixtures/material-vector-ps.dxbc");

fn list_words(nth: usize) -> [u32; 4] {
    std::array::from_fn(|at| 0x9100_0001 + ((nth as u32) << 8) + ((at as u32) << 4))
}

struct Lifecycle {
    rig: Rig,
    list: HostList,
    state: Box<State>,
    location: PcBindingLocation,
    page: AtomicU64,
    list_record: Record,
    out: usize,
}

impl Lifecycle {
    fn new() -> Option<Self> {
        let mut rig = Rig::with_fed(TITLE_BUFFER_BYTES, |fed| {
            write_fed(fed);
            for nth in 0..5 {
                write_title(fed + LISTS_AT + LIST_STEP * nth as u64 + PICKED_WORD, &list_words(nth));
            }
        }, VECTOR_PS, OUT_WORDS)?;
        for (at, word) in ROOTS_AT.into_iter().zip(ROOT_READS) {
            write_title(rig.world.memory + at, &[!word, 0, !word, word]);
        }
        let mut pipeline = graphics_pipeline(VECTOR_PS);
        let read = read_at(&pipeline, MATERIAL as u8, 1) as u32;
        let meta = Arc::make_mut(pipeline.pc_meta.as_mut().unwrap());
        let at = (0..meta.bindings.len())
            .find(|&at| meta.plan.binding_reads[at] == read && meta.bindings[at].metadata.byte_length.is_some())
            .unwrap();
        meta.plan.raw_srv_zero_tail[at] = true;
        meta.plan.raw_srv_min[at] = 0;
        let location = meta.bindings[at].location;
        rig.pipeline = with_moving_root(
            pipeline, (PcBindingSourceDesc::RootDescriptor { slot: 2, is_uav: false }, Some(ViewKind::RawBuffer)),
        );
        BOUND.set(Some(rig.pipeline));
        let (list, state) = rig.list();
        Some(Self { rig, list, state, location, page: AtomicU64::new(0), list_record: Record([0; 8]), out: 0 })
    }

    fn name_list(&mut self, nth: usize, ring: bool) -> u32 {
        let pc = self.rig.identity();
        let address = self.rig.fed + LISTS_AT + LIST_STEP * nth as u64;
        let copy = crate::heapfeed::copy_holding(address, LIST_BYTES).unwrap();
        let (id, bias, tag) = if ring {
            pc.exact_raw_for_page(copy, address, LIST_BYTES, &self.page).unwrap()
        } else {
            pc.exact_raw_record_with_cap(copy, address, LIST_BYTES, 1).unwrap()
        };
        let kind = if ring { RING_RAW_RECORD } else { EXACT_RAW_RECORD };
        let place = PASS_RING + 3 + nth as u32;
        self.rig.world.buffer(self.rig.world.handle(place), false, address, LIST_BYTES as u32 / 4, UINT);
        let mut record = record_at(&self.rig.world, place);
        record.0[3..].copy_from_slice(&raw_record_words(id, bias, copy.id(), tag, kind, pc.raw_identity()).unwrap());
        self.list_record = record;
        id
    }

    fn turn_page(&self, ends_lists: bool) {
        if ends_lists {
            self.rig.identity().retire_page_raw(self.page.swap(0, Ordering::AcqRel));
        }
        retire_ring_descriptors(0);
    }

    fn draw(&mut self, material: bool, out: Option<(usize, usize)>) -> u32 {
        if let Some((out, _)) = out {
            self.out = out;
        }
        let unread = From::Held(Record([0; 8]));
        let views = Views {
            raw: unread, typed: From::Index(UNFED), strided: From::Held(self.list_record), ..self.rig.views(0, self.out)
        };
        let [pass, lists] = Rig::tables(&views);
        let tables = [material.then_some((0, &lists[..])), out.map(|_| (1, &pass[..])), None, None];
        if material || out.is_some() {
            let answer = self.rig.title.flush(&self.rig.world, &mut self.state, false, tables, Runs::default());
            assert_ne!(answer, REFUSED);
        }
        if let Some((_, root)) = out {
            self.state.set_view(false, 2, self.rig.world.memory + ROOTS_AT[root], 16);
        }
        assert!(self.state.bind(&self.list, self.rig.pipeline, false));
        if out.is_some() {
            unsafe { self.list.list().DrawInstanced(3, 1, 0, 0) };
        }
        self.state.native_id_for_test(false, self.location)
    }

    fn rescues(&self) -> Vec<u64> {
        counted(&self.state, &RESCUES)
    }

    fn holds(&self) -> PointHolds {
        self.state.native_point_holds(false)
    }

    fn typed_generation(&self) -> u64 {
        self.state.native_point_generations(false).unwrap().1[read_at(self.rig.pipeline, 0, 0)]
    }
}

#[test]
fn pc_native_one_packet_keeps_slot_generations_ring_lists_and_held_copies_in_step() {
    let test = "draw::pc_pass::tests::native::lifecycle::pc_native_one_packet_keeps_slot_generations_ring_lists_and_held_copies_in_step";
    if relayed(test, &[&VERIFIED, &STAGED]) {
        return;
    }
    let Some(mut life) = Lifecycle::new() else { return };
    let ring_now = || Some(crate::descriptor::ring_upload_revision());

    let first = life.name_list(0, true);
    assert_eq!(life.draw(true, Some((0, 0))), first);
    let typed_generation = life.typed_generation();
    assert_ne!(typed_generation, u64::MAX);
    assert_eq!(life.rescues(), [0; 7]);
    assert_eq!(life.holds(), PointHolds { ring_revision: ring_now(), exact_tables: vec![first], loose: 1 });

    overwrite_other(&life.rig);
    life.turn_page(false);
    assert_ne!(life.holds().ring_revision, ring_now());
    assert_eq!(life.draw(false, None), first);
    assert_eq!(life.rescues(), [1, 0, 0, 0, 1, 0, 0]);
    assert_eq!(life.holds(), PointHolds { ring_revision: ring_now(), exact_tables: vec![first], loose: 1 });

    overwrite_other(&life.rig);
    life.turn_page(false);
    assert_eq!(life.draw(false, Some((1, 1))), first);
    assert_eq!(life.rescues(), [1, 1, 0, 0, 1, 1, 0]);
    assert_eq!(counted(&life.state, &[Count::PartialWithLooseReuses]), [1]);
    assert_eq!(life.holds(), PointHolds { ring_revision: ring_now(), exact_tables: vec![first], loose: 1 });
    assert_eq!((reasons(&life.state), checks(&life.state)), (vec![], checked(3)));

    life.turn_page(true);
    life.draw(false, None);
    assert_eq!(reasons(&life.state), [(Fallback::OwnerChanged, 1)], "a packet over an ended list is not reused");
    assert_eq!((life.rescues(), checks(&life.state)), (vec![1, 1, 0, 0, 1, 1, 0], checked(3)));

    let second = life.name_list(1, true);
    assert_eq!(life.draw(true, Some((2, 0))), second);
    assert_eq!(life.holds(), PointHolds { ring_revision: ring_now(), exact_tables: vec![second], loose: 1 });

    let stable = life.name_list(2, false);
    assert_eq!(life.draw(true, None), stable);
    assert_eq!(life.rescues(), [1, 2, 0, 0, 1, 1, 0]);
    life.turn_page(true);
    assert_eq!(life.draw(false, None), stable);
    assert_eq!(life.rescues(), [2, 2, 0, 0, 1, 1, 0]);
    assert_eq!(life.holds(), PointHolds { ring_revision: None, exact_tables: vec![stable], loose: 1 });

    let kept = life.list_record;
    let evicting = life.name_list(3, false);
    assert_ne!(evicting, stable);
    assert!(!life.rig.identity().shows_raw_record(stable, kept.0[6]));
    overwrite_other(&life.rig);
    assert_eq!(life.draw(false, None), stable);
    assert_eq!(life.rescues(), [3, 2, 0, 0, 2, 1, 0]);
    assert_eq!(checks(&life.state), checked(7), "the held copy vouches for the view its record no longer names");
    assert_eq!(life.draw(false, Some((3, 1))), stable);

    let third = life.name_list(4, true);
    assert_eq!(life.draw(true, None), third);
    assert_eq!(life.rescues(), [3, 4, 0, 0, 2, 1, 0]);
    assert_eq!(life.holds(), PointHolds { ring_revision: ring_now(), exact_tables: vec![third], loose: 1 });
    assert_eq!(life.draw(false, Some((4, 0))), third);
    life.turn_page(true);
    life.draw(false, None);
    assert_eq!(reasons(&life.state), [(Fallback::OwnerChanged, 2)], "a list named by a partial refresh ends its packet too");

    let last = life.name_list(0, true);
    assert_eq!(life.draw(true, Some((5, 1))), last);
    let typed = life.rig.fed + TYPED_AT[1];
    life.rig.world.buffer(life.rig.world.handle(UNFED), false, typed, 16, UINT);
    assert!(fact_of(&life.rig, UNFED).is_some());
    assert_eq!(life.draw(false, None), last);
    assert_eq!(life.rescues(), [3, 5, 1, 0, 2, 1, 1]);
    assert_ne!(life.typed_generation(), typed_generation);
    assert_eq!(checks(&life.state), checked(12));

    let Lifecycle { rig, list, state, .. } = life;
    rig.run(list, state);
    let words = |list: usize, root: usize| {
        let [first, rest @ ..] = list_words(list);
        let mut row = vec![TYPED_WORDS[1] + 1, first, BLOCKS[0], ROOT_READS[root], EnginePass::DIRECT, EnginePass::BYTES];
        row.extend(rest);
        row
    };
    let places: Vec<_> = (0..6).map(|out| (out_at(rig.fed, out), OUT_WORDS as usize)).collect();
    let expected = [(0, 0), (0, 1), (1, 0), (2, 1), (4, 0), (0, 1)].map(|(list, root)| words(list, root));
    assert_eq!(stored(crate::host::host().unwrap(), &places), expected, "the typed slot was written over before the list ran");
}
