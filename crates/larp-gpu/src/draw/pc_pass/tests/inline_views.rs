use super::*;
use crate::descriptor::host::By;
use crate::pacing::counting::allocations;

const TEST: &str = "draw::pc_pass::tests::inline_views::pc_entries_bind_the_same_views_whether_or_not_the_mirror_decodes_again";
const REPEATS: u32 = 2000;
const HALVES: u32 = 34;
const RGBA8: u32 = DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32;

struct Case {
    name: &'static str,
    index: u32,
    kind: ViewKind,
    halves: bool,
}

fn case(name: &'static str, index: u32, kind: ViewKind) -> Case {
    Case { name, index, kind, halves: false }
}

pub(super) fn placed_texture(at: u64, writes: bool, handle: u64) {
    placed_texture_of(at, writes, [RGBA8; 2], handle);
}

pub(super) fn unmakeable_texture_at_an_object(at: u64, handle: u64) {
    let words = [3, 0, 0, 0, 16, 0, 16, 1 | 1 << 16, RGBA8, 1, 0, 0, 0, 0];
    crate::resource::addressed_for_paging_test(at, &words);
    placed_texture_of(at, false, [DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE.0 as u32, RGBA8], handle);
}

pub(super) fn placed_texture_of(at: u64, writes: bool, [format, read]: [u32; 2], handle: u64) {
    let flags = if writes { 4 } else { 0 };
    let resource = [3, 0, 0, 0, 16, 0, 16, 1 | 1 << 16, format, 1, 0, 0, flags, 0];
    let (lo, hi) = (at as u32, (at >> 32) as u32);
    if writes {
        let desc = [RGBA8, 4, 0, 0, 0, 0, 0, 0, 0, 0, lo, hi, 0, 0, 0, 0];
        crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &desc, handle);
    } else {
        let desc = [read, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0, lo, hi, 0, 0, 0, 0];
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &resource, &desc, handle);
    }
}

fn cases(world: &TitleWorld) -> Vec<Case> {
    let uint = Elements::Typed { format: DXGI_FORMAT_R32_UINT.0 as u32, bytes: 4 };
    let halves = Elements::Typed { format: HALVES, bytes: 4 };
    let memory = world.memory;
    let (stored, textures) = (title_buffer(2), title_buffer(3));
    let object = title_buffer(4);
    let at = |index: u32| world.handle(index);
    for (offset, first) in [(0, 10), (0x4000, RECORDS)] {
        world.buffer(at(first), false, memory + offset + 0x100, 16, uint);
        world.buffer(at(first + 1), false, memory + offset + 0x804, 4, Elements::Structured { stride: 20 });
        world.buffer(at(first + 2), false, memory + offset + 0x900, 16, Elements::Raw);
        world.buffer(at(first + 3), false, memory + offset + 0xa00, 16, halves);
        world.buffer(at(first + 4), true, stored + offset + 0x100, 16, uint);
        world.buffer(at(first + 5), true, stored + offset + 0x800, 16, Elements::Raw);
        world.buffer(at(first + 6), true, stored + offset + 0xa00, 16, halves);
        world.constants(at(first + 7), memory + offset + 0xc00, 64);
    }
    crate::resource::texture_at_address_for_test(textures, RGBA8, 0, [16, 16]);
    crate::resource::texture_at_address_for_test(textures + 0x4000, RGBA8, 4, [16, 16]);
    placed_texture(textures, false, at(20));
    placed_texture(textures + 0x4000, true, at(21));
    placed_texture(crate::mips::HANDLE | 0x100_0012, false, at(24));
    let width = TITLE_BUFFER_BYTES as u32;
    let buffer = crate::resource::addressed_for_paging_test(object, &[1, 0, 0, 0, width, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0]);
    let words = [DXGI_FORMAT_R32_UINT.0 as u32, 1, 0x1688, 0, 16, 0, 16, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null_mut(), buffer, &words, at(22));
    let texture = crate::resource::texture_at_address_for_test(title_buffer(5), RGBA8, 0, [16, 16]);
    crate::descriptor::create_srv(std::ptr::null_mut(), texture, &[RGBA8, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0], at(23));
    let half = |name, index, kind| Case { halves: true, ..case(name, index, kind) };
    let mut cases = Vec::new();
    for first in [10, RECORDS] {
        cases.extend([
            case("typed", first, ViewKind::TypedBufferUint),
            case("typed as raw", first, ViewKind::RawBuffer),
            case("structured", first + 1, ViewKind::RawBuffer),
            case("raw", first + 2, ViewKind::RawBuffer),
            half("halves", first + 3, ViewKind::TypedBufferUint),
            case("stored typed", first + 4, ViewKind::UavTypedBufferUint),
            case("stored typed as raw", first + 4, ViewKind::UavRawBuffer),
            case("stored raw", first + 5, ViewKind::UavRawBuffer),
            half("stored halves", first + 6, ViewKind::UavTypedBufferUint),
            case("constants", first + 7, ViewKind::RawBuffer),
        ]);
    }
    cases.extend([
        case("placed texture", 20, ViewKind::Tex2D),
        case("stored placed texture", 21, ViewKind::UavTex2D),
        case("buffer object", 22, ViewKind::TypedBufferUint),
        case("texture object", 23, ViewKind::Tex2D),
        case("mip handle", 24, ViewKind::Tex2D),
        case("never written", 25, ViewKind::Tex2D),
    ]);
    cases
}

#[test]
fn pc_entries_bind_the_same_views_whether_or_not_the_mirror_decodes_again() {
    let modes = [["1", "1"], ["1", "0"], ["0", "0"]].map(|[shared, verify]| {
        in_child_with(TEST, &[("LARP_PC_ZERO_ARC_VIEW", shared), ("LARP_PC_MATERIAL_VERIFY", verify)])
    });
    if let [Some(verified), Some(shared), Some(again)] = &modes {
        let bound = |log: &str| log.lines().filter(|line| line.starts_with("BOUND")).map(str::to_owned).collect::<Vec<_>>();
        for (mode, log) in [("verified", verified), ("shared", shared), ("again", again)] {
            let told = log.lines().filter(|line| ["BOUND", "ENTRY", "SKIP"].iter().any(|tag| line.starts_with(tag)));
            told.for_each(|line| println!("{mode} {line}"));
        }
        assert_eq!(bound(shared), bound(again));
        assert_eq!(bound(shared), bound(verified));
        assert!(shared.contains("SKIP SM 6.6") || !bound(shared).is_empty());
        return;
    }
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let cases = cases(&world);
    let (heap, pc) = world.heap.host().map(|heap| (heap, heap.identity().unwrap())).unwrap();
    let pipeline = compute_pipeline(CS);
    let meta = pipeline.pc_meta().unwrap();
    let list = host.new_list().unwrap();
    let mut state = state_over(&world);
    let pass = Pass { list: &list, host: heap, pc, pipeline: &pipeline, meta, compute: true };
    let mut recorder = PcRecorder::default();
    recorder.begin(&list, pc);
    let source = PcBindingSourceDesc::RtasPositionPool;
    for case in &cases {
        let titled = case.index < RECORDS;
        let head = Head {
            record: identity_of(record_at(&world, case.index)),
            past_index: if titled { case.index + 1 } else { 0 },
            ..Head::default()
        };
        let mut binding = meta.bindings[0].clone();
        (binding.key.shape, binding.key.comp_type) =
            if case.halves { (PcResourceShape::BufferTyped, PcComponentType::U32) } else { (PcResourceShape::BufferRaw, PcComponentType::None) };
        let mut entry = |recorder: &mut PcRecorder| {
            recorder.stamps.views += 1;
            recorder.needs = 0;
            state.pc_entry(recorder, &pass, head, case.kind, &binding, source, RawReadPolicy::default()).unwrap()
        };
        let reused = recorder.work[ZERO_ARC_MIRROR_REUSE];
        let bound = entry(&mut recorder);
        let (named, generation) = head.words();
        let whole = crate::descriptor::lifetime(named, generation) == crate::descriptor::Lifetime::Record;
        let shares = crate::perf_flags::pc_zero_arc_view() && titled && case.kind.is_uav() && whole;
        assert_eq!(recorder.work[ZERO_ARC_MIRROR_REUSE] - reused, u64::from(shares), "{}", case.name);
        println!(
            "BOUND {} titled={titled} id={} bias={} bytes={} stride={} word={:#x} valid={} needs={}",
            case.name, bound.id, bound.raw_bias, bound.byte_length, bound.stride, bound.word, bound.valid, recorder.needs
        );
        let own_slots = !titled || case.halves;
        let repeats = if own_slots { 1024 } else { REPEATS };
        let again = entry(&mut recorder);
        assert!(own_slots || (again.id, again.raw_bias, again.byte_length) == (bound.id, bound.raw_bias, bound.byte_length));
        let start = std::time::Instant::now();
        let ((), entries) = allocations(|| (0..repeats).for_each(|_| { std::hint::black_box(entry(&mut recorder)); }));
        let spent = start.elapsed().as_nanos() / u128::from(repeats);
        let mirrors = titled.then(|| {
            let handle = world.handle(case.index);
            allocations(|| (0..REPEATS).for_each(|_| { std::hint::black_box(heap.mirror_by(case.index, handle, By::Draw)); })).1
        });
        println!("ENTRY {} titled={titled} ns={spent} repeats={repeats} allocations={entries} mirror_allocations={mirrors:?}", case.name);
        let growing_logs = case.kind.is_uav() || ["constants", "mip handle"].contains(&case.name);
        let most = if growing_logs { u64::from(REPEATS) / 100 } else { 0 };
        assert!(own_slots || entries <= most, "{} allocated {entries}", case.name);
        assert!(mirrors.unwrap_or(0) <= most, "{}'s mirror allocated", case.name);
    }
    let [views, reuses, mismatches] = [ZERO_ARC_VIEW, ZERO_ARC_MIRROR_REUSE, ZERO_ARC_MISMATCH].map(|count| recorder.work[count]);
    println!("ENTRY totals views={views} reuses={reuses} mismatches={mismatches}");
    assert_eq!(mismatches, 0);
    assert!(views >= 8 * u64::from(REPEATS));
    assert_eq!(reuses != 0, crate::perf_flags::pc_zero_arc_view());
    list.close();
    drop(recorder);
    drop(state);
    assert_eq!(host.log_messages(), None);
    log_pc_counts();
}

#[test]
fn pc_open_textures_are_kept_only_for_views_the_list_cannot_name() {
    if relay(in_child("draw::pc_pass::tests::inline_views::pc_open_textures_are_kept_only_for_views_the_list_cannot_name")) {
        return;
    }
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    if !admitted(host) {
        return;
    }
    crate::shader_replace::open().unwrap();
    let mut cases = cases(&world);
    let object = |resource: usize, flags: u32| {
        let at = title_buffer(resource);
        let words = [3, 0, 0, 0, 16, 0, 16, 1 | 1 << 16, RGBA8, 1, 0, 0, flags, 0];
        (at, crate::resource::addressed_for_paging_test(at, &words))
    };
    let (filled, _) = object(6, 0);
    placed_texture(filled, false, world.handle(26));
    let (_, stored) = object(7, 4);
    let words = [RGBA8, 4, 0, 0, 0, 0, 0, 0, 0, 0];
    crate::descriptor::create_uav(std::ptr::null_mut(), stored, std::ptr::null_mut(), &words, world.handle(27));
    unmakeable_texture_at_an_object(title_buffer(8), world.handle(28));
    cases.extend([
        case("placed at a texture object", 26, ViewKind::Tex2D),
        case("stored texture object", 27, ViewKind::UavTex2D),
        case("placed where no texture can be made", 28, ViewKind::Tex2D),
    ]);
    let (heap, pc) = world.heap.host().map(|heap| (heap, heap.identity().unwrap())).unwrap();
    let pipeline = compute_pipeline(CS);
    let meta = pipeline.pc_meta().unwrap();
    let mut told = Vec::new();
    for case in &cases {
        let list = host.new_list().unwrap();
        let mut state = state_over(&world);
        let pass = Pass { list: &list, host: heap, pc, pipeline: &pipeline, meta, compute: true };
        let mut recorder = PcRecorder::default();
        recorder.begin(&list, pc);
        let head = Head {
            record: identity_of(record_at(&world, case.index)),
            past_index: if case.index < RECORDS { case.index + 1 } else { 0 },
            ..Head::default()
        };
        let source = PcBindingSourceDesc::RtasPositionPool;
        let registry = head.resolve().is_some_and(|view| crate::texevents::takes(&view));
        assert_eq!(registry, ["placed texture", "mip handle"].contains(&case.name), "{}", case.name);
        state.pc_entry(&mut recorder, &pass, head, case.kind, &meta.bindings[0], source, RawReadPolicy::default()).unwrap();
        let (open, textures) = list.texture_touch_for_test();
        println!("TOUCH {} open={open} textures={textures:?}", case.name);
        told.push((case.name, open, textures));
        list.close();
    }
    for kind in [crate::queues::SEND_EVENT_TEXTURES, crate::queues::SEND_MIP_HANDLES] {
        assert!(!crate::host::send_can_narrow(kind), "send {kind} must wait for every flight to exempt the registry's views");
    }
    for (name, open, textures) in told {
        let expected = match name {
            "placed at a texture object" | "texture object" => (false, vec![false]),
            "stored texture object" => (false, vec![true]),
            "stored placed texture" | "placed where no texture can be made" => (true, vec![]),
            _ => (false, vec![]),
        };
        assert_eq!((open, textures), expected, "{name}");
    }
}
