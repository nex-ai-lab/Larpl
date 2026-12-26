use super::super::inline_views::placed_texture;
use super::shared::texture_pipeline;
use super::*;
use crate::draw::pc_pass::verify::{LiveWords, fields};
use crate::pc_bindless::placed::PlacedCell;
use larp_shader_abi::emit::roots::USER_WINDOW_NIGHT;
use larp_shader_abi::emit::rr::{RR_GLASS_GATE_SLOT, RR_REFLECTION_GATE_SLOT, RR_WATER_GATE_SLOT};
use larp_shader_abi::emit::sites::sun_shadows_abi::{RR_ON, USER_SUN_RR, USER_SUN_SEED};

const RGBA8: u32 = DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32;
const PLACED: usize = 1;

fn placed_scene() -> Option<(Rig, u64)> {
    let mut rig = Rig::new()?;
    let address = title_buffer(4);
    crate::resource::addressed_for_paging_test(address, &[3, 0, 0, 0, 16, 0, 16, 1 | 1 << 16, RGBA8, 1, 0, 0, 0, 0]);
    placed_texture(address, false, rig.world.handle(TYPED[PLACED]));
    rig.pipeline = texture_pipeline(graphics_pipeline(MATERIAL_PS), MATERIAL as u8, 0, ViewKind::Tex2D);
    BOUND.set(Some(rig.pipeline));
    Some((rig, address))
}

fn drawn_with(rig: &mut Rig, list: &HostList, state: &mut State, how: Break, step: usize) -> [u64; 4] {
    let counts = [Count::RasterAdmitted, Count::VerifyChecked, Count::VerifyMismatches, Count::VerifyRaced];
    let before = counted(state, &counts);
    BREAK.set(how);
    rig.draw(list, state, &rig.stepped(PLACED, step, step));
    BREAK.set(Break::None);
    let after = counted(state, &counts);
    std::array::from_fn(|at| after[at] - before[at])
}

#[test]
fn pc_native_placed_texture_that_moves_after_admission_still_verifies() {
    let test = "draw::pc_pass::tests::native::admission::pc_native_placed_texture_that_moves_after_admission_still_verifies";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    let Some((mut rig, address)) = placed_scene() else { return };
    let (list, mut state) = rig.list();
    assert_eq!(drawn_with(&mut rig, &list, &mut state, Break::None, 0), [1, 1, 0, 0]);
    let before = PlacedCell::at(address).stamp();
    let moved = Break::PlacedAfterAdmission(Placed::Moved, address);
    assert_eq!(drawn_with(&mut rig, &list, &mut state, moved, 1), [1, 1, 0, 1]);
    assert_ne!(PlacedCell::at(address).stamp(), before, "the texture moved while the draw was packed");
    assert_eq!(fields(), [("view_epoch_moved", 1)].into());
    list.close();
    println!("PASS SM 6.6 native placed texture that moves after admission");
}

#[test]
fn pc_native_placed_texture_that_moves_during_its_check_is_raced() {
    let test = "draw::pc_pass::tests::native::admission::pc_native_placed_texture_that_moves_during_its_check_is_raced";
    if let Some(log) = in_child_with(test, &VERIFIED) {
        let told = format!("view_epoch_moved {{ descriptor: {}, admitted (epoch, cell): (", TYPED[PLACED]);
        for part in [told.as_str(), "list=", "admitted_after_submits=[", "checked_after_submits=["] {
            assert!(log.contains("SKIP SM 6.6") || log.contains(part), "{part}: {log}");
        }
        relay(Some(log));
        return;
    }
    let Some((mut rig, address)) = placed_scene() else { return };
    let (list, mut state) = rig.list();
    assert_eq!(drawn_with(&mut rig, &list, &mut state, Break::None, 0), [1, 1, 0, 0]);
    let before = PlacedCell::at(address).stamp();
    assert_eq!(drawn_with(&mut rig, &list, &mut state, Break::PlacedMovedDuringCheck(address), 1), [1, 1, 0, 1]);
    assert_ne!(PlacedCell::at(address).stamp(), before, "the texture moved while the draw was checked");
    assert_eq!(fields(), [("view_epoch_moved", 1)].into());
    list.close();
    println!("PASS SM 6.6 native placed texture that moves during its check");
}

#[test]
fn pc_native_placed_slot_remade_after_admission_is_raced_every_time() {
    let test = "draw::pc_pass::tests::native::admission::pc_native_placed_slot_remade_after_admission_is_raced_every_time";
    if let Some(log) = in_child_with(test, &VERIFIED) {
        let told = format!("view_epoch_replaced {{ descriptor: {}, admitted (epoch, cell): (", TYPED[PLACED]);
        for part in [told.as_str(), "list=", "admitted_after_submits=[", "checked_after_submits=["] {
            assert!(log.contains(part), "{part}: {log}");
        }
        relay(Some(log));
        return;
    }
    let Some((mut rig, address)) = placed_scene() else { return };
    let (list, mut state) = rig.list();
    assert_eq!(drawn_with(&mut rig, &list, &mut state, Break::None, 0), [1, 1, 0, 0]);
    let host = rig.world.heap.host().unwrap();
    let texture = host.kept_by(TYPED[PLACED]).expect("the slot shows the texture");
    let remade = Break::PlacedAfterAdmission(Placed::Remade, address);
    for step in 1..=8 {
        assert_eq!(drawn_with(&mut rig, &list, &mut state, remade, step), [1, 1, 0, 1], "republish {step}");
        assert_eq!(fields(), [("view_epoch_replaced", step as u64)].into());
    }
    assert!(list.names(&texture) && host_texture(&rig) == texture, "the list holds what both publications show");
    assert_eq!(drawn_with(&mut rig, &list, &mut state, Break::None, 9), [1, 1, 0, 0]);
    list.close();
    println!("PASS SM 6.6 native placed slot remade after admission");
}

fn host_texture(rig: &Rig) -> windows::Win32::Graphics::Direct3D12::ID3D12Resource {
    rig.world.heap.host().unwrap().kept_by(TYPED[PLACED]).unwrap()
}

#[test]
fn pc_native_placed_slot_lost_after_admission_is_a_mismatch_without_its_publication() {
    let test = "draw::pc_pass::tests::native::admission::pc_native_placed_slot_lost_after_admission_is_a_mismatch_without_its_publication";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    let Some((mut rig, address)) = placed_scene() else { return };
    let (list, mut state) = rig.list();
    assert_eq!(drawn_with(&mut rig, &list, &mut state, Break::None, 0), [1, 1, 0, 0]);
    let lost = Break::PlacedAfterAdmission(Placed::Lost, address);
    assert_eq!(drawn_with(&mut rig, &list, &mut state, lost, 1), [1, 1, 1, 0]);
    assert_eq!(fields(), [("view_missing", 1)].into(), "nothing else tells a view that is no longer published");
    list.close();
    println!("PASS SM 6.6 native placed slot lost after admission");
}

fn withdrawn_view_is_raced(test: &str, how: Break) {
    let name = format!("draw::pc_pass::tests::native::admission::{test}");
    if let Some(log) = in_child_with(&name, &VERIFIED) {
        let told = format!("view_withdrawn {{ descriptor: {}, admitted record: ", TYPED[PLACED]);
        for part in [told.as_str(), "list=", "admitted_after_submits=[", "checked_after_submits=["] {
            assert!(log.contains("SKIP SM 6.6") || log.contains(part), "{part}: {log}");
        }
        relay(Some(log));
        return;
    }
    let Some((mut rig, address)) = placed_scene() else { return };
    let (list, mut state) = rig.list();
    assert_eq!(drawn_with(&mut rig, &list, &mut state, Break::None, 0), [1, 1, 0, 0]);
    let before = PlacedCell::at(address).stamp();
    assert_eq!(drawn_with(&mut rig, &list, &mut state, how, 1), [1, 1, 0, 1]);
    assert_eq!(fields(), [("view_withdrawn", 1)].into());
    assert_eq!(PlacedCell::at(address).stamp(), before, "the texture itself never moved");
    assert!(rig.world.heap.host().unwrap().placed_fresh(TYPED[PLACED], address), "the slot still shows it");
    list.close();
    println!("PASS SM 6.6 {test}");
}

#[test]
fn pc_native_view_withdrawn_after_admission_is_raced() {
    withdrawn_view_is_raced("pc_native_view_withdrawn_after_admission_is_raced", Break::WithdrawnAfterAdmission(TYPED[PLACED]));
}

#[test]
fn pc_native_view_withdrawn_during_its_check_is_raced() {
    withdrawn_view_is_raced("pc_native_view_withdrawn_during_its_check_is_raced", Break::WithdrawnDuringCheck(TYPED[PLACED]));
}

#[test]
fn pc_native_placed_texture_admitted_stale_is_a_verify_mismatch() {
    let test = "draw::pc_pass::tests::native::admission::pc_native_placed_texture_admitted_stale_is_a_verify_mismatch";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    let Some((mut rig, address)) = placed_scene() else { return };
    let (list, mut state) = rig.list();
    assert_eq!(drawn_with(&mut rig, &list, &mut state, Break::None, 0), [1, 1, 0, 0]);
    assert_eq!(drawn_with(&mut rig, &list, &mut state, Break::PlacedMovedBeforeAdmission(address), 1), [0, 0, 0, 0]);
    assert_eq!(drawn_with(&mut rig, &list, &mut state, Break::None, 2), [1, 1, 0, 0]);
    assert_eq!(fields(), [].into());
    assert_eq!(drawn_with(&mut rig, &list, &mut state, Break::AdmitStalePlaced(address), 3), [1, 1, 1, 0]);
    assert_eq!(fields(), [("view_epoch_stale", 1), ("view_mirrored", 1)].into());
    list.close();
    println!("PASS SM 6.6 native placed texture admitted stale");
}

#[test]
fn pc_native_live_pass_words_verify_against_their_emission() {
    let test = "draw::pc_pass::tests::native::admission::pc_native_live_pass_words_verify_against_their_emission";
    if relayed(test, &[&VERIFIED]) {
        return;
    }
    let Some((mut scene, _, inputs)) = compute_scene() else { return };
    let mut pipeline = compute_pipeline(CS);
    let meta = Arc::make_mut(pipeline.pc_meta.as_mut().unwrap());
    let last = *meta.pass_cbv_words.last().unwrap();
    let live = [(USER_SUN_RR, 0), (USER_WINDOW_NIGHT, 0), (USER_SUN_SEED, 0)];
    for (at, (kind, slot)) in live.into_iter().enumerate() {
        let index = last.index + 1 + at as u32;
        meta.pass_cbv_words.push(PcPassCbvWordDesc { index, slot, root_kind: PcPassCbvWordKind::Other(kind), dword: 0, ..last });
    }
    let pipeline: &'static HostPipeline = Box::leak(Box::new(pipeline));
    BOUND.set(Some(pipeline));
    let words = |state: &State| {
        let words = &state.pc.as_deref().unwrap().words;
        <[u32; 3]>::try_from(&words[words.len() - 3..]).unwrap()
    };
    let (list, mut state) = scene.list();
    let mut places = Vec::new();
    for (step, how, mismatches) in [
        (0, Break::None, 0),
        (1, Break::LiveWordsMovedAfterEmission, 0),
        (2, Break::WrongPassWord, 1),
        (3, Break::None, 0),
    ] {
        let seed = state.seed_word();
        let night = crate::WINDOW_NIGHT.load(std::sync::atomic::Ordering::Relaxed);
        let (entries, out) = compute_entries(&scene, &inputs[0], step);
        let runs = Runs { constants: (1, &PICKED), ..Runs::default() };
        let before = checks(&state);
        BREAK.set(how);
        scene.dispatch(&list, &mut state, pipeline, (2, &entries), runs);
        BREAK.set(Break::None);
        let after = checks(&state);
        assert_eq!([after[0] - before[0], after[1] - before[1]], [1, mismatches], "{how:?}");
        assert_eq!(state.native_tally().of(Count::VerifyRaced), u64::from(step >= 1), "{how:?}");
        let gate = if step < 2 { 0 } else { RR_ON };
        assert_eq!(words(&state), [gate, night, seed ^ u32::from(how == Break::WrongPassWord)], "{how:?}");
        places.push((out, RESULTS));
    }
    assert!(reasons(&state).is_empty());
    assert_eq!(fields(), [("pass_words", 1), ("pass_words_raced", 2)].into());
    let now = LiveWords::now(77);
    for slot in 0..=RR_WATER_GATE_SLOT + 1 {
        let wanted = crate::rr_sun::word(USER_SUN_RR, slot, None, 0);
        let paned = matches!(slot, RR_GLASS_GATE_SLOT | RR_WATER_GATE_SLOT);
        assert_eq!(now.word(USER_SUN_RR, slot), wanted.filter(|_| !paned));
    }
    assert_ne!(now.word(USER_SUN_RR, 0), now.word(USER_SUN_RR, RR_REFLECTION_GATE_SLOT));
    assert_eq!((now.word(USER_SUN_SEED, 0), now.word(USER_SUN_SEED + 1, 0)), (Some(77), None));
    scene.run(list, state);
    assert_eq!(stored(crate::host::host().unwrap(), &places), vec![inputs[0].expected().to_vec(); 4]);
    println!("PASS SM 6.6 native live pass words");
}
