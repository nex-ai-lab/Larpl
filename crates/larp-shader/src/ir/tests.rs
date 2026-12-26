//! The tiled cascade shadow programs' three cases (tiled cascade shadow test cases),
//! as small programs of GFX10 words: an early-out through a far jump, scalar phis that only pass
//! one value on, and a scalar pair parked in lanes that hold other scalars elsewhere.

use super::*;

const S_ENDPGM: u32 = 0xBF81_0000;

/// The IR of `words` (a wave64 program that ends with `s_endpgm`).
fn built(words: &[u32]) -> Program {
    built_on(words, true)
}

fn built_on(words: &[u32], wave64: bool) -> Program {
    let mut words = words.to_vec();
    words.push(S_ENDPGM);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    build(&code, wave64, 16).expect("ir::build")
}

fn branches_named(p: &Program, name: &str) -> usize {
    p.blocks
        .iter()
        .filter(|b| b.insts.last().is_some_and(|i| i.name() == name))
        .count()
}

/// A program that leaves early when no lane is below s0, as the console's compiler does when
/// the end of the program is too far for a branch: `s_cbranch_execnz` over a far jump to the
/// end. `extra` are words that go into the far jump's block before it, and `work_at_end` puts an
/// instruction between the jump's target and the end of the program. After it a store that
/// every lane that is still running makes.
fn far_early_out(extra: &[u32], work_at_end: bool) -> Program {
    let rest = [
        0x7E02_0281, // v_mov_b32 v1, 1
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 1 << 8 | 2, // buffer_store_dword v1, v2, s[8:11], 0 offen
    ];
    let jump = [
        0xBE8E_1F00, // s_getpc_b64 s[14:15]
        0x800E_FF0E,
        4 * (4 + rest.len() as u32), // s_add_u32 s14, s14, the way to the end
        0x820F_800F,                 // s_addc_u32 s15, s15, 0
        0xBE80_200E,                 // s_setpc_b64 s[14:15]
    ];
    let mut words = vec![
        0x7D88_0000,                                     // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A,                                     // s_and_saveexec_b64 s[12:13], vcc
        0xBF89_0000 | (extra.len() + jump.len()) as u32, // s_cbranch_execnz over the jump
    ];
    words.extend_from_slice(extra);
    words.extend_from_slice(&jump);
    words.extend_from_slice(&rest);
    if work_at_end {
        words.push(0x7E06_0281); // v_mov_b32 v3, 1
    }
    built(&words)
}

#[test]
fn a_panic_under_with_gone_puts_the_flag_back() {
    let caught = std::panic::catch_unwind(|| with_gone(true, || panic!("inside with_gone")));
    assert!(caught.is_err());
    assert!(!gone_on());
}

#[test]
fn a_far_early_out_is_left_out_by_both_stripped_forms() {
    let p = far_early_out(&[], false);
    assert_eq!(branches_named(&p, "s_cbranch_execnz"), 1);
    let store = |p: &Program| {
        p.blocks
            .iter()
            .position(|b| b.insts.iter().any(|i| i.name() == "buffer_store_dword"))
            .expect("the store")
    };
    for gone in [false, true] {
        let forms = with_gone(gone, || {
            [
                ("early-outs", without_early_outs(&p)),
                ("skips", without_skips(&p, false)),
                ("deep", without_skips(&p, true)),
            ]
        });
        for (name, form) in forms {
            let form = form
                .unwrap_or_else(|| panic!("without {name}, gone {gone}: the far early-out stays"));
            if gone {
                // The mark stays, and `left` sees the early-out and the code behind it.
                assert_eq!(
                    branches_named(&form, "s_cbranch_execnz"),
                    1,
                    "without {name}, gone {gone}"
                );
                let sites = left(&form);
                assert_eq!(sites.len(), 1, "without {name}, gone {gone}");
                let site = &sites[0];
                assert!(site.ends, "without {name}, gone {gone}");
                assert!(site.region[store(&form)], "without {name}, gone {gone}");
                let end = form
                    .blocks
                    .iter()
                    .position(|b| b.exit == Exit::End)
                    .expect("the end");
                assert!(!site.region[end], "without {name}, gone {gone}");
            } else {
                // Without the marks the far jump's branch goes, as before.
                assert_eq!(
                    branches_named(&form, "s_cbranch_execnz"),
                    0,
                    "without {name}, gone {gone}"
                );
                assert!(left(&form).is_empty(), "without {name}, gone {gone}");
            }
        }
    }
}

/// [`far_early_out`], with the words between the far jump and the end (instead of the
/// default store) given by `rest`: a load, a loop, a store.
fn far_early_out_over(rest: &[u32]) -> Program {
    let jump = [
        0xBE8E_1F00,                 // s_getpc_b64 s[14:15]
        0x800E_FF0E,
        4 * (4 + rest.len() as u32), // s_add_u32 s14, s14, the way to the end
        0x820F_800F,                 // s_addc_u32 s15, s15, 0
        0xBE80_200E,                 // s_setpc_b64 s[14:15]
    ];
    let mut words = vec![
        0x7D88_0000,                                    // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A,                                    // s_and_saveexec_b64 s[12:13], vcc
        0xBF89_0000 | jump.len() as u32,                // s_cbranch_execnz over the jump
    ];
    words.extend_from_slice(&jump);
    words.extend_from_slice(rest);
    built(&words)
}

/// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0` (soffset = null).
const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), 125 << 25]
}

/// The store of [`far_early_out`]'s rest.
const STORE: [u32; 4] = [
    0x7E02_0281, // v_mov_b32 v1, 1
    0x3404_0082, // v_lshlrev_b32 v2, 2, v0
    0x38 << 26 | 0x1C << 18 | 1 << 12,
    0x80 << 24 | 2 << 16 | 1 << 8 | 2, // buffer_store_dword v1, v2, s[8:11], 0 offen
];

/// A far early-out whose region loads SMEM and loops on a counter: a wave with no lane
/// left leaves the loop at its test (`ways`), so the branch may stay left out.
fn far_early_out_over_a_counted_loop() -> Program {
    let mut rest = Vec::new();
    rest.extend_from_slice(&s_load_dwordx4(20, 8));
    rest.extend_from_slice(&[
        0x7E28_0501,          // v_readfirstlane_b32 s20, v1
        0xBE95_0380,          // s_mov_b32 s21, 0
        0x8015_8115,          // s_add_u32 s21, s21, 1
        0xBF0A_1415,          // s_cmp_lt_u32 s21, s20
        0xBF85_0000 | 0xFFFD, // s_cbranch_scc1 back to the add
    ]);
    rest.extend_from_slice(&STORE);
    far_early_out_over(&rest)
}

/// A far early-out whose region loads SMEM and loops for ever: a wave with no lane left
/// would walk it to the iteration limit.
fn far_early_out_over_an_endless_loop() -> Program {
    let mut rest = Vec::new();
    rest.extend_from_slice(&s_load_dwordx4(20, 8));
    rest.push(0xBF82_0000 | 0xFFFD); // s_branch back to the load
    far_early_out_over(&rest)
}

#[test]
fn a_far_early_out_over_a_load_and_a_counted_loop_keeps_its_mark_and_left() {
    let p = far_early_out_over_a_counted_loop();
    let form = with_gone(true, || without_early_outs(&p)).expect("left out, as a mark");
    assert_eq!(branches_named(&form, "s_cbranch_execnz"), 1);
    let sites = left(&form);
    assert_eq!(sites.len(), 1);
    let site = &sites[0];
    assert!(site.ends);
    // The structure knows the left-out branch and that its lane bit is EXEC clear.
    let st = crate::structure::structure(&form).expect("structure");
    assert!(st.left.contains_key(&site.block));
    assert_ne!(st.left[&site.block], crate::structure::Bool::TRUE);
}

#[test]
fn a_far_early_out_over_an_endless_loop_is_kept_unfit() {
    let p = far_early_out_over_an_endless_loop();
    assert!(with_gone(true, || without_early_outs(&p)).is_none());
}

#[test]
fn a_strict_endless_loop_keeps_its_skip_even_as_a_mark() {
    let body = [0xBF82_0000 | 0xFFFF]; // s_branch to itself
    let mut words = vec![
        0x7D88_0000,                     // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A,                     // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | body.len() as u32, // s_cbranch_execz past the body
    ];
    words.extend_from_slice(&body);
    words.extend_from_slice(&STORE[..2]);
    words.extend_from_slice(&STORE[2..]);
    words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    let p = built(&words);
    assert_eq!(branches_named(&p, "s_cbranch_execz"), 1);
    assert!(
        with_gone(true, || without_skips(&p, true)).is_none(),
        "the strict endless loop keeps its skip"
    );
}

#[test]
fn what_follows_a_left_out_far_early_out_is_the_code_every_lane_runs() {
    let p = far_early_out(&[], false);
    let form = without_early_outs(&p).expect("left out");
    let stores = |p: &Program| {
        let store = |b: &Block| b.insts.iter().any(|i| i.name() == "buffer_store_dword");
        p.blocks.iter().position(store).expect("the store")
    };
    let b = stores(&form);
    assert!(form.blocks[b].preds.len() == 1, "reached by one way only");
    let before = form.blocks[b].preds[0];
    assert_eq!(form.blocks[before].exit, Exit::Jump(b));
    assert!(left(&form).is_empty());
}

#[test]
fn a_far_jump_that_does_work_is_not_an_early_out() {
    for (name, p) in [
        ("work in the jump", far_early_out(&[0xBE94_0385], false)), // s_mov_b32 s20, 5
        ("work at the target", far_early_out(&[], true)),
    ] {
        assert_eq!(branches_named(&p, "s_cbranch_execnz"), 1, "{name}");
        assert!(without_early_outs(&p).is_none(), "{name}");
        assert!(without_skips(&p, false).is_none(), "{name}");
        assert!(without_skips(&p, true).is_none(), "{name}");
    }
}

/// `if (t < s0) { park s[20:21]; if (s1 == 0) {..} else {..}; take it back }` and a read of
/// s[20:21] after the join, as the console's compiler leaves a parked scalar across an inner
/// branch. `then` is the inner branch's first arm; the second one leaves the parked scalar alone.
fn parked_across_an_inner_branch(then: u32) -> Program {
    let body = [
        0xBE96_0414, // s_mov_b64 s[22:23], s[20:21]
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0002, // s_cbranch_scc1 to the second arm
        then,
        0xBF82_0001, // s_branch to the join
        0xBE98_0382, // s_mov_b32 s24, 2
        0xBE94_0416, // s_mov_b64 s[20:21], s[22:23]
    ];
    let mut words = vec![
        0xBE94_0406,                     // s_mov_b64 s[20:21], s[6:7]
        0x7D88_0000,                     // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A,                     // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | body.len() as u32, // s_cbranch_execz past the body
    ];
    words.extend_from_slice(&body);
    words.extend_from_slice(&[
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7E02_0214, // v_mov_b32 v1, s20
    ]);
    built(&words)
}

#[test]
fn a_skip_whose_scalars_pass_an_inner_branch_unchanged_is_left_out() {
    // (s22 comes back through a phi of the inner join whose two arguments are copies of one
    // value: only `deep` follows it)
    let p = parked_across_an_inner_branch(0xBE96_0314); // s_mov_b32 s22, s20
    assert_eq!(branches_named(&p, "s_cbranch_execz"), 1);
    assert!(without_skips(&p, false).is_none());
    let deep = without_skips(&p, true).expect("left out");
    assert_eq!(branches_named(&deep, "s_cbranch_execz"), 0);
}

#[test]
fn a_skip_whose_scalar_an_inner_branch_changes_is_kept() {
    let p = parked_across_an_inner_branch(0xBE96_0387); // s_mov_b32 s22, 7
    assert_eq!(branches_named(&p, "s_cbranch_execz"), 1);
    for gone in [false, true] {
        assert!(
            with_gone(gone, || without_skips(&p, false)).is_none(),
            "gone {gone}"
        );
        assert!(
            with_gone(gone, || without_skips(&p, true)).is_none(),
            "gone {gone}"
        );
    }
}

#[test]
fn a_skip_whose_scalars_pass_an_inner_branch_unchanged_is_left_out_as_a_mark_too() {
    let p = parked_across_an_inner_branch(0xBE96_0314); // s_mov_b32 s22, s20
    assert!(with_gone(true, || without_skips(&p, false)).is_none());
    let deep = with_gone(true, || without_skips(&p, true)).expect("left out");
    assert_eq!(left(&deep).len(), 1);
}

/// `if (t < s0) { s20 = a lane's value; loop s21 times }` where the loop is bounded by a scalar
/// counter, in front of a region that reads a lane and has a loop.
fn a_loop_bounded_by_a_counter() -> Program {
    let words = [
        0x7D88_0000,          // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A,          // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | 5,      // s_cbranch_execz past the body
        0x7E28_0501,          // v_readfirstlane_b32 s20, v1
        0xBE95_0380,          // s_mov_b32 s21, 0
        0x8015_8115,          // s_add_u32 s21, s21, 1
        0xBF0A_1415,          // s_cmp_lt_u32 s21, s20
        0xBF85_0000 | 0xFFFD, // s_cbranch_scc1 back to the add
        0xBEFE_040C,          // s_mov_b64 exec, s[12:13]
    ];
    built(&words)
}

#[test]
fn a_skip_before_a_counted_loop_that_reads_a_lane_is_kept_even_as_a_mark() {
    let p = a_loop_bounded_by_a_counter();
    assert_eq!(branches_named(&p, "s_cbranch_execz"), 1);
    let plain = without_skips(&p, true);
    assert!(
        plain.is_none(),
        "the cautious half of the stall guard keeps it"
    );
    let marked = with_gone(true, || without_skips(&p, true));
    assert!(marked.is_none(), "marks do not open the guard");
    let (open, _) = without_stall_guard(|| without_skips(&p, true));
    assert!(open.is_some(), "the guard is what kept it");
}

/// `v_writelane_b32 vN, sX, K`.
fn writelane(n: u32, x: u32, lane: u32) -> Vec<u32> {
    vec![0xD761_0000 | n, (128 + lane) << 9 | x]
}

/// `v_readlane_b32 sX, vN, K`.
fn readlane(x: u32, n: u32, lane: u32) -> Vec<u32> {
    vec![0xD760_0000 | x, (128 + lane) << 9 | (256 + n)]
}

fn parked(words: &[Vec<u32>]) -> Program {
    built(&words.concat())
}

fn instructions<'a>(p: &'a Program, name: &str) -> Vec<&'a Inst> {
    p.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| i.name() == name)
        .collect()
}

fn regs<T>(of: &[(Reg, T)]) -> Vec<Reg> {
    of.iter().map(|r| r.0).collect()
}

#[test]
fn a_pair_parked_in_lanes_that_hold_other_scalars_elsewhere_moves_as_a_pair() {
    // s[20:21] goes into lanes 4 and 5 of v10 and comes back into s[22:23]; later lane 4
    // holds s30 for a while: no lane of the two is the pair's alone
    let p = parked(&[
        writelane(10, 20, 4),
        writelane(10, 21, 5),
        vec![0x7E04_0281], // v_mov_b32 v2, 1
        readlane(22, 10, 4),
        readlane(23, 10, 5),
        writelane(10, 30, 4),
        readlane(31, 10, 4),
    ]);
    let wide = instructions(&p, "s_mov_b64");
    let [save, restore] = wide[..] else {
        panic!("one pair save and one pair restore: {} moves", wide.len())
    };
    assert_eq!(regs(&save.reads), [Reg::S(20), Reg::S(21)]);
    assert_eq!(regs(&restore.writes), [Reg::S(22), Reg::S(23)]);
    assert_eq!(regs(&restore.reads), regs(&save.writes));
    // the single scalar has its own lane register, not the pair's
    let narrow = instructions(&p, "s_mov_b32");
    let lone_save = narrow
        .iter()
        .find(|i| regs(&i.reads) == [Reg::S(30)])
        .expect("the save of s30");
    let lone_restore = narrow
        .iter()
        .find(|i| regs(&i.writes) == [Reg::S(31)])
        .expect("the restore into s31");
    assert_eq!(regs(&lone_restore.reads), regs(&lone_save.writes));
    assert!(
        regs(&lone_save.writes)
            .iter()
            .all(|r| !regs(&save.writes).contains(r))
    );
}

#[test]
fn a_pair_parked_for_a_wave32_program_stays_two_scalars() {
    let words = [
        writelane(10, 20, 4),
        writelane(10, 21, 5),
        vec![0x7E04_0281], // v_mov_b32 v2, 1
        readlane(22, 10, 4),
        readlane(23, 10, 5),
        writelane(10, 30, 4),
        readlane(31, 10, 4),
    ];
    let p = built_on(&words.concat(), false);
    assert!(instructions(&p, "s_mov_b64").is_empty());
    assert_eq!(instructions(&p, "s_mov_b32").len(), 6);
}

#[test]
fn a_parked_pair_another_save_or_restore_shares_stays_two_scalars() {
    let cases = [
        (
            "a lone restore of the lane",
            vec![
                writelane(10, 20, 4),
                writelane(10, 21, 5),
                readlane(22, 10, 4),
                readlane(23, 10, 5),
                readlane(24, 10, 4),
            ],
        ),
        (
            "another save of the lane on one path to the restore",
            vec![
                writelane(10, 20, 4),
                writelane(10, 21, 5),
                vec![0xBF06_8001, 0xBF85_0002], // s_cmp_eq_u32 s1, 0 and s_cbranch_scc1 over the save
                writelane(10, 30, 4),
                readlane(22, 10, 4),
                readlane(23, 10, 5),
            ],
        ),
    ];
    for (name, words) in cases {
        let p = parked(&words);
        assert!(instructions(&p, "s_mov_b64").is_empty(), "{name}");
        assert!(!instructions(&p, "s_mov_b32").is_empty(), "{name}");
    }
}


#[test]
fn an_entry_skip_over_a_group_barrier_meets_there_before_testing_exec_again() {
    let program = |body: &[u32]| {
        let mut words = vec![0x7D84_0080, 0xBE94_246A, 0xBF88_0000 | body.len() as u32];
        words.extend_from_slice(body);
        words.push(0xBEFE_0414);
        built(&words)
    };
    let met = reconverge_entry_barrier(&program(&[0x7E02_0281, 0xBF8A_0000, 0x7E04_0282]))
        .expect("an entry skip over the barrier");
    let Exit::Branch {
        taken: meeting,
        not_taken: writer,
    } = met.blocks[0].exit
    else {
        panic!("{:?}", met.blocks[0].exit);
    };
    assert_eq!(met.blocks[writer].exit, Exit::Jump(meeting));
    let names: Vec<_> = met.blocks[meeting].insts.iter().map(Inst::name).collect();
    assert_eq!(names, ["s_barrier", "s_cbranch_execz"]);
    let Exit::Branch {
        taken: skip,
        not_taken: reader,
    } = met.blocks[meeting].exit
    else {
        panic!("{:?}", met.blocks[meeting].exit);
    };
    assert_eq!(met.blocks[reader].exit, Exit::Jump(skip));
    assert_eq!(met.blocks[reader].insts[0].name(), "v_mov_b32");
    assert!(reconverge_entry_barrier(&program(&[0xBF8A_0000, 0xBF8A_0000])).is_none());
    assert!(reconverge_entry_barrier(&program(&[0xBEFE_0414, 0xBF8A_0000])).is_none());
}


#[test]
fn valu_accumulator_ops_include_dst_in_operand_reads() {
    // VOP3 encodings of VOP2 ops (0x100 + vop2_op) writing v3..v10 with scalar sources s0, s1.
    let vop3_vop2 = |vop2_op: u32, vdst: u32| -> [u32; 2] {
        [0xD400_0000 | ((0x100 + vop2_op) << 16) | vdst, 1 << 9]
    };
    let mut words = Vec::new();
    let cases: &[(u32, u8, &str, bool)] = &[
        (0x2B, 3, "v_fmac_f32", true),
        (0x1F, 4, "v_mac_f32", true),
        (0x06, 5, "v_mac_legacy_f32", true),
        (0x36, 6, "v_fmac_f16", true),
        (0x3C, 7, "v_pk_fmac_f16", true),
        (0x02, 8, "v_dot2c_f32_f16", true),
        (0x0D, 9, "v_dot4c_i32_i8", true),
        (0x32, 10, "v_add_f16", true),
        (0x03, 11, "v_add_f32", false),
    ];
    for &(op, vdst, _, _) in cases {
        words.extend_from_slice(&vop3_vop2(op, u32::from(vdst)));
    }
    // v_cvt_f16_f32 v12, s0 (VOP1 0x00a) and v_fma_mixlo_f16 v13, s0, s1, s2 (VOP3P 0x021)
    words.push(0x7E00_0000 | (12 << 17) | (0x00A << 9));
    words.extend_from_slice(&[0xCC21_000D, (1 << 9) | (2 << 18)]);
    let p = built(&words);
    for (idx, &(_, vdst, name, expects_dst)) in cases.iter().enumerate() {
        let inst = &p.blocks[0].insts[idx];
        assert_eq!(inst.name(), name);
        let ops = operand_reads(&p, inst);
        assert_eq!(
            ops.contains(&Reg::V(vdst)),
            expects_dst,
            "{name}: operand_reads = {ops:?}"
        );
    }
    let cvt = &p.blocks[0].insts[cases.len()];
    assert_eq!(cvt.name(), "v_cvt_f16_f32");
    assert!(operand_reads(&p, cvt).contains(&Reg::V(12)));
    let mix = &p.blocks[0].insts[cases.len() + 1];
    assert_eq!(mix.name(), "v_fma_mixlo_f16");
    assert!(operand_reads(&p, mix).contains(&Reg::V(13)));
    assert!(keeps_dst_bits("v_fmac_legacy_f32"));
    assert!(!keeps_dst_bits("v_cvt_f32_f16"));
    assert!(!keeps_dst_bits("v_cmp_lt_f16"));
}
