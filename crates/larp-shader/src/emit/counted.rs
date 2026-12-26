//! Loops that count to a literal: a loop whose one back edge is taken on a
//! compare of a counter with a constant, where the counter starts at a
//! constant and is stepped by a constant once a pass, ends after a number
//! of passes the code states. The lowering leaves the iteration limit
//! (`lower::LOOP_LIMIT`) off such a loop: the limit is for a loop whose end
//! depends on data, and it cut these short where the title counts past it
//! (three pixel programs that take 1,024 samples a pixel were left after
//! 128: a run's loop report).
//!
//! The shape, on the IR's values: the header has one back edge, from a
//! block that ends in `s_cbranch_scc0` or `s_cbranch_scc1`; SCC there is
//! made by `s_cmp_*` or `s_cmpk_*` (32 bits) of a value with a constant;
//! that value is one of the header's joins plus a constant (through
//! `s_add_*`, `s_sub_*`, `s_addk_i32` of constants and plain copies: a
//! loop the title's compiler unrolled steps its counter several times a
//! pass), and the join takes a constant from every entry and itself plus a
//! constant from the back edge. The values are SSA, so each is that
//! function of the join wherever its instruction stands in the loop; a
//! scalar instruction runs in every thread that reaches it
//! (`structure::Structured::guards`), so every thread makes the same
//! passes.
//!
//! Loops with a bound: a loop whose end depends on data, but where such a
//! counter, past a constant, sends every lane out too. The title's compiler
//! turns the compare into a whole-wave mask (`s_cselect_b64 x, exec, 0`, or
//! `_b32` in wave32) and ORs it into the mask of the lanes that leave, which
//! the back edge's test reads (`s_and_saveexec` of it, then `s_andn2` of the
//! lanes still looping, `s_cbranch_scc1` back). The scattering system's
//! volumetric density marches (48 compute programs across scattering and cloud caches)
//! stop at 10,000 steps so, and the compute programs' limit of 4,096 cut
//! them short. Such a loop makes at most the passes the counter states, and
//! the lowering leaves the limit off it, as off one that counts to a
//! literal. (The same reading takes in loops that count to a literal whose
//! test stands before a block that restores EXEC on the way back.)
//!
//! The shape is read off the per-lane form (`structure`), which the
//! lowering turns into the loop's test as it is: the branch that sends a
//! lane back (the latch's, or the one in front of a run of blocks that only
//! jump on to the latch, each the one way into the next) goes on a
//! condition over the lane's booleans, and one of them is the SCC of such a
//! compare ([`Atom::Uniform`]: a scalar's, the same in every lane). Where no
//! lane goes back with that SCC past the bound, whatever the other booleans
//! are (no path of the condition's diagram to "back" with that SCC), every
//! lane has left after the pass where the counter first gets there. A
//! counter in a vector register, a step or bound that is not a constant, or
//! a mask that does not reach the back edge's test leave the limit on.

use super::bitcode::FxHashMap;
use crate::det::HashSet;

use crate::gfx10::{Fields, Operand};
use crate::ir::{Exit, Inst, Program, Reg, Value};
use crate::structure::{Atom, Bool, Bools, LaneExit, Structured};

/// The most passes a count is followed for. A loop that counts further is
/// not told from one that does not end, and keeps the limit.
const FOLLOWED: u32 = 1 << 20;

#[derive(Clone, Copy)]
enum Rel {
    Eq,
    Ne,
    Gt,
    Ge,
    Lt,
    Le,
}

fn holds(rel: Rel, signed: bool, a: u32, b: u32) -> bool {
    let order = if signed { (a as i32).cmp(&(b as i32)) } else { a.cmp(&b) };
    match rel {
        Rel::Eq => order.is_eq(),
        Rel::Ne => order.is_ne(),
        Rel::Gt => order.is_gt(),
        Rel::Ge => order.is_ge(),
        Rel::Lt => order.is_lt(),
        Rel::Le => order.is_le(),
    }
}

fn immediate(op: Operand) -> Option<u32> {
    match op {
        // (the integers 0 to 64 and -1 to -16; not the floats and the flags)
        Operand::Const(c @ 128..=208) => crate::resource::inline(c),
        Operand::Literal(n) => Some(n),
        _ => None,
    }
}

/// A 32-bit scalar compare of a register with a constant: the relation,
/// whether it is signed, the constant, and the register's value.
fn compare(inst: &Inst) -> Option<(Rel, bool, u32, Value)> {
    let name = inst.name();
    let (immediate_form, rest) = match name.strip_prefix("s_cmpk_") {
        Some(rest) => (true, rest),
        None => (false, name.strip_prefix("s_cmp_")?),
    };
    let (rel, ty) = rest.split_once('_')?;
    let signed = match ty {
        "i32" => true,
        "u32" => false,
        _ => return None,
    };
    let rel = match rel {
        "eq" => Rel::Eq,
        "lg" => Rel::Ne,
        "gt" => Rel::Gt,
        "ge" => Rel::Ge,
        "lt" => Rel::Lt,
        "le" => Rel::Le,
        _ => return None,
    };
    let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
    let k = match (immediate_form, src.as_slice(), imm) {
        (true, [Operand::Scalar { dwords: 1, .. }], Some(k)) => {
            if signed {
                *k as i16 as i32 as u32
            } else {
                u32::from(*k)
            }
        }
        (false, [Operand::Scalar { dwords: 1, .. }, k], _) => immediate(*k)?,
        _ => return None,
    };
    let [(Reg::S(_), v)] = inst.reads.as_slice() else { return None };
    Some((rel, signed, k, *v))
}

/// A register stepped by a constant: the value stepped and the step.
fn stepped(inst: &Inst) -> Option<(Value, u32)> {
    let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
    let [(Reg::S(_), from)] = inst.reads.as_slice() else { return None };
    let step = match (inst.name(), src.as_slice(), imm) {
        ("s_add_i32" | "s_add_u32", [Operand::Scalar { dwords: 1, .. }, k], _)
        | ("s_add_i32" | "s_add_u32", [k, Operand::Scalar { dwords: 1, .. }], _) => immediate(*k)?,
        ("s_sub_i32" | "s_sub_u32", [Operand::Scalar { dwords: 1, .. }, k], _) => immediate(*k)?.wrapping_neg(),
        ("s_addk_i32", [], Some(k)) => *k as i16 as i32 as u32,
        _ => return None,
    };
    (step != 0).then_some((*from, step))
}

/// A program's values by the instruction that makes each.
pub(super) struct Counted<'a> {
    p: &'a Program,
    st: &'a Structured,
    made: FxHashMap<Value, (usize, usize)>,
}

impl<'a> Counted<'a> {
    pub(super) fn new(p: &'a Program, st: &'a Structured) -> Self {
        let mut made = FxHashMap::default();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    made.insert(v, (b, i));
                }
            }
        }
        Self { p, st, made }
    }

    fn inst(&self, v: Value) -> Option<&'a Inst> {
        let &(b, i) = self.made.get(&v)?;
        Some(&self.p.blocks[b].insts[i])
    }

    /// `v`, or the value it is a plain copy of (`s_mov_b32` of a register).
    fn source(&self, mut v: Value) -> Value {
        for _ in 0..8 {
            let Some(inst) = self.inst(v) else { break };
            let Fields::Sop { src, .. } = &inst.fields else { break };
            let ("s_mov_b32", [Operand::Scalar { dwords: 1, .. }], [(Reg::S(_), from)]) =
                (inst.name(), src.as_slice(), inst.reads.as_slice())
            else {
                break;
            };
            v = *from;
        }
        v
    }

    /// `v` as a value plus a constant: the value under its constant steps
    /// and plain copies.
    fn plus(&self, v: Value) -> (Value, u32) {
        let (mut v, mut by) = (self.source(v), 0u32);
        for _ in 0..64 {
            let Some((from, step)) = self.inst(v).and_then(stepped) else { break };
            by = by.wrapping_add(step);
            v = self.source(from);
        }
        (v, by)
    }

    /// The constant `v` is, where one instruction says so.
    fn constant(&self, v: Value) -> Option<u32> {
        let inst = self.inst(self.source(v))?;
        let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
        match (inst.name(), src.as_slice(), imm) {
            ("s_mov_b32", [k], _) => immediate(*k),
            ("s_movk_i32", [], Some(k)) => Some(*k as i16 as i32 as u32),
            _ => None,
        }
    }

    /// The loop at `header`'s one back edge: its place among the header's
    /// predecessors, and the latch. `back` tells the predecessors that are
    /// back edges.
    fn latch(&self, header: usize, back: impl Fn(usize) -> bool) -> Option<(usize, usize)> {
        let h = &self.p.blocks[header];
        let mut latches = h.preds.iter().enumerate().filter(|&(_, &q)| back(q));
        let (at, &latch) = latches.next()?;
        latches.next().is_none().then_some((at, latch))
    }

    /// `tested` as a counter of the loop at `header` whose back edge is the
    /// header's predecessor `at`: the counter's first value, its step a
    /// pass, and what `tested` is ahead of it.
    fn counter(&self, header: usize, at: usize, tested: Value) -> Option<(u32, u32, u32)> {
        let h = &self.p.blocks[header];
        let (join, ahead) = self.plus(tested);
        let join = h.phis.iter().find(|f| f.value == join)?;
        if join.args.len() != h.preds.len() {
            return None;
        }
        let (mut start, mut step) = (None, 0);
        for (i, &arg) in join.args.iter().enumerate() {
            if i == at {
                let (from, by) = self.plus(arg);
                if from != join.value || by == 0 {
                    return None;
                }
                step = by;
            } else {
                let c = self.constant(arg)?;
                if start.is_some_and(|s| s != c) {
                    return None;
                }
                start = Some(c);
            }
        }
        Some((start?, step, ahead))
    }

    /// The passes the loop at `header` makes each time it is entered, if it
    /// counts to a literal (the module's comment), or the most it makes, if
    /// a count it states sends every lane out (a bound). `back` tells the
    /// header's predecessors that are back edges.
    pub(super) fn passes(&self, header: usize, back: impl Fn(usize) -> bool) -> Option<u32> {
        let (at, latch) = self.latch(header, back)?;
        self.literal(header, at, latch).or_else(|| self.bounded(header, at, latch))
    }

    /// [`Self::passes`] of a loop whose back edge is taken on a compare of
    /// its counter.
    fn literal(&self, header: usize, at: usize, latch: usize) -> Option<u32> {
        let l = &self.p.blocks[latch];
        let Exit::Branch { taken, not_taken } = l.exit else { return None };
        if (taken == header) == (not_taken == header) {
            return None;
        }
        let branch = l.insts.last()?;
        let on = match branch.name() {
            "s_cbranch_scc1" => true,
            "s_cbranch_scc0" => false,
            _ => return None,
        };
        // The back edge is taken while the compare gives this.
        let stays = on == (taken == header);
        let scc = branch.reads.iter().find(|r| r.0 == Reg::Scc)?.1;
        let (rel, signed, k, tested) = compare(self.inst(scc)?)?;
        let (start, step, ahead) = self.counter(header, at, tested)?;
        first(rel, signed, k, start, step, ahead, !stays)
    }

    /// [`Self::passes`] of a loop with a bound (the module's comment): the
    /// fewest passes after which a compare of a counter sends every lane out.
    fn bounded(&self, header: usize, at: usize, latch: usize) -> Option<u32> {
        // The branch that decides: the latch's, or that of the block before a
        // run of blocks that only jump on, each the one way into the next
        // (the title's compiler puts the restore of EXEC there).
        let (mut on, mut to, mut decides) = (latch, header, None);
        for _ in 0..self.p.blocks.len() {
            match self.st.exits[on] {
                LaneExit::Branch { when, taken, not_taken } if (taken == to) != (not_taken == to) => {
                    // (a lane goes back where `when` is the second)
                    decides = Some((when, taken == to));
                    break;
                }
                LaneExit::Jump(t) if t == to && on != header => match self.p.blocks[on].preds[..] {
                    [q] => (on, to) = (q, on),
                    _ => return None,
                },
                _ => return None,
            }
        }
        let (when, stays) = decides?;
        let bools = &self.st.bools;
        let mut most: Option<u32> = None;
        for scc in uniforms(bools, when) {
            let atom = Atom::Uniform(scc);
            let Some((rel, signed, k, tested)) = self.inst(scc).and_then(compare) else { continue };
            let Some((start, step, ahead)) = self.counter(header, at, tested) else { continue };
            for leaves in [false, true] {
                if reaches(bools, when, (atom, leaves), if stays { Bool::TRUE } else { Bool::FALSE }) {
                    continue;
                }
                if let Some(n) = first(rel, signed, k, start, step, ahead, leaves) {
                    most = Some(most.map_or(n, |m| m.min(n)));
                }
            }
        }
        most
    }
}

/// The pass, counted from 1, at the end of which the compare (`rel`,
/// `signed`, `k`) of a counter that starts at `start` and is stepped by
/// `step`, read `ahead` of it, first gives `leaves`: within
/// [`FOLLOWED`] passes.
fn first(rel: Rel, signed: bool, k: u32, start: u32, step: u32, ahead: u32, leaves: bool) -> Option<u32> {
    let mut c = start;
    for n in 1..=FOLLOWED {
        if holds(rel, signed, c.wrapping_add(ahead), k) == leaves {
            return Some(n);
        }
        c = c.wrapping_add(step);
    }
    None
}

/// The SCC values `b` reads ([`Atom::Uniform`]), each once.
fn uniforms(bools: &Bools, b: Bool) -> Vec<Value> {
    let (mut seen, mut work, mut found) = (HashSet::default(), vec![b], Vec::new());
    while let Some(b) = work.pop() {
        let Some((atom, lo, hi)) = bools.node(b) else { continue };
        if !seen.insert(b) {
            continue;
        }
        if let Atom::Uniform(scc) = atom
            && !found.contains(&scc)
        {
            found.push(scc);
        }
        work.extend([lo, hi]);
    }
    found
}

/// Whether `b` is `to` for some lane where the atom of `fixed` has the
/// value it gives: a path of the diagram to the constant `to` that takes
/// that atom's way where it meets it (each atom is tested at most once on
/// a path, so every path is some lane's).
fn reaches(bools: &Bools, b: Bool, fixed: (Atom, bool), to: Bool) -> bool {
    let (mut seen, mut work) = (HashSet::default(), vec![b]);
    while let Some(b) = work.pop() {
        let Some((atom, lo, hi)) = bools.node(b) else {
            if b == to {
                return true;
            }
            continue;
        };
        if !seen.insert(b) {
            continue;
        }
        match (atom == fixed.0, fixed.1) {
            (true, false) => work.push(lo),
            (true, true) => work.push(hi),
            (false, _) => work.extend([lo, hi]),
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bounded volumetric march shape, wave64: s10 counts the passes, s[20:21] holds the
    /// lanes still marching, and a lane leaves where v16 > v14 or, in every
    /// lane, once s10 is past 9,999.
    const MARCH: [u32; 15] = [
        0xBE8A_0380, // s_mov_b32 s10, 0
        0xBE94_047E, // s_mov_b64 s[20:21], exec
        0xBE96_047E, // s_mov_b64 s[22:23], exec
        0xBF82_0001, // s_branch over the next (to the header)
        0x87FE_1400, // s_and_b64 exec, s[0:1], s[20:21] (the back edge comes here)
        0x810A_810A, // s_add_i32 s10, s10, 1 (the header)
        0xD404_0000,
        0x0002_1D10, // v_cmp_gt_f32 s[0:1], v16, v14
        0xB28A_270F, // s_cmpk_gt_i32 s10, 0x270f
        0x8582_807E, // s_cselect_b64 s[2:3], exec, 0
        0x8880_0002, // s_or_b64 s[0:1], s[2:3], s[0:1]
        0xBE80_2400, // s_and_saveexec_b64 s[0:1], s[0:1]
        0x8A94_7E14, // s_andn2_b64 s[20:21], s[20:21], exec
        0xBF85_FFF6, // s_cbranch_scc1 back
        0xBEFE_0416, // s_mov_b64 exec, s[22:23]
    ];

    /// [`MARCH`] in wave32.
    const MARCH_32: [u32; 15] = [
        0xBE8A_0380, // s_mov_b32 s10, 0
        0xBE94_037E, // s_mov_b32 s20, exec_lo
        0xBE96_037E, // s_mov_b32 s22, exec_lo
        0xBF82_0001, // s_branch over the next (to the header)
        0x877E_1400, // s_and_b32 exec_lo, s0, s20 (the back edge comes here)
        0x810A_810A, // s_add_i32 s10, s10, 1 (the header)
        0xD404_0000,
        0x0002_1D10, // v_cmp_gt_f32 s0, v16, v14
        0xB28A_270F, // s_cmpk_gt_i32 s10, 0x270f
        0x8502_807E, // s_cselect_b32 s2, exec_lo, 0
        0x8800_0002, // s_or_b32 s0, s2, s0
        0xBE80_3C00, // s_and_saveexec_b32 s0, s0
        0x8A14_7E14, // s_andn2_b32 s20, s20, exec_lo
        0xBF85_FFF6, // s_cbranch_scc1 back
        0xBEFE_0316, // s_mov_b32 exec_lo, s22
    ];

    /// What [`Counted::passes`] answers for each loop of `words` (a program
    /// that ends with `s_endpgm`).
    fn passes(words: &[u32], wave64: bool) -> Vec<Option<u32>> {
        let mut words = words.to_vec();
        words.push(0xBF81_0000); // s_endpgm
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = crate::ir::build(&code, wave64, 32).expect("ir::build");
        let st = crate::structure::structure(&p).expect("structure");
        let order = crate::ir::reverse_postorder(&p.blocks);
        let mut rpo = vec![usize::MAX; p.blocks.len()];
        for (n, &b) in order.iter().enumerate() {
            rpo[b] = n;
        }
        let counted = Counted::new(&p, &st);
        order
            .iter()
            .filter_map(|&b| {
                let back = |q: usize| rpo[q] != usize::MAX && rpo[b] <= rpo[q];
                p.blocks[b].preds.iter().any(|&q| back(q)).then(|| counted.passes(b, back))
            })
            .collect()
    }

    fn with(base: &[u32], at: usize, words: &[u32]) -> Vec<u32> {
        let mut v = base.to_vec();
        v.splice(at..at + words.len(), words.iter().copied());
        v
    }

    #[test]
    fn a_march_with_a_bound_makes_at_most_its_passes() {
        // (stepped before the compare: the 10,000th pass sees 10,000)
        assert_eq!(passes(&MARCH, true), [Some(10_000)]);
        assert_eq!(passes(&MARCH_32, false), [Some(10_000)]);
        // counted from 5 by 3 to past 20: 5 8 11 14 17 20 23, after the 6th step
        let by_three = with(&MARCH, 0, &[0xBE8A_0385]); // s_mov_b32 s10, 5
        let by_three = with(&by_three, 5, &[0x810A_830A]); // s_add_i32 s10, s10, 3
        let by_three = with(&by_three, 8, &[0xB28A_0014]); // s_cmpk_gt_i32 s10, 20
        assert_eq!(passes(&by_three, true), [Some(6)]);
        // the compare the other way round, and the mask with it
        let le = with(&MARCH, 8, &[0xB40A_270F, 0x8582_7E80]);
        // (s_cmpk_le_i32 s10, 0x270f; s_cselect_b64 s[2:3], 0, exec)
        assert_eq!(passes(&le, true), [Some(10_000)]);
    }

    #[test]
    fn a_march_without_a_bound_keeps_the_limit() {
        // a counter in a vector register: v3 += 1, vcc = 9999 < v3, OR'd in
        let lanes = with(&MARCH, 5, &[0x4A06_0681]); // v_add_nc_u32 v3, 1, v3
        let lanes = with(&lanes, 8, &[0x7D82_06FF, 0x0000_270F, 0x8880_006A]);
        // (v_cmp_lt_u32 vcc, 0x270f, v3; s_or_b64 s[0:1], vcc, s[0:1])
        assert_eq!(passes(&lanes, true), [None]);
        // the whole-wave mask OR'd into a mask that is not the lanes that leave
        let elsewhere = with(&MARCH, 10, &[0x8884_0002]); // s_or_b64 s[4:5], s[2:3], s[0:1]
        assert_eq!(passes(&elsewhere, true), [None]);
        // AND'd in: the count only keeps lanes from leaving
        let and = with(&MARCH, 10, &[0x8780_0002]); // s_and_b64 s[0:1], s[2:3], s[0:1]
        assert_eq!(passes(&and, true), [None]);
        // a step that is not a constant
        let step = with(&MARCH, 5, &[0x810A_0B0A]); // s_add_i32 s10, s10, s11
        assert_eq!(passes(&step, true), [None]);
        // a start that is not a constant
        let start = with(&MARCH, 0, &[0xBE8A_030B]); // s_mov_b32 s10, s11
        assert_eq!(passes(&start, true), [None]);
        // a bound that is not a constant
        let bound = with(&MARCH, 8, &[0xBF02_0B0A]); // s_cmp_gt_i32 s10, s11
        assert_eq!(passes(&bound, true), [None]);
    }
}
