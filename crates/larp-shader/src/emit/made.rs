//! First-lane reads of values made of scalars.
//!
//! The console compiler does a wave's scalar float arithmetic in VGPRs: it moves the scalars
//! in, computes in every lane of EXEC, and takes the result back with `v_readfirstlane` (a
//! light's direction normalised, a reciprocal, the bits of a mask still to walk kept across
//! a loop). Every lane of EXEC holds the same result, a function of the scalars alone.
//!
//! A console wave64 program in two host waves of 32 cannot ask "the first lane of EXEC" of
//! one host wave: the lane may be in the other one, and where EXEC is a guard (the wave took
//! the branch together, [`crate::structure::structure_wide`]) a host wave may have no lane in
//! EXEC at all. The lowering then makes the halves meet twice per read (who has a lane, then
//! its value: four group barriers), and such reads stand inside the loops over lights.
//!
//! None of that is needed for these values. What the lanes of EXEC hold is what the
//! instructions make of the scalars, so every thread can compute it for itself, whether its
//! own lane is in EXEC or not: the same instructions on the thread's scalars, without the
//! guards. [`find`] names the values for which that holds and the reads it serves; the
//! lowering keeps "what the scalars make" beside the register's value for them
//! (`Lower::free`) and gives a read that.
//!
//! What is proved, per value (nothing is taken from the shape of the code):
//!
//! - it is written by a plain vector instruction (no DPP, no SDWA, no lane operation, no
//!   carry) whose operands are scalars that are not lane masks, constants, and such values
//!   again; or by a select (`v_cndmask_b32`) between such operands on the result of a
//!   compare of such operands, which is one answer for the wave; or it joins such values;
//! - a lane that runs the instruction ran the instructions that made its operands (their
//!   guards follow from this one's and from what holds in the block), so in a lane of EXEC
//!   the operands are what the scalars made, not what the register held before;
//! - at the read, a lane of EXEC ran the instruction that made the value, and the console
//!   wave has a lane in EXEC: either the read has no guard (a thread that gets there is such
//!   a lane), or it stands where every lane runs, behind the edge of a wave-wide branch
//!   that is only taken with some lane of that EXEC, or nothing but vector instructions and
//!   buffer and image accesses of lanes of that EXEC see what it gives ([`unseen_when_empty`]:
//!   the step of a march over the lanes still marching). (With EXEC empty the console reads
//!   lane 0's old register; the read is left to the exchange then, unless nothing sees it.)
//!
//! A condition that must still hold later is only compared with one made earlier where the
//! lane bits it is built from cannot have been written again in between: both instructions
//! are dominated by the writers of those bits, and for a value carried around a loop by a
//! join the writers must dominate the join.

use crate::det::{HashMap, HashSet};

use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, VCC, Value};
use crate::structure::{Atom, Bool, LaneExit, Meets, Structured};

/// What [`find`] proved.
#[derive(Debug, Default)]
pub(super) struct Made {
    /// Values for which the lowering keeps what the scalars make beside the register's value.
    pub needed: HashSet<Value>,
    /// Compares (block, instruction) of such values that a select among them reads: lowered
    /// from what the scalars make of their operands, so that every thread has the answer.
    pub compares: HashSet<(usize, usize)>,
    /// The first-lane reads (block, instruction) that are given it.
    pub reads: HashSet<(usize, usize)>,
    pub tests: HashSet<usize>,
}

/// Under what a lane holds what the scalars make.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tag {
    /// Every lane that holds the value at all (that got to where it is written).
    Every,
    /// The lanes in which this held when the value was written.
    When(Bool),
}

/// An instruction that can make a value of scalars.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// A plain vector instruction and the VGPR dword it writes, lane by lane, from its
    /// operands alone.
    Plain(Value),
    /// A compare and (the low dword of) the lane mask it writes.
    Compare(Value),
    /// A select on the lane mask `1`, writing `0`.
    Select(Value, Value),
}

fn kind(inst: &Inst) -> Option<Kind> {
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    let name = inst.name();
    if v.dpp.is_some() || v.sdwa.is_some() {
        return None;
    }
    // (EXEC as an operand is a lane mask read as a number)
    if v.src.iter().any(|o| matches!(*o, Operand::Scalar { code, .. } if code == EXEC || code == EXEC + 1) || *o == Operand::Const(252)) {
        return None;
    }
    if name.starts_with("v_cmp_") {
        // (not `v_cmpx`: that one writes EXEC)
        let Some(Operand::Scalar { code, .. }) = v.dst else {
            return None;
        };
        return inst.write(Reg::S(code)).map(Kind::Compare);
    }
    if name.starts_with("v_cmp")
        || name.starts_with("v_mbcnt")
        || name.contains("lane")
        || name.contains("_co_")
        || name.contains("_ci_")
        || !matches!(v.dst, Some(Operand::Vector { .. }))
    {
        return None;
    }
    let &[(Reg::V(_), w)] = inst.writes.as_slice() else {
        return None;
    };
    // (a result of 16 bits keeps the other half of the register's old value, which a lane
    // outside EXEC does not have as the scalars made it)
    if partial(name) {
        return None;
    }
    if name == "v_cndmask_b32" {
        let Some(&Operand::Scalar { code, .. }) = v.src.get(2) else {
            return None;
        };
        return inst.read(Reg::S(code)).map(|m| Kind::Select(w, m));
    }
    Some(Kind::Plain(w))
}

/// Whether `name` writes 16 bits of its destination and keeps the rest.
pub(super) fn partial(name: &str) -> bool {
    if name.starts_with("v_pk_") || name.starts_with("v_cvt_pk") {
        return false;
    }
    if name.contains("mixlo") || name.contains("mixhi") {
        return true;
    }
    // the first type in the name is the result's (`v_cvt_f32_f16`: 32 bits)
    name.split('_')
        .find(|t| t.len() > 1 && t[1..].chars().all(|c| c.is_ascii_digit()) && matches!(&t[..1], "f" | "i" | "u" | "b"))
        .is_some_and(|t| t.ends_with("16") || t.ends_with('8'))
}

/// The registers an instruction reads as operands ([`crate::ir::operand_reads`]) and, for
/// one that adds into its destination (`v_fmac_f32` and the like), the destination: its old
/// value is an operand there, which the lowering reads as one.
pub(super) fn operands(p: &Program, inst: &Inst) -> Vec<Reg> {
    let mut regs = crate::ir::operand_reads(p, inst);
    let name = inst.name();
    let accumulates = name.contains("mac_") || name.starts_with("v_dot") && name.contains("c_");
    if accumulates && let Fields::Valu(v) = &inst.fields && let Some(Operand::Vector { reg, .. }) = v.dst {
        regs.push(Reg::V(reg));
    }
    regs
}

/// The registers of the lane mask a select reads (not operands made of scalars: the compare
/// that wrote the mask is asked instead).
fn select_mask(inst: &Inst) -> Option<u8> {
    match &inst.fields {
        Fields::Valu(v) if inst.name() == "v_cndmask_b32" => match v.src.get(2) {
            Some(&Operand::Scalar { code, .. }) => Some(code),
            _ => None,
        },
        _ => None,
    }
}

/// Joins [`implied`] takes apart one inside the other, and the steps it takes for one
/// question, before the answer is "not known".
const DEPTH: usize = 6;
const STEPS: usize = 256;

/// The masks a joined mask's bit can be a copy of: `x` is a lane mask joined at a block's
/// entry (EXEC put back after a branch's arms or around a loop: an [`Atom::Phi`]). A lane's
/// bit of it is the bit of the mask that came over the edge the lane arrived by. Where that
/// mask is again a joined mask's bare bit (loops that put EXEC back as they found it hand
/// the same bit round: the inner loop's join, the join behind it, the outer loop's), the
/// lane's bit is in the end a copy of a mask that came in from outside those joins.
///
/// Returns those masks with the blocks their edges leave, or `None` if there is none or the
/// copies cannot be followed. A join is only followed into another whose block lies under
/// `x`'s (dominated by it) and dominates the edge that brings its bit: from the moment the
/// outside mask came in until the lane stands anywhere under `x`'s block, the lane then
/// never left the blocks `x`'s block dominates (it would have had to come back in through
/// that block, by an edge from outside). So an outside mask still says now what it said
/// then if none of its lane bits is written under `x`'s block: the caller's check.
fn copied_from(
    p: &Program,
    st: &Structured,
    def: &HashMap<Value, (usize, Option<usize>)>,
    dominates: &dyn Fn(usize, usize) -> bool,
    x: Value,
) -> Option<(usize, Vec<(Bool, usize)>, bool)> {
    let join = |e: Bool| match st.bools.node(e) {
        Some((Atom::Phi(z), Bool::FALSE, Bool::TRUE)) if st.masks.get(&z) == Some(&e) => match def.get(&z) {
            Some(&(block, None)) => Some((z, block)),
            _ => None,
        },
        _ => None,
    };
    let (_, head) = join(*st.masks.get(&x)?)?;
    let (mut inside, mut work, mut outside) = (vec![x], vec![x], Vec::new());
    let mut handed_round = false;
    while let Some(y) = work.pop() {
        let (edges, &(block, _)) = (st.phi_masks.get(&y)?, def.get(&y)?);
        let preds = &p.blocks[block].preds;
        if edges.len() != preds.len() {
            return None;
        }
        for (&e, &q) in edges.iter().zip(preds) {
            match join(e) {
                Some((z, zb)) if st.phi_masks.contains_key(&z) && dominates(head, zb) && dominates(zb, q) => {
                    handed_round = true;
                    if !inside.contains(&z) {
                        inside.push(z);
                        work.push(z);
                    }
                }
                _ => outside.push((e, q)),
            }
        }
    }
    (!outside.is_empty()).then_some((head, outside, handed_round))
}

/// Whether `t` holds in every lane that is in block `at` with all of `facts` holding.
///
/// Where that does not follow from the conditions as they stand, a joined lane mask is
/// taken apart ([`copied_from`]), up to `depth` of them one inside the other:
/// - `t` itself a joined mask's bit holds if every mask it can be a copy of does;
/// - with a joined mask's bit among the facts, `t` follows if it does with the bit clear
///   and with the bit set together with each mask it can be a copy of.
///
/// That needs the lane to have come through the join's block (it dominates `at`; for a join
/// found on an edge of another, the block that edge leaves), and the masks to be built from
/// lane bits that are not written again between the join and where the facts are taken:
/// none whose writer is dominated by the join's block or by one of `through`, the blocks of
/// the joins already taken apart (a bit written in a loop the join heads would be the last
/// round's on the edge and this round's in `facts`).
#[allow(clippy::too_many_arguments)]
fn implied(
    p: &Program,
    st: &Structured,
    def: &HashMap<Value, (usize, Option<usize>)>,
    dominates: &dyn Fn(usize, usize) -> bool,
    (seen, steps): (&std::cell::RefCell<Meets>, &std::cell::Cell<usize>),
    (facts, at, through): (&[(Bool, bool)], usize, &[usize]),
    t: Bool,
    depth: usize,
) -> bool {
    // (a question that takes too many steps is answered "not known")
    if steps.get() == 0 {
        return false;
    }
    steps.set(steps.get() - 1);
    let mut all: Vec<(Bool, bool)> = facts.to_vec();
    all.push((t, false));
    if !st.bools.meet_seen(&all, &mut seen.borrow_mut()) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    // whether a lane bit `e` is built from may have been written again under one of `blocks`
    let stale = |e: Bool, blocks: &[usize]| {
        st.bools.support(e).iter().any(|a| {
            a.values().any(|v| def.get(&v).is_some_and(|&(d, _)| blocks.iter().any(|&j| dominates(j, d))))
        })
    };
    if let Some((Atom::Phi(x), Bool::FALSE, Bool::TRUE)) = st.bools.node(t)
        && st.masks.get(&x) == Some(&t)
        && let Some((head, outside, _)) = copied_from(p, st, def, dominates, x)
        && dominates(head, at)
    {
        let mut through = through.to_vec();
        through.push(head);
        if outside.iter().all(|&(e, _)| {
            !stale(e, &through) && implied(p, st, def, dominates, (seen, steps), (facts, at, &through), e, depth - 1)
        }) {
            return true;
        }
    }
    let joins: Vec<Value> = facts
        .iter()
        .flat_map(|f| st.bools.support(f.0))
        .filter_map(|a| match a {
            Atom::Phi(x) => Some(x),
            _ => None,
        })
        .collect();
    joins.into_iter().any(|x| {
        let Some(&bit) = st.masks.get(&x) else {
            return false;
        };
        let Some((head, outside, handed_round)) = copied_from(p, st, def, dominates, x) else {
            return false;
        };
        if !dominates(head, at) {
            return false;
        }
        let mut through = through.to_vec();
        through.push(head);
        // (handed round a loop, the bit is as old as the loop's start: `t` must not be
        // built from bits written in the loop either)
        if outside.iter().any(|&(e, _)| stale(e, &through)) || handed_round && stale(t, &through) {
            return false;
        }
        let with = |more: &[(Bool, bool)], at: usize| {
            let mut f = facts.to_vec();
            f.extend_from_slice(more);
            implied(p, st, def, dominates, (seen, steps), (&f, at, &through), t, depth - 1)
        };
        // (with the bit clear nothing new is known: only what already followed)
        with(&[(bit, false)], at) && outside.iter().all(|&(e, q)| with(&[(bit, true), (e, true)], q))
    })
}

/// The values made of scalars and the first-lane reads they serve. `all`: per block, whether
/// every lane runs it (`lower::all_lane_blocks`).
pub(super) fn find(p: &Program, st: &Structured, all: &[bool]) -> Made {
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (n, &b) in order.iter().enumerate() {
        index[b] = n;
    }
    let idom = crate::ir::idoms(&p.blocks, &order, &index);
    let dominates = |a: usize, mut b: usize| loop {
        if a == b {
            return true;
        }
        let d = idom.get(b).copied().unwrap_or(usize::MAX);
        if d == b || d == usize::MAX {
            return false;
        }
        b = d;
    };
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    // where each value is written (program inputs: nowhere, before everything)
    let mut def: HashMap<Value, (usize, Option<usize>)> = HashMap::default();
    // the VGPR values made of scalars, and the compares' answers (by the mask's low dword)
    let mut tags: HashMap<Value, Tag> = HashMap::default();
    let mut answers: HashMap<Value, Tag> = HashMap::default();
    for &b in &order {
        let block = &p.blocks[b];
        for phi in &block.phis {
            def.insert(phi.value, (b, None));
            if matches!(phi.reg, Reg::V(_)) {
                tags.insert(phi.value, Tag::Every);
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, w) in &inst.writes {
                def.insert(w, (b, Some(i)));
            }
            let tag = st.guards[b][i].map_or(Tag::Every, Tag::When);
            match kind(inst) {
                Some(Kind::Plain(w) | Kind::Select(w, _)) => {
                    tags.insert(w, tag);
                }
                Some(Kind::Compare(m)) => {
                    answers.insert(m, tag);
                }
                None => {}
            }
        }
    }
    let seen = std::cell::RefCell::new(Meets::default());
    // whether the lane bits `t` is built from are all written before block `b` is entered,
    // every time it is (their writers dominate it)
    let settled = |t: Bool, b: usize| {
        st.bools.support(t).iter().all(|a| a.values().all(|v| def.get(&v).is_none_or(|&(d, _)| d != b && dominates(d, b))))
    };
    // whether `t` holds in every lane that is in block `at` with all of `facts` holding
    // (asked again and again while the set settles: each question is answered once)
    let asked: std::cell::RefCell<HashMap<(Vec<(Bool, bool)>, usize, Bool), bool>> = Default::default();
    let implies = |facts: &[(Bool, bool)], at: usize, t: Bool| {
        let key = (facts.to_vec(), at, t);
        if let Some(&known) = asked.borrow().get(&key) {
            return known;
        }
        let steps = std::cell::Cell::new(STEPS);
        let r = implied(p, st, &def, &dominates, (&seen, &steps), (facts, at, &[]), t, DEPTH);
        asked.borrow_mut().insert(key, r);
        r
    };
    let held = |facts: &[(Bool, bool)], at: usize, tag: Option<Tag>| match tag {
        None => false,
        Some(Tag::Every) => true,
        Some(Tag::When(t)) => implies(facts, at, t),
    };
    // The largest set that keeps itself: start from every candidate and take out what
    // fails, until nothing does. (A value carried around a loop is made of scalars if what
    // enters the loop is and what the loop makes of it is.)
    loop {
        let mut changed = false;
        for &b in &order {
            let block = &p.blocks[b];
            for phi in &block.phis {
                let Some(&old) = tags.get(&phi.value) else {
                    continue;
                };
                // The lanes that hold it over every edge: all of them, or those of one
                // condition the edges' own follow from (EXEC inside a loop and the wider
                // EXEC the loop was entered with).
                let args: Option<Vec<(Tag, usize)>> = phi
                    .args
                    .iter()
                    .enumerate()
                    .map(|(k, a)| Some((tags.get(a).copied()?, block.preds.get(k).copied()?)))
                    .collect();
                let tag = args.and_then(|args| {
                    // (`c`: what is known of a lane on each edge beyond what holds in the
                    // block the edge leaves)
                    let over = |c: &dyn Fn(usize) -> Option<Bool>| {
                        args.iter().enumerate().all(|(k, &(t, q))| {
                            let mut facts = vec![(st.reach[q], true)];
                            facts.extend(c(k).map(|c| (c, true)));
                            held(&facts, q, Some(t))
                        })
                    };
                    if over(&|_| None) {
                        return Some(Tag::Every);
                    }
                    if let Some(c) = args.iter().find_map(|&(t, _)| match t {
                        Tag::When(c) if settled(c, b) && over(&|_| Some(c)) => Some(c),
                        _ => None,
                    }) {
                        return Some(Tag::When(c));
                    }
                    // The lanes of EXEC as it is joined at this very block (a loop that
                    // narrows EXEC once it is entered): on each edge that is the mask the
                    // edge brings, and the join is written together with this one.
                    let exec = block.phis.iter().find(|x| x.reg == Reg::S(EXEC))?.value;
                    let (&bit, edges) = (st.masks.get(&exec)?, st.phi_masks.get(&exec)?);
                    (st.bools.node(bit) == Some((Atom::Phi(exec), Bool::FALSE, Bool::TRUE))
                        && edges.len() == args.len()
                        && over(&|k| Some(edges[k])))
                    .then_some(Tag::When(bit))
                });
                if tag != Some(old) {
                    changed = true;
                    match tag {
                        Some(t) => tags.insert(phi.value, t),
                        None => tags.remove(&phi.value),
                    };
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                let Some(k) = kind(inst) else { continue };
                let there = match k {
                    Kind::Plain(w) | Kind::Select(w, _) => tags.contains_key(&w),
                    Kind::Compare(m) => answers.contains_key(&m),
                };
                if !there {
                    continue;
                }
                let mut facts = vec![(st.reach[b], true)];
                facts.extend(st.guards[b][i].map(|g| (g, true)));
                let mask = select_mask(inst);
                let mut ok = operands(p, inst).into_iter().all(|reg| match reg {
                    // (every vector instruction reads EXEC; [`kind`] takes none that names it)
                    Reg::S(c) if c == EXEC || c == EXEC + 1 => true,
                    Reg::S(c) if mask.is_some_and(|m| c == m || c == m + 1) => true,
                    Reg::S(_) => inst.read(reg).is_none_or(|x| !is_mask(x)),
                    Reg::V(_) => held(&facts, b, inst.read(reg).and_then(|x| tags.get(&x).copied())),
                    _ => false,
                });
                // a select: the lanes that run it ran the compare, whose answer is one for
                // the wave
                if let Kind::Select(_, m) = k {
                    ok = ok && held(&facts, b, answers.get(&m).copied());
                }
                if !ok {
                    match k {
                        Kind::Plain(w) | Kind::Select(w, _) => tags.remove(&w),
                        Kind::Compare(m) => answers.remove(&m),
                    };
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    // where each value is read: (block, instruction); a join's argument as `usize::MAX`
    let mut uses: HashMap<Value, Vec<(usize, usize)>> = HashMap::default();
    for (b, block) in p.blocks.iter().enumerate() {
        for phi in &block.phis {
            for &a in &phi.args {
                uses.entry(a).or_default().push((b, usize::MAX));
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, v) in &inst.reads {
                uses.entry(v).or_default().push((b, i));
            }
        }
    }
    // The reads.
    let mut made = Made::default();
    let Some(regions) = super::lower::lane_regions(st) else {
        return made;
    };
    let has_lane = |b: usize, g: Bool| {
        all.get(b).copied().unwrap_or(false)
            && (0..st.exits.len()).filter(|q| st.wide.contains(q)).any(|q| {
                let LaneExit::Branch { when, taken, not_taken } = st.exits[q] else {
                    return false;
                };
                let Some(any) = st.wave_any.get(q).copied().flatten() else {
                    return false;
                };
                // the edge the wave only takes with some lane for it (`when` holding
                // in one, or failing in one)
                let s = if any { taken } else { not_taken };
                taken != not_taken
                    && p.blocks[s].preds.as_slice() == [q]
                    && dominates(s, b)
                    && implies(&[(when, any), (st.reach[b], true)], b, g)
            })
    };
    for &b in &order {
        let Some(last) = p.blocks[b].insts.last() else { continue };
        if !matches!(last.name(), "s_cbranch_vccz" | "s_cbranch_vccnz") {
            continue;
        }
        let Some(m) = last.read(Reg::S(VCC)) else { continue };
        let Some(&(cb, Some(ci))) = def.get(&m) else { continue };
        let compare = &p.blocks[cb].insts[ci];
        let scalars = kind(compare) == Some(Kind::Compare(m))
            && operands(p, compare).into_iter().all(|reg| match reg {
                Reg::S(c) if c == EXEC || c == EXEC + 1 => true,
                Reg::S(_) => compare.read(reg).is_none_or(|x| !is_mask(x)),
                _ => false,
            });
        if scalars && st.guards[cb][ci].is_none_or(|g| has_lane(cb, g)) {
            made.tests.insert(b);
        }
    }
    for &b in &order {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if inst.name() != "v_readfirstlane_b32" {
                continue;
            }
            let Fields::Valu(v) = &inst.fields else { continue };
            let Some(&Operand::Vector { reg, .. }) = v.src.first() else {
                continue;
            };
            let Some(w) = inst.read(Reg::V(reg)) else { continue };
            let guard = st.guards[b][i];
            let mut facts = vec![(st.reach[b], true)];
            facts.extend(guard.map(|g| (g, true)));
            // a lane of EXEC here ran the instruction that made the value
            if !held(&facts, b, tags.get(&w).copied()) {
                continue;
            }
            // and there is one
            if let Some(g) = guard
                && !has_lane(b, g)
                && !unseen_when_empty(p, st, &uses, &implies, (b, i), g)
            {
                continue;
            }
            // What the read is made of, and whether every lane of the console wave that
            // holds it holds the same: see [`alike`].
            match alike(p, &def, &regions, w, b) {
                Ok((needed, compares)) => {
                    made.reads.insert((b, i));
                    made.needed.extend(needed);
                    made.compares.extend(compares);
                }
                Err(_) => {}
            }
        }
    }
    made
}

/// Whether the result of the first-lane read `at` (block, instruction), under the guard `g`,
/// is seen only where a lane of that EXEC is: what the console reads with no lane in EXEC
/// (lane 0's old register) then changes nothing, and the number the scalars make is as good.
///
/// Followed through scalar arithmetic (SOP instructions that write no lane mask, EXEC
/// included, and SCC): every other reader must be a vector instruction that is not a lane
/// operation (a lane outside EXEC keeps its own result whatever the operands) or a buffer or
/// image access (masked by EXEC), whose lanes, wherever it stands, are lanes for which `g`
/// held at the read. Any other reader, a join, a branch or a scalar load, says no.
fn unseen_when_empty(
    p: &Program,
    st: &Structured,
    uses: &HashMap<Value, Vec<(usize, usize)>>,
    implies: &dyn Fn(&[(Bool, bool)], usize, Bool) -> bool,
    at: (usize, usize),
    g: Bool,
) -> bool {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let Some(&(_, w)) = p.blocks[at.0].insts[at.1].writes.first() else { return false };
    let (mut work, mut seen) = (vec![w], HashSet::default());
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if seen.len() > 64 {
            return false;
        }
        for &(b, i) in uses.get(&v).map_or(&[][..], Vec::as_slice) {
            let Some(inst) = p.blocks[b].insts.get(i) else { return false };
            let name = inst.name();
            match &inst.fields {
                Fields::Sop { .. } => {
                    let plain = !name.starts_with("s_cbranch") && !name.contains("saveexec") && !name.starts_with("s_setreg");
                    let writes = inst.writes.iter().all(|&(r, x)| match r {
                        Reg::S(c) => c != EXEC && c != EXEC + 1 && !is_mask(x),
                        Reg::Scc => true,
                        _ => false,
                    });
                    if !plain || !writes {
                        return false;
                    }
                    work.extend(inst.writes.iter().map(|w| w.1));
                }
                Fields::Valu(_) | Fields::Buffer { .. } | Fields::Image { .. } if !name.contains("lane") => {
                    let mut facts = vec![(st.reach[b], true)];
                    facts.extend(st.guards[b][i].map(|x| (x, true)));
                    if !implies(&facts, b, g) || !implies(&facts, b, st.reach[at.0]) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
    }
    true
}

/// The values a first-lane read of `w` (in block `at`) is made of, and the compares among
/// them a select reads, if every lane of the console wave that gets to the read with `w`
/// holds the same value; else the block where that fails.
///
/// What a lane holds is what the scalars made along the lane's own path. That is one value
/// for the wave where every choice of path the values depend on is the whole wave's: no
/// value is made under a per-lane branch (in its region, [`super::lower::lane_regions`]) and
/// used where lanes that did not take that path, or took it another number of times (a
/// per-lane loop left at different rounds), stand too; and no join of them takes its value
/// by an edge that a per-lane branch chose. Each thread of the two host waves then computes
/// the value the console's first lane of EXEC holds, whichever lane that is.
fn alike(
    p: &Program,
    def: &HashMap<Value, (usize, Option<usize>)>,
    regions: &[(usize, Vec<bool>)],
    w: Value,
    at: usize,
) -> Result<(HashSet<Value>, HashSet<(usize, usize)>), usize> {
    // made in `d`, used in `u`: `d` in a per-lane region that `u` is not in
    let apart = |d: usize, u: usize| regions.iter().any(|(_, r)| r[d] && !r[u]);
    // a join some of whose ways in a per-lane branch chose
    let chosen = |b: usize| {
        regions.iter().any(|(x, r)| !r[b] && p.blocks[b].preds.iter().any(|&q| q == *x || r[q]))
    };
    let vectors = |b: usize, i: usize| {
        let inst = &p.blocks[b].insts[i];
        operands(p, inst)
            .into_iter()
            .filter(|r| matches!(r, Reg::V(_)))
            .filter_map(|r| inst.read(r))
            .collect::<Vec<Value>>()
    };
    let (mut needed, mut compares) = (HashSet::default(), HashSet::default());
    let mut seen: HashSet<(Value, usize)> = HashSet::default();
    let mut work = vec![(w, at)];
    while let Some((v, u)) = work.pop() {
        if !seen.insert((v, u)) {
            continue;
        }
        needed.insert(v);
        let Some(&(b, i)) = def.get(&v) else { continue };
        if apart(b, u) {
            return Err(p.blocks[u].offset);
        }
        match i {
            None => {
                if chosen(b) {
                    return Err(p.blocks[b].offset);
                }
                if let Some(phi) = p.blocks[b].phis.iter().find(|phi| phi.value == v) {
                    work.extend(phi.args.iter().map(|&a| (a, b)));
                }
            }
            Some(i) => {
                work.extend(vectors(b, i).into_iter().map(|a| (a, b)));
                if let Some(Kind::Select(_, m)) = kind(&p.blocks[b].insts[i])
                    && let Some(&(cb, Some(ci))) = def.get(&m)
                {
                    if apart(cb, b) {
                        return Err(p.blocks[b].offset);
                    }
                    compares.insert((cb, ci));
                    work.extend(vectors(cb, ci).into_iter().map(|a| (a, cb)));
                }
            }
        }
    }
    Ok((needed, compares))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure;

    // Synthetic GFX10 words. Scalar operand codes: s0-s105, vcc 106, exec 126, the integers
    // 0-64 from 128; a VGPR as a VALU source from 256.
    const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | op << 8 | ssrc0
    }
    const fn sopp(op: u32, at: u32, to: u32) -> u32 {
        0xBF80_0000 | op << 16 | (((to as i32 - at as i32 - 4) / 4) as u32 & 0xFFFF)
    }
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | vdst << 17 | op << 9 | src0
    }
    const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
        0x7C00_0000 | op << 17 | vsrc1 << 9 | src0
    }
    const VCC: u32 = 106;
    const EXEC: u32 = 126;
    const fn int(n: u32) -> u32 {
        128 + n
    }
    const fn v(n: u32) -> u32 {
        256 + n
    }
    const S_MOV_B32: u32 = 0x03;
    const S_MOV_B64: u32 = 0x04;
    const S_AND_SAVEEXEC_B64: u32 = 0x24;
    const S_CBRANCH_EXECZ: u32 = 0x08;
    const V_MOV_B32: u32 = 0x01;
    const V_READFIRSTLANE_B32: u32 = 0x02;
    const V_CMP_EQ_U32: u32 = 0xc2;
    const V_CMPX_EQ_U32: u32 = 0xd2;
    const S_ENDPGM: u32 = 0xBF81_0000;
    const S_CBRANCH_VCCNZ: u32 = 0x07;
    const fn vop3(op: u32, dst: u32, src0: u32, src1: u32) -> [u32; 2] {
        [0xD400_0000 | op << 16 | dst, src1 << 9 | src0]
    }

    fn program(words: &[u32], listing: &[&str]) -> (Program, Structured) {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let text: Vec<String> = crate::gfx10::decode(&code).unwrap().iter().map(|i| i.text(true)).collect();
        assert_eq!(text, listing);
        let p = crate::ir::build(&code, true, 8).unwrap();
        let st = structure::structure(&p).unwrap();
        (p, st)
    }

    /// A per-lane skip around code that reloads s27, which the compiler keeps in s60 and moves
    /// back before the lanes join (as a multi-copy submerged volume pass does):
    /// every thread holds the same s27 after the join, whether it ran the region or not. Without
    /// the move back, a thread that ran the region holds 7 where one that skipped it holds 5.
    #[test]
    fn a_scalar_moved_back_does_not_escape() {
        let words = |back: bool| {
            vec![
                sop1(S_MOV_B32, 27, int(5)),            // 0x00
                vopc(V_CMP_EQ_U32, int(0), 0),          // 0x04
                sop1(S_AND_SAVEEXEC_B64, 0, VCC),       // 0x08
                sopp(S_CBRANCH_EXECZ, 0x0c, 0x20),      // 0x0c
                sop1(S_MOV_B32, 60, 27),                // 0x10
                sop1(S_MOV_B32, 27, int(7)),            // 0x14
                vop1(V_MOV_B32, 1, 27),                 // 0x18
                if back { sop1(S_MOV_B32, 27, 60) } else { 0xBF80_0000 }, // 0x1c
                sop1(S_MOV_B64, EXEC, 0),               // 0x20
                vop1(V_MOV_B32, 2, 27),                 // 0x24
                S_ENDPGM,
            ]
        };
        let listing = |back: &'static str| {
            vec![
                "s_mov_b32 s27, 5",
                "v_cmp_eq_u32 vcc, 0, v0",
                "s_and_saveexec_b64 s[0:1], vcc",
                "s_cbranch_execz label_0020",
                "s_mov_b32 s60, s27",
                "s_mov_b32 s27, 7",
                "v_mov_b32 v1, s27",
                back,
                "s_mov_b64 exec, s[0:1]",
                "v_mov_b32 v2, s27",
                "s_endpgm",
            ]
        };
        let (p, st) = program(&words(true), &listing("s_mov_b32 s27, s60"));
        assert_eq!(super::super::lower::scalar_escapes(&p, &st), Some(vec![]));
        let (p, st) = program(&words(false), &listing("s_nop 0x0000"));
        assert!(super::super::lower::scalar_escapes(&p, &st).is_some_and(|e| !e.is_empty()));
    }

    /// A first-lane read of a value made of scalars under a guard no wave-wide branch shows has
    /// a lane: given what the scalars make where only the guard's lanes read the result, and
    /// left to the exchange where a lane outside the guard reads it too (with no lane in EXEC
    /// the console's read gives lane 0's old register).
    #[test]
    fn a_read_seen_only_under_its_guard_is_made() {
        let words = |outside: bool| {
            vec![
                vop1(V_MOV_B32, 1, 2),                  // 0x00 v1 = s2
                sop1(S_MOV_B64, 0, EXEC),               // 0x04
                vopc(V_CMPX_EQ_U32, int(0), 0),         // 0x08
                vop1(V_READFIRSTLANE_B32, 3, v(1)),     // 0x0c
                vop1(V_MOV_B32, 4, 3),                  // 0x10
                sop1(S_MOV_B64, EXEC, 0),               // 0x14
                if outside { vop1(V_MOV_B32, 5, 3) } else { 0xBF80_0000 }, // 0x18
                S_ENDPGM,
            ]
        };
        let listing = |last: &'static str| {
            vec![
                "v_mov_b32 v1, s2",
                "s_mov_b64 s[0:1], exec",
                "v_cmpx_eq_u32 exec, 0, v0",
                "v_readfirstlane_b32 s3, v1",
                "v_mov_b32 v4, s3",
                "s_mov_b64 exec, s[0:1]",
                last,
                "s_endpgm",
            ]
        };
        let reads = |p: &Program, st: &Structured| {
            let all = super::super::lower::all_lane_blocks(st).unwrap();
            let made = find(p, st, &all);
            made.reads.iter().map(|&(b, i)| p.blocks[b].insts[i].machine.offset).collect::<Vec<usize>>()
        };
        let (p, st) = program(&words(false), &listing("s_nop 0x0000"));
        assert_eq!(reads(&p, &st), [0x0c]);
        let (p, st) = program(&words(true), &listing("v_mov_b32 v5, s3"));
        assert_eq!(reads(&p, &st), Vec::<usize>::new());
    }

    #[test]
    fn a_branch_on_a_compare_of_scalars_is_one_test_for_the_wave() {
        let tests = |words: &[u32], listing: &[&str]| {
            let (p, st) = program(words, listing);
            let all = super::super::lower::all_lane_blocks(&st).unwrap();
            let mut at: Vec<usize> = find(&p, &st, &all)
                .tests
                .iter()
                .map(|&b| p.blocks[b].insts.last().unwrap().machine.offset)
                .collect();
            at.sort_unstable();
            at
        };
        let [lo, hi] = vop3(V_CMP_EQ_U32, VCC, 2, int(0));
        let of_scalars = [lo, hi, sopp(S_CBRANCH_VCCNZ, 0x08, 0x10), vop1(V_MOV_B32, 1, 2), S_ENDPGM];
        assert_eq!(
            tests(
                &of_scalars,
                &["v_cmp_eq_u32 vcc, s2, 0", "s_cbranch_vccnz label_0010", "v_mov_b32 v1, s2", "s_endpgm"],
            ),
            [0x08]
        );
        let of_a_lane_value = [
            vopc(V_CMP_EQ_U32, int(0), 0),
            sopp(S_CBRANCH_VCCNZ, 0x04, 0x0c),
            vop1(V_MOV_B32, 1, 2),
            S_ENDPGM,
        ];
        assert_eq!(
            tests(
                &of_a_lane_value,
                &["v_cmp_eq_u32 vcc, 0, v0", "s_cbranch_vccnz label_000C", "v_mov_b32 v1, s2", "s_endpgm"],
            ),
            Vec::<usize>::new()
        );
        let under_an_unproven_guard = [
            sop1(S_MOV_B64, 0, EXEC),
            vopc(V_CMPX_EQ_U32, int(0), 0),
            lo,
            hi,
            sopp(S_CBRANCH_VCCNZ, 0x10, 0x18),
            vop1(V_MOV_B32, 1, 2),
            sop1(S_MOV_B64, EXEC, 0),
            S_ENDPGM,
        ];
        assert_eq!(
            tests(
                &under_an_unproven_guard,
                &[
                    "s_mov_b64 s[0:1], exec",
                    "v_cmpx_eq_u32 exec, 0, v0",
                    "v_cmp_eq_u32 vcc, s2, 0",
                    "s_cbranch_vccnz label_0018",
                    "v_mov_b32 v1, s2",
                    "s_mov_b64 exec, s[0:1]",
                    "s_endpgm",
                ],
            ),
            Vec::<usize>::new()
        );
    }
}
