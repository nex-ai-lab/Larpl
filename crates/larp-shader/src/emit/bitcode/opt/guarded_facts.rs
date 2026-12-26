//! [`FOLD`](super::FOLD): monotone guarded-demand simplification of `select`
//! chains and `and` guards (`Module::simplify_guarded_uses`).
//!
//! A value's demand is two small sets of `i1` values: those known `true` and
//! those known `false` in every lane where the value is read. Using a monotone
//! lattice instead of a single-polar domain preserves facts when a `select`
//! is reached both as the false arm of another `select` and unguarded.
//!
//! Transfer, from a demand `d = (T, F)`:
//! - `select(c, t, f)`: `c` gets `d`; `t` gets `(T + conj(c), F)`; `f` gets
//!   `(T, F + disj(c))`, where `conj` splits an `and` tree into its leaves and
//!   `disj` an `or` tree. When `d` already says which way `c` goes, only that
//!   arm is read, with `d`, and `c` gets nothing known.
//! - `and(a, b)` (`i1`): `a` gets `d`, `b` gets `(T + conj(a), F)` (operands
//!   in id order).
//! - a phi: the facts whose definition dominates the phi's block, on every
//!   incoming value.
//! - a pure per-lane operation that cannot trap: `d` on every operand; any
//!   other: nothing.
//!
//! Every transfer only adds facts to what `d` holds, so the fixed point is
//! exact and independent of work-list order.

use super::super::{Bin, Func, Module, Op, Term, TypeDef, V, for_each_operand};
use super::{Effect, Tree, dominates, map_operands};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LaneDemand {
    control: bool,
    samples: bool,
    votes: bool,
}

impl LaneDemand {
    const NONE: Self = Self::of(false, false, false);
    const CONTROL: Self = Self::of(true, false, false);
    const SAMPLES: Self = Self::of(false, true, false);
    const CONTROL_SAMPLES: Self = Self::of(true, true, false);
    const SAMPLES_VOTES: Self = Self::of(false, true, true);
    const ALL: Self = Self::of(true, true, true);

    const fn of(control: bool, samples: bool, votes: bool) -> Self {
        Self { control, samples, votes }
    }
}

const LANE_DEMAND_TABLE: &[(u64, LaneDemand)] = &[
    (0x191e_caed_66ee_a3b1, LaneDemand::ALL),
    (0x2809_db6c_31de_483d, LaneDemand::CONTROL),
    (0x2889_c213_28c6_9e58, LaneDemand::SAMPLES_VOTES),
    (0x31d7_0320_7b51_549a, LaneDemand::SAMPLES_VOTES),
    (0x369c_be90_6ea7_2764, LaneDemand::CONTROL),
    (0x466e_c41d_3f9d_24c0, LaneDemand::CONTROL_SAMPLES),
    (0x5567_9a05_4764_9d0b, LaneDemand::CONTROL),
    (0x56f3_bf2d_9388_e5a7, LaneDemand::SAMPLES_VOTES),
    (0x5dc3_b259_8662_2949, LaneDemand::CONTROL_SAMPLES),
    (0x65de_113e_23fa_4fdd, LaneDemand::ALL),
    (0x804b_342c_b4b9_d1e9, LaneDemand::SAMPLES_VOTES),
    (0x89d0_8e56_1897_d4e5, LaneDemand::CONTROL),
    (0x9d1d_228b_02e5_6a96, LaneDemand::CONTROL),
    (0xab54_55fc_6abb_804f, LaneDemand::SAMPLES_VOTES),
    (0xabd7_a221_0689_8c66, LaneDemand::SAMPLES),
    (0xd7db_5773_1ada_919b, LaneDemand::ALL),
];

fn lane_demand_for(hash: u64) -> LaneDemand {
    match LANE_DEMAND_TABLE.binary_search_by_key(&hash, |&(h, _)| h) {
        Ok(at) => LANE_DEMAND_TABLE[at].1,
        Err(_) => LaneDemand::NONE,
    }
}

fn lane_demand_of(m: &Module) -> LaneDemand {
    if m.lane_pairs && crate::emit::lane_guard_demand_enabled() {
        lane_demand_for(crate::emit::by_hash::current_hash())
    } else {
        LaneDemand::NONE
    }
}

fn path_facts(m: &Module, tree: &Tree, b: usize) -> Facts {
    let mut facts = Facts::NONE;
    let mut cur = b;
    while cur != 0 {
        let parent = tree.idom[cur];
        if parent == usize::MAX || parent == cur {
            break;
        }
        if let [only] = tree.preds[cur].as_slice()
            && let Some(Term::CondBr(c, t, f)) = m.blocks[*only].term
            && t != f
        {
            facts = if t == cur { arm_true(&m.insts, facts, c) } else { arm_false(&m.insts, facts, c) };
        }
        cur = parent;
    }
    facts
}

fn is_true_const(m: &Module, v: V) -> bool {
    match v {
        V::Const(c) => matches!(
            m.consts.get(c as usize),
            Some((t, super::super::Const::Int(k)))
                if matches!(m.types[t.0 as usize], TypeDef::Int(1)) && (*k & 1) != 0
        ),
        _ => false,
    }
}

fn refuted(m: &Module, d: Facts, x: V, depth: u8) -> Facts {
    let V::Inst(id) = x else { return d };
    let inst = &m.insts[id as usize];
    if depth > 0 && matches!(m.types[inst.ty.0 as usize], TypeDef::Int(1)) {
        match inst.op {
            Op::Select(p, q, k) if is_true_const(m, k) => {
                return refuted(m, arm_true(&m.insts, d, p), q, depth - 1);
            }
            Op::Bin(Bin::Xor, z, k, _) if is_true_const(m, k) => return arm_true(&m.insts, d, z),
            Op::Bin(Bin::Xor, k, z, _) if is_true_const(m, k) => return arm_true(&m.insts, d, z),
            _ => {}
        }
    }
    arm_false(&m.insts, d, x)
}

fn earlier_true_arm(m: &Module, ext: LaneDemand, c: V, t: V, f: V) -> bool {
    ext.votes && is_true_const(m, f) && matches!((t, c), (V::Inst(ti), V::Inst(ci)) if ti < ci)
}

fn is_lod_sample(m: &Module, i: u32) -> bool {
    matches!(&m.insts[i as usize].op, Op::Call(f, _) if {
        let name = m.funcs[*f as usize].name.as_str();
        name.starts_with("dx.op.sampleLevel.") || name.starts_with("dx.op.sampleCmpLevelZero.")
    })
}

fn is_f32(m: &Module, v: V) -> bool {
    matches!(m.types[m.type_of(v).0 as usize], TypeDef::Float)
}

const MAX_SET: usize = 8;

/// Small sorted set of `i1` instruction ids; an insert into a full set is
/// dropped (fewer facts: still exact).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Set {
    items: [u32; MAX_SET],
    len: u8,
}

impl Set {
    const EMPTY: Self = Self {
        items: [0; MAX_SET],
        len: 0,
    };

    fn as_slice(&self) -> &[u32] {
        &self.items[..self.len as usize]
    }

    fn contains(&self, id: u32) -> bool {
        self.as_slice().binary_search(&id).is_ok()
    }

    fn insert(&mut self, id: u32) {
        if let Err(pos) = self.as_slice().binary_search(&id)
            && (self.len as usize) < MAX_SET
        {
            let len = self.len as usize;
            self.items.copy_within(pos..len, pos + 1);
            self.items[pos] = id;
            self.len += 1;
        }
    }

    /// The leaves of `v`'s tree of `bin` (`and` or `or`), at most 8 deep.
    fn leaves(insts: &[super::super::Inst], v: V, bin: Bin) -> Self {
        let mut out = Self::EMPTY;
        let mut stack = [(v, 8u8); 16];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let (cur, depth) = stack[sp];
            let V::Inst(id) = cur else { continue };
            match insts[id as usize].op {
                Op::Bin(b, x, y, _) if b == bin && depth > 0 && sp + 2 <= stack.len() => {
                    stack[sp] = (y, depth - 1);
                    stack[sp + 1] = (x, depth - 1);
                    sp += 2;
                }
                _ => out.insert(id),
            }
        }
        out
    }

    fn intersect(self, other: Self) -> Self {
        if self.len == 0 || other.len == 0 {
            return Self::EMPTY;
        }
        if self == other {
            return self;
        }
        let mut out = Self::EMPTY;
        for &id in self.as_slice() {
            if other.contains(id) {
                out.items[out.len as usize] = id;
                out.len += 1;
            }
        }
        out
    }

    fn union(mut self, other: Self) -> Self {
        for &id in other.as_slice() {
            self.insert(id);
        }
        self
    }

    fn filter_dom(self, def_block: &[usize], idom: &[usize], b: usize) -> Self {
        let mut out = Self::EMPTY;
        for &id in self.as_slice() {
            let gb = def_block[id as usize];
            if gb != usize::MAX && gb != b && dominates(idom, gb, b) {
                out.items[out.len as usize] = id;
                out.len += 1;
            }
        }
        out
    }
}

/// What is known where a value is read: `None` = not read at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Facts {
    t: Set,
    f: Set,
}

impl Facts {
    const NONE: Self = Self {
        t: Set::EMPTY,
        f: Set::EMPTY,
    };

    fn known(&self) -> bool {
        self.t.len > 0 || self.f.len > 0
    }
}

fn join(a: Option<Facts>, b: Facts) -> Facts {
    match a {
        None => b,
        Some(a) if !a.known() => a,
        Some(_) if !b.known() => b,
        Some(a) => Facts {
            t: a.t.intersect(b.t),
            f: a.f.intersect(b.f),
        },
    }
}

type Insts = [super::super::Inst];

fn implied_true(insts: &Insts, v: V, s: &Set, depth: u8) -> bool {
    let V::Inst(id) = v else { return false };
    if s.contains(id) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    match insts[id as usize].op {
        Op::Bin(Bin::And, a, b, _) => {
            implied_true(insts, a, s, depth - 1) && implied_true(insts, b, s, depth - 1)
        }
        Op::Bin(Bin::Or, a, b, _) => {
            implied_true(insts, a, s, depth - 1) || implied_true(insts, b, s, depth - 1)
        }
        _ => false,
    }
}

/// `v` is false: one of its `and` leaves is a known-false value, all of its
/// `or` leaves are, or it is `xor(x, true)` with `x` known true.
fn implied_false(m: &Module, v: V, d: &Facts, depth: u8) -> bool {
    let V::Inst(id) = v else { return false };
    if d.f.contains(id) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let inst = &m.insts[id as usize];
    match inst.op {
        Op::Bin(Bin::And, a, b, _) => {
            implied_false(m, a, d, depth - 1) || implied_false(m, b, d, depth - 1)
        }
        Op::Bin(Bin::Or, a, b, _) => {
            implied_false(m, a, d, depth - 1) && implied_false(m, b, d, depth - 1)
        }
        Op::Bin(Bin::Xor, a, b, _) if matches!(m.types[inst.ty.0 as usize], TypeDef::Int(1)) => {
            let is_true = |x: V| match x {
                V::Const(c) => matches!(
                    m.consts.get(c as usize),
                    Some((t, super::super::Const::Int(k)))
                        if matches!(m.types[t.0 as usize], TypeDef::Int(1)) && (*k & 1) != 0
                ),
                _ => false,
            };
            (is_true(b) && implied_true(&m.insts, a, &d.t, depth - 1))
                || (is_true(a) && implied_true(&m.insts, b, &d.t, depth - 1))
        }
        _ => false,
    }
}

fn implied_cond(m: &Module, c: V, d: &Facts, plan: super::hot4k::Plan) -> Option<bool> {
    if !d.known() {
        return None;
    }
    if plan == super::hot4k::Plan::Word
        && let Some(known) = known_word(m, c, d)
    {
        return Some(known);
    }
    if plan == super::hot4k::Plan::Exec
        && matches!(c, V::Inst(_))
        && m.int_bits(m.type_of(c)) == Some(1)
    {
        for (holds, set) in [(true, d.t), (false, d.f)] {
            for &id in set.as_slice() {
                if let Some(v) = m.guard_implies(V::Inst(id), holds, c, 4) {
                    return Some(v);
                }
            }
        }
    }
    if d.t.len != 0 && implied_true(&m.insts, c, &d.t, 8) {
        Some(true)
    } else if implied_false(m, c, d, 8) {
        Some(false)
    } else {
        None
    }
}

/// `c` itself first (a set that is full keeps it), then its leaves.
fn atoms(insts: &Insts, c: V, bin: Bin) -> Set {
    let V::Inst(id) = c else {
        return Set::EMPTY;
    };
    let mut s = Set::EMPTY;
    s.insert(id);
    if matches!(insts[id as usize].op, Op::Bin(op, ..) if op == bin) {
        s = s.union(Set::leaves(insts, c, bin));
    }
    s
}

fn arm_true(insts: &Insts, d: Facts, c: V) -> Facts {
    Facts {
        t: d.t.union(atoms(insts, c, Bin::And)),
        f: d.f,
    }
}

fn arm_false(insts: &Insts, d: Facts, c: V) -> Facts {
    Facts {
        t: d.t,
        f: d.f.union(atoms(insts, c, Bin::Or)),
    }
}

fn is_i1_and(m: &Module, i: u32) -> Option<(V, V)> {
    match m.insts[i as usize].op {
        Op::Bin(Bin::And, a, b, _)
            if matches!(m.types[m.insts[i as usize].ty.0 as usize], TypeDef::Int(1)) =>
        {
            Some((a, b))
        }
        _ => None,
    }
}

fn can_propagate(m: &Module, funcs: &[Func], effects: &[Effect], i: u32) -> bool {
    let inst = &m.insts[i as usize];
    match &inst.op {
        Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, _, _, _)
            if matches!(m.types[inst.ty.0 as usize], TypeDef::Int(_)) =>
        {
            false
        }
        Op::Bin(..) | Op::Cmp(..) | Op::Cast(..) | Op::Extract(..) | Op::Select(..) => true,
        Op::Call(f, args) => {
            if effects[*f as usize] != Effect::Pure {
                return false;
            }
            let name = funcs[*f as usize].name.as_str();
            let name = name.strip_prefix("dx.op.").unwrap_or(name);
            m.is_speculatable_pure_call(name, args)
        }
        _ => false,
    }
}

impl Module {
    /// Monotone guarded-demand simplification over `select` chains and `and` guards.
    pub(super) fn simplify_guarded_uses(
        &mut self,
        plan: super::hot4k::Plan,
        tree: &mut Option<Tree>,
    ) -> bool {
        let ext = lane_demand_of(self);
        self.simplify_guarded_uses_with(ext, plan, tree)
    }

    fn simplify_guarded_uses_with(
        &mut self,
        ext: LaneDemand,
        plan: super::hot4k::Plan,
        tree: &mut Option<Tree>,
    ) -> bool {
        if self.blocks.is_empty() || self.insts.is_empty() {
            return false;
        }
        #[cfg(test)]
        if super::FRESH_TREES.get() {
            *tree = None;
        }
        let tree = tree.get_or_insert_with(|| self.dominator_tree());
        let effects = self.effects();
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }

        let mut demand: Vec<Option<Facts>> = vec![None; self.insts.len()];
        let mut in_work = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let push = |demand: &mut [Option<Facts>],
                    in_work: &mut [bool],
                    work: &mut Vec<u32>,
                    v: V,
                    d: Facts| {
            if let V::Inst(idx) = v {
                let u = idx as usize;
                if def_block[u] != usize::MAX {
                    if demand[u].is_some_and(|old| !old.known()) {
                        return;
                    }
                    let merged = join(demand[u], d);
                    if Some(merged) != demand[u] {
                        demand[u] = Some(merged);
                        if !in_work[u] {
                            in_work[u] = true;
                            work.push(idx);
                        }
                    }
                }
            }
        };

        for &b in &tree.order {
            let seed = if ext.control { path_facts(self, tree, b) } else { Facts::NONE };
            for &i in &self.blocks[b].body {
                if self.has_effect(&effects, i) {
                    push(&mut demand, &mut in_work, &mut work, V::Inst(i), seed);
                }
            }
            if let Some(Term::CondBr(c, ..)) = self.blocks[b].term {
                push(&mut demand, &mut in_work, &mut work, c, Facts::NONE);
            }
        }

        while let Some(i) = work.pop() {
            in_work[i as usize] = false;
            let Some(d) = demand[i as usize] else { continue };
            if let Some((a, b)) = is_i1_and(self, i) {
                let (first, second) = if a <= b { (a, b) } else { (b, a) };
                push(&mut demand, &mut in_work, &mut work, first, d);
                if matches!(second, V::Inst(_)) {
                    let sd = arm_true(&self.insts, d, first);
                    push(&mut demand, &mut in_work, &mut work, second, sd);
                }
                continue;
            }
            match &self.insts[i as usize].op {
                &Op::Select(c, t, f) => {
                    if let Some(want) = implied_cond(self, c, &d, plan) {
                        push(&mut demand, &mut in_work, &mut work, c, Facts::NONE);
                        push(&mut demand, &mut in_work, &mut work, if want { t } else { f }, d);
                    } else if earlier_true_arm(self, ext, c, t, f) {
                        push(&mut demand, &mut in_work, &mut work, t, d);
                        let cd = refuted(self, d, t, 4);
                        push(&mut demand, &mut in_work, &mut work, c, cd);
                    } else {
                        push(&mut demand, &mut in_work, &mut work, c, d);
                        if matches!(t, V::Inst(_)) {
                            let td = arm_true(&self.insts, d, c);
                            push(&mut demand, &mut in_work, &mut work, t, td);
                        }
                        if matches!(f, V::Inst(_)) {
                            let fd = arm_false(&self.insts, d, c);
                            push(&mut demand, &mut in_work, &mut work, f, fd);
                        }
                    }
                }
                Op::Phi(inc) => {
                    let pb = def_block[i as usize];
                    let prop = Facts {
                        t: d.t.filter_dom(&def_block, &tree.idom, pb),
                        f: d.f.filter_dom(&def_block, &tree.idom, pb),
                    };
                    for &(v, _) in inc {
                        push(&mut demand, &mut in_work, &mut work, v, prop);
                    }
                }
                op => {
                    if !d.known() {
                        for_each_operand(op, |v| {
                            push(&mut demand, &mut in_work, &mut work, v, Facts::NONE);
                        });
                    } else {
                        let sample = ext.samples && is_lod_sample(self, i);
                        let prop = if sample
                            || can_propagate(self, &self.funcs, &effects, i)
                            || (ext.control && self.has_effect(&effects, i))
                        {
                            d
                        } else {
                            Facts::NONE
                        };
                        for_each_operand(op, |v| {
                            let vd = if sample && !is_f32(self, v) { Facts::NONE } else { prop };
                            push(&mut demand, &mut in_work, &mut work, v, vd);
                        });
                    }
                }
            }
        }

        let (true_k, false_k) = (self.bool(true), self.bool(false));
        let subst = |m: &Module, mut v: V, d: &Facts| -> V {
            if !matches!(v, V::Inst(_)) || !d.known() {
                return v;
            }
            while let V::Inst(s) = v
                && let Op::Select(c, t, f) = m.insts[s as usize].op
                && let Some(want) = implied_cond(m, c, d, plan)
            {
                v = if want { t } else { f };
            }
            match implied_cond(m, v, d, plan) {
                Some(true) => true_k,
                Some(false) => false_k,
                None => v,
            }
        };
        let mut changed = false;

        // Phis first, then bodies in reverse dominator order and reverse
        // instruction order: every consumer reads a select's operands before
        // that select is rewritten.
        for &b in &tree.order {
            for n in 0..self.blocks[b].phis.len() {
                let p = self.blocks[b].phis[n];
                let Some(d) = demand[p as usize] else { continue };
                if !d.known() {
                    continue;
                }
                let pd = Facts {
                    t: d.t.filter_dom(&def_block, &tree.idom, b),
                    f: d.f.filter_dom(&def_block, &tree.idom, b),
                };
                if !pd.known() {
                    continue;
                }
                let Op::Phi(ref inc) = self.insts[p as usize].op else {
                    continue;
                };
                let mut updated: Option<Vec<(V, usize)>> = None;
                for (idx, &(v, _)) in inc.iter().enumerate() {
                    let nv = subst(self, v, &pd);
                    if nv != v {
                        updated.get_or_insert_with(|| inc.clone())[idx].0 = nv;
                    }
                }
                if let Some(buf) = updated {
                    self.insts[p as usize].op = Op::Phi(buf);
                    changed = true;
                }
            }
        }

        let mut operands = Vec::new();
        for &b in tree.order.iter().rev() {
            for n in (0..self.blocks[b].body.len()).rev() {
                let i = self.blocks[b].body[n];
                let Some(d) = demand[i as usize] else { continue };
                if let Some((a, b2)) = is_i1_and(self, i) {
                    let (a_first, first, second) =
                        if a <= b2 { (true, a, b2) } else { (false, b2, a) };
                    let sd = arm_true(&self.insts, d, first);
                    let nfirst = subst(self, first, &d);
                    let nsecond = subst(self, second, &sd);
                    let (na, nb) = if a_first {
                        (nfirst, nsecond)
                    } else {
                        (nsecond, nfirst)
                    };
                    if (na, nb) != (a, b2) {
                        self.insts[i as usize].op = Op::Bin(Bin::And, na, nb, 0);
                        changed = true;
                    }
                    continue;
                }
                match self.insts[i as usize].op {
                    Op::Select(c, t, f) => {
                        if implied_cond(self, c, &d, plan).is_some() {
                            // Every live consumer unwraps `i` directly.
                            continue;
                        }
                        if earlier_true_arm(self, ext, c, t, f) {
                            let cd = refuted(self, d, t, 4);
                            let nc = subst(self, c, &cd);
                            let nt = subst(self, t, &d);
                            if (nc, nt) != (c, t) {
                                self.insts[i as usize].op = Op::Select(nc, nt, f);
                                changed = true;
                            }
                            continue;
                        }
                        let td = arm_true(&self.insts, d, c);
                        let fd = arm_false(&self.insts, d, c);
                        let nc = subst(self, c, &d);
                        let nt = subst(self, t, &td);
                        let nf = subst(self, f, &fd);
                        if (nc, nt, nf) != (c, t, f) {
                            self.insts[i as usize].op = Op::Select(nc, nt, nf);
                            changed = true;
                        }
                    }
                    _ => {
                        let sample = ext.samples && is_lod_sample(self, i);
                        if !d.known()
                            || !(sample
                                || can_propagate(self, &self.funcs, &effects, i)
                                || (ext.control && self.has_effect(&effects, i)))
                        {
                            continue;
                        }
                        operands.clear();
                        let mut inst_changed = false;
                        for_each_operand(&self.insts[i as usize].op, |v| {
                            let nv = if sample && !is_f32(self, v) {
                                v
                            } else {
                                subst(self, v, &d)
                            };
                            inst_changed |= nv != v;
                            operands.push(nv);
                        });
                        if inst_changed {
                            let mut replacements = operands.iter().copied();
                            map_operands(&mut self.insts[i as usize].op, |_| {
                                replacements.next().unwrap()
                            });
                            changed = true;
                        }
                    }
                }
            }
        }
        changed
    }
}

// Match (word & mask) == bits and its inverse, including single-bit tests.
fn word_test(m: &Module, c: V) -> Option<(V, u32, u32, bool)> {
    use super::pred;
    let &Op::Cmp(p, a, b) = m.op_of(c)? else {
        return None;
    };
    if !matches!(p, pred::EQ | pred::NE) {
        return None;
    }
    let split = |x, y| match (m.int_k(x), m.int_k(y)) {
        (Some((32, k)), None) => Some((y, k as u32)),
        (None, Some((32, k))) => Some((x, k as u32)),
        _ => None,
    };
    let (v, mut bits) = split(a, b)?;
    let &Op::Bin(Bin::And, x, y, 0) = m.op_of(v)? else {
        return None;
    };
    let (mut word, mut mask) = split(x, y)?;
    if mask == 0 || bits & !mask != 0 {
        return None;
    }
    if let Some(&Op::Bin(Bin::LShr, w, k, 0)) = m.op_of(word)
        && let Some((32, s @ 1..=31)) = m.int_k(k)
        && mask <= u32::MAX >> s
    {
        word = w;
        mask <<= s;
        bits <<= s;
    }
    matches!(word, V::Inst(_)).then_some((word, mask, bits, p == pred::EQ))
}

// A failed multi-bit equality does not say which bit was wrong.
// A single contradictory bit disproves an equality. Proving one requires
// every tested bit to be known, on the exact same SSA word.
fn known_word(m: &Module, c: V, d: &Facts) -> Option<bool> {
    let (word, mask, bits, eq) = word_test(m, c)?;
    let mut known = 0;
    for (holds, set) in [(true, d.t), (false, d.f)] {
        for &id in set.as_slice() {
            let Some((w, k, mut val, is_eq)) = word_test(m, V::Inst(id)) else {
                continue;
            };
            if w != word {
                continue;
            }
            if holds != is_eq {
                if !k.is_power_of_two() {
                    continue;
                }
                val ^= k;
            }
            if (bits ^ val) & mask & k != 0 {
                return Some(!eq);
            }
            known |= k;
        }
    }
    (known & mask == mask).then_some(eq)
}

#[cfg(test)]
mod word_tests {
    use super::super::pred;
    use super::*;

    fn test(m: &mut Module, word: V, mask: u32, val: u32, pred: u8) -> V {
        let k = m.i32(mask);
        let v = m.bin(0, Bin::And, k, word);
        let rhs = m.i32(val);
        m.cmp(0, pred, rhs, v)
    }

    #[test]
    fn different_bits_combine_only_on_the_same_word() {
        let mut m = Module::default();
        m.new_block();
        let ty = m.int(32);
        let x = m.phi(0, ty);
        let y = m.phi(0, ty);
        let twelve = m.i32(12);
        let high = m.bin(0, Bin::LShr, x, twelve);
        let a = test(&mut m, high, 1, 1, pred::EQ);
        let b = test(&mut m, x, 1, 0, pred::NE);
        let both = test(&mut m, x, 4097, 4097, pred::EQ);
        let other = test(&mut m, y, 4097, 4097, pred::EQ);
        let d = arm_true(&m.insts, Facts::NONE, a);
        assert_eq!(known_word(&m, both, &d), None);
        let yes = arm_true(&m.insts, d, b);
        assert_eq!(known_word(&m, both, &yes), Some(true));
        assert_eq!(known_word(&m, other, &yes), None);
        assert_eq!(
            known_word(&m, both, &arm_false(&m.insts, d, b)),
            Some(false)
        );
        // A false multi-bit equality does not identify which bit differs.
        let no = arm_false(&m.insts, Facts::NONE, both);
        assert_eq!(known_word(&m, a, &no), None);
        assert_eq!(known_word(&m, b, &no), None);
    }

    #[test]
    fn no_truncated_shifts_or_non_equality_inferences() {
        let mut m = Module::default();
        m.new_block();
        let ty = m.int(32);
        let x = m.phi(0, ty);
        let sign = test(&mut m, x, 1 << 31, 0, pred::EQ);
        let d = arm_false(&m.insts, Facts::NONE, sign);
        for (n, k, want) in [(31, 1, Some(true)), (31, 3, None), (32, 1, None)] {
            let amount = m.i32(n);
            let high = m.bin(0, Bin::LShr, x, amount);
            let c = test(&mut m, high, k, 1, pred::EQ);
            assert_eq!(known_word(&m, c, &d), want);
        }
        let lt = test(&mut m, x, 1 << 31, 1 << 31, pred::IULT);
        assert_eq!(known_word(&m, lt, &d), None);
    }
    #[test]
    fn four_bit_implications_match_the_complete_truth_table() {
        let mut m = Module::default();
        m.new_block();
        let ty = m.int(32);
        let x = m.phi(0, ty);
        let mut cases = Vec::new();
        for k in 1..16u32 {
            for v in 0..=k {
                if v & !k != 0 {
                    continue;
                }
                for p in [pred::EQ, pred::NE] {
                    let c = test(&mut m, x, k, v, p);
                    let truth = (0..16).fold(0u16, |mask, i| {
                        mask | (u16::from((i & k == v) == (p == pred::EQ)) << i)
                    });
                    cases.push((c, truth));
                }
            }
        }
        let mut proofs = 0;
        for &(guard, mask) in &cases {
            for (d, lanes) in [
                (arm_true(&m.insts, Facts::NONE, guard), mask),
                (arm_false(&m.insts, Facts::NONE, guard), !mask),
            ] {
                for &(cond, truth) in &cases {
                    if let Some(result) = known_word(&m, cond, &d) {
                        assert_eq!(lanes & truth, if result { lanes } else { 0 });
                        proofs += 1;
                    }
                }
            }
        }
        assert!(proofs > 1000);
    }
}

impl Module {
    // PHI operands are read on incoming edges. Specialize just that use,
    // never the shared definition or another predecessor. An outer select
    // gives the same proof for the arm it actually reads.
    pub(super) fn branch_guards(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            for &i in &self.blocks[b].phis {
                let Op::Phi(ref inc) = self.insts[i as usize].op else {
                    continue;
                };
                let mut edits = vec![];
                for (k, &(v, pred)) in inc.iter().enumerate() {
                    if let Some(Term::CondBr(guard, yes, no)) = self.blocks[pred].term
                        && yes != no
                        && (b == yes || b == no)
                        && let Some(&Op::Select(c, t, f)) = self.op_of(v)
                        && matches!(c, V::Inst(_))
                        && matches!(guard, V::Inst(_))
                        && let Some(take) = self.guard_implies(guard, b == yes, c, 6)
                    {
                        edits.push((k, if take { t } else { f }));
                    }
                }
                if let Op::Phi(ref mut inc) = self.insts[i as usize].op {
                    for (k, v) in edits {
                        inc[k].0 = v;
                        changed = true;
                    }
                }
            }
            for &i in &self.blocks[b].body {
                let Op::Select(c, t, f) = self.insts[i as usize].op else {
                    continue;
                };
                let peel = |v, holds| {
                    if let Some(&Op::Select(inner, x, y)) = self.op_of(v)
                        && matches!(c, V::Inst(_))
                        && matches!(inner, V::Inst(_))
                        && let Some(take) = self.guard_implies(c, holds, inner, 6)
                    {
                        if take { x } else { y }
                    } else {
                        v
                    }
                };
                let (nt, nf) = (peel(t, true), peel(f, false));
                if (nt, nf) != (t, f) {
                    self.insts[i as usize].op = Op::Select(c, nt, nf);
                    changed = true;
                }
            }
        }
        changed
    }
}
#[cfg(test)]
mod edge_tests {
    use super::super::pred;
    use super::*;

    #[test]
    fn phi_fact_is_local_to_its_incoming_edge() {
        let mut m = Module::default();
        let (entry, other, join) = (m.new_block(), m.new_block(), m.new_block());
        let ty = m.int(32);
        let x = m.phi(entry, ty);
        let zero = m.i32(0);
        let one = m.i32(1);
        let cond = m.cmp(entry, pred::NE, x, zero);
        let sel = m.select(entry, cond, one, zero);
        m.terminate(entry, Term::CondBr(cond, other, join));
        m.terminate(other, Term::Br(join));
        let ph = m.phi(join, ty);
        m.set_phi(ph, vec![(sel, entry), (sel, other)]);
        m.terminate(join, Term::Ret);
        assert!(m.branch_guards());
        let Some(Op::Phi(xs)) = m.op_of(ph) else {
            panic!()
        };
        assert_eq!(xs, &[(zero, entry), (sel, other)]);
        assert!(!m.branch_guards());
    }

    #[test]
    fn a_shared_destination_carries_no_edge_fact() {
        let mut m = Module::default();
        let (entry, join) = (m.new_block(), m.new_block());
        let ty = m.int(32);
        let x = m.phi(entry, ty);
        let zero = m.i32(0);
        let cond = m.cmp(entry, pred::NE, x, zero);
        let v = m.select(entry, cond, x, zero);
        m.terminate(entry, Term::CondBr(cond, join, join));
        let p = m.phi(join, ty);
        m.set_phi(p, vec![(v, entry)]);
        m.terminate(join, Term::Ret);
        assert!(!m.branch_guards());
    }
}

#[cfg(test)]
mod exec_tests {
    use super::super::hot4k::Plan;
    use super::super::pred;
    use super::*;

    #[test]
    fn true_masked_predicate_requires_both_inputs_but_false_does_not() {
        let mut m = Module::default();
        m.new_block();
        let ty = m.int(32);
        let x = m.phi(0, ty);
        let y = m.phi(0, ty);
        let z = m.i32(0);
        let mask = m.cmp(0, pred::NE, x, z);
        let p = m.cmp(0, pred::NE, y, z);
        let no = m.bool(false);
        let guard = m.select(0, mask, p, no);
        let on = arm_true(&m.insts, Facts::NONE, guard);
        let off = arm_false(&m.insts, Facts::NONE, guard);
        for v in [mask, p] {
            assert_eq!(implied_cond(&m, v, &on, Plan::Exec), Some(true));
            assert_eq!(implied_cond(&m, v, &off, Plan::Exec), None);
            assert_eq!(implied_cond(&m, v, &on, Plan::Stock), None);
            assert_eq!(implied_cond(&m, v, &join(Some(on), off), Plan::Exec), None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{Attr, Cast, Const, Ty, pred};
    use super::*;
    use crate::emit::shader::Shader;

    const GRID: [u32; 5] = [0, 1, 0x7fc0_0000, 0x8000_0000, 0x3f80_0000];
    const VOTES: LaneDemand = LaneDemand::of(false, false, true);

    fn mix(a: u64, b: u64) -> u64 {
        (a ^ b.wrapping_mul(0x9e37_79b9_7f4a_7c15)).rotate_left(23).wrapping_mul(0xff51_afd7_ed55_8ccd)
    }

    fn mask(m: &Module, ty: Ty) -> u64 {
        match m.types[ty.0 as usize] {
            TypeDef::Int(1) => 1,
            TypeDef::Int(_) | TypeDef::Float => 0xffff_ffff,
            _ => u64::MAX,
        }
    }

    fn float(m: &Module, ty: Ty) -> bool {
        matches!(m.types[ty.0 as usize], TypeDef::Float)
    }

    struct Machine<'a> {
        m: &'a Module,
        inputs: &'a [u32],
        values: Vec<u64>,
        loads: usize,
        seen: Vec<(u32, u64)>,
    }

    impl Machine<'_> {
        fn get(&self, v: V) -> u64 {
            let raw = match v {
                V::Inst(i) => self.values[i as usize],
                V::Const(c) => match &self.m.consts[c as usize].1 {
                    Const::Int(k) => *k as u64,
                    Const::Float(bits) => u64::from(*bits),
                    _ => 0,
                },
                V::Global(g) => return 0x1_0000_0000 | u64::from(g),
                V::Func(f) => return 0x2_0000_0000 | u64::from(f),
            };
            raw & mask(self.m, self.m.type_of(v))
        }

        fn input(&mut self) -> u64 {
            let v = self.inputs[self.loads % self.inputs.len()];
            self.loads += 1;
            u64::from(v)
        }

        fn call(&mut self, i: u32, f: u32, args: &[V]) -> u64 {
            let m = self.m;
            let name = m.funcs[f as usize].name.as_str();
            let all: Vec<u64> = args.iter().map(|&v| self.get(v)).collect();
            let folded = all.iter().fold(u64::from(f), |acc, &v| mix(acc, v));
            let lod_sample =
                name.starts_with("dx.op.sampleLevel.") || name.starts_with("dx.op.sampleCmpLevelZero.");
            if lod_sample {
                for (&v, &x) in args.iter().zip(&all) {
                    if !float(m, m.type_of(v)) {
                        self.seen.push((i, x));
                    }
                }
                return folded;
            }
            match super::super::effect(&m.funcs[f as usize]) {
                Effect::Pure => folded,
                Effect::Reads => {
                    self.seen.extend(all.iter().map(|&x| (i, x)));
                    folded
                }
                Effect::Lanes => {
                    self.seen.extend(all.iter().map(|&x| (i, x)));
                    self.input()
                }
                Effect::Writes => {
                    self.seen.extend(all.iter().map(|&x| (i, x)));
                    0
                }
            }
        }

        fn step(&mut self, i: u32) {
            let m = self.m;
            let inst = &m.insts[i as usize];
            let value = match &inst.op {
                &Op::Bin(op, a, b, _) => {
                    let (x, y) = (self.get(a), self.get(b));
                    if float(m, inst.ty) {
                        let (x, y) = (f32::from_bits(x as u32), f32::from_bits(y as u32));
                        let r = match op {
                            Bin::Add => x + y,
                            Bin::Sub => x - y,
                            Bin::Mul => x * y,
                            _ => panic!("float {op:?}"),
                        };
                        u64::from(r.to_bits())
                    } else {
                        match op {
                            Bin::Add => x.wrapping_add(y),
                            Bin::Sub => x.wrapping_sub(y),
                            Bin::And => x & y,
                            Bin::Or => x | y,
                            Bin::Xor => x ^ y,
                            Bin::UDiv => x.checked_div(y).expect("division by zero"),
                            _ => panic!("integer {op:?}"),
                        }
                    }
                }
                &Op::Cmp(p, a, b) => {
                    let (x, y) = (self.get(a), self.get(b));
                    let (fx, fy) = (f32::from_bits(x as u32), f32::from_bits(y as u32));
                    u64::from(match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IULT => x < y,
                        pred::OLT => fx < fy,
                        pred::UNE => fx != fy,
                        _ => panic!("predicate {p}"),
                    })
                }
                &Op::Select(c, t, f) => {
                    if self.get(c) & 1 == 1 {
                        self.get(t)
                    } else {
                        self.get(f)
                    }
                }
                &Op::Cast(_, v) => self.get(v),
                &Op::Extract(agg, at) => mix(self.get(agg), u64::from(at)),
                Op::Gep(_, base, at) => at.iter().fold(self.get(*base), |acc, &v| mix(acc, self.get(v))),
                &Op::Load(ptr) => {
                    let at = self.get(ptr);
                    self.seen.push((i, at));
                    self.input()
                }
                &Op::Store(ptr, v) => {
                    let (at, v) = (self.get(ptr), self.get(v));
                    self.seen.extend([(i, at), (i, v)]);
                    0
                }
                Op::Call(f, args) => self.call(i, *f, args),
                op => panic!("unsupported {op:?}"),
            };
            self.values[i as usize] = value & mask(m, inst.ty);
        }
    }

    fn run(m: &Module, inputs: &[u32]) -> Vec<(u32, u64)> {
        let mut vm = Machine {
            m,
            inputs,
            values: vec![0; m.insts.len()],
            loads: 0,
            seen: Vec::new(),
        };
        let (mut at, mut from) = (0usize, usize::MAX);
        for _ in 0..64 {
            let incoming: Vec<(u32, u64)> = m.blocks[at]
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(inc) = &m.insts[p as usize].op else { unreachable!() };
                    let &(v, _) = inc.iter().find(|&&(_, b)| b == from).expect("phi edge");
                    (p, vm.get(v))
                })
                .collect();
            for (p, v) in incoming {
                vm.values[p as usize] = v;
            }
            for &i in &m.blocks[at].body {
                vm.step(i);
            }
            let next = match m.blocks[at].term.expect("terminated block") {
                Term::Ret => return vm.seen,
                Term::Br(b) => b,
                Term::CondBr(c, t, f) => {
                    if vm.get(c) & 1 == 1 {
                        t
                    } else {
                        f
                    }
                }
            };
            (from, at) = (at, next);
        }
        panic!("no return");
    }

    fn rewritten(build: fn() -> (Shader, Vec<V>), ext: LaneDemand, loads: u32) -> (Module, Vec<V>) {
        let before = build().0.m;
        let (after, marks) = build();
        let mut after = after.m;
        after.simplify_guarded_uses_with(ext, super::super::hot4k::Plan::Stock, &mut None);
        let mut inputs = vec![0u32; loads as usize];
        for n in 0..GRID.len().pow(loads) {
            let mut digits = n;
            for slot in &mut inputs {
                *slot = GRID[digits % GRID.len()];
                digits /= GRID.len();
            }
            assert_eq!(run(&before, &inputs), run(&after, &inputs), "{ext:?} {inputs:x?}");
        }
        (after, marks)
    }

    fn operands(m: &Module, inst: V) -> Vec<V> {
        let V::Inst(i) = inst else { panic!("not an instruction") };
        let mut out = Vec::new();
        for_each_operand(&m.insts[i as usize].op, |v| out.push(v));
        out
    }

    fn stored(m: &Module, block: usize) -> V {
        m.blocks[block]
            .body
            .iter()
            .find_map(|&i| match m.insts[i as usize].op {
                Op::Store(_, v) => Some(v),
                _ => None,
            })
            .expect("a store")
    }

    fn flag(s: &mut Shader, block: usize, ptr: V) -> V {
        let zero = s.m.i32(0);
        let raw = s.m.load(block, ptr);
        s.m.cmp(block, pred::NE, raw, zero)
    }

    fn branch_arms() -> (Shader, Vec<V>) {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let (then, other, exit) = (s.m.new_block(), s.m.new_block(), s.m.new_block());
        let ptr = s.m.global("v", s.t.i32, 3);
        let mask = flag(&mut s, entry, ptr);
        let x = s.m.load(entry, ptr);
        let y = s.m.load(entry, ptr);
        let taken = s.m.select(entry, mask, x, y);
        let skipped = s.m.select(entry, mask, y, x);
        s.m.terminate(entry, Term::CondBr(mask, then, other));
        s.m.store(then, ptr, taken);
        s.m.terminate(then, Term::Br(exit));
        s.m.store(other, ptr, skipped);
        s.m.terminate(other, Term::Br(exit));
        s.m.terminate(exit, Term::Ret);
        (s, vec![x, taken, skipped])
    }

    #[test]
    fn control_facts_fold_a_store_under_either_arm() {
        let (m, marks) = rewritten(branch_arms, LaneDemand::CONTROL, 3);
        assert_eq!(stored(&m, 1), marks[0]);
        assert_eq!(stored(&m, 2), marks[0]);
        let (m, marks) = rewritten(branch_arms, LaneDemand::NONE, 3);
        assert_eq!(stored(&m, 1), marks[1]);
        assert_eq!(stored(&m, 2), marks[2]);
    }

    fn branch_join() -> (Shader, Vec<V>) {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let (then, exit) = (s.m.new_block(), s.m.new_block());
        let ptr = s.m.global("v", s.t.i32, 3);
        let mask = flag(&mut s, entry, ptr);
        let x = s.m.load(entry, ptr);
        let y = s.m.load(entry, ptr);
        let picked = s.m.select(entry, mask, x, y);
        s.m.terminate(entry, Term::CondBr(mask, then, exit));
        s.m.terminate(then, Term::Br(exit));
        s.m.store(exit, ptr, picked);
        s.m.terminate(exit, Term::Ret);
        (s, vec![picked])
    }

    #[test]
    fn control_facts_stop_at_a_block_with_two_predecessors() {
        let (m, marks) = rewritten(branch_join, LaneDemand::ALL, 3);
        assert_eq!(stored(&m, 2), marks[0]);
    }

    fn branch_to_one_block() -> (Shader, Vec<V>) {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let exit = s.m.new_block();
        let ptr = s.m.global("v", s.t.i32, 3);
        let mask = flag(&mut s, entry, ptr);
        let x = s.m.load(entry, ptr);
        let y = s.m.load(entry, ptr);
        let picked = s.m.select(entry, mask, x, y);
        s.m.terminate(entry, Term::CondBr(mask, exit, exit));
        s.m.store(exit, ptr, picked);
        s.m.terminate(exit, Term::Ret);
        (s, vec![picked])
    }

    #[test]
    fn control_facts_ignore_a_branch_with_one_target() {
        let (m, marks) = rewritten(branch_to_one_block, LaneDemand::ALL, 3);
        assert_eq!(stored(&m, 1), marks[0]);
    }

    fn loop_carried() -> (Shader, Vec<V>) {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let (head, hit, latch, exit) = (s.m.new_block(), s.m.new_block(), s.m.new_block(), s.m.new_block());
        let ptr = s.m.global("v", s.t.i32, 3);
        let (zero, one, end) = (s.m.i32(0), s.m.i32(1), s.m.i32(3));
        let first = s.m.load(entry, ptr);
        s.m.terminate(entry, Term::Br(head));
        let carried = s.m.phi(head, s.t.i32);
        let count = s.m.phi(head, s.t.i32);
        let mask = flag(&mut s, head, ptr);
        let fresh = s.m.load(head, ptr);
        let next = s.m.select(head, mask, fresh, carried);
        s.m.terminate(head, Term::CondBr(mask, hit, latch));
        s.m.store(hit, ptr, carried);
        s.m.terminate(hit, Term::Br(latch));
        let counted = s.m.bin(latch, Bin::Add, count, one);
        let more = s.m.cmp(latch, pred::IULT, counted, end);
        s.m.terminate(latch, Term::CondBr(more, head, exit));
        s.m.terminate(exit, Term::Ret);
        s.m.set_phi(carried, vec![(first, entry), (next, latch)]);
        s.m.set_phi(count, vec![(zero, entry), (counted, latch)]);
        (s, vec![carried, next])
    }

    #[test]
    fn control_facts_do_not_cross_a_loop_phi() {
        let (m, marks) = rewritten(loop_carried, LaneDemand::ALL, 4);
        assert_eq!(operands(&m, marks[0])[1], marks[1]);
        assert_eq!(operands(&m, marks[1])[2], marks[0]);
    }

    fn trapping_operands() -> (Shader, Vec<V>) {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let (then, exit) = (s.m.new_block(), s.m.new_block());
        let ptr = s.m.global("v", s.t.i32, 3);
        let cells = s.m.array(4, s.t.i32);
        let table = s.m.global("t", cells, 3);
        let (zero, one) = (s.m.i32(0), s.m.i32(1));
        let d = s.m.load(entry, ptr);
        let mask = s.m.cmp(entry, pred::NE, d, zero);
        let n = s.m.load(entry, ptr);
        let divisor = s.m.select(entry, mask, d, one);
        let quotient = s.m.bin(entry, Bin::UDiv, n, divisor);
        let index = s.m.select(entry, mask, d, zero);
        let cell = s.m.element(entry, table, index);
        let read = s.m.load(entry, cell);
        s.m.terminate(entry, Term::CondBr(mask, then, exit));
        s.m.store(then, ptr, quotient);
        s.m.store(then, ptr, read);
        s.m.terminate(then, Term::Br(exit));
        s.m.terminate(exit, Term::Ret);
        (s, vec![quotient, divisor, cell, index])
    }

    #[test]
    fn control_facts_leave_divisors_and_addresses_masked() {
        let (m, marks) = rewritten(trapping_operands, LaneDemand::ALL, 3);
        assert_eq!(operands(&m, marks[0])[1], marks[1]);
        assert_eq!(*operands(&m, marks[2]).last().unwrap(), marks[3]);
    }

    fn sampled(s: &mut Shader, block: usize, name: &str, opcode: u32, index: V, u: V, extra: V) -> V {
        let (class, id, uniform) = (s.m.i8(0), s.m.i32(0), s.m.bool(false));
        let texture = s.op(block, "createHandle", Attr::ReadOnly, s.t.handle, 57, &[class, id, index, uniform]);
        let lod = s.m.f32(0);
        s.op(block, name, Attr::ReadOnly, s.t.res_ret, opcode, &[texture, u, extra, lod])
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Twist {
        None,
        MaskedIndex,
        MaskedOffset,
        OpenReader,
    }

    fn masked_sample_with(name: &str, opcode: u32, twist: Twist) -> (Shader, Vec<V>) {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let ptr = s.m.global("v", s.t.i32, 3);
        let zero = s.m.i32(0);
        let none = s.m.f32(0);
        let mask = flag(&mut s, entry, ptr);
        let raw = s.m.load(entry, ptr);
        let slot = s.m.load(entry, ptr);
        let u = s.m.cast(entry, Cast::Bitcast, raw, s.t.f32);
        let coord = s.m.select(entry, mask, u, none);
        let index = if twist == Twist::MaskedIndex { s.m.select(entry, mask, slot, zero) } else { slot };
        let offset = if twist == Twist::MaskedOffset { s.m.select(entry, mask, slot, zero) } else { slot };
        let texel = sampled(&mut s, entry, name, opcode, index, coord, offset);
        let red = s.m.extract(entry, texel, 0);
        let bits = s.m.cast(entry, Cast::Bitcast, red, s.t.i32);
        let kept = s.m.select(entry, mask, bits, zero);
        s.m.store(entry, ptr, kept);
        if twist == Twist::OpenReader {
            s.m.store(entry, ptr, bits);
        }
        s.m.terminate(entry, Term::Ret);
        let V::Inst(call) = texel else { unreachable!() };
        let Op::Call(_, ref args) = s.m.insts[call as usize].op else { unreachable!() };
        let handle = args[1];
        (s, vec![texel, u, coord, offset, handle, index])
    }

    fn masked_sample() -> (Shader, Vec<V>) {
        masked_sample_with("sampleLevel.f32", 62, Twist::None)
    }

    fn masked_sample_index() -> (Shader, Vec<V>) {
        masked_sample_with("sampleLevel.f32", 62, Twist::MaskedIndex)
    }

    fn masked_sample_offset() -> (Shader, Vec<V>) {
        masked_sample_with("sampleLevel.f32", 62, Twist::MaskedOffset)
    }

    fn masked_compare_sample() -> (Shader, Vec<V>) {
        masked_sample_with("sampleCmpLevelZero.f32", 65, Twist::None)
    }

    fn masked_gradient_sample() -> (Shader, Vec<V>) {
        masked_sample_with("sample.f32", 60, Twist::None)
    }

    fn masked_bias_sample() -> (Shader, Vec<V>) {
        masked_sample_with("sampleBias.f32", 61, Twist::None)
    }

    fn masked_gradient_compare_sample() -> (Shader, Vec<V>) {
        masked_sample_with("sampleCmp.f32", 64, Twist::None)
    }

    fn openly_read_sample() -> (Shader, Vec<V>) {
        masked_sample_with("sampleLevel.f32", 62, Twist::OpenReader)
    }

    #[test]
    fn sample_facts_fold_a_coordinate_read_under_a_mask() {
        for build in [masked_sample, masked_compare_sample] {
            let (m, marks) = rewritten(build, LaneDemand::SAMPLES, 3);
            assert_eq!(operands(&m, marks[0])[2], marks[1]);
            let (m, marks) = rewritten(build, LaneDemand::CONTROL, 3);
            assert_eq!(operands(&m, marks[0])[2], marks[2]);
        }
    }

    #[test]
    fn sample_facts_leave_integer_operands_masked() {
        let (m, marks) = rewritten(masked_sample_offset, LaneDemand::ALL, 3);
        assert_eq!(operands(&m, marks[0])[3], marks[3]);
    }

    #[test]
    fn sample_facts_leave_a_handle_index_masked() {
        let (m, marks) = rewritten(masked_sample_index, LaneDemand::ALL, 3);
        assert_eq!(operands(&m, marks[0])[1], marks[4]);
        assert_eq!(operands(&m, marks[4])[3], marks[5]);
    }

    #[test]
    fn sample_facts_skip_samples_that_take_gradients() {
        for build in [masked_gradient_sample, masked_bias_sample, masked_gradient_compare_sample] {
            let (m, marks) = rewritten(build, LaneDemand::ALL, 3);
            assert_eq!(operands(&m, marks[0])[2], marks[2]);
        }
    }

    #[test]
    fn sample_facts_need_every_reader_masked() {
        let (m, marks) = rewritten(openly_read_sample, LaneDemand::ALL, 3);
        assert_eq!(operands(&m, marks[0])[2], marks[2]);
    }

    fn voted(s: &mut Shader, block: usize, ptr: V, vote: V) {
        let (zero, one) = (s.m.i32(0), s.m.i32(1));
        let all = s.op(block, "waveAllTrue", Attr::ReadOnly, s.t.i1, 114, &[vote]);
        let word = s.m.select(block, all, one, zero);
        s.m.store(block, ptr, word);
        s.m.terminate(block, Term::Ret);
    }

    fn late_vote() -> (Shader, Vec<V>) {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let ptr = s.m.global("v", s.t.i32, 3);
        let yes = s.m.bool(true);
        let a = flag(&mut s, entry, ptr);
        let b = flag(&mut s, entry, ptr);
        let x = s.m.load(entry, ptr);
        let y = s.m.load(entry, ptr);
        let k = s.m.load(entry, ptr);
        let outside = s.m.bin(entry, Bin::Xor, a, yes);
        let early = s.m.select(entry, b, outside, yes);
        let inside = s.m.bin(entry, Bin::And, b, a);
        let picked = s.m.select(entry, inside, x, y);
        let late = s.m.cmp(entry, pred::NE, picked, k);
        let vote = s.m.select(entry, late, early, yes);
        voted(&mut s, entry, ptr, vote);
        (s, vec![late, x, picked])
    }

    #[test]
    fn vote_facts_fold_the_late_condition_where_the_early_arm_fails() {
        let (m, marks) = rewritten(late_vote, VOTES, 5);
        assert_eq!(operands(&m, marks[0])[0], marks[1]);
        let (m, marks) = rewritten(late_vote, LaneDemand::CONTROL_SAMPLES, 5);
        assert_eq!(operands(&m, marks[0])[0], marks[2]);
    }

    fn early_arm_under_a_late_leaf() -> (Shader, Vec<V>) {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let ptr = s.m.global("v", s.t.i32, 3);
        let (zero, yes) = (s.m.i32(0), s.m.bool(true));
        let k = flag(&mut s, entry, ptr);
        let z = flag(&mut s, entry, ptr);
        let x = s.m.load(entry, ptr);
        let y = s.m.load(entry, ptr);
        let inner = s.m.select(entry, k, x, y);
        let early = s.m.cmp(entry, pred::NE, inner, zero);
        let late = s.m.bin(entry, Bin::And, k, z);
        let vote = s.m.select(entry, late, early, yes);
        voted(&mut s, entry, ptr, vote);
        (s, vec![early, inner, x])
    }

    #[test]
    fn vote_facts_read_the_early_arm_without_the_late_condition() {
        let (m, marks) = rewritten(early_arm_under_a_late_leaf, VOTES, 4);
        assert_eq!(operands(&m, marks[0])[0], marks[1]);
        let (m, marks) = rewritten(early_arm_under_a_late_leaf, LaneDemand::NONE, 4);
        assert_eq!(operands(&m, marks[0])[0], marks[2]);
    }

    fn masked_vote_operand() -> (Shader, Vec<V>) {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let (then, exit) = (s.m.new_block(), s.m.new_block());
        let ptr = s.m.global("v", s.t.i32, 3);
        let (zero, one, no) = (s.m.i32(0), s.m.i32(1), s.m.bool(false));
        let mask = flag(&mut s, entry, ptr);
        let raw = flag(&mut s, entry, ptr);
        let lane = s.m.select(entry, mask, raw, no);
        let all = s.op(entry, "waveAllTrue", Attr::ReadOnly, s.t.i1, 114, &[lane]);
        let word = s.m.select(entry, all, one, zero);
        let kept = s.m.select(entry, mask, word, zero);
        s.m.terminate(entry, Term::CondBr(mask, then, exit));
        s.m.store(then, ptr, kept);
        s.m.terminate(then, Term::Br(exit));
        s.m.terminate(exit, Term::Ret);
        (s, vec![all, lane])
    }

    #[test]
    fn wave_operands_stay_masked_under_every_fact() {
        let (m, marks) = rewritten(masked_vote_operand, LaneDemand::ALL, 3);
        assert_eq!(operands(&m, marks[0])[1], marks[1]);
    }

    #[test]
    fn lane_demand_takes_a_paired_module_and_the_switch() {
        assert!(LANE_DEMAND_TABLE.windows(2).all(|w| w[0].0 < w[1].0));
        assert!(LANE_DEMAND_TABLE.iter().all(|&(_, mode)| mode != LaneDemand::NONE));
        let (hash, mode) = LANE_DEMAND_TABLE[0];
        let mut s = Shader::new(false);
        let _program = crate::emit::by_hash::enter_hash(hash);
        crate::emit::with_lane_guard_demand(true, || assert_eq!(lane_demand_of(&s.m), LaneDemand::NONE));
        s.m.lane_pairs = true;
        crate::emit::with_lane_guard_demand(true, || assert_eq!(lane_demand_of(&s.m), mode));
        crate::emit::with_lane_guard_demand(false, || assert_eq!(lane_demand_of(&s.m), LaneDemand::NONE));
    }

    fn listed_program_store(hash: u64) -> V {
        let (mut s, _) = branch_arms();
        s.m.lane_pairs = true;
        let _program = crate::emit::by_hash::enter_hash(hash);
        crate::emit::with_lane_guard_demand(true, || {
            s.m.simplify_guarded_uses(super::super::hot4k::Plan::Stock, &mut None)
        });
        stored(&s.m, 1)
    }

    #[test]
    fn only_a_listed_program_folds_through_the_pass_entry() {
        let (_, marks) = branch_arms();
        let listed = LANE_DEMAND_TABLE.iter().find(|&&(_, mode)| mode.control).unwrap().0;
        assert_eq!(listed_program_store(listed), marks[0]);
        assert_eq!(listed_program_store(listed ^ 1), marks[1]);
    }
}
