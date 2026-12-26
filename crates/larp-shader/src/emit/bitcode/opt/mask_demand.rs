use super::super::{Bin, Cast, Module, Op, Term, TypeDef, V, for_each_operand, successors};
use super::{Effect, NaturalLoop, Tree, dominates, map_operands};
use crate::det::{HashMap, HashSet};

pub(super) type Bdd = u32;

pub(super) const ANY: &str = "dx.op.waveAnyTrue";
pub(super) const BALLOT: &str = "dx.op.waveActiveBallot";
pub(super) const ALL: &str = "dx.op.waveAllTrue";
pub(super) const NO: Bdd = 0;
const YES: Bdd = 1;
const NODE_BUDGET: usize = 1 << 21;
const RAISES_BEFORE_WIDENING: u8 = 24;
const COMPARE_DEPTH: u8 = 8;

struct Diagrams {
    nodes: Vec<(u32, Bdd, Bdd)>,
    unique: HashMap<(u32, Bdd, Bdd), Bdd>,
    choices: HashMap<(Bdd, Bdd, Bdd), Bdd>,
    budget: usize,
}

impl Diagrams {
    fn new(budget: usize) -> Self {
        Self {
            nodes: vec![(u32::MAX, NO, NO), (u32::MAX, YES, YES)],
            unique: HashMap::default(),
            choices: HashMap::default(),
            budget,
        }
    }

    fn node(&mut self, var: u32, low: Bdd, high: Bdd) -> Option<Bdd> {
        if low == high {
            return Some(low);
        }
        if let Some(&at) = self.unique.get(&(var, low, high)) {
            return Some(at);
        }
        if self.nodes.len() >= self.budget {
            return None;
        }
        let at = self.nodes.len() as Bdd;
        self.nodes.push((var, low, high));
        self.unique.insert((var, low, high), at);
        Some(at)
    }

    fn cofactors(&self, f: Bdd, var: u32) -> (Bdd, Bdd) {
        let (at, low, high) = self.nodes[f as usize];
        if at == var { (low, high) } else { (f, f) }
    }

    fn choose(&mut self, c: Bdd, t: Bdd, f: Bdd) -> Option<Bdd> {
        match (c, t, f) {
            (YES, _, _) => return Some(t),
            (NO, _, _) => return Some(f),
            (_, YES, NO) => return Some(c),
            _ if t == f => return Some(t),
            _ => {}
        }
        let key = (c, t, f);
        if let Some(&known) = self.choices.get(&key) {
            return Some(known);
        }
        let var = [c, t, f].map(|x| self.nodes[x as usize].0).into_iter().min()?;
        let ((c0, c1), (t0, t1), (f0, f1)) =
            (self.cofactors(c, var), self.cofactors(t, var), self.cofactors(f, var));
        let low = self.choose(c0, t0, f0)?;
        let high = self.choose(c1, t1, f1)?;
        let out = self.node(var, low, high)?;
        self.choices.insert(key, out);
        Some(out)
    }

    fn and(&mut self, a: Bdd, b: Bdd) -> Option<Bdd> {
        let (a, b) = (a.min(b), a.max(b));
        self.choose(a, b, NO)
    }

    fn or(&mut self, a: Bdd, b: Bdd) -> Option<Bdd> {
        let (a, b) = (a.min(b), a.max(b));
        self.choose(a, YES, b)
    }

    fn not(&mut self, a: Bdd) -> Option<Bdd> {
        self.choose(a, NO, YES)
    }

    fn implies(&mut self, a: Bdd, b: Bdd) -> bool {
        self.choose(a, b, YES) == Some(YES)
    }

    fn support(&self, f: Bdd) -> Vec<u32> {
        let mut vars = Vec::new();
        let mut stack = vec![f];
        let mut seen = HashSet::default();
        while let Some(at) = stack.pop() {
            if at > YES && seen.insert(at) {
                let (var, low, high) = self.nodes[at as usize];
                vars.push(var);
                stack.extend([low, high]);
            }
        }
        vars.sort_unstable();
        vars.dedup();
        vars
    }

    fn forget(
        &mut self,
        f: Bdd,
        gone: &dyn Fn(u32) -> bool,
        seen: &mut HashMap<Bdd, Bdd>,
    ) -> Option<Bdd> {
        if f <= YES {
            return Some(f);
        }
        if let Some(&known) = seen.get(&f) {
            return Some(known);
        }
        let (var, low, high) = self.nodes[f as usize];
        let low = self.forget(low, gone, seen)?;
        let high = self.forget(high, gone, seen)?;
        let out = if gone(var) {
            self.or(low, high)?
        } else {
            let atom = self.node(var, NO, YES)?;
            self.choose(atom, high, low)?
        };
        seen.insert(f, out);
        Some(out)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Atom {
    Value(u32),
    Compare(u8, V, V),
}

#[derive(Clone, Copy)]
enum VoteKind {
    Any,
    All,
    Nobody,
}

#[derive(Clone, Copy)]
struct Vote {
    var: u32,
    of: V,
    kind: VoteKind,
}

pub(super) fn ballot_of(m: &Module, word: V) -> Option<V> {
    let &Op::Extract(ballot, 0) = m.op_of(word)? else { return None };
    match m.call_args(ballot, BALLOT) {
        Some(&[_, p]) => Some(p),
        _ => None,
    }
}

struct Path {
    taken: Bdd,
    exact: bool,
}

pub(super) struct Masks<'a> {
    m: &'a Module,
    tree: &'a Tree,
    loops: Vec<NaturalLoop>,
    def_block: Vec<usize>,
    diagrams: Diagrams,
    atoms: HashMap<Atom, u32>,
    atom_blocks: Vec<[usize; 2]>,
    votes: Vec<Vote>,
    value: Vec<Option<Bdd>>,
    path: Vec<Path>,
}

fn opposite(p: u8) -> Option<u8> {
    use super::pred::*;
    Some(match p {
        FALSE..=TRUE => p ^ 15,
        EQ => NE,
        NE => EQ,
        IUGT => IULE,
        IULE => IUGT,
        IUGE => IULT,
        IULT => IUGE,
        SGT => SLE,
        SLE => SGT,
        SGE => SLT,
        SLT => SGE,
        _ => return None,
    })
}

impl<'a> Masks<'a> {
    pub(super) fn new(m: &'a Module, tree: &'a Tree) -> Option<Self> {
        Self::within(m, tree, NODE_BUDGET)
    }

    pub(super) fn of(&mut self, v: V) -> Option<Bdd> {
        self.read(v)
    }

    pub(super) fn both(&mut self, a: Bdd, b: Bdd) -> Option<Bdd> {
        self.diagrams.and(a, b)
    }

    pub(super) fn follows(&mut self, a: Bdd, b: Bdd) -> bool {
        self.diagrams.implies(a, b)
    }

    pub(super) fn follows_by_vote(&mut self, a: Bdd, b: Bdd) -> bool {
        let known = self.with_votes_of(a, b);
        self.diagrams.implies(known, b)
    }

    pub(super) fn never_both(&mut self, a: Bdd, b: Bdd) -> bool {
        let Some(both) = self.diagrams.and(a, b) else { return false };
        self.with_votes(both) == NO
    }

    pub(super) fn negated(&mut self, a: Bdd) -> Option<Bdd> {
        self.diagrams.not(a)
    }

    pub(super) fn reached(&self, b: usize) -> Bdd {
        self.path[b].taken
    }

    pub(super) fn along(&mut self, from: usize, to: usize) -> Option<Bdd> {
        (!self.back_edge(from, to)).then(|| self.edge(from, to).taken)
    }

    pub(super) fn home(&self, v: V) -> usize {
        self.block_of(v)
    }

    pub(super) fn ready_at_end(&self, v: V, b: usize) -> bool {
        let def = self.block_of(v);
        def != usize::MAX && dominates(&self.tree.idom, def, b)
    }

    pub(super) fn same_loop(&self, a: u32, b: u32) -> bool {
        let (a, b) = (self.def_block[a as usize], self.def_block[b as usize]);
        self.loops.iter().all(|l| l.in_loop[a] == l.in_loop[b])
    }

    fn within(m: &'a Module, tree: &'a Tree, budget: usize) -> Option<Self> {
        let forward = |from: usize, to: usize| tree.rpo[from] < tree.rpo[to];
        for &b in &tree.order {
            for &s in successors(m.blocks[b].term).iter() {
                if !forward(b, s) && !dominates(&tree.idom, s, b) {
                    return None;
                }
            }
        }
        let mut def_block = vec![usize::MAX; m.insts.len()];
        for &b in &tree.order {
            for &i in m.blocks[b].phis.iter().chain(&m.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }
        let mut masks = Self {
            m,
            tree,
            loops: m.natural_loops(tree),
            def_block,
            diagrams: Diagrams::new(budget),
            atoms: HashMap::default(),
            atom_blocks: Vec::new(),
            votes: Vec::new(),
            value: vec![None; m.insts.len()],
            path: m.blocks.iter().map(|_| Path { taken: YES, exact: false }).collect(),
        };
        for &b in &tree.order {
            masks.path[b] = masks.path_into(b);
            for &i in m.blocks[b].phis.iter().chain(&m.blocks[b].body) {
                if m.int_bits(m.insts[i as usize].ty) == Some(1) {
                    let known = masks.define(b, i);
                    masks.value[i as usize] = known;
                }
            }
        }
        Some(masks)
    }

    fn back_edge(&self, from: usize, to: usize) -> bool {
        self.tree.rpo[from] >= self.tree.rpo[to]
    }

    fn path_into(&mut self, b: usize) -> Path {
        if b == 0 {
            return Path { taken: YES, exact: true };
        }
        let mut path = Path { taken: NO, exact: true };
        let mut preds = self.tree.preds[b].clone();
        preds.sort_unstable();
        preds.dedup();
        for p in preds {
            if self.back_edge(p, b) {
                continue;
            }
            let edge = self.edge(p, b);
            let joined = edge.exact.then(|| self.diagrams.or(path.taken, edge.taken)).flatten();
            path = match joined {
                Some(taken) if path.exact => Path { taken, exact: true },
                _ => Path {
                    taken: self.diagrams.or(path.taken, edge.taken).unwrap_or(YES),
                    exact: false,
                },
            };
        }
        path
    }

    fn edge(&mut self, from: usize, to: usize) -> Path {
        let Path { taken, exact } = self.path[from];
        let Some(Term::CondBr(c, yes, no)) = self.m.blocks[from].term else {
            return Path { taken, exact };
        };
        if yes == no {
            return Path { taken, exact };
        }
        let side = self.read(c).and_then(|c| if to == yes { Some(c) } else { self.diagrams.not(c) });
        match side.and_then(|side| self.diagrams.and(taken, side)) {
            Some(both) => Path { taken: self.with_votes(both), exact },
            None => Path { taken, exact: false },
        }
    }

    fn with_votes(&mut self, f: Bdd) -> Bdd {
        self.with_votes_of(f, f)
    }

    fn with_votes_of(&mut self, f: Bdd, votes: Bdd) -> Bdd {
        if self.m.pixel || self.votes.is_empty() {
            return f;
        }
        let used = self.diagrams.support(votes);
        let mut out = f;
        for n in 0..self.votes.len() {
            let vote = self.votes[n];
            if used.binary_search(&vote.var).is_ok()
                && let Some(law) = self.vote_law(vote)
            {
                out = self.diagrams.and(out, law).unwrap_or(out);
            }
        }
        out
    }

    fn vote_law(&mut self, vote: Vote) -> Option<Bdd> {
        let Vote { var, of, kind } = vote;
        let atom = self.diagrams.node(var, NO, YES)?;
        let cast = self.read(of)?;
        match kind {
            VoteKind::Any => self.diagrams.choose(cast, atom, YES),
            VoteKind::All => self.diagrams.choose(atom, cast, YES),
            VoteKind::Nobody => {
                let out = self.diagrams.not(cast)?;
                self.diagrams.choose(atom, out, YES)
            }
        }
    }

    fn vote_kind(&self, atom: Atom) -> Option<(V, VoteKind)> {
        match atom {
            Atom::Value(i) => [(ANY, VoteKind::Any), (ALL, VoteKind::All)]
                .into_iter()
                .find_map(|(name, kind)| match self.m.call_args(V::Inst(i), name) {
                    Some(&[_, p]) => Some((p, kind)),
                    _ => None,
                }),
            Atom::Compare(super::pred::EQ, word, k)
                if self.m.int_k(k).is_some_and(|(_, k)| k == 0)
                    && crate::emit::lower::host_max_wave() == 32 =>
            {
                ballot_of(self.m, word).map(|p| (p, VoteKind::Nobody))
            }
            _ => None,
        }
    }

    fn read(&mut self, v: V) -> Option<Bdd> {
        match v {
            V::Inst(i) => self.value[i as usize],
            _ => self.m.int_k(v).map(|(_, k)| if k & 1 == 1 { YES } else { NO }),
        }
    }

    fn atom(&mut self, atom: Atom, blocks: [usize; 2]) -> Option<Bdd> {
        let next = self.atom_blocks.len() as u32;
        let var = *self.atoms.entry(atom).or_insert(next);
        if var == next {
            self.atom_blocks.push(blocks);
            if let Some((of, kind)) = self.vote_kind(atom) {
                self.votes.push(Vote { var, of, kind });
            }
        }
        self.diagrams.node(var, NO, YES)
    }

    fn block_of(&self, v: V) -> usize {
        match v {
            V::Inst(i) => self.def_block[i as usize],
            _ => 0,
        }
    }

    fn define(&mut self, b: usize, i: u32) -> Option<Bdd> {
        self.structure(b, i).or_else(|| self.atom(Atom::Value(i), [b, b]))
    }

    fn structure(&mut self, b: usize, i: u32) -> Option<Bdd> {
        match self.m.insts[i as usize].op {
            Op::Bin(op, x, y, _) => {
                let (x, y) = (self.read(x)?, self.read(y)?);
                match op {
                    Bin::And => self.diagrams.and(x, y),
                    Bin::Or => self.diagrams.or(x, y),
                    Bin::Xor => {
                        let other = self.diagrams.not(y)?;
                        self.diagrams.choose(x, other, y)
                    }
                    _ => None,
                }
            }
            Op::Select(c, t, f) => {
                let (c, t, f) = (self.read(c)?, self.read(t)?, self.read(f)?);
                self.diagrams.choose(c, t, f)
            }
            Op::Cmp(p, x, y) => self.compare(p, x, y, COMPARE_DEPTH),
            Op::Phi(ref inc) => {
                let inc = inc.clone();
                self.join(b, &inc)
            }
            _ => None,
        }
    }

    fn join(&mut self, b: usize, inc: &[(V, usize)]) -> Option<Bdd> {
        let mut out = NO;
        for &(v, p) in inc {
            if self.back_edge(p, b) {
                return None;
            }
            let edge = self.edge(p, b);
            if !edge.exact {
                return None;
            }
            let v = self.read(v)?;
            let here = self.diagrams.and(edge.taken, v)?;
            out = self.diagrams.or(out, here)?;
        }
        Some(out)
    }

    fn compare(&mut self, p: u8, x: V, y: V, depth: u8) -> Option<Bdd> {
        if let Some(known) = self.constant_compare(p, x, y) {
            return Some(known);
        }
        if depth > 0 && matches!(p, super::pred::EQ | super::pred::NE) {
            for (word, k) in [(x, y), (y, x)] {
                if self.m.int_k(k).is_none() {
                    continue;
                }
                match self.m.op_of(word) {
                    Some(&Op::Select(c, t, f)) => {
                        let t = self.compare(p, t, k, depth - 1)?;
                        let f = self.compare(p, f, k, depth - 1)?;
                        let c = self.read(c)?;
                        return self.diagrams.choose(c, t, f);
                    }
                    Some(&Op::Cast(Cast::ZExt | Cast::SExt, bit))
                        if self.m.int_bits(self.m.type_of(bit)) == Some(1) =>
                    {
                        return self.extended_compare(p, word, bit, k);
                    }
                    _ => {}
                }
            }
        }
        let against = opposite(p)?;
        let (x, y) = if self.m.int_k(x).is_some() && matches!(p, super::pred::EQ | super::pred::NE) {
            (y, x)
        } else {
            (x, y)
        };
        let blocks = [self.block_of(x), self.block_of(y)];
        if against < p {
            let atom = self.atom(Atom::Compare(against, x, y), blocks)?;
            self.diagrams.not(atom)
        } else {
            self.atom(Atom::Compare(p, x, y), blocks)
        }
    }

    fn constant_compare(&self, p: u8, x: V, y: V) -> Option<Bdd> {
        let ((_, x), (_, y)) = (self.m.int_k(x)?, self.m.int_k(y)?);
        match p {
            super::pred::EQ => Some(if x == y { YES } else { NO }),
            super::pred::NE => Some(if x != y { YES } else { NO }),
            _ => None,
        }
    }

    fn extended_compare(&mut self, p: u8, word: V, bit: V, k: V) -> Option<Bdd> {
        let (bits, k) = self.m.int_k(k)?;
        let set = match self.m.op_of(word)? {
            Op::Cast(Cast::ZExt, _) => 1,
            _ => super::mask(bits),
        };
        let when = |raw: u64| (raw == k) == (p == super::pred::EQ);
        let c = self.read(bit)?;
        let side = |on: bool| if on { YES } else { NO };
        self.diagrams.choose(c, side(when(set)), side(when(0)))
    }

    fn forget_loops(&mut self, f: Bdd, crossed: impl Fn(&NaturalLoop) -> bool) -> Bdd {
        if f <= YES {
            return f;
        }
        let loops: Vec<_> = self.loops.iter().filter(|l| crossed(l)).collect();
        let gone: Vec<bool> = self
            .atom_blocks
            .iter()
            .map(|blocks| {
                blocks.iter().any(|&b| b == usize::MAX || loops.iter().any(|l| l.in_loop[b]))
            })
            .collect();
        if !gone.contains(&true) {
            return f;
        }
        self.diagrams
            .forget(f, &|var| gone[var as usize], &mut HashMap::default())
            .unwrap_or(YES)
    }

    fn seen_from(&mut self, f: Bdd, user: usize, def: usize) -> Bdd {
        if self.loops.iter().any(|l| l.in_loop[user] && !l.in_loop[def]) {
            self.forget_loops(f, |l| l.in_loop[user] && !l.in_loop[def])
        } else {
            f
        }
    }

    fn seen_across(&mut self, f: Bdd, header: usize) -> Bdd {
        self.forget_loops(f, |l| l.header == header)
    }
}

pub(super) struct Demand {
    pub(super) of: Vec<Bdd>,
    raises: Vec<u8>,
}

impl Demand {
    fn raise(&mut self, masks: &mut Masks, user: usize, v: V, f: Bdd) -> bool {
        let V::Inst(i) = v else { return false };
        let i = i as usize;
        let def = masks.def_block[i];
        let old = self.of[i];
        if def == usize::MAX || old == YES || f == NO {
            return false;
        }
        let f = masks.seen_from(f, user, def);
        let mut next = masks.diagrams.or(old, f).unwrap_or(YES);
        if next == old {
            return false;
        }
        self.raises[i] = self.raises[i].saturating_add(1);
        if self.raises[i] > RAISES_BEFORE_WIDENING {
            next = YES;
        }
        self.of[i] = next;
        true
    }
}

fn passes_demand(m: &Module, effects: &[Effect], i: u32) -> bool {
    let inst = &m.insts[i as usize];
    match &inst.op {
        Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, ..) => {
            !matches!(m.types[inst.ty.0 as usize], TypeDef::Int(_))
        }
        Op::Bin(..) | Op::Cmp(..) | Op::Cast(..) | Op::Extract(..) => true,
        Op::Call(f, args) => {
            let name = m.funcs[*f as usize].name.as_str();
            let name = name.strip_prefix("dx.op.").unwrap_or(name);
            effects[*f as usize] == Effect::Pure && m.is_speculatable_pure_call(name, args)
        }
        _ => false,
    }
}

fn samples_at_fixed_level(m: &Module, i: u32) -> bool {
    matches!(&m.insts[i as usize].op, Op::Call(f, _) if {
        let name = m.funcs[*f as usize].name.as_str();
        name.starts_with("dx.op.sampleLevel.") || name.starts_with("dx.op.sampleCmpLevelZero.")
    })
}

fn is_f32(m: &Module, v: V) -> bool {
    matches!(m.types[m.type_of(v).0 as usize], TypeDef::Float)
}

fn operand_demands(
    masks: &mut Masks,
    effects: &[Effect],
    b: usize,
    i: u32,
    d: Bdd,
    out: &mut Vec<(V, Bdd)>,
) {
    out.clear();
    let m = masks.m;
    let here = masks.path[b].taken;
    match m.insts[i as usize].op {
        Op::Select(c, t, f) => {
            let mask = masks.read(c);
            let on = mask.and_then(|c| masks.diagrams.and(d, c)).unwrap_or(d);
            let off = mask
                .and_then(|c| masks.diagrams.not(c))
                .and_then(|c| masks.diagrams.and(d, c))
                .unwrap_or(d);
            let decided = on == NO || off == NO;
            out.extend([(c, if decided { NO } else { d }), (t, on), (f, off)]);
        }
        Op::Bin(bin @ (Bin::And | Bin::Or), x, y, _)
            if m.int_bits(m.insts[i as usize].ty) == Some(1) =>
        {
            let undecided = masks.read(x.min(y)).and_then(|first| {
                let open = if bin == Bin::And { first } else { masks.diagrams.not(first)? };
                masks.diagrams.and(d, open)
            });
            let rest = undecided.unwrap_or(d);
            out.extend(if x <= y { [(x, d), (y, rest)] } else { [(x, rest), (y, d)] });
        }
        ref op => {
            let passes = passes_demand(m, effects, i);
            let samples = samples_at_fixed_level(m, i);
            for_each_operand(op, |v| {
                let narrow = passes || (samples && is_f32(m, v));
                out.push((v, if narrow { d } else { here }));
            });
        }
    }
}

impl Module {
    pub(super) fn mask_implies(&self, a: V, b: V) -> bool {
        let tree = self.dominator_tree();
        let Some(mut masks) = Masks::new(self, &tree) else { return false };
        let (Some(a), Some(b)) = (masks.of(a), masks.of(b)) else { return false };
        masks.follows(a, b)
    }

    pub(super) fn narrow_masked_demand(&mut self) -> bool {
        self.narrow_masked_demand_within(NODE_BUDGET)
    }

    fn narrow_masked_demand_within(&mut self, budget: usize) -> bool {
        if self.blocks.is_empty() || self.insts.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let effects = self.effects();
        let Some(mut masks) = Masks::within(self, &tree, budget) else {
            return false;
        };
        let demand = solve(&mut masks, &effects);
        let edits = plan_edits(&mut masks, &effects, &demand);
        let twins = if edits.is_empty() { equal_masks(&masks) } else { HashMap::default() };
        drop(masks);
        if twins.is_empty() {
            return self.apply_mask_edits(edits);
        }
        self.forward_reads(&twins);
        self.drop_dead_insts();
        true
    }

    fn apply_mask_edits(&mut self, edits: Vec<Edit>) -> bool {
        let changed = !edits.is_empty();
        let mut forwards = HashMap::default();
        for edit in edits {
            match edit {
                Edit::Forward(i, v) => {
                    forwards.insert(V::Inst(i), v);
                }
                Edit::Operands(i, reads) => {
                    let reads: Vec<V> = reads
                        .into_iter()
                        .map(|read| match read {
                            Read::Keep(v) => v,
                            Read::Known(k) => self.bool(k),
                            Read::Unread(ty) => self.undef(ty),
                        })
                        .collect();
                    let mut reads = reads.into_iter();
                    map_operands(&mut self.insts[i as usize].op, |v| reads.next().unwrap_or(v));
                }
                Edit::Branch(b, taken) => {
                    let k = self.bool(taken);
                    if let Some(Term::CondBr(c, ..)) = &mut self.blocks[b].term {
                        *c = k;
                    }
                }
            }
        }
        if !forwards.is_empty() {
            self.forward_reads(&forwards);
        }
        changed
    }

    pub(super) fn forward_reads(&mut self, forwards: &HashMap<V, V>) {
        let last = |mut v: V| {
            while let Some(&next) = forwards.get(&v) {
                v = next;
            }
            v
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, last);
        }
        for block in &mut self.blocks {
            if let Some(Term::CondBr(c, ..)) = &mut block.term {
                *c = last(*c);
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Read {
    Keep(V),
    Known(bool),
    Unread(super::Ty),
}

enum Edit {
    Forward(u32, V),
    Operands(u32, Vec<Read>),
    Branch(usize, bool),
}

pub(super) fn solve(masks: &mut Masks, effects: &[Effect]) -> Demand {
    let m = masks.m;
    let mut demand = Demand { of: vec![NO; m.insts.len()], raises: vec![0; m.insts.len()] };
    let mut reads = Vec::new();
    loop {
        let mut again = false;
        for &b in masks.tree.order.iter().rev() {
            let here = masks.path[b].taken;
            if let Some(Term::CondBr(c, ..)) = m.blocks[b].term {
                again |= demand.raise(masks, b, c, here) && !masks.loops.is_empty();
            }
            for &i in m.blocks[b].body.iter().rev() {
                if m.has_effect(effects, i) {
                    demand.of[i as usize] = YES;
                }
                let d = demand.of[i as usize];
                if d == NO {
                    continue;
                }
                operand_demands(masks, effects, b, i, d, &mut reads);
                for &(v, d) in &reads {
                    again |= demand.raise(masks, b, v, d) && !masks.loops.is_empty();
                }
            }
            for &i in &m.blocks[b].phis {
                let d = demand.of[i as usize];
                let Op::Phi(ref inc) = m.insts[i as usize].op else { continue };
                for &(v, p) in inc {
                    let d = phi_demand(masks, b, p, d);
                    again |= demand.raise(masks, p, v, d) && !masks.loops.is_empty();
                }
            }
        }
        if !again {
            return demand;
        }
    }
}

fn phi_demand(masks: &mut Masks, b: usize, p: usize, d: Bdd) -> Bdd {
    if d == NO {
        return NO;
    }
    let outside = masks.seen_across(d, b);
    let edge = masks.edge(p, b).taken;
    masks.diagrams.and(outside, edge).unwrap_or(outside)
}

fn known_read(masks: &mut Masks, v: V, d: Bdd) -> Read {
    let V::Inst(i) = v else { return Read::Keep(v) };
    if masks.def_block[i as usize] == usize::MAX {
        return Read::Keep(v);
    }
    if d == NO {
        return Read::Unread(masks.m.insts[i as usize].ty);
    }
    let known = masks.value[i as usize];
    let d = known.map_or(d, |f| masks.with_votes_of(d, f));
    match known {
        Some(f) if masks.diagrams.implies(d, f) => Read::Known(true),
        Some(f) if masks.diagrams.and(d, f) == Some(NO) => Read::Known(false),
        _ => Read::Keep(v),
    }
}

fn only_read(masks: &mut Masks, b: usize, i: u32, d: Bdd) -> Option<V> {
    let m = masks.m;
    match m.insts[i as usize].op {
        Op::Select(c, t, f) => {
            let c = masks.read(c)?;
            if masks.diagrams.implies(d, c) {
                Some(t)
            } else {
                (masks.diagrams.and(d, c)? == NO).then_some(f)
            }
        }
        Op::Phi(ref inc) => {
            let mut only = None;
            for &(v, p) in inc {
                if v == V::Inst(i) || phi_demand(masks, b, p, d) == NO {
                    continue;
                }
                if only.is_some_and(|seen| seen != v) {
                    return None;
                }
                only = Some(v);
            }
            only.filter(|&v| match v {
                V::Inst(_) => {
                    let def = masks.block_of(v);
                    def != b && dominates(&masks.tree.idom, def, b)
                }
                _ => true,
            })
        }
        _ => None,
    }
}

fn equal_masks(masks: &Masks) -> HashMap<V, V> {
    let m = masks.m;
    let mut first: HashMap<Bdd, Vec<u32>> = HashMap::default();
    let mut twins = HashMap::default();
    for &b in &masks.tree.order {
        for &i in m.blocks[b].phis.iter().chain(&m.blocks[b].body) {
            let Some(f) = masks.value[i as usize].filter(|&f| f > YES) else {
                continue;
            };
            let seen = first.entry(f).or_default();
            let twin = seen
                .iter()
                .find(|&&w| dominates(&masks.tree.idom, masks.def_block[w as usize], b));
            match twin {
                Some(&w) => {
                    twins.insert(V::Inst(i), V::Inst(w));
                }
                None => seen.push(i),
            }
        }
    }
    twins
}

fn plan_edits(masks: &mut Masks, effects: &[Effect], demand: &Demand) -> Vec<Edit> {
    let m = masks.m;
    let mut edits = Vec::new();
    let mut reads = Vec::new();
    for &b in &masks.tree.order {
        for &i in m.blocks[b].phis.iter().chain(&m.blocks[b].body) {
            let d = demand.of[i as usize];
            if d == NO {
                continue;
            }
            if let Some(v) = only_read(masks, b, i, d) {
                edits.push(Edit::Forward(i, v));
                continue;
            }
            if let Op::Phi(ref inc) = m.insts[i as usize].op {
                reads.clear();
                for &(v, p) in inc {
                    reads.push((v, phi_demand(masks, b, p, d)));
                }
            } else {
                operand_demands(masks, effects, b, i, d, &mut reads);
            }
            let known: Vec<Read> = reads.iter().map(|&(v, d)| known_read(masks, v, d)).collect();
            if known.iter().any(|read| !matches!(read, Read::Keep(_))) {
                edits.push(Edit::Operands(i, known));
            }
        }
        if let Some(Term::CondBr(c, yes, no)) = m.blocks[b].term
            && yes != no
            && let Read::Known(taken) = known_read(masks, c, masks.path[b].taken)
        {
            edits.push(Edit::Branch(b, taken));
        }
    }
    edits
}
