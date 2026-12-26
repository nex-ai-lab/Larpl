//! Lane pairs: a module written for waves of 64 lanes, rewritten so that every thread carries
//! two of those lanes, for a host whose waves have 32.
//!
//! A console wave of 64 lanes then is one host wave: host lane `n` holds console lanes `n`
//! (the thread's first lane, "A") and `n + 32` (its second, "B"). Nothing has to cross from
//! one host wave to another, so the form needs no group barrier and no group memory for the
//! wave-wide values (a ballot is the first lanes' ballot with the second lanes' above it, a
//! reduction is the two reductions combined, a lane read picks the half). A thread group of
//! `g` console threads is declared with `g / 2` host threads.
//!
//! What the module must be: the program as the console runs it, every branch on a lane mask
//! taken by the whole wave ([`crate::structure::structure_wide`] with every such branch), so
//! that the only branches a single lane takes are the ones around a guarded instruction (a
//! store under EXEC). The rewrite then is mechanical:
//! - A value is *uniform* when every lane of the wave computes the same: constants, what is
//!   computed from uniform values alone, and the results of the wave's reductions. Everything
//!   else is *varying* and is computed twice, once per lane of the thread, as is every
//!   instruction with an effect (each lane stores for itself).
//! - A branch on a uniform condition stays: all 64 lanes go the same way. A branch on a
//!   varying condition must close a region with one way in and one join (the guarded
//!   instruction's `if`); the region is run twice in a row, once under each lane's condition,
//!   and the values joined after it are joined once per lane.
//! - The wave operations are the 64-lane wave's: see [`Pairing::wave_op`].
//!
//! Anything else (a wave operation inside a per-lane region, a lane ending the program inside
//! one, group memory, a barrier) is refused with its reason, and the program keeps its other
//! forms.

use crate::det::{HashMap, HashSet};

use super::{Attr, Bin, Inst, Module, Op, Rmw, Term, Ty, TypeDef, V, for_each_operand, map_operands, pred, successors};

type Why = &'static str;

// `dx.op` codes.
const BARRIER: i64 = 80;
const THREAD_ID: i64 = 93;
const THREAD_ID_IN_GROUP: i64 = 95;
const FLAT_THREAD_ID: i64 = 96;
const WAVE_IS_FIRST_LANE: i64 = 110;
const WAVE_LANE_INDEX: i64 = 111;
const WAVE_LANE_COUNT: i64 = 112;
const WAVE_ANY: i64 = 113;
const WAVE_ALL: i64 = 114;
const WAVE_ALL_EQUAL: i64 = 115;
const WAVE_BALLOT: i64 = 116;
const WAVE_READ_AT: i64 = 117;
const WAVE_READ_FIRST: i64 = 118;
const WAVE_ACTIVE_OP: i64 = 119;
const WAVE_ACTIVE_BIT: i64 = 120;
const WAVE_PREFIX_OP: i64 = 121;
const QUAD_READ_AT: i64 = 122;
const QUAD_OP: i64 = 123;
const WAVE_ALL_BIT_COUNT: i64 = 135;
const WAVE_PREFIX_BIT_COUNT: i64 = 136;

const NOT_KNOWN: Why = "lane pairs: a wave or thread operation the pairing does not know";
const IN_REGION: Why = "lane pairs: a wave operation inside a per-lane branch";
const LEAVES: Why = "lane pairs: a lane leaving the program inside a per-lane branch";
const ENTERED: Why = "lane pairs: a per-lane branch entered from elsewhere";
const JOINED: Why = "lane pairs: a per-lane branch joining other paths";
const LOOPS: Why = "lane pairs: a per-lane loop";
const MEMORY: Why = "lane pairs: stack or non-shared memory write";
const BARRIER_IN_REGION: Why = "lane pairs: a barrier inside a per-lane branch";
const SHARED_IN_REGION: Why = "lane pairs: shared memory read and written, or written twice, inside a per-lane branch";
const GROUP_SHARED: u32 = 3;
const BALLOT_USE: Why = "lane pairs: a ballot read other than by its dwords";
const REDUCTION: Why = "lane pairs: a wave reduction the pairing does not combine";
const MALFORMED: Why = "lane pairs: the paired module is not well formed";

struct SharedSplit {
    head: usize,
    region: usize,
    join: usize,
    cuts: Vec<usize>,
    carried: Vec<u32>,
}

fn rematerialized(op: &Op) -> bool {
    matches!(op, Op::Bin(..) | Op::Cmp(..) | Op::Cast(..) | Op::Select(..) | Op::Gep(..))
}

/// Immediate dominators of the graph `succ` from `root` (Cooper, Harvey and Kennedy;
/// `usize::MAX` for nodes not reached).
fn idoms(succ: &[Vec<usize>], root: usize) -> Vec<usize> {
    let n = succ.len();
    let mut seen = vec![false; n];
    let mut post = Vec::new();
    let mut stack = vec![(root, 0usize)];
    seen[root] = true;
    while let Some(top) = stack.last_mut() {
        let (b, k) = *top;
        top.1 += 1;
        match succ[b].get(k) {
            Some(&s) if !seen[s] => {
                seen[s] = true;
                stack.push((s, 0));
            }
            Some(_) => {}
            None => {
                post.push(b);
                stack.pop();
            }
        }
    }
    post.reverse();
    let rpo = post;
    let mut order = vec![usize::MAX; n];
    for (i, &b) in rpo.iter().enumerate() {
        order[b] = i;
    }
    let mut preds = vec![Vec::new(); n];
    for &b in &rpo {
        for &s in &succ[b] {
            preds[s].push(b);
        }
    }
    let mut idom = vec![usize::MAX; n];
    idom[root] = root;
    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo.iter().skip(1) {
            let mut new = usize::MAX;
            for &p in &preds[b] {
                if idom[p] == usize::MAX {
                    continue;
                }
                new = if new == usize::MAX {
                    p
                } else {
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while order[x] > order[y] {
                            x = idom[x];
                        }
                        while order[y] > order[x] {
                            y = idom[y];
                        }
                    }
                    x
                };
            }
            if new != idom[b] {
                idom[b] = new;
                changed = true;
            }
        }
    }
    idom
}

struct Pairing<'m> {
    m: &'m mut Module,
    /// Per instruction of the module as it came: whether its value differs between lanes.
    var: Vec<bool>,
    /// Per block: the block whose per-lane branch opens the region holding it.
    head: Vec<Option<usize>>,
    /// Per such opening block: where its region joins.
    join: HashMap<usize, usize>,
    /// The joins.
    joins: HashSet<usize>,
    /// The two lanes' values of an instruction, where they are not the instruction itself.
    map: HashMap<u32, [V; 2]>,
    /// The ballots of the first and of the second lanes, by the 64-lane ballot.
    ballots: HashMap<u32, [V; 2]>,
    /// Phis whose operands are named when every block is done: (phi, lane).
    later: Vec<(u32, usize)>,
    /// The console lane and the console thread index of the thread's two lanes.
    lane: [V; 2],
    flat: [V; 2],
}

impl Module {
    /// The `dx.op` code of instruction `i`, if it is such a call.
    pub(super) fn dx_code(&self, i: u32) -> Option<i64> {
        match &self.insts[i as usize].op {
            Op::Call(f, args) if self.funcs[*f as usize].name.starts_with("dx.op.") => {
                args.first().and_then(|&a| self.int_value(a))
            }
            _ => None,
        }
    }

    /// Rewrites the module (one written for waves of 64 lanes, see the module notes) for
    /// host waves of 32 whose threads each run console lanes `n` and `n + 32`.
    ///
    /// `counter`: a dword of group memory (the array and the index) from which the host waves
    /// of a group take their console wave's number, with the mode of the group barrier that
    /// orders it; none for a group of one console wave. A GPU need not give a host wave
    /// consecutive thread indices, so the waves count themselves: every thread zeroes the
    /// dword, the group meets, each wave's first lane adds 64 and the wave takes what it
    /// found. In the entry block, which every thread runs.
    pub fn pair_lanes(&mut self, counter: Option<(V, u32, u32)>) -> Result<(), Why> {
        // (no group memory but the counter's)
        let own = counter.map(|c| c.0);
        if (0..self.globals.len()).any(|g| {
            self.globals[g].init.is_none()
                && self.globals[g].space != GROUP_SHARED
                && own != Some(V::Global(g as u32))
        }) {
            return Err(MEMORY);
        }
        let (rpo, preds, _) = self.analyze();
        let n = self.blocks.len();
        let count = self.insts.len();
        // post-dominators: the reversed graph from an exit node behind every return
        let mut back: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        for &b in &rpo {
            let s = successors(self.blocks[b].term);
            if s.is_empty() {
                back[n].push(b);
            }
            for &t in s.iter() {
                back[t].push(b);
            }
        }
        let ipdom = idoms(&back, n);

        // What varies between lanes, and the per-lane regions, to a fixpoint: a region's
        // values and the values joined behind it vary, which can make more branches per-lane.
        let mut var = vec![false; count];
        let mut head: Vec<Option<usize>> = vec![None; n];
        let mut join: HashMap<usize, usize> = HashMap::default();
        loop {
            let mut changed = false;
            // values
            loop {
                let mut more = false;
                let joins: HashSet<usize> = join.values().copied().collect();
                for &b in &rpo {
                    let regional = head[b].is_some();
                    let joined = joins.contains(&b);
                    for (k, &i) in self.blocks[b].phis.iter().chain(&self.blocks[b].body).enumerate() {
                        if var[i as usize] {
                            continue;
                        }
                        let is_var = |v: V| matches!(v, V::Inst(x) if var[x as usize]);
                        let inst = &self.insts[i as usize];
                        let v = regional
                            || joined && k < self.blocks[b].phis.len()
                            || match (self.dx_code(i), &inst.op) {
                                (Some(WAVE_LANE_INDEX | FLAT_THREAD_ID | WAVE_PREFIX_OP), _) => true,
                                (Some(BARRIER | WAVE_ANY | WAVE_ALL | WAVE_BALLOT | WAVE_READ_FIRST | WAVE_ACTIVE_OP | WAVE_ACTIVE_BIT), _) => {
                                    false
                                }
                                (Some(WAVE_READ_AT), Op::Call(_, args)) => args.get(2).is_some_and(|&l| is_var(l)),
                                _ => {
                                    let mut any = self.effect(i);
                                    for_each_operand(&inst.op, |v| any |= is_var(v));
                                    any
                                }
                            };
                        if v {
                            var[i as usize] = true;
                            more = true;
                        }
                    }
                }
                changed |= more;
                if !more {
                    break;
                }
            }
            // regions, anew: outermost first (a region holds the per-lane branches inside it)
            let was = join.clone();
            head.fill(None);
            join.clear();
            for &h in &rpo {
                if head[h].is_some() {
                    continue;
                }
                let Some(Term::CondBr(c, t, f)) = self.blocks[h].term else { continue };
                if t == f || !matches!(c, V::Inst(x) if var[x as usize]) {
                    continue;
                }
                let j = ipdom[h];
                if j >= n {
                    return Err(LEAVES);
                }
                let mut region = Vec::new();
                let mut stack = vec![t, f];
                while let Some(x) = stack.pop() {
                    if x == j || head[x] == Some(h) {
                        continue;
                    }
                    if x == h {
                        return Err(LOOPS);
                    }
                    if head[x].is_some() {
                        return Err(ENTERED);
                    }
                    head[x] = Some(h);
                    region.push(x);
                    stack.extend(successors(self.blocks[x].term).iter().copied());
                }
                let inside = |p: usize| p == h || head[p] == Some(h);
                if region.iter().any(|&x| !preds[x].iter().all(|&p| inside(p))) {
                    return Err(ENTERED);
                }
                if !preds[j].iter().all(|&p| inside(p)) {
                    return Err(JOINED);
                }
                join.insert(h, j);
            }
            if !changed && was == join {
                break;
            }
        }

        // what the rewrite cannot carry
        let mut ballots: HashSet<u32> = HashSet::default();
        for &b in &rpo {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                let inst = &self.insts[i as usize];
                let Some(code) = self.dx_code(i) else { continue };
                // (whatever else asks which lanes run it)
                if let Op::Call(f, _) = &inst.op
                    && super::opt::effect(&self.funcs[*f as usize]) == super::opt::Effect::Lanes
                    && !matches!(code, WAVE_LANE_INDEX | WAVE_ANY | WAVE_ALL | WAVE_BALLOT..=WAVE_PREFIX_OP)
                {
                    return Err(NOT_KNOWN);
                }
                match code {
                    BARRIER if head[b].is_some() => return Err(BARRIER_IN_REGION),
                    BARRIER => {}
                    THREAD_ID | THREAD_ID_IN_GROUP | WAVE_IS_FIRST_LANE | WAVE_LANE_COUNT | WAVE_ALL_EQUAL | QUAD_READ_AT
                    | QUAD_OP | WAVE_ALL_BIT_COUNT | WAVE_PREFIX_BIT_COUNT => return Err(NOT_KNOWN),
                    WAVE_ANY | WAVE_ALL | WAVE_BALLOT | WAVE_READ_AT | WAVE_READ_FIRST | WAVE_ACTIVE_OP | WAVE_ACTIVE_BIT
                    | WAVE_PREFIX_OP
                        if head[b].is_some() =>
                    {
                        return Err(IN_REGION);
                    }
                    WAVE_BALLOT => {
                        ballots.insert(i);
                    }
                    WAVE_ACTIVE_OP | WAVE_PREFIX_OP => {
                        let Op::Call(_, args) = &inst.op else { unreachable!() };
                        let op = args.get(2).and_then(|&a| self.int_value(a));
                        let plain = matches!(
                            self.types[inst.ty.0 as usize],
                            TypeDef::Int(32) | TypeDef::Float | TypeDef::Double
                        );
                        let double = self.types[inst.ty.0 as usize] == TypeDef::Double;
                        let ok = match (code, op) {
                            (_, Some(0)) => plain,
                            (WAVE_ACTIVE_OP, Some(2 | 3)) => plain && !double,
                            _ => false,
                        };
                        if !ok {
                            return Err(REDUCTION);
                        }
                    }
                    WAVE_ACTIVE_BIT => {
                        let Op::Call(_, args) = &inst.op else { unreachable!() };
                        if !matches!(args.get(2).and_then(|&a| self.int_value(a)), Some(0..=2)) {
                            return Err(REDUCTION);
                        }
                    }
                    _ => {}
                }
            }
        }
        for &b in &rpo {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                let inst = &self.insts[i as usize];
                let mut bad = false;
                for_each_operand(&inst.op, |v| {
                    bad |= matches!(v, V::Inst(x) if ballots.contains(&x)) && !matches!(inst.op, Op::Extract(_, 0 | 1));
                });
                if bad {
                    return Err(BALLOT_USE);
                }
            }
        }
        let unordered = self.memory_checked(&rpo, &head)?;
        if !unordered.is_empty() {
            let splits: Option<Vec<SharedSplit>> =
                unordered.iter().map(|&h| self.straight_shared_region(h, join[&h], &head)).collect();
            let Some(splits) = splits else { return Err(SHARED_IN_REGION) };
            for split in splits {
                self.split_at_shared_accesses(split);
            }
            return self.pair_lanes(counter);
        }

        // The thread's two lanes and their console thread indices, at the top of the entry
        // block.
        let i32t = self.int(32);
        let mut pro: Vec<u32> = Vec::new();
        let lane_a = {
            let f = self.dx_func("waveGetLaneIndex", Attr::ReadOnly, i32t, &[]);
            let code = self.i32(WAVE_LANE_INDEX as u32);
            self.make(&mut pro, i32t, Op::Call(f, vec![code]))
        };
        let k32 = self.i32(32);
        let lane_b = self.make(&mut pro, i32t, Op::Bin(Bin::Add, lane_a, k32, 0));
        let base = match counter {
            None => self.i32(0),
            Some((lds, slot, mode)) => {
                let TypeDef::Ptr(arr, space) = self.types[self.type_of(lds).0 as usize] else {
                    return Err(MEMORY);
                };
                let TypeDef::Array(_, elem) = self.types[arr.0 as usize] else {
                    return Err(MEMORY);
                };
                let pty = self.ptr_in(elem, space);
                let (zero, slot) = (self.i32(0), self.i32(slot));
                let void = self.void();
                let ptr = self.make(&mut pro, pty, Op::Gep(arr, lds, vec![zero, slot]));
                self.make(&mut pro, void, Op::Store(ptr, zero));
                let f = self.dx_func("barrier", Attr::NoDuplicate, void, &[i32t]);
                let (code, mode) = (self.i32(BARRIER as u32), self.i32(mode));
                self.make(&mut pro, void, Op::Call(f, vec![code, mode]));
                let first = {
                    let i1t = self.int(1);
                    self.make(&mut pro, i1t, Op::Cmp(pred::EQ, lane_a, zero))
                };
                let k64 = self.i32(64);
                let add = self.make(&mut pro, i32t, Op::Select(first, k64, zero));
                let ptr = self.make(&mut pro, pty, Op::Gep(arr, lds, vec![zero, slot]));
                let old = self.make(&mut pro, i32t, Op::AtomicRmw(Rmw::Add, ptr, add));
                let f = self.dx_func("waveReadLaneFirst.i32", Attr::NoUnwind, i32t, &[i32t]);
                let code = self.i32(WAVE_READ_FIRST as u32);
                self.make(&mut pro, i32t, Op::Call(f, vec![code, old]))
            }
        };
        let flat_a = self.make(&mut pro, i32t, Op::Bin(Bin::Add, base, lane_a, 0));
        let flat_b = self.make(&mut pro, i32t, Op::Bin(Bin::Add, flat_a, k32, 0));

        let joins = join.values().copied().collect();
        let mut p = Pairing {
            m: self,
            var,
            head,
            join,
            joins,
            map: HashMap::default(),
            ballots: HashMap::default(),
            later: Vec::new(),
            lane: [lane_a, lane_b],
            flat: [flat_a, flat_b],
        };
        // (every lane's own number and thread index, wherever they are asked for)
        for &b in &rpo {
            for &i in &p.m.blocks[b].body {
                match p.m.dx_code(i) {
                    Some(WAVE_LANE_INDEX) => {
                        p.map.insert(i, p.lane);
                    }
                    Some(FLAT_THREAD_ID) => {
                        p.map.insert(i, p.flat);
                    }
                    _ => {}
                }
            }
        }
        for &b in &rpo {
            if p.head[b].is_some() {
                continue; // with its region
            }
            p.block(b, if b == 0 { std::mem::take(&mut pro) } else { Vec::new() })?;
        }
        for (i, lane) in std::mem::take(&mut p.later) {
            let mut op = p.m.insts[i as usize].op.clone();
            map_operands(&mut op, |v| *v = p.at(*v, lane));
            p.m.insts[i as usize].op = op;
        }
        self.well_formed()
    }

    /// The declaration of `dx.op.<name>` returning `ret` for `params` after the code.
    fn dx_func(&mut self, name: &str, attr: Attr, ret: Ty, params: &[Ty]) -> u32 {
        let i32t = self.int(32);
        let mut all = vec![i32t];
        all.extend_from_slice(params);
        let fty = self.func_ty(ret, all);
        self.ptr(fty);
        let V::Func(f) = self.function(&format!("dx.op.{name}"), fty, Some(attr), false) else {
            unreachable!()
        };
        f
    }

    /// A new instruction at the end of `out`.
    fn make(&mut self, out: &mut Vec<u32>, ty: Ty, op: Op) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        out.push(i);
        V::Inst(i)
    }

    /// Whether instruction `i` does something beyond giving its value (a store, an atomic, a
    /// call that writes): every lane then does it for itself.
    fn effect(&self, i: u32) -> bool {
        if self.dx_code(i) == Some(BARRIER) {
            return false;
        }
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => super::opt::effect(&self.funcs[*f as usize]) == super::opt::Effect::Writes,
            _ => false,
        }
    }

    /// Checks memory accesses through pointers across `rpo` (`ravana` LDS-capable lane pairing):
    /// allows `GROUP_SHARED` (addrspace 3) reads/writes/atomics outside per-lane regions, and
    /// inside per-lane regions allows reads-only, single-write, disjoint constant-place writes,
    /// or commutative no-live-reader atomic updates.
    fn memory_checked(&self, rpo: &[usize], head: &[Option<usize>]) -> Result<Vec<usize>, Why> {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Access {
            Read,
            Write,
            Update(Rmw),
            Both,
        }
        type Place = (V, Vec<i64>);
        #[derive(Default)]
        struct Tally {
            accesses: usize,
            looping: bool,
            reads: usize,
            writes: Vec<Option<Place>>,
            updates: Vec<(Rmw, Option<Place>)>,
        }
        impl Tally {
            fn add(&mut self, access: Access, place: Option<Place>) {
                self.accesses += 1;
                match access {
                    Access::Read => self.reads += 1,
                    Access::Write => self.writes.push(place),
                    Access::Update(kind) => self.updates.push((kind, place)),
                    Access::Both => {
                        self.reads += 1;
                        self.writes.push(place);
                    }
                }
            }
            fn updates_commute(&self) -> bool {
                self.updates.iter().enumerate().all(|(k, (kind, place))| {
                    self.updates[k + 1..].iter().all(|(other, at)| {
                        other == kind || place.is_some() && at.is_some() && place != at
                    })
                })
            }
            fn in_order(&self) -> bool {
                if self.accesses == 1 && !self.looping {
                    return true;
                }
                match (self.reads, self.writes.len(), self.updates.len()) {
                    (_, 0, 0) => true,
                    (0, 0, _) => self.updates_commute(),
                    (0, 1, 0) => !self.looping,
                    (0, _, 0) if !self.looping => {
                        let mut taken = std::collections::BTreeSet::new();
                        self.writes
                            .iter()
                            .all(|p| p.as_ref().is_some_and(|place| taken.insert(place)))
                    }
                    _ => false,
                }
            }
        }

        // Backward liveness to find instruction results read by live ops or terminators.
        let mut live = vec![false; self.insts.len()];
        let mut work = Vec::new();
        let mut read = HashSet::default();
        for &b in rpo {
            for &i in &self.blocks[b].body {
                if self.effect(i) || self.dx_code(i) == Some(BARRIER) {
                    if !live[i as usize] {
                        live[i as usize] = true;
                        work.push(i);
                    }
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[b].term {
                read.insert(c);
                if !live[c as usize] {
                    live[c as usize] = true;
                    work.push(c);
                }
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                if let V::Inst(op) = v {
                    read.insert(op);
                    if !live[op as usize] {
                        live[op as usize] = true;
                        work.push(op);
                    }
                }
            });
        }

        let (_, preds, idom) = self.analyze();
        let dominated = |mut b: usize, by: usize| loop {
            if b == by {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        let known = |b: usize| -> Option<(V, bool)> {
            let h = head[b]?;
            let Some(Term::CondBr(c, t, f)) = self.blocks[h].term else { return None };
            let side = |s: usize| head[s] == Some(h) && preds[s] == [h] && dominated(b, s);
            if side(t) {
                Some((c, true))
            } else if side(f) {
                Some((c, false))
            } else {
                None
            }
        };
        let place_of = |ptr: V, b: usize| -> Option<Place> {
            let V::Inst(at) = ptr else { return None };
            let Op::Gep(_, base, indices) = &self.insts[at as usize].op else {
                return None;
            };
            let idxs = indices
                .iter()
                .map(|&idx| self.folded_int(idx, known(b), 8))
                .collect::<Option<Vec<_>>>()?;
            Some((*base, idxs))
        };

        let mut order = vec![usize::MAX; self.blocks.len()];
        for (k, &b) in rpo.iter().enumerate() {
            order[b] = k;
        }
        let mut tallies: HashMap<usize, Tally> = HashMap::default();
        for &b in rpo {
            if let Some(opener) = head[b]
                && successors(self.blocks[b].term)
                    .iter()
                    .any(|&s| head[s] == Some(opener) && order[s] <= order[b])
            {
                tallies.entry(opener).or_default().looping = true;
            }
        }
        for &b in rpo {
            for &i in &self.blocks[b].body {
                let (ptr, access) = match self.insts[i as usize].op {
                    Op::Load(p) => (p, Access::Read),
                    Op::Store(p, _) => (p, Access::Write),
                    Op::AtomicRmw(kind, p, _) if kind != Rmw::Xchg && !read.contains(&i) => {
                        (p, Access::Update(kind))
                    }
                    Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, ..) => (p, Access::Both),
                    _ => continue,
                };
                let shared = matches!(
                    self.types[self.type_of(ptr).0 as usize],
                    TypeDef::Ptr(_, GROUP_SHARED)
                );
                if !shared {
                    if access != Access::Read {
                        return Err(MEMORY);
                    }
                    continue;
                }
                if let Some(opener) = head[b] {
                    tallies.entry(opener).or_default().add(access, place_of(ptr, b));
                }
            }
        }
        let mut unordered: Vec<usize> = tallies.iter().filter(|(_, t)| !t.in_order()).map(|(&h, _)| h).collect();
        unordered.sort_unstable();
        Ok(unordered)
    }

    fn shared_access(&self, i: u32) -> bool {
        let ptr = match self.insts[i as usize].op {
            Op::Load(p) | Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, ..) => p,
            _ => return false,
        };
        matches!(self.types[self.type_of(ptr).0 as usize], TypeDef::Ptr(_, GROUP_SHARED))
    }

    fn straight_shared_region(&self, h: usize, j: usize, head: &[Option<usize>]) -> Option<SharedSplit> {
        let Some(Term::CondBr(_, t, f)) = self.blocks[h].term else { return None };
        let x = match (t == j, f == j) {
            (true, false) => f,
            (false, true) => t,
            _ => return None,
        };
        let block = &self.blocks[x];
        let alone = head.iter().filter(|&&o| o == Some(h)).count() == 1;
        let straight = matches!(block.term, Some(Term::Br(to)) if to == j) && block.phis.is_empty();
        if !alone || head[x] != Some(h) || !straight {
            return None;
        }
        let mut cuts = Vec::new();
        let mut segment: HashMap<u32, usize> = HashMap::default();
        let mut opened = false;
        for (k, &i) in block.body.iter().enumerate() {
            if self.shared_access(i) {
                if opened {
                    cuts.push(k);
                }
                opened = true;
            }
            segment.insert(i, cuts.len());
        }
        if cuts.is_empty() {
            return None;
        }
        let before = |v: V, s: usize| match v {
            V::Inst(d) if segment.get(&d).is_some_and(|&at| at < s) => Some(d),
            _ => None,
        };
        let mut work = Vec::new();
        for &i in &block.body {
            for_each_operand(&self.insts[i as usize].op, |v| work.extend(before(v, segment[&i])));
        }
        for &p in &self.blocks[j].phis {
            if let Op::Phi(incoming) = &self.insts[p as usize].op {
                work.extend(incoming.iter().filter(|&&(_, from)| from == x).filter_map(|&(v, _)| before(v, cuts.len())));
            }
        }
        let mut needed: HashSet<u32> = HashSet::default();
        while let Some(d) = work.pop() {
            if !needed.insert(d) {
                continue;
            }
            let inst = &self.insts[d as usize];
            if rematerialized(&inst.op) {
                for_each_operand(&inst.op, |v| work.extend(before(v, segment[&d] + 1)));
            } else if matches!(
                self.types[inst.ty.0 as usize],
                TypeDef::Ptr(..) | TypeDef::Struct(..) | TypeDef::Array(..) | TypeDef::Void
            ) {
                return None;
            }
        }
        let carried = block.body.iter().copied().filter(|i| needed.contains(i)).collect();
        Some(SharedSplit { head: h, region: x, join: j, cuts, carried })
    }

    fn split_at_shared_accesses(&mut self, split: SharedSplit) {
        let SharedSplit { head: h, region: x, join: j, cuts, carried } = split;
        let Some(Term::CondBr(c, t, _)) = self.blocks[h].term else { unreachable!() };
        let branch = |on: usize, off: usize| if t == x { Term::CondBr(c, on, off) } else { Term::CondBr(c, off, on) };
        let mut parts = vec![x];
        for &at in cuts.iter().rev() {
            let rest = self.split_tail(x, at);
            self.blocks[x].term = Some(Term::Br(rest));
            parts.insert(1, rest);
        }
        let segment: HashMap<u32, usize> = parts
            .iter()
            .enumerate()
            .flat_map(|(k, &part)| self.blocks[part].body.iter().map(move |&i| (i, k)))
            .collect();
        let last = parts.len() - 1;
        let tail = parts[last];
        let mut moved: HashMap<u32, V> = HashMap::default();
        let mut skipped_from = h;
        for (k, &part) in parts[..last].iter().enumerate() {
            let merge = self.new_block();
            self.blocks[part].term = Some(Term::Br(merge));
            self.blocks[skipped_from].term = Some(branch(part, merge));
            for &d in carried.iter().filter(|d| segment[d] == k) {
                let ty = self.insts[d as usize].ty;
                let value = if rematerialized(&self.insts[d as usize].op) {
                    let mut op = self.insts[d as usize].op.clone();
                    map_operands(&mut op, |v| {
                        if let V::Inst(o) = *v
                            && let Some(&m) = moved.get(&o)
                        {
                            *v = m;
                        }
                    });
                    self.push(merge, ty, op)
                } else {
                    let undef = self.undef(ty);
                    let phi = self.phi(merge, ty);
                    self.set_phi(phi, vec![(V::Inst(d), part), (undef, skipped_from)]);
                    phi
                };
                moved.insert(d, value);
            }
            skipped_from = merge;
        }
        let from_before = |v: &mut V, s: usize| {
            if let V::Inst(o) = *v
                && segment.get(&o).is_some_and(|&at| at < s)
            {
                *v = moved[&o];
            }
        };
        for (k, &part) in parts.iter().enumerate().skip(1) {
            for &i in &self.blocks[part].body {
                map_operands(&mut self.insts[i as usize].op, |v| from_before(v, k));
            }
        }
        self.blocks[skipped_from].term = Some(branch(tail, j));
        for &id in &self.blocks[j].phis {
            if let Op::Phi(incoming) = &mut self.insts[id as usize].op {
                for (v, from) in incoming.iter_mut() {
                    if *from == tail {
                        from_before(v, last);
                    } else if *from == h {
                        *from = skipped_from;
                    }
                }
            }
        }
    }

    fn folded_int(&self, v: V, known: Option<(V, bool)>, depth: u32) -> Option<i64> {
        if let Some(k) = self.int_value(v) {
            return Some(k);
        }
        let V::Inst(i) = v else { return None };
        if depth == 0 || self.types[self.insts[i as usize].ty.0 as usize] != TypeDef::Int(32) {
            return None;
        }
        let word = |x: V| self.folded_int(x, known, depth - 1).map(|k| k as u32);
        let value = match self.insts[i as usize].op {
            Op::Select(c, a, b) => match known {
                Some((k, holds)) if k == c => word(if holds { a } else { b })?,
                _ => {
                    let a = word(a)?;
                    (a == word(b)?).then_some(a)?
                }
            },
            Op::Bin(op, a, b, _) => {
                let (a, b) = (word(a)?, word(b)?);
                match op {
                    Bin::Add => a.wrapping_add(b),
                    Bin::Sub => a.wrapping_sub(b),
                    Bin::Mul => a.wrapping_mul(b),
                    Bin::Shl if b < 32 => a << b,
                    Bin::LShr if b < 32 => a >> b,
                    Bin::And => a & b,
                    Bin::Or => a | b,
                    Bin::Xor => a ^ b,
                    _ => return None,
                }
            }
            _ => return None,
        };
        Some(i64::from(value as i32))
    }

    /// Whether every value read is defined where it is read (in a block dominating the
    /// reader, or its predecessor for a phi), every phi names each predecessor once, and every
    /// instruction stands in one block. The rewrite's own check: a module that fails it is
    /// not written.
    pub(super) fn well_formed(&self) -> Result<(), Why> {
        let (rpo, preds, idom) = self.analyze();
        let mut place: Vec<Option<(usize, usize)>> = vec![None; self.insts.len()];
        for &b in &rpo {
            let blk = &self.blocks[b];
            for (k, &i) in blk.phis.iter().chain(&blk.body).enumerate() {
                if place[i as usize].replace((b, k)).is_some() {
                    return Err(MALFORMED);
                }
            }
        }
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        // `v` is there at the end of block `b`
        let at_end = |v: V, b: usize| match v {
            V::Inst(x) => place[x as usize].is_some_and(|(d, _)| dominates(d, b)),
            _ => true,
        };
        for &b in &rpo {
            let blk = &self.blocks[b];
            for (k, &i) in blk.phis.iter().chain(&blk.body).enumerate() {
                let inst = &self.insts[i as usize];
                if let Op::Phi(inc) = &inst.op {
                    if k >= blk.phis.len() {
                        return Err(MALFORMED);
                    }
                    let mut from: Vec<usize> = inc.iter().map(|x| x.1).collect();
                    let mut want = preds[b].clone();
                    from.sort_unstable();
                    want.sort_unstable();
                    want.dedup();
                    if from != want || !inc.iter().all(|&(v, q)| at_end(v, q) && self.type_of(v) == inst.ty) {
                        return Err(MALFORMED);
                    }
                    continue;
                }
                let mut ok = k >= blk.phis.len();
                for_each_operand(&inst.op, |v| {
                    ok &= match v {
                        V::Inst(x) => match place[x as usize] {
                            Some((d, at)) if d == b => at < k,
                            Some((d, _)) => dominates(d, b),
                            None => false,
                        },
                        _ => true,
                    };
                });
                if !ok {
                    return Err(MALFORMED);
                }
            }
            match blk.term {
                Some(Term::CondBr(c, ..)) if !at_end(c, b) => return Err(MALFORMED),
                None => return Err(MALFORMED),
                _ => {}
            }
        }
        Ok(())
    }
}

impl Pairing<'_> {
    /// `v` in the thread's lane `lane` (0: the first, 1: the second).
    fn at(&self, v: V, lane: usize) -> V {
        match v {
            V::Inst(i) => self.map.get(&i).map_or(v, |x| x[lane]),
            _ => v,
        }
    }

    /// One block all 64 lanes run together, starting with `out`; and, when its branch is one
    /// each lane takes for itself, the region behind it.
    fn block(&mut self, b: usize, mut out: Vec<u32>) -> Result<(), Why> {
        if !self.joins.contains(&b) {
            // (a join's phis were made per lane with its region)
            let mut phis = Vec::new();
            for i in std::mem::take(&mut self.m.blocks[b].phis) {
                phis.push(i);
                self.later.push((i, 0));
                if self.var[i as usize] {
                    let inst = self.m.insts[i as usize].clone();
                    let V::Inst(second) = self.m.make(&mut phis, inst.ty, inst.op) else { unreachable!() };
                    self.later.push((second, 1));
                    self.map.insert(i, [V::Inst(i), V::Inst(second)]);
                }
            }
            self.m.blocks[b].phis = phis;
        }
        for i in std::mem::take(&mut self.m.blocks[b].body) {
            self.inst(i, &mut out)?;
        }
        self.m.blocks[b].body = out;
        if let Some(Term::CondBr(c, t, f)) = self.m.blocks[b].term {
            match self.join.get(&b).copied() {
                Some(j) => self.region(b, j, c, t, f),
                None => self.m.blocks[b].term = Some(Term::CondBr(self.at(c, 0), t, f)),
            }
        }
        Ok(())
    }

    /// The region between the per-lane branch closing `h` and its join `j`, twice: the
    /// blocks as they are for the first lane, joined in a new block that branches for the
    /// second lane into a copy of them, which joins in `j`.
    fn region(&mut self, h: usize, j: usize, c: V, t: usize, f: usize) {
        let region: Vec<usize> = (0..self.head.len()).filter(|&x| self.head[x] == Some(h)).collect();
        let own = |m: &Module, i: u32| matches!(m.dx_code(i), Some(WAVE_LANE_INDEX | FLAT_THREAD_ID));
        let first_join = self.m.new_block();
        // the second lane's copy, from the instructions as they came
        let copy: HashMap<usize, usize> = region.iter().map(|&x| (x, self.m.new_block())).collect();
        let mut local: HashMap<u32, V> = HashMap::default();
        for &x in &region {
            let cx = copy[&x];
            for i in self.m.blocks[x].phis.clone() {
                let inst = self.m.insts[i as usize].clone();
                let mut phis = std::mem::take(&mut self.m.blocks[cx].phis);
                local.insert(i, self.m.make(&mut phis, inst.ty, inst.op));
                self.m.blocks[cx].phis = phis;
            }
            for i in self.m.blocks[x].body.clone() {
                if own(self.m, i) {
                    continue;
                }
                let inst = self.m.insts[i as usize].clone();
                let mut body = std::mem::take(&mut self.m.blocks[cx].body);
                local.insert(i, self.m.make(&mut body, inst.ty, inst.op));
                self.m.blocks[cx].body = body;
            }
        }
        let second = |p: &Self, v: V| match v {
            V::Inst(i) => local.get(&i).copied().unwrap_or_else(|| p.at(v, 1)),
            _ => v,
        };
        let to_copy = |x: usize| copy.get(&x).copied().unwrap_or(x);
        for &x in &region {
            let cx = copy[&x];
            for i in self.m.blocks[cx].phis.iter().chain(&self.m.blocks[cx].body).copied().collect::<Vec<_>>() {
                let mut op = self.m.insts[i as usize].op.clone();
                map_operands(&mut op, |v| *v = second(self, *v));
                if let Op::Phi(inc) = &mut op {
                    for e in inc.iter_mut() {
                        e.1 = if e.1 == h { first_join } else { to_copy(e.1) };
                    }
                }
                self.m.insts[i as usize].op = op;
            }
            self.m.blocks[cx].term = match self.m.blocks[x].term {
                Some(Term::Br(a)) => Some(Term::Br(to_copy(a))),
                Some(Term::CondBr(k, a, e)) => Some(Term::CondBr(second(self, k), to_copy(a), to_copy(e))),
                other => other,
            };
        }
        // the first lane's: the region itself, joining in the new block
        let to_first = |x: usize| if x == j { first_join } else { x };
        for &x in &region {
            let body: Vec<u32> = self.m.blocks[x].body.iter().copied().filter(|&i| !own(self.m, i)).collect();
            for &i in self.m.blocks[x].phis.iter().chain(&body) {
                let mut op = self.m.insts[i as usize].op.clone();
                map_operands(&mut op, |v| *v = self.at(*v, 0));
                self.m.insts[i as usize].op = op;
            }
            self.m.blocks[x].body = body;
            self.m.blocks[x].term = match self.m.blocks[x].term {
                Some(Term::Br(a)) => Some(Term::Br(to_first(a))),
                Some(Term::CondBr(k, a, e)) => Some(Term::CondBr(self.at(k, 0), to_first(a), to_first(e))),
                other => other,
            };
        }
        self.m.blocks[h].term = Some(Term::CondBr(self.at(c, 0), to_first(t), to_first(f)));
        self.m.blocks[first_join].term = Some(Term::CondBr(self.at(c, 1), to_copy(t), to_copy(f)));
        // what the region joins, once per lane
        for i in self.m.blocks[j].phis.clone() {
            let inst = self.m.insts[i as usize].clone();
            let Op::Phi(inc) = inst.op else { unreachable!() };
            let a: Vec<(V, usize)> = inc.iter().map(|&(v, q)| (self.at(v, 0), q)).collect();
            let b: Vec<(V, usize)> =
                inc.iter().map(|&(v, q)| (second(self, v), if q == h { first_join } else { to_copy(q) })).collect();
            let mut phis = std::mem::take(&mut self.m.blocks[first_join].phis);
            let first = self.m.make(&mut phis, inst.ty, Op::Phi(a));
            self.m.blocks[first_join].phis = phis;
            self.m.insts[i as usize].op = Op::Phi(b);
            self.map.insert(i, [first, V::Inst(i)]);
        }
    }

    /// One instruction where all 64 lanes are: once if it is uniform and has no effect, else
    /// once per lane of the thread; a wave operation as the 64-lane wave's.
    fn inst(&mut self, i: u32, out: &mut Vec<u32>) -> Result<(), Why> {
        let inst = self.m.insts[i as usize].clone();
        let code = self.m.dx_code(i);
        if let (Some(WAVE_LANE_INDEX | FLAT_THREAD_ID), _) = (code, &inst.op) {
            return Ok(()); // named before (`map`)
        }
        if code == Some(BARRIER) {
            out.push(i);
            return Ok(());
        }
        if let Op::Extract(V::Inst(agg), k) = inst.op
            && let Some(&halves) = self.ballots.get(&agg)
        {
            // dword 0 is the first lanes' ballot, dword 1 the second lanes'
            self.m.insts[i as usize].op = Op::Extract(halves[k as usize], 0);
            out.push(i);
            return Ok(());
        }
        if let (Some(code @ WAVE_IS_FIRST_LANE..=WAVE_PREFIX_OP), Op::Call(f, args)) = (code, &inst.op) {
            return self.wave_op(i, code, *f, args, inst.ty, out);
        }
        let (mut a, mut b) = (inst.op.clone(), inst.op);
        map_operands(&mut a, |v| *v = self.at(*v, 0));
        map_operands(&mut b, |v| *v = self.at(*v, 1));
        let twice = self.m.effect(i) || {
            let mut differ = false;
            let mut second = Vec::new();
            for_each_operand(&b, |v| second.push(v));
            let mut k = 0;
            for_each_operand(&a, |v| {
                differ |= second[k] != v;
                k += 1;
            });
            differ
        };
        self.m.insts[i as usize].op = a;
        out.push(i);
        if twice {
            let second = self.m.make(out, inst.ty, b);
            self.map.insert(i, [V::Inst(i), second]);
        }
        Ok(())
    }

    /// A wave operation of the 64-lane wave, where all its lanes are (so all 32 host lanes
    /// are, each with both its lanes):
    /// - a ballot: the first lanes' ballot (dword 0) and the second lanes' (dword 1);
    /// - "some lane" / "every lane": of the thread's two lanes joined;
    /// - the first lane's value: host lane 0's first lane's;
    /// - the value at a lane: read in the half that holds the lane;
    /// - a reduction: the first lanes' and the second lanes' combined by its operation;
    /// - a prefix sum: the first lanes' prefix; for a second lane, all the first lanes'
    ///   total and the second lanes' prefix.
    fn wave_op(&mut self, i: u32, code: i64, f: u32, args: &[V], ty: Ty, out: &mut Vec<u32>) -> Result<(), Why> {
        let x = args.get(1).copied().ok_or(NOT_KNOWN)?;
        let (xa, xb) = (self.at(x, 0), self.at(x, 1));
        // the operation with another operand in place of `x`
        let with = |x: V| {
            let mut all = args.to_vec();
            all[1] = x;
            Op::Call(f, all)
        };
        match code {
            WAVE_BALLOT => {
                self.m.insts[i as usize].op = with(xa);
                out.push(i);
                let second = if xa == xb { V::Inst(i) } else { self.m.make(out, ty, with(xb)) };
                self.ballots.insert(i, [V::Inst(i), second]);
            }
            WAVE_ANY | WAVE_ALL => {
                let both = if xa == xb {
                    xa
                } else {
                    let i1t = self.m.int(1);
                    let join = if code == WAVE_ANY { Bin::Or } else { Bin::And };
                    self.m.make(out, i1t, Op::Bin(join, xa, xb, 0))
                };
                self.m.insts[i as usize].op = with(both);
                out.push(i);
            }
            WAVE_READ_FIRST => {
                self.m.insts[i as usize].op = with(xa);
                out.push(i);
            }
            WAVE_READ_AT => {
                let lane = args.get(2).copied().ok_or(NOT_KNOWN)?;
                if xa == xb {
                    // every lane holds it
                    self.map.insert(i, [xa, xa]);
                    return Ok(());
                }
                let (i1t, i32t) = (self.m.int(1), self.m.int(32));
                let (k31, k32) = (self.m.i32(31), self.m.i32(32));
                let mut read = |p: &mut Self, lane: V| {
                    let within = p.m.make(out, i32t, Op::Bin(Bin::And, lane, k31, 0));
                    let a = p.m.make(out, ty, Op::Call(f, vec![args[0], xa, within]));
                    let b = p.m.make(out, ty, Op::Call(f, vec![args[0], xb, within]));
                    let low = p.m.make(out, i1t, Op::Cmp(pred::IULT, lane, k32));
                    p.m.make(out, ty, Op::Select(low, a, b))
                };
                let (la, lb) = (self.at(lane, 0), self.at(lane, 1));
                let a = read(self, la);
                let b = if la == lb { a } else { read(self, lb) };
                self.map.insert(i, [a, b]);
            }
            WAVE_ACTIVE_OP | WAVE_ACTIVE_BIT => {
                self.m.insts[i as usize].op = with(xa);
                out.push(i);
                let a = V::Inst(i);
                let b = if xa == xb { a } else { self.m.make(out, ty, with(xb)) };
                let op = args.get(2).and_then(|&k| self.m.int_value(k)).ok_or(REDUCTION)?;
                let both = match (code, op) {
                    (WAVE_ACTIVE_OP, 0) => self.m.make(out, ty, Op::Bin(Bin::Add, a, b, 0)),
                    (WAVE_ACTIVE_OP, 2 | 3) => {
                        let float = self.m.types[ty.0 as usize] == TypeDef::Float;
                        let unsigned = args.get(3).and_then(|&k| self.m.int_value(k)) == Some(1);
                        // FMax 35, FMin 36, IMax 37, IMin 38, UMax 39, UMin 40
                        let binary = match (float, unsigned, op == 3) {
                            (true, _, true) => 35,
                            (true, _, false) => 36,
                            (false, false, true) => 37,
                            (false, false, false) => 38,
                            (false, true, true) => 39,
                            (false, true, false) => 40,
                        };
                        let g = self.m.dx_func(if float { "binary.f32" } else { "binary.i32" }, Attr::ReadNone, ty, &[ty, ty]);
                        let k = self.m.i32(binary);
                        self.m.make(out, ty, Op::Call(g, vec![k, a, b]))
                    }
                    (WAVE_ACTIVE_BIT, 0) => self.m.make(out, ty, Op::Bin(Bin::And, a, b, 0)),
                    (WAVE_ACTIVE_BIT, 1) => self.m.make(out, ty, Op::Bin(Bin::Or, a, b, 0)),
                    (WAVE_ACTIVE_BIT, 2) => self.m.make(out, ty, Op::Bin(Bin::Xor, a, b, 0)),
                    _ => return Err(REDUCTION),
                };
                self.map.insert(i, [both, both]);
            }
            WAVE_PREFIX_OP => {
                self.m.insts[i as usize].op = with(xa);
                out.push(i);
                let sfx = match self.m.types[ty.0 as usize] {
                    TypeDef::Int(32) => "i32",
                    TypeDef::Float => "f32",
                    TypeDef::Double => "f64",
                    _ => return Err(REDUCTION),
                };
                let i8t = self.m.int(8);
                let g = self.m.dx_func(&format!("waveActiveOp.{sfx}"), Attr::NoUnwind, ty, &[ty, i8t, i8t]);
                let (k, sum) = (self.m.i32(WAVE_ACTIVE_OP as u32), self.m.i8(0));
                let sign = args.get(3).copied().ok_or(NOT_KNOWN)?;
                let total = self.m.make(out, ty, Op::Call(g, vec![k, xa, sum, sign]));
                let below = self.m.make(out, ty, with(xb));
                let second = self.m.make(out, ty, Op::Bin(Bin::Add, total, below, 0));
                self.map.insert(i, [V::Inst(i), second]);
            }
            _ => return Err(NOT_KNOWN),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Built {
        m: Module,
        lds: V,
        lane: V,
    }

    fn console_wave() -> Built {
        let mut m = Module::default();
        let entry = m.new_block();
        let i32t = m.int(32);
        let arr = m.array(16, i32t);
        let lds = m.global("lds", arr, GROUP_SHARED);
        let f = m.dx_func("waveGetLaneIndex", Attr::ReadOnly, i32t, &[]);
        let code = m.i32(WAVE_LANE_INDEX as u32);
        let lane = m.call(entry, V::Func(f), vec![code]);
        Built { m, lds, lane }
    }

    fn guarded_counter(b: &mut Built, from: usize, dword: u32, extra: bool, both_halves: bool) -> (usize, V) {
        let m = &mut b.m;
        let (region, join) = (m.new_block(), m.new_block());
        let some = if both_halves {
            let (one, zero) = (m.i32(1), m.i32(0));
            let odd = m.bin(from, Bin::And, b.lane, one);
            m.cmp(from, pred::EQ, odd, zero)
        } else {
            let k16 = m.i32(16);
            m.cmp(from, pred::IULT, b.lane, k16)
        };
        m.terminate(from, Term::CondBr(some, region, join));
        let (one, zero) = (m.i32(1), m.i32(0));
        let at = m.i32(dword);
        let ptr = m.element(region, b.lds, at);
        let old = m.atomic(region, Rmw::Add, ptr, one);
        if extra {
            m.atomic(region, Rmw::Add, ptr, old);
        }
        m.terminate(region, Term::Br(join));
        let i32t = m.int(32);
        let seen = m.phi(join, i32t);
        m.set_phi(seen, vec![(old, region), (zero, from)]);
        let k8 = m.i32(8);
        let slot = m.bin(join, Bin::Add, b.lane, k8);
        let out = m.element(join, b.lds, slot);
        m.store(join, out, seen);
        (join, old)
    }

    fn in_order(m: &Module, what: fn(&Op) -> bool) -> Vec<(u32, usize)> {
        let (rpo, _, _) = m.analyze();
        rpo.iter()
            .flat_map(|&b| m.blocks[b].body.iter().map(move |&i| (i, b)))
            .filter(|&(i, _)| what(&m.insts[i as usize].op))
            .collect()
    }

    fn reads(m: &Module, of: V, from: V) -> bool {
        let V::Inst(i) = of else { return false };
        let mut hit = false;
        for_each_operand(&m.insts[i as usize].op, |v| hit |= v == from);
        hit
    }

    #[test]
    fn returning_lds_atomics_in_per_lane_branches_pair_in_lane_order() {
        let mut b = console_wave();
        let (mid, first) = guarded_counter(&mut b, 0, 2, false, false);
        let (end, second) = guarded_counter(&mut b, mid, 3, false, false);
        b.m.terminate(end, Term::Ret);

        b.m.pair_lanes(None).expect("lone returning atomics in per-lane branches pair");

        let atomics = in_order(&b.m, |op| matches!(op, Op::AtomicRmw(..)));
        assert_eq!(atomics.len(), 4, "each console atomic runs once per lane of the thread");
        let ids: Vec<V> = atomics.iter().map(|&(i, _)| V::Inst(i)).collect();
        assert_eq!(ids[0], first, "the first lanes take the first counter before the second lanes");
        assert_eq!(ids[2], second, "the second counter comes after both lanes took the first");
        for (a, other) in [(0, 1), (2, 3)] {
            assert_ne!(atomics[a].1, atomics[other].1, "the second lanes count in their own copy of the branch");
            let (Op::AtomicRmw(_, pa, _), Op::AtomicRmw(_, pb, _)) =
                (&b.m.insts[atomics[a].0 as usize].op, &b.m.insts[atomics[other].0 as usize].op)
            else {
                unreachable!()
            };
            let place = |p: &V| match p {
                V::Inst(g) => match &b.m.insts[*g as usize].op {
                    Op::Gep(_, base, at) => Some((*base, at.clone())),
                    _ => None,
                },
                _ => None,
            };
            assert!(place(pa).is_some());
            assert_eq!(place(pa), place(pb), "both lanes count on the same dword");
        }
        let stores = in_order(&b.m, |op| matches!(op, Op::Store(..)));
        assert_eq!(stores.len(), 4, "every lane stores what its own counter gave it");
        for (k, &(store, _)) in stores.iter().enumerate() {
            let Op::Store(_, value) = b.m.insts[store as usize].op else { unreachable!() };
            assert!(reads(&b.m, value, ids[k]), "store {k} reads the counter of its own lane");
            for (other, &id) in ids.iter().enumerate().filter(|&(other, _)| other != k) {
                assert!(!reads(&b.m, value, id), "store {k} does not read the counter of atomic {other}");
            }
        }
    }

    fn at_lane(m: &Module, v: V, lane: i64) -> Option<i64> {
        if let Some(k) = m.int_value(v) {
            return Some(k);
        }
        let V::Inst(i) = v else { return None };
        if m.dx_code(i) == Some(WAVE_LANE_INDEX) {
            return Some(lane);
        }
        match m.insts[i as usize].op {
            Op::Bin(op, a, b, _) => {
                let (a, b) = (at_lane(m, a, lane)?, at_lane(m, b, lane)?);
                match op {
                    Bin::Add => Some(a + b),
                    Bin::And => Some(a & b),
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p == pred::EQ => Some(i64::from(at_lane(m, a, lane)? == at_lane(m, b, lane)?)),
            Op::Cmp(p, a, b) if p == pred::IULT => Some(i64::from(at_lane(m, a, lane)? < at_lane(m, b, lane)?)),
            _ => None,
        }
    }

    fn entered_at(m: &Module, block: usize, lane: i64) -> Option<bool> {
        let (_, preds, _) = m.analyze();
        let &[from] = preds[block].as_slice() else { return None };
        let Some(Term::CondBr(c, t, f)) = m.blocks[from].term else { return None };
        let holds = at_lane(m, c, lane)? != 0;
        (t != f).then_some(holds == (t == block))
    }

    #[test]
    fn a_returning_lds_atomic_both_halves_take_runs_once_in_each_lane_in_lane_order() {
        let mut b = console_wave();
        let (end, first) = guarded_counter(&mut b, 0, 2, false, true);
        b.m.terminate(end, Term::Ret);

        b.m.pair_lanes(None).expect("a lone returning atomic in a per-lane branch pairs");

        let atomics = in_order(&b.m, |op| matches!(op, Op::AtomicRmw(..)));
        assert_eq!(atomics.len(), 2, "one copy of the atomic per lane of the thread");
        assert_eq!(V::Inst(atomics[0].0), first, "the first lane takes the counter first");
        for lane in 0..32 {
            let even = lane % 2 == 0;
            assert_eq!(entered_at(&b.m, atomics[0].1, lane), Some(even), "console lane {lane}");
            assert_eq!(entered_at(&b.m, atomics[1].1, lane), Some(even), "console lane {}", lane + 32);
        }
        let stores = in_order(&b.m, |op| matches!(op, Op::Store(..)));
        assert_eq!(stores.len(), 2, "each lane stores what its own atomic returned");
        for (k, &(store, _)) in stores.iter().enumerate() {
            let Op::Store(_, value) = b.m.insts[store as usize].op else { unreachable!() };
            assert!(reads(&b.m, value, V::Inst(atomics[k].0)), "store {k} reads its own lane's atomic");
            assert!(!reads(&b.m, value, V::Inst(atomics[1 - k].0)), "store {k} does not read the other lane's");
        }
    }

    fn returning_lds_atomic_in_a_per_lane_branch(looped: bool) -> Result<(), Why> {
        let mut b = console_wave();
        let m = &mut b.m;
        let (body, join) = (m.new_block(), m.new_block());
        let k16 = m.i32(16);
        let some = m.cmp(0, pred::IULT, b.lane, k16);
        m.terminate(0, Term::CondBr(some, body, join));
        let (one, zero, at) = (m.i32(1), m.i32(0), m.i32(2));
        let ptr = m.element(body, b.lds, at);
        let old = m.atomic(body, Rmw::Add, ptr, one);
        if looped {
            let k3 = m.i32(3);
            let again = m.cmp(body, pred::IULT, old, k3);
            m.terminate(body, Term::CondBr(again, body, join));
        } else {
            m.terminate(body, Term::Br(join));
        }
        let i32t = m.int(32);
        let seen = m.phi(join, i32t);
        m.set_phi(seen, vec![(old, body), (zero, 0)]);
        let k8 = m.i32(8);
        let slot = m.bin(join, Bin::Add, b.lane, k8);
        let out = m.element(join, b.lds, slot);
        m.store(join, out, seen);
        m.terminate(join, Term::Ret);
        b.m.pair_lanes(None)
    }

    #[test]
    fn a_returning_lds_atomic_in_a_loop_inside_a_per_lane_branch_stays_refused() {
        assert_eq!(returning_lds_atomic_in_a_per_lane_branch(false), Ok(()));
        assert_eq!(returning_lds_atomic_in_a_per_lane_branch(true), Err(SHARED_IN_REGION));
    }

    fn dead_lds_updates_in_a_per_lane_branch(second: Rmw, dword: u32) -> Result<(), Why> {
        let mut b = console_wave();
        let m = &mut b.m;
        let (region, join) = (m.new_block(), m.new_block());
        let k16 = m.i32(16);
        let some = m.cmp(0, pred::IULT, b.lane, k16);
        m.terminate(0, Term::CondBr(some, region, join));
        let (one, ten, first, other) = (m.i32(1), m.i32(10), m.i32(2), m.i32(dword));
        let ptr = m.element(region, b.lds, first);
        m.atomic(region, Rmw::Add, ptr, one);
        let ptr = m.element(region, b.lds, other);
        m.atomic(region, second, ptr, ten);
        m.terminate(region, Term::Br(join));
        m.terminate(join, Term::Ret);
        b.m.pair_lanes(None)
    }

    #[test]
    fn dead_lds_updates_of_different_kinds_on_one_dword_pair_one_update_at_a_time() {
        assert_eq!(dead_lds_updates_in_a_per_lane_branch(Rmw::UMax, 2), Ok(()));
        assert_eq!(dead_lds_updates_in_a_per_lane_branch(Rmw::Add, 2), Ok(()), "updates of one kind commute");
        assert_eq!(dead_lds_updates_in_a_per_lane_branch(Rmw::UMax, 3), Ok(()), "updates on distinct dwords");
    }

    #[test]
    fn two_returning_lds_atomics_in_one_per_lane_branch_pair_one_atomic_at_a_time() {
        let mut b = console_wave();
        let (end, first) = guarded_counter(&mut b, 0, 2, true, false);
        b.m.terminate(end, Term::Ret);

        b.m.pair_lanes(None).expect("a straight per-lane branch of two returning atomics pairs");

        let atomics = in_order(&b.m, |op| matches!(op, Op::AtomicRmw(..)));
        assert_eq!(atomics.len(), 4, "each console atomic runs once per lane of the thread");
        assert_eq!(V::Inst(atomics[0].0), first, "the first lanes take the first atomic before anything else");
        let blocks: HashSet<usize> = atomics.iter().map(|&(_, block)| block).collect();
        assert_eq!(blocks.len(), 4, "every lane runs every atomic under its own branch");
        for (k, lane_a) in [(0, true), (1, false), (2, true), (3, false)] {
            assert_eq!(entered_at(&b.m, atomics[k].1, 0), Some(lane_a), "atomic {k} belongs to the lane in its turn");
        }
        for (second, own, other) in [(2, 0, 1), (3, 1, 0)] {
            let Op::AtomicRmw(_, _, value) = b.m.insts[atomics[second].0 as usize].op else { unreachable!() };
            let own = V::Inst(atomics[own].0);
            assert!(value == own || reads(&b.m, value, own), "atomic {second} adds what its own lane's first atomic gave");
            assert!(!reads(&b.m, value, V::Inst(atomics[other].0)), "atomic {second} does not add the other lane's");
        }
    }

    #[test]
    fn two_stores_in_a_branching_per_lane_region_stay_refused() {
        let mut b = console_wave();
        let m = &mut b.m;
        let (outer, inner, join) = (m.new_block(), m.new_block(), m.new_block());
        let (zero, k16, k8) = (m.i32(0), m.i32(16), m.i32(8));
        let some = m.cmp(0, pred::IULT, b.lane, k16);
        m.terminate(0, Term::CondBr(some, outer, join));
        let ptr = m.element(outer, b.lds, b.lane);
        m.store(outer, ptr, zero);
        let fewer = m.cmp(outer, pred::IULT, b.lane, k8);
        m.terminate(outer, Term::CondBr(fewer, inner, join));
        let at = m.bin(inner, Bin::Add, b.lane, k8);
        let ptr = m.element(inner, b.lds, at);
        m.store(inner, ptr, zero);
        m.terminate(inner, Term::Br(join));
        m.terminate(join, Term::Ret);
        assert_eq!(b.m.pair_lanes(None), Err(SHARED_IN_REGION));
    }

    #[test]
    fn non_shared_memory_without_initializer_stays_refused() {
        let mut b = console_wave();
        let i32t = b.m.int(32);
        let arr = b.m.array(4, i32t);
        b.m.global("private", arr, 0);
        b.m.terminate(0, Term::Ret);
        assert_eq!(b.m.pair_lanes(None), Err(MEMORY));
    }

    fn two_stores_behind_first_lane(byte_in_branch: bool) -> Result<(), Why> {
        let mut b = console_wave();
        let m = &mut b.m;
        let (region, join) = (m.new_block(), m.new_block());
        let zero = m.i32(0);
        let first = m.cmp(0, pred::EQ, b.lane, zero);
        let byte = if byte_in_branch {
            m.select(0, first, zero, b.lane)
        } else {
            m.select(0, first, b.lane, zero)
        };
        m.terminate(0, Term::CondBr(first, region, join));
        let k2 = m.i32(2);
        for offset in [16, 20] {
            let offset = m.i32(offset);
            let at = m.bin(region, Bin::Add, byte, offset);
            let dword = m.bin(region, Bin::LShr, at, k2);
            let ptr = m.element(region, b.lds, dword);
            m.store(region, ptr, zero);
        }
        m.terminate(region, Term::Br(join));
        m.terminate(join, Term::Ret);
        b.m.pair_lanes(None)
    }

    #[test]
    fn stores_at_places_the_branch_condition_fixes_pair() {
        assert_eq!(two_stores_behind_first_lane(true), Ok(()));
    }

    #[test]
    fn stores_at_places_the_branch_condition_leaves_open_pair_one_store_at_a_time() {
        let mut b = console_wave();
        let m = &mut b.m;
        let (region, join) = (m.new_block(), m.new_block());
        let (zero, k2) = (m.i32(0), m.i32(2));
        let first = m.cmp(0, pred::EQ, b.lane, zero);
        let byte = m.select(0, first, b.lane, zero);
        m.terminate(0, Term::CondBr(first, region, join));
        let mut console = Vec::new();
        for offset in [16, 20] {
            let offset = m.i32(offset);
            let at = m.bin(region, Bin::Add, byte, offset);
            let dword = m.bin(region, Bin::LShr, at, k2);
            let ptr = m.element(region, b.lds, dword);
            m.store(region, ptr, zero);
            console.push(*m.blocks[region].body.last().unwrap());
        }
        m.terminate(region, Term::Br(join));
        m.terminate(join, Term::Ret);

        b.m.pair_lanes(None).expect("two stores at open places in a straight per-lane branch pair");

        let stores = in_order(&b.m, |op| matches!(op, Op::Store(..)));
        assert_eq!(stores.len(), 4, "each console store runs once per lane of the thread");
        assert_eq!([stores[0].0, stores[2].0], [console[0], console[1]], "the first lanes store in console order");
        let blocks: HashSet<usize> = stores.iter().map(|&(_, block)| block).collect();
        assert_eq!(blocks.len(), 4, "every lane runs every store under its own branch");
        for (k, lane_a) in [(0, true), (1, false), (2, true), (3, false)] {
            assert_eq!(entered_at(&b.m, stores[k].1, 0), Some(lane_a), "store {k} belongs to the lane in its turn");
        }
    }

    #[test]
    fn a_place_made_before_the_first_access_is_made_again_for_the_next_one_not_joined() {
        let mut b = console_wave();
        let m = &mut b.m;
        let (region, join) = (m.new_block(), m.new_block());
        let (one, k16) = (m.i32(1), m.i32(16));
        let some = m.cmp(0, pred::IULT, b.lane, k16);
        m.terminate(0, Term::CondBr(some, region, join));
        let first = m.element(region, b.lds, b.lane);
        let second = m.element(region, b.lds, k16);
        let old = m.atomic(region, Rmw::Add, first, one);
        m.store(region, second, old);
        m.terminate(region, Term::Br(join));
        m.terminate(join, Term::Ret);

        b.m.pair_lanes(None).expect("a straight per-lane branch of an atomic and a store pairs");

        let pointer_phis = in_order(&b.m, |op| matches!(op, Op::Phi(..)))
            .into_iter()
            .filter(|&(i, _)| matches!(b.m.types[b.m.insts[i as usize].ty.0 as usize], TypeDef::Ptr(..)));
        assert_eq!(pointer_phis.count(), 0, "a group memory place is never joined from a lane that skipped it");
        let stores = in_order(&b.m, |op| matches!(op, Op::Store(..)));
        assert_eq!(stores.len(), 2, "each lane stores what its own atomic returned");
        let atomics = in_order(&b.m, |op| matches!(op, Op::AtomicRmw(..)));
        for (k, &(store, _)) in stores.iter().enumerate() {
            let Op::Store(_, value) = b.m.insts[store as usize].op else { unreachable!() };
            assert!(reads(&b.m, value, V::Inst(atomics[k].0)), "store {k} writes its own lane's count");
        }
        let accesses: Vec<bool> = in_order(&b.m, |op| matches!(op, Op::AtomicRmw(..) | Op::Store(..)))
            .iter()
            .map(|&(i, _)| matches!(b.m.insts[i as usize].op, Op::Store(..)))
            .collect();
        assert_eq!(accesses, [false, false, true, true], "both lanes count before either stores, as the console wave does");
    }
}
