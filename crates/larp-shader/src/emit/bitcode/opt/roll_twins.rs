use super::super::{Bin, Inst, Module, Op, Term, TypeDef, V, for_each_operand, successors};
use super::pressure::post_dominators;
use super::{Effect, Tree, dominates, map_operands};
use crate::det::{HashMap, HashSet};

const EXIT_STEPS: usize = 8;
const MOST_TURNED: usize = 8;

struct Span {
    entry: usize,
    exit: usize,
    inside: Vec<usize>,
}

struct Twins {
    first: Span,
    second: Span,
    between: Vec<usize>,
    blocks: HashMap<usize, usize>,
    of: HashMap<u32, u32>,
    saved: usize,
}

struct Matcher<'m> {
    m: &'m Module,
    home: &'m [usize],
    entries: [usize; 2],
    local: [Vec<bool>; 2],
    blocks: HashMap<usize, usize>,
    of: HashMap<u32, u32>,
    taken: HashSet<u32>,
    log: Vec<u32>,
    inputs: Vec<(V, V)>,
}

fn operands(op: &Op) -> Vec<V> {
    let mut out = Vec::new();
    for_each_operand(op, |v| out.push(v));
    out
}

fn same_kind(a: &Op, b: &Op) -> bool {
    let bare = |op: &Op| {
        let mut op = op.clone();
        map_operands(&mut op, |_| V::Const(0));
        op
    };
    bare(a) == bare(b)
}

impl Matcher<'_> {
    fn same(&mut self, x: V, y: V, open: bool) -> bool {
        if let (V::Inst(i), V::Inst(j)) = (x, y)
            && self.local[0][i as usize]
            && self.local[1][j as usize]
        {
            match self.of.get(&j).copied() {
                Some(bound) if bound == i => return true,
                None if !self.taken.contains(&i) => {
                    let mark = self.mark();
                    if self.bind(i, j) {
                        if !open || self.inputs.len() < mark.1 + 2 {
                            return true;
                        }
                        self.undo(mark);
                        return self.input(x, y) || self.bind(i, j);
                    }
                }
                _ => {}
            }
        }
        if x == y && !self.is_local(0, x) && !self.is_local(1, y) {
            return true;
        }
        open && self.input(x, y)
    }

    fn is_local(&self, side: usize, v: V) -> bool {
        matches!(v, V::Inst(i) if self.local[side][i as usize])
    }

    fn input(&mut self, x: V, y: V) -> bool {
        if self.m.type_of(x) != self.m.type_of(y)
            || !self.m.carried(x)
            || !self.leaves(0, x)
            || !self.leaves(1, y)
        {
            return false;
        }
        if !self.inputs.contains(&(x, y)) {
            self.inputs.push((x, y));
        }
        true
    }

    fn leaves(&self, side: usize, v: V) -> bool {
        self.throughout(v, |i, op| {
            if self.stays(side, V::Inst(i)) {
                return Some(true);
            }
            (!self.m.movable(op)).then_some(false)
        })
    }

    fn stays(&self, side: usize, v: V) -> bool {
        self.throughout(v, |i, op| {
            if !self.local[side][i as usize] {
                return Some(true);
            }
            let ahead = self.home[i as usize] == self.entries[side]
                && !self.is_bound(side, i)
                && !matches!(op, Op::Phi(_));
            (!ahead).then_some(false)
        })
    }

    fn throughout(&self, v: V, settled: impl Fn(u32, &Op) -> Option<bool>) -> bool {
        let mut seen: HashSet<u32> = HashSet::default();
        let mut work = vec![v];
        while let Some(v) = work.pop() {
            let V::Inst(i) = v else { continue };
            if !seen.insert(i) {
                continue;
            }
            let op = &self.m.insts[i as usize].op;
            match settled(i, op) {
                Some(true) => {}
                Some(false) => return false,
                None => work.extend(operands(op)),
            }
        }
        true
    }

    fn is_bound(&self, side: usize, i: u32) -> bool {
        if side == 0 { self.taken.contains(&i) } else { self.of.contains_key(&i) }
    }

    fn bind(&mut self, i: u32, j: u32) -> bool {
        let m = self.m;
        let (p, q) = (&m.insts[i as usize], &m.insts[j as usize]);
        if p.ty != q.ty || self.blocks.get(&self.home[j as usize]) != Some(&self.home[i as usize]) {
            return false;
        }
        let mark = self.mark();
        self.of.insert(j, i);
        self.taken.insert(i);
        self.log.push(j);
        let bound = match (&p.op, &q.op) {
            (Op::Phi(a), Op::Phi(b)) => {
                a.len() == b.len()
                    && b.iter().all(|&(v, from)| {
                        let from = self.blocks.get(&from).copied();
                        a.iter()
                            .find(|&&(_, p)| Some(p) == from)
                            .is_some_and(|&(u, _)| self.same(u, v, true))
                    })
            }
            (Op::Phi(_), _) | (_, Op::Phi(_)) => false,
            (a, b) => {
                same_kind(a, b)
                    && operands(a).into_iter().zip(operands(b)).enumerate().all(|(slot, (u, v))| {
                        let open = m.takes_any(a, slot, [u, v]);
                        self.same(u, v, open)
                    })
            }
        };
        if !bound {
            self.undo(mark);
        }
        bound
    }

    fn copies(&self) -> usize {
        let mut seen: HashSet<(usize, u32)> = HashSet::default();
        let mut work: Vec<(usize, V)> = self.inputs.iter().flat_map(|&(x, y)| [(0, x), (1, y)]).collect();
        while let Some((side, v)) = work.pop() {
            if let V::Inst(i) = v
                && !self.stays(side, v)
                && seen.insert((side, i))
            {
                let op = &self.m.insts[i as usize].op;
                work.extend(operands(op).into_iter().map(|v| (side, v)));
            }
        }
        seen.into_iter().filter(|&(side, i)| self.is_bound(side, i)).count()
    }

    fn mark(&self) -> (usize, usize) {
        (self.log.len(), self.inputs.len())
    }

    fn undo(&mut self, (bound, inputs): (usize, usize)) {
        for j in self.log.drain(bound..) {
            if let Some(i) = self.of.remove(&j) {
                self.taken.remove(&i);
            }
        }
        self.inputs.truncate(inputs);
    }

    fn bind_best(&mut self, j: u32, among: &[u32]) -> bool {
        if self.of.contains_key(&j) {
            return true;
        }
        let mut best: Option<(usize, u32)> = None;
        for &i in among {
            if self.taken.contains(&i) {
                continue;
            }
            let mark = self.mark();
            if self.bind(i, j) {
                let added = self.inputs.len() - mark.1;
                if best.is_none_or(|(least, _)| added < least) {
                    best = Some((added, i));
                }
                self.undo(mark);
            }
        }
        best.is_some_and(|(_, i)| self.bind(i, j))
    }
}

impl Module {
    pub(super) fn roll_twins(&mut self, least: usize) -> bool {
        let mut rolled = false;
        while !self.pixel && !self.blocks.is_empty() {
            let mut found = self.find_twins(least);
            found.sort_by_key(|twins| std::cmp::Reverse(twins.saved));
            if !found.iter().any(|twins| self.checked_rewrite(|m| m.roll(twins))) {
                break;
            }
            rolled = true;
        }
        rolled
    }

    fn carried(&self, v: V) -> bool {
        matches!(
            self.types[self.type_of(v).0 as usize],
            TypeDef::Int(_) | TypeDef::Float | TypeDef::Half
        )
    }

    fn movable(&self, op: &Op) -> bool {
        match op {
            Op::Bin(bin, ..) => !matches!(bin, Bin::UDiv | Bin::SDiv | Bin::URem),
            Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, args) => self
                .func_name(*f)
                .strip_prefix("dx.op.")
                .is_some_and(|name| self.is_speculatable_pure_call(name, args)),
            _ => false,
        }
    }

    fn takes_any(&self, op: &Op, slot: usize, values: [V; 2]) -> bool {
        let fixed = values.iter().any(|v| matches!(v, V::Const(_)));
        match op {
            Op::Gep(..) => !fixed,
            Op::Call(..) if slot == 0 => false,
            Op::Call(f, _) if fixed && !self.movable(op) => {
                let name = self.func_name(*f);
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                match name.split('.').next().unwrap_or(name) {
                    "rawBufferLoad" | "bufferLoad" => matches!(slot, 2 | 3),
                    "cbufferLoadLegacy" => slot == 2,
                    "textureLoad" => matches!(slot, 2..=5),
                    "sampleLevel" => matches!(slot, 3..=6 | 10),
                    _ => false,
                }
            }
            _ => true,
        }
    }

    fn spans(&self, tree: &Tree, after: &[usize]) -> Vec<Span> {
        let mut out = Vec::new();
        for &entry in &tree.order {
            let mut exit = entry;
            for _ in 0..EXIT_STEPS {
                exit = after[exit];
                if exit >= self.blocks.len() || !dominates(&tree.idom, entry, exit) {
                    break;
                }
                if let Some(inside) = self.enclosed(tree, entry, exit) {
                    out.push(Span { entry, exit, inside });
                }
            }
        }
        out
    }

    pub(super) fn enclosed(&self, tree: &Tree, entry: usize, exit: usize) -> Option<Vec<usize>> {
        let mut inside = Vec::new();
        let mut seen: HashSet<usize> = [entry, exit].into_iter().collect();
        let mut work = vec![entry];
        while let Some(b) = work.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if s == entry {
                    return None;
                }
                if seen.insert(s) {
                    inside.push(s);
                    work.push(s);
                }
            }
        }
        inside.sort_by_key(|&b| tree.rpo[b]);
        let own = |b: &usize| *b == entry || inside.contains(b);
        let closed = inside.iter().chain([&exit]).all(|&b| tree.preds[b].iter().all(own));
        closed.then_some(inside)
    }

    fn matching_blocks(&self, a: &Span, b: &Span) -> Option<HashMap<usize, usize>> {
        if a.inside.len() != b.inside.len() {
            return None;
        }
        let mut blocks: HashMap<usize, usize> = HashMap::default();
        let mut work = vec![(a.entry, b.entry)];
        while let Some((x, y)) = work.pop() {
            if (x == a.exit) != (y == b.exit) {
                return None;
            }
            match blocks.insert(y, x) {
                Some(seen) if seen != x => return None,
                Some(_) => continue,
                None => {}
            }
            if x == a.exit {
                continue;
            }
            match (self.blocks[x].term?, self.blocks[y].term?) {
                (Term::Br(u), Term::Br(v)) => work.push((u, v)),
                (Term::CondBr(_, u, v), Term::CondBr(_, s, t)) => work.extend([(u, s), (v, t)]),
                _ => return None,
            }
        }
        (blocks.len() == a.inside.len() + 2).then_some(blocks)
    }

    fn find_twins(&self, least: usize) -> Vec<Twins> {
        let tree = self.dominator_tree();
        let after = post_dominators(self, &tree);
        let effects = self.effects();
        let mut home = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                home[i as usize] = b;
            }
        }
        let spans = self.spans(&tree, &after);
        let quiet = |span: &Span| {
            span.inside.iter().all(|&b| {
                let body = &self.blocks[b].body;
                body.iter().all(|&i| matches!(self.class(&effects, i), Effect::Pure | Effect::Reads))
            })
        };
        let spans: Vec<Span> = spans.into_iter().filter(quiet).collect();
        let mut out = Vec::new();
        for a in &spans {
            for b in &spans {
                if !dominates(&tree.idom, a.exit, b.entry) {
                    continue;
                }
                let between = if a.exit == b.entry {
                    Some(Vec::new())
                } else {
                    self.enclosed(&tree, a.exit, b.entry)
                };
                let Some(between) = between else { continue };
                let Some(blocks) = self.matching_blocks(a, b) else { continue };
                if let Some((of, saved)) = self.match_spans(&home, &effects, a, b, &blocks)
                    && saved >= least
                {
                    let copy = |s: &Span| Span { entry: s.entry, exit: s.exit, inside: s.inside.clone() };
                    out.push(Twins { first: copy(a), second: copy(b), between, blocks, of, saved });
                }
            }
        }
        out
    }

    fn match_spans(
        &self,
        home: &[usize],
        effects: &[Effect],
        a: &Span,
        b: &Span,
        blocks: &HashMap<usize, usize>,
    ) -> Option<(HashMap<u32, u32>, usize)> {
        let local = |span: &Span| {
            let mut out = vec![false; self.insts.len()];
            for &i in &self.blocks[span.entry].body {
                out[i as usize] = matches!(self.class(effects, i), Effect::Pure | Effect::Reads);
            }
            for &b in &span.inside {
                for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    out[i as usize] = true;
                }
            }
            for &i in &self.blocks[span.exit].phis {
                out[i as usize] = true;
            }
            out
        };
        let mut matcher = Matcher {
            m: self,
            home,
            entries: [a.entry, b.entry],
            local: [local(a), local(b)],
            blocks: blocks.clone(),
            of: HashMap::default(),
            taken: HashSet::default(),
            log: Vec::new(),
            inputs: Vec::new(),
        };
        for &y in [&b.entry].into_iter().chain(&b.inside) {
            if let (Some(Term::CondBr(c, ..)), Some(Term::CondBr(d, ..))) =
                (self.blocks[blocks[&y]].term, self.blocks[y].term)
                && !matcher.same(c, d, true)
            {
                return None;
            }
        }
        let read = self.read_outside(b);
        for &j in &self.blocks[b.exit].phis {
            if read.contains(&j) && !matcher.bind_best(j, &self.blocks[a.exit].phis) {
                return None;
            }
        }
        for &y in &b.inside {
            for &j in self.blocks[y].phis.iter().chain(&self.blocks[y].body) {
                if read.contains(&j) {
                    let twin = &self.blocks[blocks[&y]];
                    let among: Vec<u32> = twin.phis.iter().chain(&twin.body).copied().collect();
                    if !matcher.bind_best(j, &among) {
                        return None;
                    }
                }
            }
        }
        let shared = matcher.of.keys().filter(|&&j| !matches!(self.insts[j as usize].op, Op::Phi(_)));
        let saved = shared.count().saturating_sub(matcher.inputs.len() + matcher.copies());
        Some((matcher.of, saved))
    }

    fn read_outside(&self, span: &Span) -> HashSet<u32> {
        let mut out = HashSet::default();
        let own = |b: usize| b == span.entry || span.inside.contains(&b);
        for (b, block) in self.blocks.iter().enumerate() {
            let mut note = |v: V| {
                if let V::Inst(i) = v {
                    out.insert(i);
                }
            };
            for &i in &block.phis {
                if let Op::Phi(ref inc) = self.insts[i as usize].op {
                    inc.iter().filter(|&&(_, p)| !own(p)).for_each(|&(v, _)| note(v));
                }
            }
            if !own(b) {
                for &i in &block.body {
                    for_each_operand(&self.insts[i as usize].op, &mut note);
                }
                if let Some(Term::CondBr(c, ..)) = block.term {
                    note(c);
                }
            }
        }
        out
    }

    fn part_entry(&self, effects: &[Effect], entry: usize, bound: &HashSet<u32>) -> Option<[Vec<u32>; 2]> {
        let (mut before, mut shared) = (Vec::new(), Vec::new());
        let mut held: HashSet<u32> = HashSet::default();
        let mut read = false;
        for &i in &self.blocks[entry].body {
            let class = self.class(effects, i);
            let follows = operands(&self.insts[i as usize].op)
                .into_iter()
                .any(|v| matches!(v, V::Inst(i) if held.contains(&i)));
            if bound.contains(&i) || follows {
                if matches!(class, Effect::Lanes | Effect::Writes) {
                    return None;
                }
                read |= class == Effect::Reads;
                held.insert(i);
                shared.push(i);
            } else {
                if read && class == Effect::Writes {
                    return None;
                }
                before.push(i);
            }
        }
        Some([before, shared])
    }

    fn move_edges(&mut self, blocks: &[usize], from: usize, to: usize) {
        for &b in blocks {
            for i in self.blocks[b].phis.clone() {
                if let Op::Phi(inc) = &mut self.insts[i as usize].op {
                    inc.iter_mut().filter(|edge| edge.1 == from).for_each(|edge| edge.1 = to);
                }
            }
        }
    }

    fn copy_ahead(
        &mut self,
        v: V,
        to: usize,
        inner: &HashSet<u32>,
        copies: &mut HashMap<V, V>,
    ) -> Option<V> {
        let V::Inst(i) = v else { return Some(v) };
        if !inner.contains(&i) {
            return Some(v);
        }
        if let Some(&copy) = copies.get(&v) {
            return Some(copy);
        }
        let Inst { ty, mut op } = self.insts[i as usize].clone();
        if !self.movable(&op) {
            return None;
        }
        let ahead: Option<Vec<V>> =
            operands(&op).into_iter().map(|v| self.copy_ahead(v, to, inner, copies)).collect();
        let mut ahead = ahead?.into_iter();
        map_operands(&mut op, |v| ahead.next().unwrap_or(v));
        self.insts.push(Inst { ty, op });
        let copy = self.insts.len() as u32 - 1;
        self.blocks[to].body.push(copy);
        copies.insert(v, V::Inst(copy));
        Some(V::Inst(copy))
    }

    fn roll(&mut self, twins: &Twins) -> bool {
        self.try_roll(twins).is_some()
    }

    fn try_roll(&mut self, twins: &Twins) -> Option<()> {
        let Twins { first, second, between, blocks, of, .. } = twins;
        let effects = self.effects();
        let firsts: HashSet<u32> = of.values().copied().collect();
        let seconds: HashSet<u32> = of.keys().copied().collect();
        let [pre, shared] = self.part_entry(&effects, first.entry, &firsts)?;
        let [mid, gone] = self.part_entry(&effects, second.entry, &seconds)?;

        let insts_of = |m: &Self, blocks: &[usize]| -> HashSet<u32> {
            let all = blocks.iter().flat_map(|&b| m.blocks[b].phis.iter().chain(&m.blocks[b].body));
            all.copied().collect()
        };
        let mut twice = insts_of(self, &first.inside);
        twice.extend(shared.iter().chain(&self.blocks[first.exit].phis));
        let mut dropped = insts_of(self, &second.inside);
        dropped.extend(gone.iter().chain(&self.blocks[second.exit].phis));
        let mut once = insts_of(self, between);
        once.extend(&mid);
        if first.exit != second.entry {
            once.extend(self.blocks[first.exit].body.iter().chain(&self.blocks[second.entry].phis));
        }

        let mut inputs: Vec<(u32, usize, V, V)> = Vec::new();
        let mut pairs: Vec<(u32, u32)> = of.iter().map(|(&j, &i)| (i, j)).collect();
        pairs.sort_unstable();
        let differs = |u: V, v: V| match (u, v) {
            (V::Inst(i), V::Inst(j)) if of.get(&j) == Some(&i) => false,
            _ => u != v || matches!(u, V::Inst(i) if twice.contains(&i)),
        };
        for (i, j) in pairs {
            let (a, b) = (&self.insts[i as usize].op, &self.insts[j as usize].op);
            let other: Vec<V> = match (a, b) {
                (Op::Phi(a), Op::Phi(b)) => a
                    .iter()
                    .map(|&(_, p)| b.iter().find(|&&(_, q)| blocks.get(&q) == Some(&p)).map(|e| e.0))
                    .collect::<Option<_>>()?,
                _ => operands(b),
            };
            for (slot, (u, v)) in operands(a).into_iter().zip(other).enumerate() {
                if differs(u, v) {
                    inputs.push((i, slot, u, v));
                }
            }
        }
        let mut tests: Vec<(usize, V, V)> = Vec::new();
        for &y in [&second.entry].into_iter().chain(&second.inside) {
            if let (Some(Term::CondBr(c, ..)), Some(Term::CondBr(d, ..))) =
                (self.blocks[blocks[&y]].term, self.blocks[y].term)
                && differs(c, d)
            {
                tests.push((blocks[&y], c, d));
            }
        }

        let head = self.new_block();
        let next = self.new_block();
        self.blocks[head].term = self.blocks[first.entry].term.replace(Term::Br(head));
        self.blocks[head].body = shared;
        self.blocks[first.entry].body = pre;
        self.move_edges(&first.inside, first.entry, head);
        self.move_edges(&[first.exit], first.entry, head);
        let latch = if first.exit == second.entry {
            self.blocks[next].body = mid;
            next
        } else {
            self.blocks[next].body = std::mem::take(&mut self.blocks[first.exit].body);
            self.blocks[next].term = self.blocks[first.exit].term;
            self.move_edges(between, first.exit, next);
            self.move_edges(&[second.entry], first.exit, next);
            self.blocks[second.entry].body = mid;
            second.entry
        };
        self.blocks[latch].term = Some(Term::Br(head));
        self.blocks[first.exit].body.clear();
        let bit = self.int(1);
        let again = self.phi(head, bit);
        let (no, yes) = (self.bool(false), self.bool(true));
        self.set_phi(again, vec![(no, first.entry), (yes, latch)]);
        self.blocks[first.exit].term = Some(Term::CondBr(again, second.exit, next));
        self.blocks[second.exit].phis.clear();

        let mut copies = [HashMap::default(), HashMap::default()];
        let mut joined: HashMap<(V, V), V> = HashMap::default();
        let mut join = |m: &mut Self, u: V, v: V| -> Option<V> {
            if let Some(&phi) = joined.get(&(u, v)) {
                return Some(phi);
            }
            let from = m.copy_ahead(u, first.entry, &twice, &mut copies[0])?;
            let to = m.copy_ahead(v, latch, &dropped, &mut copies[1])?;
            let phi = m.phi(head, m.type_of(u));
            m.set_phi(phi, vec![(from, first.entry), (to, latch)]);
            joined.insert((u, v), phi);
            Some(phi)
        };
        let mut entering = Vec::new();
        for (i, at, u, v) in inputs {
            entering.push((i, at, join(self, u, v)?));
        }
        let mut asked = Vec::new();
        for (b, c, d) in tests {
            asked.push((b, join(self, c, d)?));
        }
        for (i, at, phi) in entering {
            let mut slot = 0;
            map_operands(&mut self.insts[i as usize].op, |old| {
                slot += 1;
                if slot == at + 1 { phi } else { old }
            });
        }
        for (b, phi) in asked {
            if let Some(Term::CondBr(c, ..)) = &mut self.blocks[b].term {
                *c = phi;
            }
        }

        let mut inner: HashSet<usize> = between.iter().chain(&first.inside).copied().collect();
        inner.extend([head, next, first.exit, latch]);
        let reached = self.reached();
        let mut held: HashMap<V, V> = HashMap::default();
        let mut later = |m: &mut Self, v: V| {
            let V::Inst(i) = v else { return v };
            if let Some(&i) = of.get(&i) {
                return V::Inst(i);
            }
            if !twice.contains(&i) && !once.contains(&i) {
                return v;
            }
            *held.entry(v).or_insert_with(|| {
                let ty = m.insts[i as usize].ty;
                let unread = m.undef(ty);
                let phi = m.phi(head, ty);
                m.set_phi(phi, vec![(unread, first.entry), (v, latch)]);
                phi
            })
        };
        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            for i in self.blocks[b].phis.clone() {
                if let Op::Phi(mut inc) = self.insts[i as usize].op.clone() {
                    for (v, p) in &mut inc {
                        if !inner.contains(p) {
                            *v = later(self, *v);
                        }
                    }
                    self.insts[i as usize].op = Op::Phi(inc);
                }
            }
            if inner.contains(&b) {
                continue;
            }
            for i in self.blocks[b].body.clone() {
                let mut op = self.insts[i as usize].op.clone();
                map_operands(&mut op, |v| later(self, v));
                self.insts[i as usize].op = op;
            }
            if let Some(Term::CondBr(c, yes, no)) = self.blocks[b].term {
                self.blocks[b].term = Some(Term::CondBr(later(self, c), yes, no));
            }
        }
        self.drop_dead_insts();
        self.join_loops(first.entry, head, latch);
        self.drop_dead_insts();
        Some(())
    }

    fn join_loops(&mut self, outer: usize, inner: usize, latch: usize) -> Option<()> {
        let tree = self.dominator_tree();
        let [p, q] = tree.preds[outer][..] else { return None };
        let (from, back) = if dominates(&tree.idom, outer, q) { (p, q) } else { (q, p) };
        if !dominates(&tree.idom, inner, back) || dominates(&tree.idom, outer, from) {
            return None;
        }
        let body = self.blocks[outer].body.clone();
        let movable = body.iter().all(|&i| self.movable(&self.insts[i as usize].op));
        if !movable || body.len() > MOST_TURNED {
            return None;
        }
        let phis = self.blocks[outer].phis.clone();
        let mut known = [HashMap::default(), HashMap::default()];
        for (known, pred) in known.iter_mut().zip([from, back]) {
            for &i in &phis {
                let Op::Phi(ref inc) = self.insts[i as usize].op else { return None };
                known.insert(V::Inst(i), inc.iter().find(|e| e.1 == pred)?.0);
            }
        }
        for (known, pred) in known.iter_mut().zip([from, back]) {
            for &i in &body {
                let Inst { ty, mut op } = self.insts[i as usize].clone();
                map_operands(&mut op, |v| known.get(&v).copied().unwrap_or(v));
                self.insts.push(Inst { ty, op });
                let copy = self.insts.len() as u32 - 1;
                self.blocks[pred].body.push(copy);
                known.insert(V::Inst(i), V::Inst(copy));
            }
        }
        let turn = self.new_block();
        let mut state: Vec<(V, V, V, V)> = Vec::new();
        for i in self.blocks[inner].phis.clone() {
            let Op::Phi(ref inc) = self.insts[i as usize].op else { return None };
            let first = inc.iter().find(|e| e.1 == outer)?.0;
            let again = inc.iter().find(|e| e.1 == latch)?.0;
            let at = |k: usize| known[k].get(&first).copied().unwrap_or(first);
            state.push((V::Inst(i), at(0), at(1), again));
        }
        let mut lasting = HashMap::default();
        for &i in phis.iter().chain(&body) {
            let v = V::Inst(i);
            let phi = self.phi(inner, self.insts[i as usize].ty);
            lasting.insert(v, phi);
            state.push((phi, known[0][&v], known[1][&v], phi));
        }
        for (phi, start, next, again) in state {
            let turned = self.phi(turn, self.type_of(phi));
            self.set_phi(turned, vec![(next, back), (again, latch)]);
            self.set_phi(phi, vec![(start, from), (turned, turn)]);
        }
        let moved = |v: V| lasting.get(&v).copied().unwrap_or(v);
        for inst in &mut self.insts {
            map_operands(&mut inst.op, moved);
        }
        let point = |term: &mut Option<Term>, to: usize| match term {
            Some(Term::Br(next)) if *next == outer => *next = to,
            Some(Term::CondBr(_, yes, no)) => {
                for next in [yes, no] {
                    if *next == outer {
                        *next = to;
                    }
                }
            }
            _ => {}
        };
        for block in &mut self.blocks {
            if let Some(Term::CondBr(c, ..)) = &mut block.term {
                *c = moved(*c);
            }
        }
        point(&mut self.blocks[from].term, inner);
        point(&mut self.blocks[back].term, turn);
        self.blocks[latch].term = Some(Term::Br(turn));
        self.blocks[turn].term = Some(Term::Br(inner));
        Some(())
    }
}
