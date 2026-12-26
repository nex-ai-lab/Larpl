use super::mask_demand::{ALL, ANY, BALLOT, Bdd, ballot_of, Demand, Masks, NO, solve};
use super::super::{Bin, Cast, Const, Inst, Module, Op, Term, V, for_each_operand, successors};
use super::super::uniform_analysis::Scope;
use super::{Effect, OptContext, Tree, dominates};
use crate::det::{HashMap, HashSet};

const READ_AT: &str = "dx.op.waveReadLaneAt.i32";
const READ_FIRST: &str = "dx.op.waveReadLaneFirst.i32";
const FIRST_SET_BIT: u64 = 32;
const RESOLVE_DEPTH: u8 = 64;

#[derive(Clone, Copy)]
pub(super) struct LanePlan {
    pub(super) first: usize,
    pub(super) last: usize,
    pub(super) twins: Option<usize>,
}

const SHARED_STEPS: LanePlan = LanePlan { first: 24, last: 1, twins: Some(48) };

const PLANS: &[(u64, LanePlan)] = &[
    (0x191e_caed_66ee_a3b1, LanePlan { first: 24, last: 1, twins: None }),
    (0x2dc3_64df_5d32_78b8, SHARED_STEPS),
    (0x34fb_51b8_a031_2e82, SHARED_STEPS),
    (0x940c_2635_dc13_12f4, SHARED_STEPS),
];

fn plan(hash: u64) -> Option<LanePlan> {
    crate::emit::lane_branches_enabled()
        .then(|| PLANS.iter().find(|&&(listed, _)| listed == hash).map(|&(_, plan)| plan))
        .flatten()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Leaf {
    Unread,
    Bits(u64),
    Value(V),
}

struct Region {
    from: usize,
    entry: usize,
    skip: usize,
    join: usize,
    inside: Vec<usize>,
}

struct Narrowing {
    from: usize,
    entry: usize,
    masks: Vec<(V, bool)>,
    decided: bool,
}

impl Module {
    pub(super) fn lane_plan(&self, ctx: &OptContext) -> Option<LanePlan> {
        plan(crate::emit::by_hash::current_hash())
            .filter(|_| ctx.is_compute && ctx.host_wave == 32 && !self.lane_pairs)
    }

    pub(crate) fn splits_at_group_barriers(&self, ctx: &OptContext) -> bool {
        self.lane_plan(ctx).is_some() && !self.group_barriers_meet(Scope::of_context(ctx))
    }

    pub(super) fn branch_on_lanes(&mut self, least: usize) -> bool {
        if self.blocks.is_empty() || self.pixel {
            return false;
        }
        let tree = self.dominator_tree();
        let effects = self.effects();
        let Some(mut masks) = Masks::new(self, &tree) else {
            return false;
        };
        let demand = solve(&mut masks, &effects);
        let settled = self.elected_uniforms(&mut masks, &demand);
        if !settled.is_empty() {
            drop(masks);
            self.forward_reads(&settled);
            self.drop_dead_insts();
            self.branch_on_lanes(least);
            return true;
        }
        let exchanged = self.group_exchanged();
        let mut found = Vec::new();
        for &b in &tree.order {
            for region in self.regions_from(&tree, b) {
                let size: usize = region.inside.iter().map(|&b| self.blocks[b].body.len()).sum();
                let collective =
                    self.blocks[region.join].phis.iter().any(|&i| exchanged[i as usize]);
                if size < least || collective {
                    continue;
                }
                if let Some(narrowing) = self.narrowing(&mut masks, &demand, &effects, &region) {
                    found.push(narrowing);
                    break;
                }
            }
        }
        drop(masks);
        for narrowing in &found {
            self.apply_narrowing(narrowing);
        }
        !found.is_empty()
    }

    fn elected_uniforms(&self, masks: &mut Masks, demand: &Demand) -> HashMap<V, V> {
        let mut out = HashMap::default();
        let uniform = self.wave_uniform_set();
        for (b, block) in self.blocks.iter().enumerate() {
            for (at, &i) in block.body.iter().enumerate() {
                let Some(&[_, value, lane]) = self.call_args(V::Inst(i), READ_AT) else { continue };
                let Some(readers) = masks.both(demand.of[i as usize], masks.reached(b)) else { continue };
                let Some(voters) = self.electorate(masks, lane, readers) else { continue };
                let Some(voters) = masks.both(voters, masks.reached(b)) else { continue };
                if voters == NO {
                    continue;
                }
                let leaf = self.resolve(masks, value, voters, RESOLVE_DEPTH, &mut HashMap::default());
                let Leaf::Value(V::Inst(u)) = leaf else { continue };
                let home = masks.home(V::Inst(u));
                let ready = if home == b {
                    block.body[..at].contains(&u) || block.phis.contains(&u)
                } else {
                    masks.ready_at_end(V::Inst(u), b)
                };
                if uniform[u as usize]
                    && ready
                    && masks.same_loop(u, i)
                    && self.insts[u as usize].ty == self.insts[i as usize].ty
                {
                    out.insert(V::Inst(i), V::Inst(u));
                }
            }
        }
        out
    }

    fn electorate(&self, masks: &mut Masks, lane: V, readers: Bdd) -> Option<Bdd> {
        let Leaf::Value(lane) =
            self.resolve(masks, lane, readers, RESOLVE_DEPTH, &mut HashMap::default())
        else {
            return None;
        };
        let &[code, word] = self.call_args(lane, "dx.op.unaryBits.i32")? else { return None };
        if self.int_k(code)?.1 != FIRST_SET_BIT {
            return None;
        }
        masks.of(ballot_of(self, word)?)
    }

    fn group_exchanged(&self) -> Vec<bool> {
        let mut out = vec![false; self.insts.len()];
        let mut work: Vec<V> = Vec::new();
        for block in &self.blocks {
            for &i in &block.body {
                if let Op::Store(_, v) = self.insts[i as usize].op {
                    work.push(v);
                }
            }
        }
        while let Some(v) = work.pop() {
            let V::Inst(i) = v else { continue };
            if self.int_bits(self.insts[i as usize].ty) == Some(1)
                || std::mem::replace(&mut out[i as usize], true)
            {
                continue;
            }
            for_each_operand(&self.insts[i as usize].op, |v| work.push(v));
        }
        out
    }

    fn regions_from(&self, tree: &Tree, b: usize) -> Vec<Region> {
        let Some(Term::CondBr(_, yes, no)) = self.blocks[b].term else {
            return Vec::new();
        };
        if yes == no {
            return Vec::new();
        }
        [(yes, no), (no, yes)]
            .into_iter()
            .filter_map(|(entry, skip)| self.region(tree, b, entry, skip))
            .collect()
    }

    fn region(&self, tree: &Tree, from: usize, entry: usize, skip: usize) -> Option<Region> {
        if tree.preds[entry] != [from] {
            return None;
        }
        let join = match self.blocks[skip].term {
            Some(Term::Br(next)) if tree.preds[skip] == [from] => next,
            _ => skip,
        };
        let inside: Vec<usize> =
            tree.order.iter().copied().filter(|&b| dominates(&tree.idom, entry, b)).collect();
        let within: HashSet<usize> = inside.iter().copied().collect();
        let closed = inside.iter().all(|&b| {
            let next = successors(self.blocks[b].term);
            if next.is_empty() {
                return self.only_returns(b) && self.only_returns(join);
            }
            next.iter().all(|&s| {
                s == join
                    || (within.contains(&s) && tree.rpo[s] > tree.rpo[b])
                    || (self.only_returns(s) && self.only_returns(join))
            })
        });
        (closed && !within.contains(&join) && !within.contains(&skip))
            .then_some(Region { from, entry, skip, join, inside })
    }

    pub(super) fn only_returns(&self, b: usize) -> bool {
        let block = &self.blocks[b];
        block.phis.is_empty() && block.body.is_empty() && matches!(block.term, Some(Term::Ret))
    }

    fn narrowing(
        &self,
        masks: &mut Masks,
        demand: &Demand,
        effects: &[Effect],
        region: &Region,
    ) -> Option<Narrowing> {
        if region.skip != region.join && !self.only_pure(effects, region.skip) {
            return None;
        }
        let entered = masks.along(region.from, region.entry)?;
        let mut valid = Vec::new();
        for (mask, when_set) in self.candidate_masks(masks, region) {
            let Some(set) = masks.of(mask) else { continue };
            let lanes = if when_set { Some(set) } else { masks.negated(set) };
            let idle = if when_set { masks.negated(set) } else { Some(set) };
            let (Some(lanes), Some(idle)) = (lanes, idle) else { continue };
            if masks.follows(entered, lanes) || masks.both(entered, lanes) == Some(NO) {
                continue;
            }
            if self.idle_lanes_only_vote(masks, demand, effects, region, lanes)
                && self.idle_lanes_change_nothing(masks, demand, region, idle)
            {
                valid.push((lanes, (mask, when_set)));
            }
        }
        let mut at = 0;
        while at < valid.len() {
            let mut others = Some(entered);
            for (k, &(lanes, _)) in valid.iter().enumerate() {
                if k != at {
                    others = others.and_then(|others| masks.both(others, lanes));
                }
            }
            if others.is_some_and(|others| masks.follows(others, valid[at].0)) {
                valid.remove(at);
            } else {
                at += 1;
            }
        }
        if valid.is_empty() {
            return None;
        }
        let here = masks.reached(region.from);
        let chosen = valid.iter().try_fold(here, |all, &(lanes, _)| masks.both(all, lanes));
        Some(Narrowing {
            from: region.from,
            entry: region.entry,
            masks: valid.into_iter().map(|(_, mask)| mask).collect(),
            decided: chosen.is_some_and(|chosen| masks.follows_by_vote(chosen, entered)),
        })
    }

    fn only_pure(&self, effects: &[Effect], b: usize) -> bool {
        self.blocks[b].phis.is_empty()
            && self.blocks[b].body.iter().all(|&i| match &self.insts[i as usize].op {
                Op::Call(f, _) => effects[*f as usize] == Effect::Pure,
                Op::Bin(..) | Op::Cmp(..) | Op::Cast(..) | Op::Select(..) | Op::Extract(..) => true,
                _ => false,
            })
    }

    fn candidate_masks(&self, masks: &Masks, region: &Region) -> Vec<(V, bool)> {
        let mut out: Vec<(V, bool)> = Vec::new();
        let mut seen = HashSet::default();
        let mut offer = |v: V| {
            if let V::Inst(_) = v
                && masks.ready_at_end(v, region.from)
                && seen.insert(v)
            {
                out.extend([(v, true), (v, false)]);
            }
        };
        if let Some(Term::CondBr(c, ..)) = self.blocks[region.from].term {
            let mut stack = vec![(c, 8u8)];
            while let Some((v, depth)) = stack.pop() {
                for name in [ANY, ALL] {
                    if let Some(&[_, p]) = self.call_args(v, name) {
                        offer(p);
                    }
                }
                if let (Some(Op::Bin(..) | Op::Select(..)), 1..) = (self.op_of(v), depth) {
                    for_each_operand(self.op_of(v).expect("matched"), |x| stack.push((x, depth - 1)));
                }
            }
        }
        let exits = region.inside.iter().copied().chain([region.skip]);
        let exits: HashSet<usize> = exits.collect();
        for &i in &self.blocks[region.join].phis {
            let Op::Phi(ref inc) = self.insts[i as usize].op else { continue };
            for &(v, p) in inc {
                if exits.contains(&p)
                    && let Some(&Op::Select(c, ..)) = self.op_of(self.uncast(v))
                {
                    offer(c);
                }
            }
        }
        out
    }

    fn uncast(&self, mut v: V) -> V {
        while let Some(&Op::Cast(Cast::Bitcast, inner)) = self.op_of(v) {
            v = inner;
        }
        v
    }

    fn idle_lanes_only_vote(
        &self,
        masks: &mut Masks,
        demand: &Demand,
        effects: &[Effect],
        region: &Region,
        lanes: Bdd,
    ) -> bool {
        region.inside.iter().all(|&b| {
            let here = masks.reached(b);
            if masks.follows(here, lanes) {
                return true;
            }
            self.blocks[b].body.iter().all(|&i| {
                let v = V::Inst(i);
                if demand.of[i as usize] == NO && self.asks_other_lanes(v) {
                    return true;
                }
                if let Some(&[_, _, lane]) = self.call_args(v, READ_AT) {
                    return self.elected_among(masks, lane, here, lanes);
                }
                if self.call_args(v, READ_FIRST).is_some() {
                    return masks
                        .both(demand.of[i as usize], here)
                        .is_some_and(|read| masks.never_both(read, lanes));
                }
                if let Some(&[_, p]) = self.call_args(v, ANY).or(self.call_args(v, BALLOT)) {
                    let p = masks.of(p);
                    return p
                        .and_then(|p| masks.both(p, here))
                        .is_some_and(|p| masks.follows(p, lanes));
                }
                if let Some(&[_, p]) = self.call_args(v, ALL) {
                    let refused = masks.of(p).and_then(|p| masks.negated(p));
                    return refused
                        .and_then(|p| masks.both(p, here))
                        .is_some_and(|p| masks.follows(p, lanes));
                }
                match &self.insts[i as usize].op {
                    Op::Call(f, args) => {
                        matches!(effects[*f as usize], Effect::Pure | Effect::Reads)
                            && !self.reads_quad(*f, args)
                    }
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => false,
                    _ => true,
                }
            })
        })
    }

    fn asks_other_lanes(&self, v: V) -> bool {
        [READ_AT, READ_FIRST, ANY, ALL, BALLOT].iter().any(|name| self.call_args(v, name).is_some())
    }

    fn reads_quad(&self, f: u32, args: &[V]) -> bool {
        let name = self.funcs[f as usize].name.as_str();
        let name = name.strip_prefix("dx.op.").unwrap_or(name);
        let code = args.first().and_then(|&code| self.int_k(code));
        ["quad", "sample.", "sampleBias.", "sampleCmp.", "sampleCmpBias.", "calculateLOD."]
            .iter()
            .any(|quad| name.starts_with(quad))
            || (name.starts_with("unary.") && matches!(code, Some((_, 83..=86))))
    }

    fn elected_among(&self, masks: &mut Masks, lane: V, here: Bdd, lanes: Bdd) -> bool {
        masks
            .both(here, lanes)
            .and_then(|readers| self.electorate(masks, lane, readers))
            .and_then(|p| masks.both(p, here))
            .is_some_and(|p| masks.follows(p, lanes))
    }

    fn idle_lanes_change_nothing(
        &self,
        masks: &mut Masks,
        demand: &Demand,
        region: &Region,
        idle: Bdd,
    ) -> bool {
        let Some(around) = masks.along(region.from, region.entry).and_then(|e| masks.both(e, idle)) else {
            return false;
        };
        let skip_from = if region.skip == region.join { region.from } else { region.skip };
        if masks.along(skip_from, region.join).is_none() {
            return false;
        }
        self.blocks[region.join].phis.iter().all(|&i| {
            let Op::Phi(ref inc) = self.insts[i as usize].op else { return false };
            let read = demand.of[i as usize];
            let mut seen = HashMap::default();
            let Some(&(kept, _)) = inc.iter().find(|&&(_, p)| p == skip_from) else {
                return false;
            };
            let Some(at_skip) = masks.both(read, around) else { return false };
            let kept = self.resolve(masks, kept, at_skip, RESOLVE_DEPTH, &mut seen);
            if at_skip == NO {
                return true;
            }
            inc.iter().filter(|&&(_, p)| region.inside.contains(&p)).all(|&(v, p)| {
                let Some(at_exit) = masks
                    .along(p, region.join)
                    .and_then(|e| masks.both(e, idle))
                    .and_then(|e| masks.both(e, read))
                else {
                    return false;
                };
                let left = self.resolve(masks, v, at_exit, RESOLVE_DEPTH, &mut seen);
                left == Leaf::Unread || left == kept
            })
        })
    }

    fn resolve(
        &self,
        masks: &mut Masks,
        v: V,
        lanes: Bdd,
        depth: u8,
        seen: &mut HashMap<(V, Bdd), Leaf>,
    ) -> Leaf {
        if lanes == NO {
            return Leaf::Unread;
        }
        let v = self.uncast(v);
        if let V::Const(c) = v {
            return match &self.consts[c as usize].1 {
                Const::Undef => Leaf::Unread,
                Const::Int(k) => Leaf::Bits(*k as u64 & 0xffff_ffff),
                Const::Float(bits) => Leaf::Bits(u64::from(*bits)),
                _ => Leaf::Value(v),
            };
        }
        if depth == 0 {
            return Leaf::Value(v);
        }
        if let Some(&known) = seen.get(&(v, lanes)) {
            return known;
        }
        let mut parts = Vec::new();
        match self.op_of(v) {
            Some(&Op::Select(c, t, f)) => {
                let c = masks.of(c);
                let off = c.and_then(|c| masks.negated(c));
                let on = c.and_then(|c| masks.both(c, lanes)).unwrap_or(lanes);
                let off = off.and_then(|c| masks.both(c, lanes)).unwrap_or(lanes);
                parts.extend([(t, on), (f, off)]);
            }
            Some(Op::Phi(inc)) => {
                let b = masks.home(v);
                for &(v, p) in inc {
                    let Some(edge) = masks.along(p, b).and_then(|e| masks.both(e, lanes)) else {
                        parts.clear();
                        break;
                    };
                    parts.push((v, edge));
                }
            }
            _ => {}
        }
        let mut out = if parts.is_empty() { Leaf::Value(v) } else { Leaf::Unread };
        for (part, lanes) in parts {
            let leaf = self.resolve(masks, part, lanes, depth - 1, seen);
            out = match (out, leaf) {
                (Leaf::Unread, x) | (x, Leaf::Unread) => x,
                (x, y) if x == y => x,
                _ => Leaf::Value(v),
            };
            if out == Leaf::Value(v) {
                break;
            }
        }
        seen.insert((v, lanes), out);
        out
    }

    fn apply_narrowing(&mut self, narrowing: &Narrowing) {
        let Narrowing { from, entry, ref masks, decided } = *narrowing;
        let Some(Term::CondBr(c, yes, no)) = self.blocks[from].term else { return };
        let bit = self.type_of(c);
        let set = self.bool(true);
        let add = |m: &mut Self, op| {
            m.insts.push(Inst { ty: bit, op });
            let i = m.insts.len() as u32 - 1;
            m.blocks[from].body.push(i);
            V::Inst(i)
        };
        let enters = yes == entry;
        let bin = if enters { Bin::And } else { Bin::Or };
        let mut taken = (!decided).then_some(c);
        for &(mask, when_set) in masks {
            let side =
                if when_set == enters { mask } else { add(self, Op::Bin(Bin::Xor, mask, set, 0)) };
            taken = Some(match taken {
                Some(taken) => add(self, Op::Bin(bin, taken, side, 0)),
                None => side,
            });
        }
        if let Some(taken) = taken {
            self.blocks[from].term = Some(Term::CondBr(taken, yes, no));
        }
    }
}
