use super::super::uniform_analysis::Scope;
use super::super::{Cast, Inst, Module, Op, Term, TypeDef, V, for_each_operand};
use super::pressure::post_dominators;
use super::{Effect, Tree, map_operands};
use crate::det::{HashMap, HashSet};

const WAITS_FOR_GROUP: u32 = 1;

struct Skip {
    from: usize,
    idle: V,
    idle_when: bool,
    end: usize,
}

struct Meeting {
    at: usize,
    idle_from: usize,
    running_from: usize,
    rest: usize,
}

struct Carried {
    meetings: Vec<Meeting>,
    tree: Tree,
    home: Vec<usize>,
    effects: Vec<Effect>,
    known: HashMap<(u32, usize), V>,
    made: Vec<Vec<u32>>,
}

fn always_reaches(post: &[usize], from: usize, to: usize) -> bool {
    let end = post.len() - 1;
    let mut at = from;
    while at != to {
        if at == end || post[at] == usize::MAX {
            return false;
        }
        at = post[at];
    }
    true
}

impl Module {
    pub(super) fn meet_at_group_barriers(&mut self, scope: Scope) -> bool {
        !self.group_barriers_meet(scope) && self.checked_rewrite(|m| m.walk_idle_threads_to_barriers(scope))
    }

    pub(super) fn group_barriers_meet(&self, scope: Scope) -> bool {
        if self.blocks.is_empty() {
            return true;
        }
        let tree = self.dominator_tree();
        let mut work: Vec<usize> = self.group_barriers(&tree).into_iter().map(|(b, _)| b).collect();
        if work.is_empty() {
            return true;
        }
        let post = post_dominators(self, &tree);
        let uniform = self.uniform_analysis(scope);
        let mut seen: HashSet<usize> = work.iter().copied().collect();
        while let Some(site) = work.pop() {
            for &b in &tree.order {
                let Some(Term::CondBr(c, yes, no)) = self.blocks[b].term else { continue };
                if always_reaches(&post, yes, site) == always_reaches(&post, no, site) {
                    continue;
                }
                if !uniform.is_group_at(c, b) {
                    return false;
                }
                if seen.insert(b) {
                    work.push(b);
                }
            }
        }
        true
    }

    fn group_barriers(&self, tree: &Tree) -> Vec<(usize, u32)> {
        let waits = |i: u32| self.barrier_mode(i).is_some_and(|mode| mode & WAITS_FOR_GROUP != 0);
        let within = |&b: &usize| self.blocks[b].body.iter().filter(|&&i| waits(i)).map(move |&i| (b, i));
        tree.order.iter().flat_map(within).collect()
    }

    fn walk_idle_threads_to_barriers(&mut self, scope: Scope) -> bool {
        let tree = self.dominator_tree();
        let barriers = self.group_barriers(&tree);
        let Some(skip) = self.skip_over_barriers(&tree, &barriers, scope) else {
            return false;
        };
        let mut meetings: Vec<Meeting> = Vec::new();
        for (_, barrier) in barriers {
            let Some(meeting) = self.meeting_at(barrier, meetings.last().map_or(skip.from, |m| m.at)) else {
                return false;
            };
            meetings.push(meeting);
        }
        for n in 0..meetings.len() {
            let next = meetings.get(n + 1).map_or(skip.end, |m| m.at);
            let Meeting { at, running_from, rest, .. } = meetings[n];
            self.terminate(running_from, Term::Br(at));
            self.terminate(at, skip.branch(next, rest));
        }
        let Some(Term::CondBr(_, yes, no)) = self.blocks[skip.from].term else { return false };
        let body = if skip.idle_when { no } else { yes };
        self.terminate(skip.from, skip.branch(meetings[0].at, body));
        self.carry_over_meetings(meetings).is_some() && self.group_barriers_meet(scope)
    }

    fn skip_over_barriers(&self, tree: &Tree, barriers: &[(usize, u32)], scope: Scope) -> Option<Skip> {
        let uniform = self.uniform_analysis(scope);
        tree.order.iter().find_map(|&from| {
            let Some(Term::CondBr(idle, yes, no)) = self.blocks[from].term else { return None };
            let (end, body, idle_when) = match (self.only_returns(yes), self.only_returns(no)) {
                (true, false) => (yes, no, true),
                (false, true) => (no, yes, false),
                _ => return None,
            };
            let skipped = barriers.iter().all(|&(b, _)| tree.dominates(body, b));
            (skipped && !uniform.is_group_at(idle, from)).then_some(Skip { from, idle, idle_when, end })
        })
    }

    fn meeting_at(&mut self, barrier: u32, idle_from: usize) -> Option<Meeting> {
        let place = |body: &Vec<u32>| body.iter().position(|&i| i == barrier);
        let (running_from, pos) =
            self.blocks.iter().enumerate().find_map(|(b, block)| Some((b, place(&block.body)?)))?;
        let rest = self.split_tail(running_from, pos + 1);
        let at = self.split_tail(running_from, pos);
        Some(Meeting { at, idle_from, running_from, rest })
    }

    fn carry_over_meetings(&mut self, meetings: Vec<Meeting>) -> Option<()> {
        let mut carried = Carried {
            made: vec![Vec::new(); meetings.len()],
            meetings,
            tree: self.dominator_tree(),
            home: self.build_def_block(),
            effects: self.effects(),
            known: HashMap::default(),
        };
        for b in carried.tree.order.clone() {
            for i in self.blocks[b].phis.clone() {
                let Op::Phi(mut inc) = self.insts[i as usize].op.clone() else { return None };
                for (v, p) in &mut inc {
                    *v = carried.seen_at(self, *v, *p)?;
                }
                self.insts[i as usize].op = Op::Phi(inc);
            }
            for i in self.blocks[b].body.clone() {
                let op = carried.reading_at(self, i, b)?;
                self.insts[i as usize].op = op;
            }
            if let Some(Term::CondBr(c, yes, no)) = self.blocks[b].term {
                let c = carried.seen_at(self, c, b)?;
                self.blocks[b].term = Some(Term::CondBr(c, yes, no));
            }
        }
        for (meeting, made) in carried.meetings.iter().zip(carried.made) {
            self.blocks[meeting.rest].body.splice(0..0, made);
        }
        Some(())
    }

    fn made_again(&self, effects: &[Effect], v: V) -> bool {
        match self.op_of(v) {
            Some(Op::Gep(..) | Op::Cast(Cast::Bitcast, _)) => true,
            Some(&Op::Extract(from, _)) => self.made_again(effects, from),
            Some(Op::Call(f, _)) => effects[*f as usize] == Effect::Pure && !self.is_scalar(v),
            _ => false,
        }
    }

    fn is_scalar(&self, v: V) -> bool {
        let ty = &self.types[self.type_of(v).0 as usize];
        matches!(ty, TypeDef::Int(_) | TypeDef::Float | TypeDef::Half | TypeDef::Double)
    }
}

impl Skip {
    fn branch(&self, idle: usize, running: usize) -> Term {
        let (yes, no) = if self.idle_when { (idle, running) } else { (running, idle) };
        Term::CondBr(self.idle, yes, no)
    }
}

impl Carried {
    fn seen_at(&mut self, m: &mut Module, v: V, b: usize) -> Option<V> {
        let V::Inst(d) = v else { return Some(v) };
        if self.tree.dominates(self.home[d as usize], b) {
            return Some(v);
        }
        let last = self.meetings.iter().rposition(|meeting| self.tree.dominates(meeting.rest, b))?;
        self.after(m, d, last)
    }

    fn reading_at(&mut self, m: &mut Module, i: u32, b: usize) -> Option<Op> {
        let mut op = m.insts[i as usize].op.clone();
        let mut reads = Vec::new();
        for_each_operand(&op, |v| reads.push(v));
        for v in &mut reads {
            *v = self.seen_at(m, *v, b)?;
        }
        let mut reads = reads.into_iter();
        map_operands(&mut op, |v| reads.next().unwrap_or(v));
        Some(op)
    }

    fn after(&mut self, m: &mut Module, d: u32, last: usize) -> Option<V> {
        if let Some(&known) = self.known.get(&(d, last)) {
            return Some(known);
        }
        let Meeting { at, idle_from, running_from, rest } = self.meetings[last];
        let ty = m.insts[d as usize].ty;
        let (out, home) = if m.made_again(&self.effects, V::Inst(d)) {
            let op = self.reading_at(m, d, rest)?;
            m.insts.push(Inst { ty, op });
            let i = m.insts.len() as u32 - 1;
            self.made[last].push(i);
            (V::Inst(i), rest)
        } else {
            if !m.is_scalar(V::Inst(d)) {
                return None;
            }
            let running = self.seen_at(m, V::Inst(d), running_from)?;
            let idle = m.undef(ty);
            let phi = m.phi(at, ty);
            m.set_phi(phi, vec![(idle, idle_from), (running, running_from)]);
            (phi, at)
        };
        debug_assert_eq!(out, V::Inst(self.home.len() as u32));
        self.home.push(home);
        self.known.insert((d, last), out);
        Some(out)
    }
}
