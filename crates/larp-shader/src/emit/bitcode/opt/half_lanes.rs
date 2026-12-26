use super::{Bin, Cast, Const, Inst, Module, Op, Ty, TypeDef, V, for_each_operand};

const LANE_DEPTH: u8 = 8;
const LANE_USE_DEPTH: u8 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lane {
    Half(V),
    Bits(u16),
    Undef,
    Join(u32, u8),
}

struct LaneSink {
    trunc: u32,
    join: u32,
    lane: u8,
}

struct LanePair {
    join: u32,
    lane: u8,
    inputs: Vec<Option<Lane>>,
    blocked: bool,
}

impl Module {
    fn lane_of(&self, v: V, lane: u8, is_join: &[bool], depth: u8) -> Option<Lane> {
        if let V::Const(c) = v {
            if matches!(self.consts[c as usize].1, Const::Undef) {
                return Some(Lane::Undef);
            }
            let Some((32, k)) = self.int_k(v) else {
                return None;
            };
            return Some(Lane::Bits((k >> (16 * u32::from(lane))) as u16));
        }
        let V::Inst(i) = v else { return None };
        if self.int_bits(self.insts[i as usize].ty) != Some(32) {
            return None;
        }
        if is_join[i as usize] {
            return Some(Lane::Join(i, lane));
        }
        let depth = depth.checked_sub(1)?;
        match self.insts[i as usize].op {
            Op::Cast(Cast::ZExt, x) if self.int_bits(self.type_of(x)) == Some(16) => {
                if lane == 1 {
                    Some(Lane::Bits(0))
                } else {
                    self.word_of(x, is_join, depth)
                }
            }
            Op::Bin(Bin::And, a, b, _) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (_, Some((32, k))) => (a, k),
                    (Some((32, k)), _) => (b, k),
                    _ => return None,
                };
                match (k >> (16 * u32::from(lane))) & 0xFFFF {
                    0 => Some(Lane::Bits(0)),
                    0xFFFF => self.lane_of(x, lane, is_join, depth),
                    _ => None,
                }
            }
            Op::Bin(Bin::Or | Bin::Xor, a, b, _) => {
                self.lane_beside_zero(a, b, lane, is_join, depth)
            }
            Op::Bin(Bin::Add, a, b, _) => {
                let carry_free = lane == 0
                    || [a, b]
                        .into_iter()
                        .any(|x| self.lane_of(x, 0, is_join, depth) == Some(Lane::Bits(0)));
                if carry_free {
                    self.lane_beside_zero(a, b, lane, is_join, depth)
                } else {
                    None
                }
            }
            Op::Bin(Bin::Shl, x, s, _) if self.int_k(s) == Some((32, 16)) => {
                if lane == 0 {
                    Some(Lane::Bits(0))
                } else {
                    self.lane_of(x, 0, is_join, depth)
                }
            }
            Op::Bin(Bin::LShr, x, s, _) if self.int_k(s) == Some((32, 16)) => {
                if lane == 1 {
                    Some(Lane::Bits(0))
                } else {
                    self.lane_of(x, 1, is_join, depth)
                }
            }
            _ => None,
        }
    }

    fn word_of(&self, x: V, is_join: &[bool], depth: u8) -> Option<Lane> {
        if let Some((16, k)) = self.int_k(x) {
            return Some(Lane::Bits(k as u16));
        }
        let V::Inst(i) = x else { return None };
        match self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, h)
                if matches!(self.types[self.type_of(h).0 as usize], TypeDef::Half) =>
            {
                Some(Lane::Half(h))
            }
            Op::Cast(Cast::Trunc, y) => self.lane_of(y, 0, is_join, depth),
            _ => None,
        }
    }

    fn lane_beside_zero(&self, a: V, b: V, lane: u8, is_join: &[bool], depth: u8) -> Option<Lane> {
        let zero = Some(Lane::Bits(0));
        let la = self.lane_of(a, lane, is_join, depth);
        if la == zero {
            return self.lane_of(b, lane, is_join, depth);
        }
        if self.lane_of(b, lane, is_join, depth) == zero {
            la
        } else {
            None
        }
    }

    fn join_inputs(&self, join: u32) -> Vec<V> {
        match &self.insts[join as usize].op {
            Op::Phi(incoming) => incoming.iter().map(|&(v, _)| v).collect(),
            &Op::Select(_, t, f) => vec![t, f],
            _ => unreachable!(),
        }
    }

    fn is_lane_plumbing(&self, i: u32) -> bool {
        let inst = &self.insts[i as usize];
        self.int_bits(inst.ty) == Some(32)
            && matches!(
                inst.op,
                Op::Bin(
                    Bin::And | Bin::Or | Bin::Xor | Bin::Add | Bin::Shl | Bin::LShr,
                    ..
                )
            )
    }

    fn is_word_trunc(&self, i: u32, i16t: Ty) -> bool {
        let inst = &self.insts[i as usize];
        inst.ty == i16t && matches!(inst.op, Op::Cast(Cast::Trunc, _))
    }

    fn join_dies(&self, join: u32, users: &[Vec<u32>], folded: &[bool], i16t: Ty) -> bool {
        users[join as usize].iter().all(|&u| {
            if folded[u as usize] || self.is_word_trunc(u, i16t) {
                return true;
            }
            if let Op::Bin(Bin::LShr, V::Inst(x), s, _) = self.insts[u as usize].op
                && x == join
                && self.int_k(s) == Some((32, 16))
                && users[u as usize]
                    .iter()
                    .all(|&t| self.is_word_trunc(t, i16t))
            {
                return true;
            }
            self.plumbing_dies(u, users, folded, LANE_USE_DEPTH)
        })
    }

    fn plumbing_dies(&self, i: u32, users: &[Vec<u32>], folded: &[bool], depth: u8) -> bool {
        let Some(depth) = depth.checked_sub(1) else {
            return false;
        };
        self.is_lane_plumbing(i)
            && users[i as usize]
                .iter()
                .all(|&u| folded[u as usize] || self.plumbing_dies(u, users, folded, depth))
    }

    fn feeds_half(&self, trunc: u32, users: &[Vec<u32>], half: Ty) -> bool {
        users[trunc as usize].iter().any(|&u| {
            let inst = &self.insts[u as usize];
            inst.ty == half && matches!(inst.op, Op::Cast(Cast::Bitcast, _))
        })
    }

    pub(super) fn split_f16x2_joins(&mut self) -> bool {
        let find = |t: TypeDef| {
            self.types
                .iter()
                .position(|x| *x == t)
                .map(|i| Ty(i as u32))
        };
        let (Some(half), Some(i16t), Some(i32t)) = (
            find(TypeDef::Half),
            find(TypeDef::Int(16)),
            find(TypeDef::Int(32)),
        ) else {
            return false;
        };
        let n = self.insts.len();
        let mut home = vec![None; n];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &i in blk.phis.iter().chain(&blk.body) {
                home[i as usize] = Some(b);
            }
        }
        if !(0..n).any(|i| home[i].is_some() && self.insts[i].ty == half) {
            return false;
        }
        let is_join: Vec<bool> = (0..n)
            .map(|i| {
                home[i].is_some()
                    && self.insts[i].ty == i32t
                    && matches!(self.insts[i].op, Op::Phi(_) | Op::Select(..))
            })
            .collect();
        let mut users = vec![Vec::new(); n];
        for blk in &self.blocks {
            for &u in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[u as usize].op, |v| {
                    if let V::Inst(d) = v {
                        users[d as usize].push(u);
                    }
                });
            }
        }
        let mut extracts = Vec::new();
        for blk in &self.blocks {
            for &t in &blk.body {
                if !self.is_word_trunc(t, i16t) {
                    continue;
                }
                let Op::Cast(Cast::Trunc, V::Inst(x)) = self.insts[t as usize].op else {
                    continue;
                };
                if is_join[x as usize] {
                    extracts.push(LaneSink {
                        trunc: t,
                        join: x,
                        lane: 0,
                    });
                } else if let Op::Bin(Bin::LShr, V::Inst(j), s, _) = self.insts[x as usize].op
                    && self.int_k(s) == Some((32, 16))
                    && is_join[j as usize]
                {
                    extracts.push(LaneSink {
                        trunc: t,
                        join: j,
                        lane: 1,
                    });
                }
            }
        }
        let mut slot = vec![[None::<usize>; 2]; n];
        let mut pairs: Vec<LanePair> = Vec::new();
        let mut stack: Vec<(u32, u8)> = extracts
            .iter()
            .filter(|s| self.feeds_half(s.trunc, &users, half))
            .map(|s| (s.join, s.lane))
            .collect();
        while !stack.is_empty() {
            while let Some((join, lane)) = stack.pop() {
                if slot[join as usize][usize::from(lane)].is_some() {
                    continue;
                }
                let inputs: Vec<Option<Lane>> = self
                    .join_inputs(join)
                    .into_iter()
                    .map(|v| self.lane_of(v, lane, &is_join, LANE_DEPTH))
                    .collect();
                for l in inputs.iter().flatten() {
                    if let Lane::Join(q, ql) = *l
                        && slot[q as usize][usize::from(ql)].is_none()
                    {
                        stack.push((q, ql));
                    }
                }
                let blocked = inputs.iter().any(Option::is_none);
                slot[join as usize][usize::from(lane)] = Some(pairs.len());
                pairs.push(LanePair {
                    join,
                    lane,
                    inputs,
                    blocked,
                });
            }
            stack = extracts
                .iter()
                .filter(|s| {
                    let lanes = slot[s.join as usize];
                    lanes.iter().any(Option::is_some) && lanes[usize::from(s.lane)].is_none()
                })
                .map(|s| (s.join, s.lane))
                .collect();
        }
        if pairs.is_empty() {
            return false;
        }
        let mut folded = vec![false; n];
        loop {
            let mut changed = false;
            for p in 0..pairs.len() {
                if pairs[p].blocked {
                    continue;
                }
                let needs_blocked = pairs[p].inputs.iter().flatten().any(|l| match *l {
                    Lane::Join(q, ql) => {
                        slot[q as usize][usize::from(ql)].is_some_and(|d| pairs[d].blocked)
                    }
                    _ => false,
                });
                let sibling_blocked = slot[pairs[p].join as usize]
                    .iter()
                    .flatten()
                    .any(|&s| pairs[s].blocked);
                if needs_blocked || sibling_blocked {
                    pairs[p].blocked = true;
                    changed = true;
                }
            }
            for (j, f) in folded.iter_mut().enumerate() {
                *f = slot[j].iter().any(Option::is_some)
                    && slot[j].iter().flatten().all(|&p| !pairs[p].blocked);
            }
            for j in 0..n {
                if folded[j] && !self.join_dies(j as u32, &users, &folded, i16t) {
                    for p in slot[j].into_iter().flatten() {
                        pairs[p].blocked = true;
                    }
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if !extracts.iter().any(|s| folded[s.join as usize]) {
            return false;
        }
        let mut twin = vec![[None::<u32>; 2]; n];
        for p in pairs.iter().filter(|p| folded[p.join as usize]) {
            let id = self.insts.len() as u32;
            let b = home[p.join as usize].expect("a placed join");
            let (op, list) = match self.insts[p.join as usize].op {
                Op::Phi(_) => (Op::Phi(Vec::new()), &mut self.blocks[b].phis),
                Op::Select(c, ..) => (
                    Op::Select(c, V::Inst(id), V::Inst(id)),
                    &mut self.blocks[b].body,
                ),
                _ => unreachable!(),
            };
            let at = list
                .iter()
                .position(|&x| x == p.join)
                .expect("a join in its block");
            list.insert(at + 1, id);
            self.insts.push(Inst { ty: half, op });
            twin[p.join as usize][usize::from(p.lane)] = Some(id);
        }
        for p in pairs.iter().filter(|p| folded[p.join as usize]) {
            let lanes: Vec<V> = p
                .inputs
                .iter()
                .map(|l| match l.expect("an unblocked lane") {
                    Lane::Half(h) => h,
                    Lane::Bits(bits) => self.f16(bits),
                    Lane::Undef => self.undef(half),
                    Lane::Join(q, ql) => {
                        V::Inst(twin[q as usize][usize::from(ql)].expect("a folded twin"))
                    }
                })
                .collect();
            let op = match &self.insts[p.join as usize].op {
                Op::Phi(incoming) => Op::Phi(
                    incoming
                        .iter()
                        .zip(&lanes)
                        .map(|(&(_, b), &v)| (v, b))
                        .collect(),
                ),
                &Op::Select(c, ..) => Op::Select(c, lanes[0], lanes[1]),
                _ => unreachable!(),
            };
            let id = twin[p.join as usize][usize::from(p.lane)].expect("a folded twin");
            self.insts[id as usize].op = op;
        }
        for s in extracts.iter().filter(|s| folded[s.join as usize]) {
            let id = twin[s.join as usize][usize::from(s.lane)].expect("a folded twin");
            self.insts[s.trunc as usize].op = Op::Cast(Cast::Bitcast, V::Inst(id));
        }
        true
    }
}
