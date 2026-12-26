//! Reroll a guarded retry of a read-only search. The two loops may use
//! different seeds and base offsets. Keep both address calculations on
//! their original paths. Only the loop body is shared.
use super::*;

fn retry_alu(m: &Module, op: &Op) -> bool {
    match op {
        Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
        Op::Call(f, args) => m
            .func_name(*f)
            .strip_prefix("dx.op.")
            .is_some_and(|name| m.is_speculatable_pure_call(name, args)),
        _ => false,
    }
}

struct Search {
    pre: usize,
    header: usize,
    exit: usize,
    blocks: Vec<usize>,
}

fn incoming(m: &Module, id: u32, from: usize) -> Option<V> {
    let Op::Phi(args) = &m.insts[id as usize].op else {
        return None;
    };
    args.iter().find(|x| x.1 == from).map(|x| x.0)
}

fn jump(m: &Module, b: usize) -> Option<usize> {
    let Term::Br(to) = m.term(b)? else { return None };
    Some(to)
}

fn empty(m: &Module, b: usize) -> bool {
    m.blocks[b].phis.is_empty() && m.blocks[b].body.is_empty()
}

impl Search {
    // One preheader, critical edges already split, single result join.
    fn find(m: &Module, t: &Tree, l: &NaturalLoop) -> Option<Self> {
        let h = l.header;
        let mut outside = t.preds[h].iter().copied().filter(|&p| !l.in_loop[p]);
        let pre = outside.next()?;
        if outside.next().is_some() || jump(m, pre)? != h {
            return None;
        }
        let mut blocks = Vec::new();
        let mut tails = Vec::new();
        for &b in &t.order {
            if !l.in_loop[b] {
                continue;
            }
            blocks.push(b);
            for &s in successors(m.term(b)).iter() {
                if !l.in_loop[s] {
                    if t.preds[s] != [b] || !empty(m, s) {
                        return None;
                    }
                    tails.push(s);
                }
            }
        }
        let exit = jump(m, *tails.first()?)?;
        if t.preds[exit].len() != tails.len()
            || !m.blocks[exit].body.is_empty()
            || tails.iter().any(|&s| jump(m, s) != Some(exit))
        {
            return None;
        }
        blocks.extend(tails);
        blocks.push(exit);
        Some(Self {
            pre,
            header: h,
            exit,
            blocks,
        })
    }

    // Compare corresponding blocks after renaming B's SSA values into A.
    // The order of independent ALU instructions can differ. There is at most
    // one read, and it must be a raw SRV read in the same block on both arms.
    fn equivalent(&self, m: &Module, other: &Self, a_base: V, b_base: V) -> Option<HashMap<V, V>> {
        let a = self;
        let b = other;
        if a.blocks.len() != b.blocks.len() || a.blocks.iter().any(|x| b.blocks.contains(x)) {
            return None;
        }
        let blocks: HashMap<_, _> = b.blocks.iter().copied().zip(a.blocks.iter().copied()).collect();
        let mut vals = HashMap::default();
        vals.insert(b_base, a_base);
        let mut loads = 0;
        for (&x, &y) in a.blocks.iter().zip(&b.blocks) {
            let (l, r) = (&m.blocks[x], &m.blocks[y]);
            if (l.phis.len() != r.phis.len() && x != a.exit)
                || l.phis.len() < r.phis.len()
                || l.body.len() != r.body.len()
            {
                return None;
            }
            for (&i, &j) in l.phis.iter().zip(&r.phis) {
                if m.insts[i as usize].ty != m.insts[j as usize].ty {
                    return None;
                }
                vals.insert(V::Inst(j), V::Inst(i));
            }
            let mut unused = l.body.clone();
            for &j in &r.body {
                let inst = &m.insts[j as usize];
                let mut op = inst.op.clone();
                match &op {
                    _ if retry_alu(m, &op) => {}
                    Op::Call(f, _)
                        if m.func_name(*f).starts_with("dx.op.rawBufferLoad.") && m.raw_srv_load(j).is_some() =>
                    {
                        loads += 1;
                        if loads > 1 {
                            return None;
                        }
                    }
                    _ => return None,
                }
                map_operands(&mut op, |v| vals.get(&v).copied().unwrap_or(v));
                let pos = unused.iter().position(|&i| {
                    let target = &m.insts[i as usize];
                    target.ty == inst.ty && target.op == op
                })?;
                vals.insert(V::Inst(j), V::Inst(unused.swap_remove(pos)));
            }
            if matches!(r.term,Some(Term::CondBr(v,_,_)) if v==b_base) {
                return None;
            }
            if x != a.exit {
                match (l.term?, r.term?) {
                    (Term::Br(u), Term::Br(v)) if u == *blocks.get(&v)? => {}
                    (Term::CondBr(c, u, v), Term::CondBr(d, s, t))
                        if c == vals.get(&d).copied().unwrap_or(d)
                            && u == *blocks.get(&s)?
                            && v == *blocks.get(&t)? => {}
                    _ => return None,
                }
            }
        }
        // Back edges can refer to values defined after the phi.
        for (&x, &y) in a.blocks.iter().zip(&b.blocks) {
            for (&i, &j) in m.blocks[x].phis.iter().zip(&m.blocks[y].phis) {
                let Op::Phi(args) = &m.insts[j as usize].op else {
                    return None;
                };
                for &(v, from) in args {
                    if y == b.header && from == b.pre {
                        continue;
                    }
                    if v == b_base || incoming(m, i, *blocks.get(&from)?)? != vals.get(&v).copied().unwrap_or(v) {
                        return None;
                    }
                }
            }
        }
        Some(vals)
    }
}

// A skipped first search must also skip its retry, and both skip edges
// must forward the same results. On failure the second search receives
// exactly its original seeds, including any explicitly reset accumulators.
struct Retry {
    join: usize,
    done: usize,
    out: usize,
    cmp: [V; 2],
    bases: [V; 2],
    seeds: Vec<(u32, V, V)>,
}

impl Module {
    fn retry_plan(&self, t: &Tree, a: &Search, b: &Search) -> Option<Retry> {
        let m = self;
        let j = jump(m, a.exit)?;
        let out = jump(m, b.exit)?;
        let Term::CondBr(c, check, done) = m.term(j)? else {
            return None;
        };
        let Term::CondBr(skip, bypass, q) = m.term(check)? else {
            return None;
        };
        let [first] = t.preds[a.pre][..] else { return None };
        let Term::CondBr(skip_a, initial, p) = m.term(first)? else {
            return None;
        };
        if p != a.pre
            || q != b.pre
            || skip_a != skip
            || t.preds[q] != [check]
            || t.preds[check] != [j]
            || !empty(m, check)
            || !empty(m, initial)
            || jump(m, initial)? != j
            || !empty(m, done)
            || !empty(m, bypass)
            || jump(m, done)? != out
            || jump(m, bypass)? != out
            || t.preds[initial] != [first]
            || t.preds[bypass] != [check]
            || t.preds[done] != [j]
            || t.preds[j].len() != 2
            || !m.blocks[q].phis.is_empty()
        {
            return None;
        }
        let V::Inst(test) = c else { return None };
        if m.blocks[j].body != [test] {
            return None;
        }
        let Op::Cmp(pred::OEQ, x, y) = *m.op_of(c)? else {
            return None;
        };
        let base = |k: usize| Some(V::Inst(*m.blocks[k].body.last()?));
        let bases = [base(p)?, base(q)?];
        if m.int_bits(m.type_of(bases[0])) != Some(32) || m.type_of(bases[1]) != m.type_of(bases[0]) {
            return None;
        }
        // Keep this a closed region. The only observable live-outs must
        // be the result phis, with matching values on both skip edges.
        let mut region: HashSet<_> = a.blocks.iter().chain(&b.blocks).copied().collect();
        for k in [p, q, j, check, initial, done, bypass] {
            if !region.insert(k) {
                return None;
            }
        }
        if region.contains(&first) || region.contains(&out) {
            return None;
        }
        let local: HashSet<V> = region
            .iter()
            .flat_map(|&k| {
                let blk = &m.blocks[k];
                blk.phis.iter().chain(&blk.body).copied().map(V::Inst)
            })
            .collect();
        for &k in &t.order {
            if region.contains(&k) {
                continue;
            }
            let blk = &m.blocks[k];
            if matches!(blk.term,Some(Term::CondBr(v,_,_)) if local.contains(&v)) {
                return None;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                let op = &m.insts[id as usize].op;
                if k == out
                    && let Op::Phi(args) = op
                {
                    if args
                        .iter()
                        .any(|&(v, from)| local.contains(&v) && ![done, bypass, b.exit].contains(&from))
                    {
                        return None;
                    }
                } else {
                    let mut escapes = false;
                    for_each_operand(op, |v| escapes |= local.contains(&v));
                    if escapes {
                        return None;
                    }
                }
            }
        }
        // The second address calculation must stay lane-local and must
        // not depend on the join we bypass on a retry.
        for &id in &m.blocks[q].body {
            let op = &m.insts[id as usize].op;
            if !retry_alu(m, op) {
                return None;
            }
            let mut escaped = false;
            for_each_operand(op, |v| {
                escaped |= local.contains(&v) && !matches!(v,V::Inst(i) if m.blocks[q].body.contains(&i))
            });
            if escaped {
                return None;
            }
        }
        let map = a.equivalent(m, b, bases[0], bases[1])?;
        let forward = |v| match v {
            V::Inst(i) if m.blocks[j].phis.contains(&i) => incoming(m, i, a.exit),
            _ => Some(v),
        };
        for &id in &m.blocks[out].phis {
            let v = incoming(m, id, done)?;
            if !matches!(v,V::Inst(i) if m.blocks[j].phis.contains(&i))
                || incoming(m, id, bypass)? != v
                || *map.get(&incoming(m, id, b.exit)?)? != forward(v)?
            {
                return None;
            }
        }
        if ![x, y]
            .iter()
            .any(|v| matches!(*v,V::Inst(i) if m.blocks[j].phis.contains(&i)))
        {
            return None;
        }
        let mut seeds = vec![];
        for (&i, &k) in m.blocks[a.header].phis.iter().zip(&m.blocks[b.header].phis) {
            let l = incoming(m, i, p)?;
            let r = forward(incoming(m, k, q)?)?;
            if !m.is_scalar_ty(m.type_of(l))
                || (local.contains(&r) && !matches!(r,V::Inst(i) if m.blocks[a.exit].phis.contains(&i)))
            {
                return None;
            }
            seeds.push((i, l, r));
        }
        Some(Retry {
            join: j,
            done,
            out,
            cmp: [forward(x)?, forward(y)?],
            bases,
            seeds,
        })
    }

    fn roll_pair(&mut self, a: &Search, b: &Search, r: Retry) {
        // The outer phi makes at most two visits. The inner loop counters,
        // latch conditions and all result phis retain their original values.
        let h = self.new_block();
        let select_seed = |m: &mut Module, l: V, v: V| {
            if l == v {
                return l;
            }
            let i = m.phi(h, m.type_of(l));
            m.set_phi(i, vec![(l, a.pre), (v, b.pre)]);
            i
        };
        let yes = self.bool(true);
        let no = self.bool(false);
        let first = select_seed(self, yes, no);
        let addr = select_seed(self, r.bases[0], r.bases[1]);
        for (id, l, v) in r.seeds {
            let input = select_seed(self, l, v);
            if let Op::Phi(args) = &mut self.insts[id as usize].op {
                for edge in args.iter_mut().filter(|edge| edge.1 == a.pre) {
                    *edge = (input, h);
                }
            }
        }
        for &k in &a.blocks {
            for &id in &self.blocks[k].body {
                map_operands(
                    &mut self.insts[id as usize].op,
                    |v| if v == r.bases[0] { addr } else { v },
                );
            }
        }
        self.blocks[a.pre].term = Some(Term::Br(h));
        self.blocks[b.pre].term = Some(Term::Br(h));
        self.blocks[h].term = Some(Term::Br(a.header));
        let retry = self.cmp(a.exit, pred::OEQ, r.cmp[0], r.cmp[1]);
        let again = self.bin(a.exit, Bin::And, retry, first);
        self.blocks[a.exit].term = Some(Term::CondBr(again, b.pre, r.join));
        self.blocks[r.join].term = Some(Term::Br(r.done));
        let reached = self.reached();
        for &i in &self.blocks[r.out].phis {
            if let Op::Phi(args) = &mut self.insts[i as usize].op {
                args.retain(|&(_, k)| reached[k]);
            }
        }
        self.drop_dead();
    }

    pub(super) fn roll_retry(&mut self) -> bool {
        let t = self.dominator_tree();
        let mut ls: Vec<_> = self
            .natural_loops(&t)
            .iter()
            .filter_map(|l| Search::find(self, &t, l))
            .collect();
        ls.sort_by_key(|l| t.rpo[l.header]);
        for pair in ls.windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            if let Some(plan) = self.retry_plan(&t, a, b) {
                return self.checked_rewrite(|m| {
                    m.roll_pair(a, b, plan);
                    true
                });
            }
        }
        false
    }
}
// FMin ignores a single NaN. Both NaNs give NaN, which fails OEQ.
// Thus min(abs(a),abs(b)) == 0 iff either operand compares equal to
// zero. This uses the same f32 zero comparison (including denorm mode)
// and keeps the original select, +0 arm, product and all FP flags.
impl Module {
    fn min_abs_zero(&self, id: u32) -> Option<([V; 2], V)> {
        let Op::Cmp(pred::OEQ, x, y) = self.insts[id as usize].op else {
            return None;
        };
        let (v, z) = if self.float_k(x) == Some(0.) { (y, x) } else { (x, y) };
        if self.float_k(z) != Some(0.) {
            return None;
        }
        let &[code, a, b] = self.call_args(v, "dx.op.binary.f32")? else {
            return None;
        };
        if self.int_value(code) != Some(36) {
            return None;
        }
        let abs = |x| self.unary_arg(x, "dx.op.unary.f32", 6);
        Some(([abs(a)?, abs(b)?], z))
    }

    pub(super) fn share_zero_tests(&mut self, min_uses: usize) {
        for b in 0..self.blocks.len() {
            let mut counts = HashMap::default();
            for &id in &self.blocks[b].body {
                if let Some((args, _)) = self.min_abs_zero(id) {
                    for v in args {
                        *counts.entry(v).or_insert(0usize) += 1;
                    }
                }
            }
            if counts.values().all(|&n| n < min_uses) {
                continue;
            }
            let mut tests = HashMap::default();
            let body = std::mem::take(&mut self.blocks[b].body);
            for id in body {
                if let Some((args, z)) = self.min_abs_zero(id)
                    && args.iter().any(|v| counts[v] >= min_uses)
                {
                    let [l, r] = args.map(|v| *tests.entry(v).or_insert_with(|| self.cmp(b, pred::OEQ, v, z)));
                    self.insts[id as usize].op = Op::Bin(Bin::Or, l, r, 0);
                }
                self.blocks[b].body.push(id);
            }
        }
        self.drop_dead();
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    // A failed first search enters the second one with the first
    // result as its seed. Each loop has a distinct base calculation.
    fn retry() -> Module {
        let mut m = Module::default();
        for _ in 0..17 {
            m.new_block();
        }
        let t = m.int(32);
        let f = m.float();
        let zero = m.f32(0);
        let one = m.i32(1);
        let two = m.i32(2);
        let skip = m.bool(false);
        m.terminate(0, Term::CondBr(skip, 5, 1));
        let joined = m.phi(6, f);
        let mut results = Vec::new();
        for (p, next, init, offset) in [(1, 6, zero, one), (10, 14, joined, two)] {
            let h = p + 1;
            let addr = m.bin(p, Bin::Add, offset, one);
            m.terminate(p, Term::Br(h));
            let seed = m.phi(h, f);
            let bits = m.cast(h, Cast::Bitcast, seed, t);
            let sum = m.bin(h, Bin::Add, bits, addr);
            let result = m.cast(h, Cast::Bitcast, sum, f);
            m.set_phi(seed, vec![(init, p), (result, h)]);
            let end = m.cmp(h, pred::IUGE, sum, two);
            m.terminate(h, Term::CondBr(end, h + 1, h));
            m.terminate(h + 1, Term::Br(h + 2));
            let exit = m.phi(h + 2, f);
            m.set_phi(exit, vec![(result, h + 1)]);
            m.terminate(h + 2, Term::Br(next));
            results.push(exit);
        }
        m.terminate(5, Term::Br(6));
        m.set_phi(joined, vec![(zero, 5), (results[0], 4)]);
        let failed = m.cmp(6, pred::OEQ, zero, joined);
        m.terminate(6, Term::CondBr(failed, 7, 8));
        m.terminate(7, Term::CondBr(skip, 9, 10));
        m.terminate(8, Term::Br(14));
        m.terminate(9, Term::Br(14));
        let out = m.phi(14, f);
        m.set_phi(out, vec![(joined, 8), (joined, 9), (results[1], 13)]);
        let good = m.cmp(14, pred::OGT, out, zero);
        m.terminate(14, Term::CondBr(good, 15, 16));
        m.terminate(15, Term::Ret);
        m.terminate(16, Term::Ret);
        m
    }

    #[test]
    fn rolls_only_an_equivalent_retry() {
        let mut m = retry();
        assert!(m.well_formed().is_ok());
        assert!(m.roll_retry());
        assert!(m.well_formed().is_ok());
        assert!(!m.reached()[11]);
        let Some(Term::CondBr(again, 10, 6)) = m.term(4) else {
            panic!("missing retry edge")
        };
        let Some(Op::Bin(Bin::And, _, first, _)) = m.op_of(again) else {
            panic!("missing trip limit")
        };
        let Some(Op::Phi(arms)) = m.op_of(*first) else {
            panic!("missing phase")
        };
        assert_eq!(
            arms.iter().map(|&(v, p)| (m.int_k(v), p)).collect::<Vec<_>>(),
            [(Some((1, 1)), 1), (Some((1, 0)), 10)]
        );
        assert!(!m.roll_retry());
    }

    #[test]
    fn rejects_changed_arithmetic_edges_and_side_effects() {
        let mut m = retry();
        let i = m.blocks[11].body[1];
        let Op::Bin(op, ..) = &mut m.insts[i as usize].op else {
            panic!()
        };
        *op = Bin::Sub;
        assert!(!m.roll_retry());
        let mut m = retry();
        let yes = m.bool(true);
        m.blocks[7].term = Some(Term::CondBr(yes, 9, 10));
        assert!(!m.roll_retry());
        let mut m = retry();
        let z = m.f32(0);
        let id = m.blocks[14].phis[0];
        let Op::Phi(args) = &mut m.insts[id as usize].op else {
            panic!()
        };
        args[1].0 = z;
        assert!(!m.roll_retry());
        let mut m = retry();
        let ty = m.int(32);
        let ft = m.func_ty(ty, vec![ty]);
        let wave = m.function("dx.op.waveGetLaneIndex", ft, Some(Attr::ReadNone), false);
        let code = m.i32(111);
        for k in [2, 11] {
            m.call(k, wave, vec![code]);
        }
        assert!(!m.roll_retry());
        let mut m = retry();
        let id = m.blocks[6].phis[0];
        let zero = m.f32(0);
        m.cmp(14, pred::OEQ, V::Inst(id), zero);
        assert!(!m.roll_retry());
    }

    fn guards(op: u32) -> (Module, V, V) {
        let mut m = Module::default();
        let b = m.new_block();
        m.new_block();
        m.new_block();
        let float = m.float();
        let int = m.int(32);
        let ty = m.func_ty(float, vec![int, float]);
        let unary = m.function("dx.op.unary.f32", ty, Some(Attr::ReadNone), false);
        let ty = m.func_ty(float, vec![int, float, float]);
        let binary = m.function("dx.op.binary.f32", ty, Some(Attr::ReadNone), false);
        let abs = m.i32(6);
        let code = m.i32(op);
        let z = m.f32(0);
        let [a, b1, c] = [1., 2., 3.].map(|x: f32| {
            let val = m.f32(x.to_bits());
            m.call(b, unary, vec![abs, val])
        });
        let x = m.call(b, binary, vec![code, a, b1]);
        let y = m.call(b, binary, vec![code, a, c]);
        let l = m.cmp(b, pred::OEQ, x, z);
        let r = m.cmp(b, pred::OEQ, z, y);
        let either = m.bin(b, Bin::Or, l, r);
        m.terminate(b, Term::CondBr(either, 1, 2));
        m.terminate(1, Term::Ret);
        m.terminate(2, Term::Ret);
        (m, l, r)
    }

    #[test]
    fn splits_only_min_abs_and_reuses_the_same_test_in_block() {
        let (mut m, l, r) = guards(36);
        m.share_zero_tests(3);
        assert!(matches!(m.op_of(l), Some(Op::Cmp(..))));
        m.share_zero_tests(2);
        assert!(matches!((m.op_of(l),m.op_of(r)),
            (Some(Op::Bin(Bin::Or,a,_,_)),Some(Op::Bin(Bin::Or,b,_,_))) if a==b));
        assert!(m.well_formed().is_ok());
        let (mut m, l, _) = guards(35);
        m.share_zero_tests(1);
        assert!(matches!(m.op_of(l), Some(Op::Cmp(..))));
    }

    #[test]
    fn min_abs_zero_includes_signed_zero_and_single_nan() {
        for flush in [false, true] {
            let values = [
                0.,
                -0.,
                f32::NAN,
                f32::from_bits(0x7f800001),
                -f32::INFINITY,
                f32::INFINITY,
                f32::MIN_POSITIVE,
                f32::from_bits(1),
                -f32::from_bits(1),
                1.,
                -1.,
            ];
            let zero = |x: f32| x == 0. || (flush && x.is_subnormal());
            for a in values {
                for b in values {
                    assert_eq!(zero(a.abs().min(b.abs())), zero(a) || zero(b));
                }
            }
        }
    }
}
