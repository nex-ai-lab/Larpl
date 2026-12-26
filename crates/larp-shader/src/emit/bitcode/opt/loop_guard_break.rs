use super::super::map_operands;
use super::bounded_loops::BoundedLoop;
use super::pressure::{immediate_dominators, reverse_postorder};
use super::*;

#[derive(Clone, Copy)]
struct GuardEdge {
    block: usize,
    cond: V,
    abort: usize,
    stay: usize,
    abort_taken: bool,
}

#[derive(Clone, Copy)]
enum Site {
    Inst(u32),
    Incoming(u32, usize),
    Cond(usize),
}

impl Module {
    /// Redirects every `LOOP_LIMIT` guard branch into a bare `ret` (or `discard; ret`) block to its
    /// loop's post-loop merge, so a tripped guard reconverges the wave instead of leaving the program.
    pub(crate) fn break_loop_guard_aborts(&mut self) -> bool {
        if self.blocks.is_empty() || self.loop_limit_guards.is_empty() {
            return false;
        }
        let guards: HashSet<u32> = self.loop_limit_guards.iter().copied().collect();
        let mut skipped: HashSet<usize> = HashSet::default();
        let mut changed = false;
        for _ in 0..self.blocks.len() {
            let abort: Vec<bool> = (0..self.blocks.len()).map(|b| self.is_pure_abort(b)).collect();
            if !(0..self.blocks.len()).any(|b| self.guard_edge(b, &guards, &abort).is_some()) {
                break;
            }
            let tree = self.dominator_tree();
            if !self.is_reducible_cfg(&tree) {
                break;
            }
            let mut loops = self.collect_natural_loops(&tree);
            loops.sort_by_key(|lp| (lp.size, lp.header));
            let edges: Vec<GuardEdge> =
                tree.order.iter().filter_map(|&b| self.guard_edge(b, &guards, &abort)).collect();
            let cut: HashSet<(usize, usize)> = edges.iter().map(|e| (e.block, e.abort)).collect();
            let owner = |e: &GuardEdge| loops.iter().position(|lp| lp.in_loop[e.block] && lp.in_loop[e.stay]);
            let picked = loops.iter().enumerate().filter(|(_, lp)| !skipped.contains(&lp.header)).find_map(|(at, _)| {
                let owned: Vec<GuardEdge> = edges.iter().filter(|e| owner(e) == Some(at)).copied().collect();
                (!owned.is_empty()).then_some((at, owned))
            });
            let Some((at, owned)) = picked else {
                break;
            };
            if self.break_guarded_loop(&tree, &loops, &loops[at], &owned, &cut, &abort) {
                changed = true;
            } else {
                skipped.insert(loops[at].header);
            }
        }
        changed
    }

    fn is_pure_abort(&self, b: usize) -> bool {
        let blk = &self.blocks[b];
        if !blk.phis.is_empty() || !matches!(blk.term, Some(Term::Ret)) {
            return false;
        }
        match *blk.body.as_slice() {
            [] => true,
            [id] => self.call_args(V::Inst(id), "dx.op.discard").is_some_and(|args| {
                matches!(args, &[op, kill] if self.int_k(op) == Some((32, 82)) && self.int_k(kill) == Some((1, 1)))
            }),
            _ => false,
        }
    }

    fn guard_edge(&self, b: usize, guards: &HashSet<u32>, abort: &[bool]) -> Option<GuardEdge> {
        let Some(Term::CondBr(cond @ V::Inst(cid), t, f)) = self.blocks[b].term else {
            return None;
        };
        if !guards.contains(&cid) {
            return None;
        }
        match (abort[t], abort[f]) {
            (true, false) => Some(GuardEdge { block: b, cond, abort: t, stay: f, abort_taken: true }),
            (false, true) => Some(GuardEdge { block: b, cond, abort: f, stay: t, abort_taken: false }),
            _ => None,
        }
    }

    fn break_guarded_loop(
        &mut self,
        tree: &Tree,
        loops: &[BoundedLoop],
        lp: &BoundedLoop,
        owned: &[GuardEdge],
        cut: &HashSet<(usize, usize)>,
        abort: &[bool],
    ) -> bool {
        let mut exits: Vec<usize> = Vec::new();
        for &u in tree.order.iter().filter(|&&u| lp.in_loop[u]) {
            for &s in successors(self.blocks[u].term).iter() {
                if !lp.in_loop[s] && !cut.contains(&(u, s)) && !exits.contains(&s) {
                    exits.push(s);
                }
            }
        }
        exits.sort_by_key(|&s| tree.rpo[s]);
        let Some(&first) = exits.first() else {
            return false;
        };
        let target = if exits.len() == 1 {
            first
        } else {
            let ipdom = self.post_dominators_without(tree, cut);
            common_post_dominator(&ipdom, &exits)
                .filter(|&m| !lp.in_loop[m] && !abort[m])
                .or_else(|| exits.iter().copied().find(|&s| !abort[s]))
                .unwrap_or(first)
        };
        if owned.iter().any(|e| e.abort == target)
            || tree.dominates(target, lp.header)
            || loops.iter().any(|o| o.in_loop[target] && target != o.header && !o.in_loop[lp.header])
        {
            return false;
        }

        let saved: Vec<(usize, Option<Term>)> = owned.iter().map(|e| (e.block, self.blocks[e.block].term)).collect();
        let t_break = self.new_block();
        self.terminate(t_break, Term::Br(target));
        for e in owned {
            let term = if e.abort_taken {
                Term::CondBr(e.cond, t_break, e.stay)
            } else {
                Term::CondBr(e.cond, e.stay, t_break)
            };
            self.blocks[e.block].term = Some(term);
        }
        let after = self.dominator_tree();
        let def_block = self.build_def_block();
        let broken = self.broken_uses(tree, &after, &def_block);
        let fallbacks: Vec<(u32, Option<V>)> = self.blocks[target]
            .phis
            .iter()
            .map(|&pid| (pid, self.exit_fallback(pid, lp, &exits, &after, &def_block, t_break)))
            .collect();
        let repairable = broken.iter().all(|&(d, site)| {
            after.dominates(target, self.site_block(site, &def_block)) && self.zero_kind(self.insts[d as usize].ty)
        });
        let phis_ok = fallbacks.iter().all(|&(pid, v)| v.is_some() || self.zero_kind(self.insts[pid as usize].ty));
        if !repairable || !phis_ok {
            for (b, term) in saved {
                self.blocks[b].term = term;
            }
            self.blocks.pop();
            return false;
        }

        for (pid, fallback) in fallbacks {
            let v = fallback.unwrap_or_else(|| self.zero_of(self.insts[pid as usize].ty));
            if let Op::Phi(incoming) = &mut self.insts[pid as usize].op {
                incoming.push((v, t_break));
            }
        }
        let mut defs: Vec<u32> = broken.iter().map(|&(d, _)| d).collect();
        defs.sort_unstable();
        defs.dedup();
        for d in defs {
            let ty = self.insts[d as usize].ty;
            let zero = self.zero_of(ty);
            let repair = self.phi(target, ty);
            let db = def_block[d as usize];
            let incoming = after.preds[target]
                .iter()
                .map(|&q| {
                    let v = if q != t_break && after.dominates(db, q) {
                        V::Inst(d)
                    } else if q != t_break && after.dominates(target, q) {
                        repair
                    } else {
                        zero
                    };
                    (v, q)
                })
                .collect();
            self.set_phi(repair, incoming);
            for &(_, site) in broken.iter().filter(|&&(bd, _)| bd == d) {
                self.rewrite_use(site, V::Inst(d), repair);
            }
        }
        true
    }

    fn post_dominators_without(&self, tree: &Tree, cut: &HashSet<(usize, usize)>) -> Vec<usize> {
        let exit = self.blocks.len();
        let mut reverse = vec![Vec::new(); exit + 1];
        let mut forward = vec![Vec::new(); exit + 1];
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter().filter(|&&s| !cut.contains(&(b, s))) {
                reverse[s].push(b);
                forward[b].push(s);
            }
            if forward[b].is_empty() {
                reverse[exit].push(b);
                forward[b].push(exit);
            }
        }
        let mut seen = vec![false; exit + 1];
        let mut order = reverse_postorder(&reverse, exit, &mut seen);
        let stuck: Vec<usize> = tree.order.iter().copied().filter(|&b| !seen[b]).collect();
        if !stuck.is_empty() {
            for b in stuck {
                reverse[exit].push(b);
                forward[b].push(exit);
            }
            seen.fill(false);
            order = reverse_postorder(&reverse, exit, &mut seen);
        }
        immediate_dominators(&order, &forward)
    }

    fn broken_uses(&self, before: &Tree, after: &Tree, def_block: &[usize]) -> Vec<(u32, Site)> {
        let mut broken = Vec::new();
        let mut check = |v: V, at: usize, site: Site| {
            let V::Inst(d) = v else { return };
            let db = def_block[d as usize];
            if db != usize::MAX && before.dominates(db, at) && !after.dominates(db, at) {
                broken.push((d, site));
            }
        };
        for &b in &after.order {
            let blk = &self.blocks[b];
            for &id in &blk.phis {
                if let Op::Phi(incoming) = &self.insts[id as usize].op {
                    for &(v, q) in incoming {
                        check(v, q, Site::Incoming(id, q));
                    }
                }
            }
            for &id in &blk.body {
                for_each_operand(&self.insts[id as usize].op, |v| check(v, b, Site::Inst(id)));
            }
            if let Some(Term::CondBr(c, _, _)) = blk.term {
                check(c, b, Site::Cond(b));
            }
        }
        broken
    }

    fn site_block(&self, site: Site, def_block: &[usize]) -> usize {
        match site {
            Site::Inst(id) => def_block[id as usize],
            Site::Incoming(_, q) | Site::Cond(q) => q,
        }
    }

    fn rewrite_use(&mut self, site: Site, old: V, new: V) {
        match site {
            Site::Inst(id) => map_operands(&mut self.insts[id as usize].op, |v| {
                if *v == old {
                    *v = new;
                }
            }),
            Site::Incoming(phi, q) => {
                if let Op::Phi(incoming) = &mut self.insts[phi as usize].op {
                    for (v, from) in incoming.iter_mut() {
                        if *from == q && *v == old {
                            *v = new;
                        }
                    }
                }
            }
            Site::Cond(b) => {
                if let Some(Term::CondBr(c, _, _)) = &mut self.blocks[b].term
                    && *c == old
                {
                    *c = new;
                }
            }
        }
    }

    fn exit_fallback(
        &self,
        pid: u32,
        lp: &BoundedLoop,
        exits: &[usize],
        after: &Tree,
        def_block: &[usize],
        t_break: usize,
    ) -> Option<V> {
        let Op::Phi(incoming) = &self.insts[pid as usize].op else {
            return None;
        };
        let usable = |v: V| match v {
            V::Inst(d) => {
                let db = def_block[d as usize];
                db != usize::MAX && after.dominates(db, t_break)
            }
            V::Const(i) => !matches!(self.consts[i as usize].1, Const::Undef),
            _ => true,
        };
        let from_loop = |q: usize| lp.in_loop[q] || exits.contains(&q);
        incoming
            .iter()
            .find(|&&(v, q)| from_loop(q) && usable(v))
            .or_else(|| incoming.iter().find(|&&(v, _)| usable(v)))
            .map(|&(v, _)| v)
    }

    fn zero_kind(&self, ty: Ty) -> bool {
        matches!(self.types[ty.0 as usize], TypeDef::Int(_) | TypeDef::Float | TypeDef::Half)
    }

    fn zero_of(&mut self, ty: Ty) -> V {
        let zero = match self.types[ty.0 as usize] {
            TypeDef::Float => Const::Float(0),
            TypeDef::Half => Const::Half(0),
            _ => Const::Int(0),
        };
        self.constant(ty, zero)
    }
}

fn common_post_dominator(ipdom: &[usize], blocks: &[usize]) -> Option<usize> {
    let exit = ipdom.len() - 1;
    let climb = |mut x: usize, on: &[bool]| -> Option<usize> {
        loop {
            if on[x] {
                return Some(x);
            }
            let up = ipdom[x];
            if up == usize::MAX || up == x {
                return None;
            }
            x = up;
        }
    };
    let mut common = *blocks.first()?;
    for &b in &blocks[1..] {
        let mut on = vec![false; ipdom.len()];
        let mut x = common;
        loop {
            on[x] = true;
            let up = ipdom[x];
            if up == usize::MAX || up == x {
                break;
            }
            x = up;
        }
        common = climb(b, &on)?;
    }
    (common != exit).then_some(common)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::Shader;

    fn guard(m: &mut Module, block: usize, count: V, limit: u32) -> V {
        let one = m.i32(1);
        let next = m.bin(block, Bin::Add, count, one);
        let cap = m.i32(limit);
        let ok = m.cmp(block, pred::IULT, next, cap);
        m.mark_loop_limit_guard(ok);
        next
    }

    fn guard_cond(m: &Module, block: usize) -> V {
        let Some(Term::CondBr(c, _, _)) = m.blocks[block].term else { panic!("guard latch") };
        c
    }

    fn other_arm(m: &Module, block: usize, stay: usize) -> usize {
        let Some(Term::CondBr(_, t, f)) = m.blocks[block].term else { panic!("conditional") };
        assert!(t == stay || f == stay);
        if t == stay { f } else { t }
    }

    fn discard_abort(s: &mut Shader) -> usize {
        let abort = s.m.new_block();
        let kill = s.m.bool(true);
        s.op(abort, "discard", Attr::NoUnwind, s.t.void, 82, &[kill]);
        s.m.terminate(abort, Term::Ret);
        abort
    }

    fn reached(m: &Module, b: usize) -> bool {
        m.dominator_tree().order.contains(&b)
    }

    #[test]
    fn breaks_unfoldable_single_exit_ps_discard_abort_to_merge() {
        let mut s = Shader::new(true);
        s.m.set_pixel(true);
        let entry = s.entry;
        let abort = discard_abort(&mut s);
        let m = &mut s.m;
        let [head, split, l1, l2, merge] = std::array::from_fn(|_| m.new_block());
        let ty = m.int(32);
        let z = m.i32(0);
        let seven = m.i32(7);
        let three = m.i32(3);
        m.terminate(entry, Term::Br(head));
        let w = m.phi(head, ty);
        let done = m.cmp(head, pred::IUGE, w, seven);
        m.terminate(head, Term::CondBr(done, merge, split));
        let pick = m.cmp(split, pred::EQ, w, three);
        m.terminate(split, Term::CondBr(pick, l1, l2));
        let t1 = guard(m, l1, w, 128);
        let ok1 = V::Inst(m.loop_limit_guards[0]);
        m.terminate(l1, Term::CondBr(ok1, head, abort));
        let t2 = guard(m, l2, w, 128);
        let ok2 = V::Inst(m.loop_limit_guards[1]);
        m.terminate(l2, Term::CondBr(ok2, head, abort));
        m.set_phi(w, vec![(z, entry), (t1, l1), (t2, l2)]);
        m.terminate(merge, Term::Ret);
        m.verify().expect("valid before");

        assert!(m.break_loop_guard_aborts());
        m.verify().expect("valid after");
        let t_break = other_arm(m, l1, head);
        assert_eq!(other_arm(m, l2, head), t_break);
        assert!(matches!(m.blocks[t_break].term, Some(Term::Br(to)) if to == merge));
        assert!(!reached(m, abort));
        assert_eq!(m.loop_limit_guards.len(), 2);
        assert!(!m.break_loop_guard_aborts());
    }

    #[test]
    fn breaks_multi_exit_unfoldable_loop_to_cpdom_and_updates_phi() {
        let mut m = Module::default();
        let [entry, head, body, latch, x1, x2, join, abort] = std::array::from_fn(|_| m.new_block());
        let ty = m.int(32);
        let z = m.i32(0);
        let [four, five, seven, nine] = [4, 5, 7, 9].map(|k| m.i32(k));
        m.terminate(entry, Term::Br(head));
        let w = m.phi(head, ty);
        let hv = m.bin(head, Bin::Add, w, five);
        let c1 = m.cmp(head, pred::IUGE, w, nine);
        m.terminate(head, Term::CondBr(c1, x1, body));
        let c2 = m.cmp(body, pred::EQ, w, four);
        m.terminate(body, Term::CondBr(c2, x2, latch));
        let t = guard(&mut m, latch, w, 4096);
        let ok = V::Inst(m.loop_limit_guards[0]);
        m.terminate(latch, Term::CondBr(ok, head, abort));
        m.set_phi(w, vec![(z, entry), (t, latch)]);
        m.terminate(x1, Term::Br(join));
        let v2 = m.bin(x2, Bin::Add, w, seven);
        m.terminate(x2, Term::Br(join));
        let p = m.phi(join, ty);
        m.set_phi(p, vec![(v2, x2), (hv, x1)]);
        m.terminate(join, Term::Ret);
        m.terminate(abort, Term::Ret);
        m.verify().expect("valid before");

        assert!(m.break_loop_guard_aborts());
        m.verify().expect("valid after");
        let t_break = other_arm(&m, latch, head);
        assert!(matches!(m.blocks[t_break].term, Some(Term::Br(to)) if to == join));
        let V::Inst(pid) = p else { unreachable!() };
        let Op::Phi(incoming) = &m.insts[pid as usize].op else { panic!("phi") };
        assert!(incoming.contains(&(hv, t_break)), "{incoming:?}");
        assert!(!reached(&m, abort));
    }

    #[test]
    fn repairs_non_dominating_ssa_def_used_after_loop_exit() {
        let mut m = Module::default();
        let [entry, head, test, l1, l2, out, abort] = std::array::from_fn(|_| m.new_block());
        let ty = m.int(32);
        let z = m.i32(0);
        let [two, eleven, twenty] = [2, 11, 20].map(|k| m.i32(k));
        m.terminate(entry, Term::Br(head));
        let w = m.phi(head, ty);
        let side = m.cmp(head, pred::EQ, w, two);
        m.terminate(head, Term::CondBr(side, l2, test));
        let e = m.bin(test, Bin::Add, w, eleven);
        let c = m.cmp(test, pred::IUGE, e, twenty);
        m.terminate(test, Term::CondBr(c, out, l1));
        let t1 = guard(&mut m, l1, w, 4096);
        let ok1 = V::Inst(m.loop_limit_guards[0]);
        m.terminate(l1, Term::CondBr(ok1, head, abort));
        let t2 = guard(&mut m, l2, w, 4096);
        let ok2 = V::Inst(m.loop_limit_guards[1]);
        m.terminate(l2, Term::CondBr(ok2, head, abort));
        m.set_phi(w, vec![(z, entry), (t1, l1), (t2, l2)]);
        let r = m.bin(out, Bin::Mul, e, e);
        m.terminate(out, Term::Ret);
        m.terminate(abort, Term::Ret);
        m.verify().expect("valid before");

        assert!(m.break_loop_guard_aborts());
        m.verify().expect("valid after");
        let t_break = other_arm(&m, l2, head);
        assert_eq!(other_arm(&m, l1, head), t_break);
        assert_eq!(m.blocks[out].phis.len(), 1);
        let repair = V::Inst(m.blocks[out].phis[0]);
        let Op::Phi(incoming) = &m.insts[m.blocks[out].phis[0] as usize].op else { panic!("phi") };
        assert!(incoming.contains(&(e, test)) && incoming.contains(&(z, t_break)), "{incoming:?}");
        let V::Inst(rid) = r else { unreachable!() };
        assert!(matches!(m.insts[rid as usize].op, Op::Bin(Bin::Mul, a, b, _) if a == repair && b == repair));
    }

    #[test]
    fn nested_unfoldable_loops_break_inner_to_outer_and_outer_to_post() {
        let mut m = Module::default();
        let [entry, oh, ih, il, after_inner, ol, post, abort] = std::array::from_fn(|_| m.new_block());
        let ty = m.int(32);
        let z = m.i32(0);
        let [five, six] = [5, 6].map(|k| m.i32(k));
        m.terminate(entry, Term::Br(oh));
        let ow = m.phi(oh, ty);
        let oc = m.cmp(oh, pred::IUGE, ow, five);
        m.terminate(oh, Term::CondBr(oc, post, ih));
        let iw = m.phi(ih, ty);
        let ic = m.cmp(ih, pred::IUGE, iw, six);
        m.terminate(ih, Term::CondBr(ic, after_inner, il));
        let it = guard(&mut m, il, iw, 4096);
        let iok = V::Inst(m.loop_limit_guards[0]);
        m.terminate(il, Term::CondBr(iok, ih, abort));
        m.set_phi(iw, vec![(z, oh), (it, il)]);
        m.terminate(after_inner, Term::Br(ol));
        let ot = guard(&mut m, ol, ow, 4096);
        let ook = V::Inst(m.loop_limit_guards[1]);
        m.terminate(ol, Term::CondBr(ook, oh, abort));
        m.set_phi(ow, vec![(z, entry), (ot, ol)]);
        m.terminate(post, Term::Ret);
        m.terminate(abort, Term::Ret);
        m.verify().expect("valid before");

        assert!(m.break_loop_guard_aborts());
        m.verify().expect("valid after");
        let inner_break = other_arm(&m, il, ih);
        let outer_break = other_arm(&m, ol, oh);
        assert!(matches!(m.blocks[inner_break].term, Some(Term::Br(to)) if to == after_inner));
        assert!(matches!(m.blocks[outer_break].term, Some(Term::Br(to)) if to == post));
        assert!(!reached(&m, abort));
    }

    #[test]
    fn preserves_real_shader_discard_sharing_abort_block() {
        let mut s = Shader::new(true);
        s.m.set_pixel(true);
        let entry = s.entry;
        let abort = discard_abort(&mut s);
        let m = &mut s.m;
        let [head, test, latch, merge] = std::array::from_fn(|_| m.new_block());
        let ty = m.int(32);
        let z = m.i32(0);
        let [three, nine] = [3, 9].map(|k| m.i32(k));
        m.terminate(entry, Term::Br(head));
        let w = m.phi(head, ty);
        let kill = m.cmp(head, pred::EQ, w, three);
        m.terminate(head, Term::CondBr(kill, abort, test));
        let c = m.cmp(test, pred::IUGE, w, nine);
        m.terminate(test, Term::CondBr(c, merge, latch));
        let t = guard(m, latch, w, 128);
        let ok = V::Inst(m.loop_limit_guards[0]);
        m.terminate(latch, Term::CondBr(ok, head, abort));
        m.set_phi(w, vec![(z, entry), (t, latch)]);
        m.terminate(merge, Term::Ret);
        m.verify().expect("valid before");

        assert!(m.break_loop_guard_aborts());
        m.verify().expect("valid after");
        assert!(matches!(m.blocks[head].term, Some(Term::CondBr(k, a, b)) if k == kill && a == abort && b == test));
        let t_break = other_arm(m, latch, head);
        assert_ne!(t_break, abort);
        assert!(matches!(m.blocks[t_break].term, Some(Term::Br(to)) if to == merge));
        assert!(reached(m, abort));
        assert_eq!(guard_cond(m, latch), ok);
    }

    #[test]
    fn infinite_loop_with_zero_natural_exits_fails_closed() {
        let mut m = Module::default();
        let [entry, head, abort] = std::array::from_fn(|_| m.new_block());
        let ty = m.int(32);
        let z = m.i32(0);
        m.terminate(entry, Term::Br(head));
        let w = m.phi(head, ty);
        let t = guard(&mut m, head, w, 4096);
        let ok = V::Inst(m.loop_limit_guards[0]);
        m.terminate(head, Term::CondBr(ok, head, abort));
        m.set_phi(w, vec![(z, entry), (t, head)]);
        m.terminate(abort, Term::Ret);
        m.verify().expect("valid before");
        let blocks = m.blocks.len();

        assert!(!m.break_loop_guard_aborts());
        m.verify().expect("valid after");
        assert_eq!(m.blocks.len(), blocks);
        assert!(matches!(m.blocks[head].term, Some(Term::CondBr(c, s, a)) if c == ok && s == head && a == abort));
    }
}
