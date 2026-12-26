use super::{MdDef, Module, Op, Term, Tree, V, pressure};

impl Module {
    pub(super) fn fold_phi_forwarders(&mut self) -> bool {
        let n = self.blocks.len();
        if n < 3 {
            return false;
        }
        let mut changed = false;
        loop {
            let tree = self.dominator_tree();
            let loops = pressure::natural_loops(&tree);
            let mut uses = self.operand_use_counts();
            for md in &self.mds {
                if let MdDef::Value(_, V::Inst(id)) = md {
                    uses[*id as usize] += 1;
                }
            }
            let mut stale = vec![false; n];
            let mut folded = false;
            for &forwarder in &tree.order {
                let Some(join) = self.phi_forwarder_join(forwarder, &tree, &loops, &uses) else {
                    continue;
                };
                let preds = &tree.preds[forwarder];
                if stale[forwarder] || stale[join] || preds.iter().any(|&p| stale[p]) {
                    continue;
                }
                self.fold_phi_forwarder(forwarder, join, preds);
                for &b in preds.iter().chain(&[forwarder, join]) {
                    stale[b] = true;
                }
                folded = true;
            }
            if !folded {
                return changed;
            }
            changed = true;
        }
    }

    fn phi_forwarder_join(
        &self,
        forwarder: usize,
        tree: &Tree,
        loops: &[Vec<bool>],
        uses: &[u32],
    ) -> Option<usize> {
        let block = &self.blocks[forwarder];
        let Some(Term::Br(join)) = block.term else {
            return None;
        };
        let preds = &tree.preds[forwarder];
        if forwarder == 0
            || join == 0
            || join == forwarder
            || block.phis.is_empty()
            || !block.body.is_empty()
            || preds.is_empty()
        {
            return None;
        }
        let repeated = preds
            .iter()
            .enumerate()
            .any(|(k, p)| preds[..k].contains(p));
        let shared = preds.iter().any(|p| tree.preds[join].contains(p));
        let reshapes_loop = loops.iter().any(|body| {
            body[join] != body[forwarder] || preds.iter().any(|&p| body[p] != body[forwarder])
        });
        if repeated || shared || reshapes_loop || tree.dominates(join, forwarder) {
            return None;
        }
        let joins = &self.blocks[join].phis;
        let operands_before = block.phis.len() * preds.len() + joins.len();
        let operands_after = joins.len() * preds.len();
        if operands_after > operands_before {
            return None;
        }
        let mut forwarded = vec![0u32; block.phis.len()];
        for &q in joins {
            let Op::Phi(incoming) = &self.insts[q as usize].op else {
                return None;
            };
            let mut through = incoming.iter().filter(|&&(_, from)| from == forwarder);
            let (Some(&(v, _)), None) = (through.next(), through.next()) else {
                return None;
            };
            if let V::Inst(id) = v
                && let Some(k) = block.phis.iter().position(|&x| x == id)
            {
                forwarded[k] += 1;
            }
        }
        let foldable = block.phis.iter().zip(&forwarded).all(|(&x, &count)| {
            let Op::Phi(incoming) = &self.insts[x as usize].op else {
                return false;
            };
            uses[x as usize] == count
                && incoming.len() == preds.len()
                && preds
                    .iter()
                    .all(|p| incoming.iter().any(|(_, from)| from == p))
                && !incoming
                    .iter()
                    .any(|&(v, _)| matches!(v, V::Inst(id) if block.phis.contains(&id)))
        });
        foldable.then_some(join)
    }

    fn fold_phi_forwarder(&mut self, forwarder: usize, join: usize, preds: &[usize]) {
        let folded = std::mem::take(&mut self.blocks[forwarder]);
        for n in 0..self.blocks[join].phis.len() {
            let q = self.blocks[join].phis[n] as usize;
            let Op::Phi(incoming) = &self.insts[q].op else {
                unreachable!("phi_forwarder_join checked the join's phis")
            };
            let at = incoming
                .iter()
                .position(|&(_, from)| from == forwarder)
                .expect("phi_forwarder_join checked the edge");
            let arriving = match incoming[at].0 {
                V::Inst(id) if folded.phis.contains(&id) => match &self.insts[id as usize].op {
                    Op::Phi(through) => through.clone(),
                    _ => unreachable!("phi_forwarder_join checked the forwarder's phis"),
                },
                v => preds.iter().map(|&p| (v, p)).collect(),
            };
            if let Op::Phi(incoming) = &mut self.insts[q].op {
                incoming.splice(at..=at, arriving);
            }
        }
        let retarget = |b: usize| if b == forwarder { join } else { b };
        for &p in preds {
            self.blocks[p].term = match self.blocks[p].term {
                Some(Term::Br(b)) => Some(Term::Br(retarget(b))),
                Some(Term::CondBr(c, a, b)) => Some(Term::CondBr(c, retarget(a), retarget(b))),
                other => other,
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::run;
    use super::super::{ALL, Attr, Bin, pred};
    use super::*;

    struct Lab {
        m: Module,
        entry: usize,
        input: V,
        store: V,
    }

    fn lab() -> Lab {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let store = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let entry = m.new_block();
        Lab {
            m,
            entry,
            input,
            store,
        }
    }

    impl Lab {
        fn read(&mut self, block: usize, slot: u32) -> V {
            let (slot, zero) = (self.m.i32(slot), self.m.i32(0));
            self.m.call(block, self.input, vec![slot, zero])
        }

        fn emit(&mut self, block: usize, slot: u32, v: V) {
            let slot = self.m.i32(slot);
            self.m.call(block, self.store, vec![slot, v]);
        }

        fn plus(&mut self, block: usize, v: V, k: u32) -> V {
            let k = self.m.i32(k);
            self.m.bin(block, Bin::Add, v, k)
        }

        fn bit(&mut self, block: usize, v: V, bit: u32) -> V {
            let (mask, zero) = (self.m.i32(1 << bit), self.m.i32(0));
            let masked = self.m.bin(block, Bin::And, v, mask);
            self.m.cmp(block, pred::NE, masked, zero)
        }

        fn below(&mut self, block: usize, v: V, limit: u32) -> V {
            let limit = self.m.i32(limit);
            self.m.cmp(block, pred::IULT, v, limit)
        }

        fn join(&mut self, block: usize, incoming: Vec<(V, usize)>) -> V {
            let i32t = self.m.int(32);
            let phi = self.m.phi(block, i32t);
            self.m.set_phi(phi, incoming);
            phi
        }
    }

    fn cases() -> Vec<Vec<u32>> {
        (0..16u32)
            .map(|n| vec![n, n.rotate_left(3) ^ 5, 7 * n + 1, n ^ 0xA5])
            .collect()
    }

    fn traces(m: &Module) -> Vec<Vec<(String, Vec<u64>)>> {
        cases().iter().map(|inputs| run(m, inputs)).collect()
    }

    fn incoming(m: &Module, phi: V) -> Vec<(V, usize)> {
        let V::Inst(id) = phi else { panic!("a phi") };
        let Op::Phi(incoming) = &m.insts[id as usize].op else {
            panic!("a phi")
        };
        let mut incoming = incoming.clone();
        incoming.sort_by_key(|&(_, from)| from);
        incoming
    }

    fn phi_operands(m: &Module) -> (usize, usize) {
        let phis = m.blocks.iter().flat_map(|b| &b.phis);
        phis.fold((0, 0), |(count, operands), &p| {
            match &m.insts[p as usize].op {
                Op::Phi(incoming) => (count + 1, operands + incoming.len()),
                _ => (count, operands),
            }
        })
    }

    struct Diamond {
        lab: Lab,
        a: V,
        left: usize,
        right: usize,
        side: usize,
        forwarder: usize,
        join: usize,
        l: V,
        r: V,
        s: V,
        e: V,
    }

    fn diamond_behind_a_forwarder() -> Diamond {
        let mut lab = lab();
        let entry = lab.entry;
        let [split, left, right, forwarder, side, join] =
            std::array::from_fn(|_| lab.m.new_block());
        let a = lab.read(entry, 0);
        let c = lab.read(entry, 2);
        let take_split = lab.bit(entry, a, 0);
        lab.m
            .terminate(entry, Term::CondBr(take_split, split, side));
        let take_left = lab.bit(split, a, 1);
        lab.m.terminate(split, Term::CondBr(take_left, left, right));
        let l = lab.plus(left, a, 1);
        lab.emit(left, 5, l);
        lab.m.terminate(left, Term::Br(forwarder));
        let r = lab.plus(right, a, 2);
        lab.emit(right, 6, r);
        lab.m.terminate(right, Term::Br(forwarder));
        let e = lab.join(forwarder, vec![(l, left), (r, right)]);
        lab.m.terminate(forwarder, Term::Br(join));
        let s = lab.plus(side, c, 3);
        lab.emit(side, 7, s);
        lab.m.terminate(side, Term::Br(join));
        Diamond {
            lab,
            a,
            left,
            right,
            side,
            forwarder,
            join,
            l,
            r,
            s,
            e,
        }
    }

    #[test]
    fn a_forwarder_folds_into_the_join_it_feeds() {
        let Diamond {
            mut lab,
            left,
            right,
            side,
            forwarder,
            join,
            l,
            r,
            s,
            e,
            ..
        } = diamond_behind_a_forwarder();
        let q = lab.join(join, vec![(e, forwarder), (s, side)]);
        lab.emit(join, 0, q);
        lab.m.terminate(join, Term::Ret);
        let expected = traces(&lab.m);

        assert!(lab.m.fold_phi_forwarders());
        assert_eq!(incoming(&lab.m, q), vec![(l, left), (r, right), (s, side)]);
        for leaf in [left, right] {
            assert!(matches!(lab.m.blocks[leaf].term, Some(Term::Br(to)) if to == join));
        }
        assert!(lab.m.blocks[forwarder].term.is_none() && lab.m.blocks[forwarder].phis.is_empty());
        assert_eq!(phi_operands(&lab.m), (1, 3));
        assert_eq!(traces(&lab.m), expected);
        lab.m.verify().expect("valid after the fold");
        assert!(!lab.m.fold_phi_forwarders());
    }

    #[test]
    fn values_that_only_pass_the_forwarder_reach_every_edge() {
        let Diamond {
            mut lab,
            a,
            left,
            right,
            side,
            forwarder,
            join,
            l,
            r,
            s,
            e,
        } = diamond_behind_a_forwarder();
        let seven = lab.m.i32(7);
        let q = lab.join(join, vec![(e, forwarder), (s, side)]);
        let passed = lab.join(join, vec![(a, forwarder), (seven, side)]);
        lab.emit(join, 0, q);
        lab.emit(join, 1, passed);
        lab.m.terminate(join, Term::Ret);
        let expected = traces(&lab.m);
        let before = phi_operands(&lab.m);

        assert!(lab.m.fold_phi_forwarders());
        assert_eq!(incoming(&lab.m, q), vec![(l, left), (r, right), (s, side)]);
        assert_eq!(
            incoming(&lab.m, passed),
            vec![(a, left), (a, right), (seven, side)]
        );
        assert_eq!(traces(&lab.m), expected);
        let after = phi_operands(&lab.m);
        assert!(
            after.0 < before.0 && after.1 <= before.1,
            "{before:?} -> {after:?}"
        );
        lab.m.verify().expect("valid after the fold");
    }

    #[test]
    fn a_fold_that_would_add_phi_operands_is_left_alone() {
        let Diamond {
            mut lab,
            a,
            side,
            forwarder,
            join,
            s,
            e,
            ..
        } = diamond_behind_a_forwarder();
        let (seven, nine) = (lab.m.i32(7), lab.m.i32(9));
        let q = lab.join(join, vec![(e, forwarder), (s, side)]);
        let first = lab.join(join, vec![(a, forwarder), (seven, side)]);
        let second = lab.join(join, vec![(seven, forwarder), (nine, side)]);
        for (slot, v) in [q, first, second].into_iter().enumerate() {
            lab.emit(join, slot as u32, v);
        }
        lab.m.terminate(join, Term::Ret);

        assert!(!lab.m.fold_phi_forwarders());
        assert!(matches!(lab.m.blocks[forwarder].term, Some(Term::Br(to)) if to == join));
    }

    #[test]
    fn a_forwarder_read_outside_its_join_stays() {
        let Diamond {
            mut lab,
            side,
            forwarder,
            join,
            s,
            e,
            ..
        } = diamond_behind_a_forwarder();
        let q = lab.join(join, vec![(e, forwarder), (s, side)]);
        lab.emit(join, 0, q);
        lab.emit(join, 1, e);
        lab.m.terminate(join, Term::Ret);

        assert!(!lab.m.fold_phi_forwarders());
        assert_eq!(incoming(&lab.m, q), vec![(e, forwarder), (s, side)]);
    }

    #[test]
    fn a_predecessor_that_already_reaches_the_join_blocks_the_fold() {
        let Diamond {
            mut lab,
            a,
            left,
            side,
            forwarder,
            join,
            l,
            s,
            e,
            ..
        } = diamond_behind_a_forwarder();
        let skip = lab.bit(left, a, 2);
        lab.m.terminate(left, Term::CondBr(skip, join, forwarder));
        let q = lab.join(join, vec![(e, forwarder), (s, side), (l, left)]);
        lab.emit(join, 0, q);
        lab.m.terminate(join, Term::Ret);
        let expected = traces(&lab.m);

        assert!(!lab.m.fold_phi_forwarders());
        assert_eq!(traces(&lab.m), expected);
    }

    #[test]
    fn forwarders_in_a_chain_fold_one_after_another() {
        let mut lab = lab();
        let entry = lab.entry;
        let [second, third, a, b, c, d, inner, outer, join] =
            std::array::from_fn(|_| lab.m.new_block());
        let x = lab.read(entry, 0);
        let first_bit = lab.bit(entry, x, 0);
        lab.m.terminate(entry, Term::CondBr(first_bit, a, second));
        let second_bit = lab.bit(second, x, 1);
        lab.m.terminate(second, Term::CondBr(second_bit, b, third));
        let third_bit = lab.bit(third, x, 2);
        lab.m.terminate(third, Term::CondBr(third_bit, c, d));
        let leaves = [(a, inner), (b, inner), (c, outer), (d, join)];
        let values: Vec<V> = leaves
            .iter()
            .enumerate()
            .map(|(k, &(leaf, to))| {
                let v = lab.plus(leaf, x, 10 * (k as u32 + 1));
                lab.emit(leaf, 4 + k as u32, v);
                lab.m.terminate(leaf, Term::Br(to));
                v
            })
            .collect();
        let e1 = lab.join(inner, vec![(values[0], a), (values[1], b)]);
        lab.m.terminate(inner, Term::Br(outer));
        let e2 = lab.join(outer, vec![(e1, inner), (values[2], c)]);
        lab.m.terminate(outer, Term::Br(join));
        let q = lab.join(join, vec![(e2, outer), (values[3], d)]);
        lab.emit(join, 0, q);
        lab.m.terminate(join, Term::Ret);
        let expected = traces(&lab.m);

        assert!(lab.m.fold_phi_forwarders());
        assert_eq!(
            incoming(&lab.m, q),
            vec![
                (values[0], a),
                (values[1], b),
                (values[2], c),
                (values[3], d)
            ]
        );
        assert_eq!(phi_operands(&lab.m), (1, 4));
        assert_eq!(traces(&lab.m), expected);
        lab.m.verify().expect("valid after the folds");
    }

    #[test]
    fn latches_exits_and_preheaders_keep_their_blocks() {
        let mut lab = lab();
        let entry = lab.entry;
        let [pre_l, pre_r, pre, head, odd, even, latch, out, bypass, join] =
            std::array::from_fn(|_| lab.m.new_block());
        let a = lab.read(entry, 0);
        let b = lab.read(entry, 1);
        let enter = lab.bit(entry, a, 0);
        let pick = lab.bit(entry, b, 0);
        let fork = lab.m.new_block();
        lab.m.terminate(entry, Term::CondBr(enter, fork, bypass));
        lab.m.terminate(fork, Term::CondBr(pick, pre_l, pre_r));
        let x = lab.plus(pre_l, a, 1);
        lab.emit(pre_l, 8, x);
        lab.m.terminate(pre_l, Term::Br(pre));
        let y = lab.plus(pre_r, a, 2);
        lab.emit(pre_r, 9, y);
        lab.m.terminate(pre_r, Term::Br(pre));
        let start = lab.join(pre, vec![(x, pre_l), (y, pre_r)]);
        lab.m.terminate(pre, Term::Br(head));
        let i = lab.join(head, Vec::new());
        lab.emit(head, 0, i);
        let is_odd = lab.bit(head, i, 0);
        lab.m.terminate(head, Term::CondBr(is_odd, odd, even));
        let o = lab.plus(odd, i, 3);
        let odd_again = lab.below(odd, o, 40);
        lab.m.terminate(odd, Term::CondBr(odd_again, latch, out));
        let v = lab.plus(even, i, 1);
        let even_again = lab.below(even, v, 40);
        lab.m.terminate(even, Term::CondBr(even_again, latch, out));
        let next = lab.join(latch, vec![(o, odd), (v, even)]);
        lab.m.terminate(latch, Term::Br(head));
        lab.m.set_phi(i, vec![(start, pre), (next, latch)]);
        let last = lab.join(out, vec![(o, odd), (v, even)]);
        lab.m.terminate(out, Term::Br(join));
        let w = lab.plus(bypass, a, 9);
        lab.emit(bypass, 10, w);
        lab.m.terminate(bypass, Term::Br(join));
        let q = lab.join(join, vec![(last, out), (w, bypass)]);
        lab.emit(join, 1, q);
        lab.m.terminate(join, Term::Ret);
        let expected = traces(&lab.m);

        assert!(!lab.m.fold_phi_forwarders());
        for kept in [pre, latch, out] {
            assert!(lab.m.blocks[kept].term.is_some());
        }
        assert_eq!(traces(&lab.m), expected);
    }

    #[test]
    fn a_forwarder_inside_a_loop_keeps_values_that_swap_each_round() {
        let mut lab = lab();
        let entry = lab.entry;
        let [head, split, left, right, forwarder, side, join, exit] =
            std::array::from_fn(|_| lab.m.new_block());
        let a0 = lab.read(entry, 1);
        let b0 = lab.read(entry, 2);
        let zero = lab.m.i32(0);
        lab.m.terminate(entry, Term::Br(head));
        let i = lab.join(head, Vec::new());
        let a = lab.join(head, Vec::new());
        let b = lab.join(head, Vec::new());
        let mixes = lab.bit(head, i, 0);
        lab.m.terminate(head, Term::CondBr(mixes, split, side));
        let swaps = lab.bit(split, i, 1);
        lab.m.terminate(split, Term::CondBr(swaps, left, right));
        lab.emit(left, 8, i);
        lab.m.terminate(left, Term::Br(forwarder));
        lab.emit(right, 9, i);
        lab.m.terminate(right, Term::Br(forwarder));
        let e1 = lab.join(forwarder, vec![(b, left), (a, right)]);
        let e2 = lab.join(forwarder, vec![(a, left), (b, right)]);
        lab.m.terminate(forwarder, Term::Br(join));
        let s = lab.m.bin(side, Bin::Add, a, b);
        lab.emit(side, 10, s);
        lab.m.terminate(side, Term::Br(join));
        let q1 = lab.join(join, vec![(e1, forwarder), (s, side)]);
        let q2 = lab.join(join, vec![(e2, forwarder), (a, side)]);
        let next = lab.plus(join, i, 1);
        lab.emit(join, 0, q1);
        lab.emit(join, 1, q2);
        let again = lab.below(join, next, 9);
        lab.m.terminate(join, Term::CondBr(again, head, exit));
        lab.m.set_phi(i, vec![(zero, entry), (next, join)]);
        lab.m.set_phi(a, vec![(a0, entry), (q1, join)]);
        lab.m.set_phi(b, vec![(b0, entry), (q2, join)]);
        lab.m.terminate(exit, Term::Ret);
        let expected = traces(&lab.m);

        assert!(lab.m.fold_phi_forwarders());
        assert_eq!(incoming(&lab.m, q1), vec![(b, left), (a, right), (s, side)]);
        assert_eq!(incoming(&lab.m, q2), vec![(a, left), (b, right), (a, side)]);
        assert_eq!(traces(&lab.m), expected);
        lab.m.verify().expect("valid after the fold");
    }

    struct Stream {
        block: usize,
        values: Vec<V>,
    }

    fn random_merges(seed: u64) -> Module {
        let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut draw = move |below: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 11) % below
        };
        let mut lab = lab();
        let entry = lab.entry;
        let inputs: Vec<V> = (0..4).map(|slot| lab.read(entry, slot)).collect();
        let width = 1 + draw(3) as usize;
        let leaves = 3 + draw(5) as usize;
        let mut streams = Vec::new();
        let mut decide = entry;
        for leaf in 0..leaves {
            let block = lab.m.new_block();
            if leaf + 1 == leaves {
                lab.m.terminate(decide, Term::Br(block));
            } else {
                let next = lab.m.new_block();
                let taken = lab.bit(decide, inputs[draw(4) as usize], draw(4) as u32);
                lab.m.terminate(decide, Term::CondBr(taken, block, next));
                decide = next;
            }
            let values: Vec<V> = (0..width)
                .map(|_| lab.plus(block, inputs[draw(4) as usize], draw(100) as u32))
                .collect();
            lab.emit(block, 8 + leaf as u32, values[0]);
            streams.push(Stream { block, values });
        }
        while streams.len() > 1 {
            let merged = 2 + draw(streams.len().min(3) as u64 - 1) as usize;
            let arriving: Vec<Stream> = (0..merged)
                .map(|_| streams.remove(draw(streams.len() as u64) as usize))
                .collect();
            let block = lab.m.new_block();
            let mut values = Vec::new();
            for _ in 0..width {
                let incoming = arriving
                    .iter()
                    .map(|stream| {
                        let v = match draw(6) {
                            0 => lab.m.i32(draw(50) as u32),
                            1 => inputs[draw(4) as usize],
                            _ => stream.values[draw(width as u64) as usize],
                        };
                        (v, stream.block)
                    })
                    .collect();
                values.push(lab.join(block, incoming));
            }
            if draw(3) == 0 {
                values[0] = lab.plus(block, values[0], 1);
            }
            for stream in &arriving {
                lab.m.terminate(stream.block, Term::Br(block));
            }
            streams.insert(
                draw(streams.len() as u64 + 1) as usize,
                Stream { block, values },
            );
        }
        let last = streams.pop().expect("one stream left");
        for (slot, &v) in last.values.iter().enumerate() {
            lab.emit(last.block, slot as u32, v);
        }
        lab.m.terminate(last.block, Term::Ret);
        lab.m
    }

    #[test]
    fn random_merge_trees_store_the_same_after_folding() {
        let mut folded = 0;
        for seed in 1..=600u64 {
            let mut m = random_merges(seed);
            let expected = traces(&m);
            let before = phi_operands(&m);
            let changed = m.fold_phi_forwarders();
            let after = phi_operands(&m);
            assert_eq!(traces(&m), expected, "seed {seed}");
            m.verify()
                .unwrap_or_else(|fault| panic!("seed {seed}: {fault}"));
            assert!(
                after.0 <= before.0 && after.1 <= before.1,
                "seed {seed}: {before:?} -> {after:?}"
            );
            assert_eq!(changed, after.0 < before.0, "seed {seed}");
            assert!(!m.fold_phi_forwarders(), "seed {seed}");
            folded += before.0 - after.0;
        }
        assert!(folded > 300, "{folded} phis folded");
    }

    #[test]
    fn the_pipeline_folds_forwarders_unless_switched_off() {
        let build = || {
            let Diamond {
                mut lab,
                side,
                forwarder,
                join,
                s,
                e,
                ..
            } = diamond_behind_a_forwarder();
            let q = lab.join(join, vec![(e, forwarder), (s, side)]);
            lab.emit(join, 0, q);
            lab.m.terminate(join, Term::Ret);
            (lab.m, forwarder)
        };
        let (plain, _) = build();
        let expected = traces(&plain);
        for on in [true, false] {
            let (mut m, forwarder) = build();
            crate::emit::with_wavec_opt(on, || m.optimise(ALL));
            assert_eq!(m.blocks[forwarder].term.is_none(), on);
            assert_eq!(traces(&m), expected);
            m.write();
        }
    }
}
