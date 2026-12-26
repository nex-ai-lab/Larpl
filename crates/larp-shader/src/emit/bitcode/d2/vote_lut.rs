//! Fold uniform early exits in paired-lane integer switches. A true
//! WaveAllTrue implies its argument for *this* lane. A false result says
//! nothing about this lane, so the final path must always be correct.
use super::*;

struct Cascade {
    head: usize,
    // Predecessor of the join and the local condition required to exit.
    exits: Vec<(usize, Option<V>)>,
    keys: Vec<V>,
}

impl Module {
    fn vote_cascade(&self, tree: &Tree, join: usize) -> Option<Cascade> {
        let head = tree.idom[join];
        if head >= self.blocks.len() || head == join {
            return None;
        }
        let mut cur = head;
        let mut exits = Vec::new();
        let mut keys = Vec::new();
        let mut region = HashSet::default();
        loop {
            if !region.insert(cur) || cur == join || exits.len() > 64 {
                return None;
            }
            let blk = &self.blocks[cur];
            if cur != head && !blk.phis.is_empty() {
                return None;
            }
            for &i in &blk.body {
                if let Some((key, _, _)) = self.cmp_key_eq_ne(V::Inst(i))
                    && let V::Inst(k) = key
                    && matches!(self.insts[k as usize].op, Op::Select(..))
                    && self.blocks[head].body.contains(&k)
                    && !keys.contains(&key)
                {
                    keys.push(key);
                }
                if cur != head {
                    match &self.insts[i as usize].op {
                        Op::Cmp(..)
                        | Op::Select(..)
                        | Op::Bin(Bin::And | Bin::Or | Bin::Xor, ..) => {}
                        Op::Call(f, a)
                            if self.dx_name(*f) == "waveAllTrue"
                                && self.call_opcode(a) == Some(114) => {}
                        _ => return None,
                    }
                }
            }
            match blk.term? {
                Term::Br(to) if to == join => {
                    exits.push((cur, None));
                    break;
                }
                Term::CondBr(V::Inst(v), exit, next) => {
                    let Op::Call(f, args) = &self.insts[v as usize].op else {
                        return None;
                    };
                    let &[_, local] = args.as_slice() else {
                        return None;
                    };
                    if self.dx_name(*f) != "waveAllTrue"
                        || self.call_opcode(args) != Some(114)
                        || !blk.body.contains(&v)
                        || tree.preds[next] != [cur]
                    {
                        return None;
                    }
                    let pred = if exit == join {
                        cur
                    } else {
                        let e = &self.blocks[exit];
                        if !e.body.is_empty()
                            || !e.phis.is_empty()
                            || tree.preds[exit] != [cur]
                            || !matches!(e.term, Some(Term::Br(to)) if to == join)
                            || !region.insert(exit)
                        {
                            return None;
                        }
                        exit
                    };
                    exits.push((pred, Some(local)));
                    cur = next;
                }
                _ => return None,
            }
        }
        if keys.is_empty() || keys.len() > 4 || exits.len() != tree.preds[join].len() {
            return None;
        }
        // No definitions can escape except through the checked join phis.
        let removed: HashSet<_> = region
            .iter()
            .filter(|&&b| b != head)
            .flat_map(|&b| self.blocks[b].body.iter().copied())
            .collect();
        let escapes = |v| matches!(v, V::Inst(i) if removed.contains(&i));
        for &b in &tree.order {
            if region.contains(&b) {
                continue;
            }
            let blk = &self.blocks[b];
            let mut used = matches!(blk.term, Some(Term::CondBr(v,..)) if escapes(v));
            for &i in blk.body.iter().chain(blk.phis.iter().filter(|_| b != join)) {
                for_each_operand(&self.insts[i as usize].op, |v| used |= escapes(v));
            }
            if used {
                return None;
            }
        }
        Some(Cascade { head, exits, keys })
    }

    // Unknown values (including the other half of the pair) never justify
    // skipping an exit. Zero annihilates AND even with an unknown operand.
    fn vote_value(&self, v: V, memo: &mut HashMap<V, Option<u32>>, depth: u8) -> Option<u32> {
        if let Some(&val) = memo.get(&v) {
            return val;
        }
        if let Some((1 | 32, k)) = self.int_k(v) {
            return Some(k as u32);
        }
        let V::Inst(i) = v else { return None };
        let next = depth.checked_sub(1)?;
        let mut eval = |x| self.vote_value(x, memo, next);
        let val = match self.insts[i as usize].op {
            Op::Cmp(p @ (pred::NE | pred::EQ), a, b) => eval(a)
                .zip(eval(b))
                .map(|(x, y)| u32::from((x == y) == (p == pred::EQ))),
            Op::Select(c, t, f) => match eval(c) {
                Some(1) => eval(t),
                Some(0) => eval(f),
                _ => None,
            },
            Op::Bin(Bin::And, a, b, _) => match (eval(a), eval(b)) {
                (Some(0), _) | (_, Some(0)) => Some(0),
                (Some(x), Some(y)) => Some(x & y),
                _ => None,
            },
            Op::Bin(Bin::Xor, a, b, _) => eval(a).zip(eval(b)).map(|(x, y)| x ^ y),
            _ => None,
        };
        memo.insert(v, val);
        val
    }

    fn vote_table(&self, key: V, phi: u32, region: &Cascade) -> Option<Vec<u32>> {
        let V::Inst(k) = key else { return None };
        let Op::Select(V::Inst(active), V::Inst(raw), zero) = self.insts[k as usize].op else {
            return None;
        };
        let Op::Bin(Bin::And, a, b, _) = self.insts[active as usize].op else {
            return None;
        };
        let Op::Bin(Bin::And, x, y, _) = self.insts[raw as usize].op else {
            return None;
        };
        let (_, mask) = self.int_k(x).or_else(|| self.int_k(y))?;
        if !(7..64).contains(&mask)
            || !(mask + 1).is_power_of_two()
            || self.int_k(zero) != Some((32, 0))
            || a == b
            || !matches!((a, b), (V::Inst(_), V::Inst(_)))
        {
            return None;
        }
        let Op::Phi(ref inc) = self.insts[phi as usize].op else {
            return None;
        };
        let paths = region
            .exits
            .iter()
            .map(|&(p, c)| {
                inc.iter()
                    .find(|&&(_, from)| from == p)
                    .map(|&(v, _)| (c, v))
            })
            .collect::<Option<Vec<_>>>()?;
        let mut table = vec![0; mask as usize + 1];
        let mut memo = HashMap::default();
        // Build the table with both enables set. Each other enable pair
        // selects key zero and must produce its value for every raw index.
        for flags in [3, 0, 1, 2] {
            for index in 0..=mask as u32 {
                memo.clear();
                memo.insert(a, Some(flags & 1));
                memo.insert(b, Some(flags >> 1));
                memo.insert(V::Inst(raw), Some(index));
                let slot = if flags == 3 { index as usize } else { 0 };
                let result = self.vote_value(paths.last()?.1, &mut memo, 128)?;
                if flags == 3 {
                    table[slot] = result;
                }
                if result != table[slot] {
                    return None;
                }
                for &(cond, value) in &paths {
                    if cond.and_then(|v| self.vote_value(v, &mut memo, 128)) != Some(0)
                        && self.vote_value(value, &mut memo, 128) != Some(result)
                    {
                        return None;
                    }
                }
            }
        }
        Some(table)
    }

    pub(in crate::emit::bitcode) fn fold_vote_lut(&mut self) -> bool {
        if !self.blocks.iter().any(|b| {
            b.phis
                .iter()
                .any(|&i| matches!(&self.insts[i as usize].op, Op::Phi(v) if v.len() >= 7))
        }) {
            return false;
        }
        let tree = self.dominator_tree();
        for &join in &tree.order {
            let phis = &self.blocks[join].phis;
            if !(7..=65).contains(&tree.preds[join].len())
                || !(1..=8).contains(&phis.len())
                || !phis
                    .iter()
                    .all(|&i| self.is_i32_ty(self.insts[i as usize].ty))
            {
                continue;
            }
            let Some(region) = self.vote_cascade(&tree, join) else {
                continue;
            };
            let Some(plans) = phis
                .iter()
                .map(|&phi| {
                    region.keys.iter().find_map(|&key| {
                        self.vote_table(key, phi, &region)
                            .map(|table| (phi, key, table))
                    })
                })
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            let (mut cache, mut seq) = (HashMap::default(), 0);
            let h = region.head;
            for (phi, key, table) in plans {
                let mut nonzero = table.iter().enumerate().filter(|&(_, v)| *v != 0);
                let result = match (nonzero.next(), nonzero.next()) {
                    (None, _) => self.i32(0),
                    (Some((idx, &value)), None) => {
                        let (idx, value, zero) =
                            (self.i32(idx as u32), self.i32(value), self.i32(0));
                        let cmp = self.cmp(h, pred::EQ, key, idx);
                        self.select(h, cmp, value, zero)
                    }
                    _ => {
                        let gv = self.get_or_make_lut(&table, &mut cache, &mut seq);
                        let ptr = self.element(h, gv, key);
                        self.load(h, ptr)
                    }
                };
                self.replace_inst_uses(phi, result);
            }
            self.blocks[join].phis.clear();
            self.blocks[h].term = Some(Term::Br(join));
            self.drop_dead();
            return true;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::Attr;
    use super::*;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Form {
        Valid,
        WrongExit,
        AnyVote,
        Write,
        Unbounded,
        DifferentKey,
        Inactive,
    }

    fn cascade(form: Form) -> Module {
        let mut m = Module::default();
        let (i1, i32t) = (m.int(1), m.int(32));
        let void = m.void();
        let main = m.func_ty(void, vec![]);
        m.ptr(main);
        m.function("main", main, None, true);
        let head = m.new_block();
        let join = m.new_block();
        let input_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(input_ty);
        let f = m.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            input_ty,
            Some(Attr::ReadNone),
            false,
        );
        let op = m.i32(96);
        let x = m.call(head, f, vec![op]);
        let vt = m.func_ty(i1, vec![i32t, i1]);
        m.ptr(vt);
        let any = form == Form::AnyVote;
        let vote = m.function(
            if any {
                "dx.op.waveAnyTrue"
            } else {
                "dx.op.waveAllTrue"
            },
            vt,
            Some(Attr::NoUnwind),
            false,
        );
        let code = m.i32(if any { 113 } else { 114 });
        let z = m.i32(0);
        let mask = m.i32(if form == Form::Unbounded { 127 } else { 7 });
        let raw = m.bin(head, Bin::And, x, mask);
        let a = m.cmp(head, pred::NE, x, z);
        let b = m.cmp(head, pred::NE, x, mask);
        let active = m.bin(head, Bin::And, a, b);
        let key = m.select(head, active, raw, z);
        let array = m.array(1, i32t);
        let lds = m.global("output", array, 3);
        let ptr = m.element(head, lds, z);
        let mut cur = head;
        let mut pairs = Vec::new();
        let mut val = z;
        let mut matched = m.bool(false);
        for k in 1..=7 {
            let ck = m.i32(k);
            let bits = m.i32(0x8000_0000 + k);
            let index = if form == Form::DifferentKey && k == 5 {
                x
            } else if form == Form::Inactive {
                raw
            } else {
                key
            };
            let eq = m.cmp(cur, pred::EQ, index, ck);
            val = m.select(cur, eq, bits, val);
            if form == Form::Write && k == 3 {
                m.store(cur, ptr, val);
            }
            if k == 7 {
                break;
            }
            let yes = m.bool(true);
            matched = m.select(cur, eq, yes, matched);
            let c = m.call(cur, vote, vec![code, matched]);
            let exit = m.new_block();
            let next = m.new_block();
            m.terminate(cur, Term::CondBr(c, exit, next));
            m.terminate(exit, Term::Br(join));
            pairs.push((
                if k == 3 && form == Form::WrongExit {
                    z
                } else {
                    val
                },
                exit,
            ));
            cur = next;
        }
        pairs.push((val, cur));
        m.terminate(cur, Term::Br(join));
        let phi = m.phi(join, i32t);
        m.set_phi(phi, pairs);
        m.store(join, ptr, phi);
        m.terminate(join, Term::Ret);
        m
    }

    #[test]
    fn vote_lut_checks_every_early_exit_and_the_continuation() {
        let mut m = cascade(Form::Valid);
        assert!(m.fold_vote_lut());
        let init = m.globals.iter().find_map(|g| g.init).unwrap();
        let Const::Aggregate(elems) = &m.consts[init as usize].1 else {
            panic!()
        };
        let values: Vec<_> = elems
            .iter()
            .map(|&i| m.int_k(V::Const(i)).unwrap().1)
            .collect();
        assert_eq!(
            values,
            [
                0, 0x80000001, 0x80000002, 0x80000003, 0x80000004, 0x80000005, 0x80000006,
                0x80000007
            ]
        );
        assert_eq!(m.reached().into_iter().filter(|&b| b).count(), 2);
        m.write();
    }

    #[test]
    fn vote_lut_rejects_unproved_masks_votes_and_side_effects() {
        for form in [
            Form::WrongExit,
            Form::AnyVote,
            Form::Write,
            Form::Unbounded,
            Form::DifferentKey,
            Form::Inactive,
        ] {
            let mut m = cascade(form);
            assert!(!m.fold_vote_lut());
            assert!(m.globals.iter().all(|g| g.init.is_none()));
        }
    }
}
