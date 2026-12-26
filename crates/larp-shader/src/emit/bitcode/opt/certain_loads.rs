use super::{Module, Op, V, for_each_operand};

impl Module {
    pub(super) fn sinking_narrows(
        &self,
        load: u32,
        freed: usize,
        target: usize,
        use_sites: &[Vec<(u32, usize)>],
        idom: &[usize],
    ) -> bool {
        let mut stretched: Vec<u32> = Vec::new();
        for_each_operand(&self.insts[load as usize].op, |v| {
            if let V::Inst(source) = v
                && !stretched.contains(&source)
                && !use_sites[source as usize]
                    .iter()
                    .any(|&(user, at)| user != load && Self::dominates(idom, target, at))
            {
                stretched.push(source);
            }
        });
        freed > stretched.len()
    }
}

impl Module {
    pub(super) fn local_loads(&mut self, pad: usize) {
        self.schedule_local(pad, false);
    }

    pub(super) fn local_arithmetic(&mut self, pad: usize) {
        self.schedule_local(pad, true);
    }

    // Walk backwards to schedule each movable definition no later than
    // its first rescheduled use or the next write. External uses (including
    // successor PHI edges) need the value at block end. Stable ties retain
    // SSA order. The padding is scheduling slack for memory latency.
    fn schedule_local(&mut self, pad: usize, arithmetic: bool) {
        let effects = self.effects();
        let mut earliest = vec![usize::MAX; self.insts.len()];
        let mut slot = vec![0; self.insts.len()];
        for b in 0..self.blocks.len() {
            let mut body = std::mem::take(&mut self.blocks[b].body);
            if body.len() >= 64 {
                for &id in &body {
                    earliest[id as usize] = body.len();
                }
                let mut fence = body.len();
                let mut changed = false;
                for (pos, &id) in body.iter().enumerate().rev() {
                    let i = id as usize;
                    let op = &self.insts[i].op;
                    let delay = if self.has_effect(&effects, id) {
                        fence = pos;
                        None
                    } else if arithmetic {
                        // Moving only SSA expressions preserves memory and wave operation order.
                        matches!(op, Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..))
                            .then_some(pad)
                    } else if matches!(op, Op::Extract(..)) || self.is_handle_call_inst(id) {
                        Some(0)
                    } else if let Op::Call(f, args) = op
                        && (self.funcs[*f as usize]
                            .name
                            .starts_with("dx.op.cbufferLoadLegacy.")
                            || (self.funcs[*f as usize]
                                .name
                                .starts_with("dx.op.rawBufferLoad.")
                                && args.get(1).is_some_and(|&h| self.is_ro_handle(h))))
                    {
                        Some(pad)
                    } else {
                        None
                    };
                    slot[i] = if let Some(delay) = delay {
                        earliest[i].saturating_sub(delay).min(fence).max(pos)
                    } else {
                        pos
                    };
                    changed |= slot[i] != pos;
                    for_each_operand(op, |v| {
                        if let V::Inst(x) = v {
                            earliest[x as usize] = earliest[x as usize].min(slot[i]);
                        }
                    });
                }
                if changed {
                    body.sort_by_key(|&id| slot[id as usize]);
                }
            }
            self.blocks[b].body = body;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::super::{ALL, Attr, OptContext, PassConfig, Term, pred};
    use super::*;
    use crate::emit::shader::{SLOT_TABLES, Shader};

    struct Lab {
        s: Shader,
        zero: V,
        undef: V,
        mask: V,
        align: V,
    }

    fn lab() -> Lab {
        let mut s = Shader::new(false);
        let zero = s.m.i32(0);
        let undef = s.m.undef(s.t.i32);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        Lab {
            s,
            zero,
            undef,
            mask,
            align,
        }
    }

    impl Lab {
        fn load(&mut self, block: usize, index: V) -> V {
            let handle = self.s.root_srv_handle(SLOT_TABLES);
            let args = [handle, index, self.undef, self.mask, self.align];
            self.s.op(
                block,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &args,
            )
        }

        fn fields(&mut self, block: usize, load: V, count: u32) -> Vec<V> {
            (0..count)
                .map(|field| self.s.m.extract(block, load, field))
                .collect()
        }

        fn store(&mut self, block: usize, values: &[V]) {
            let handle = self.s.root_uav_handle(0);
            let mut args = vec![handle, self.zero, self.undef];
            args.extend((0..4).map(|lane| values.get(lane).copied().unwrap_or(self.undef)));
            args.extend([self.mask, self.align]);
            self.s.op(
                block,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                self.s.t.void,
                140,
                &args,
            );
        }

        fn magnitude(&mut self, block: usize, value: V) -> V {
            self.s.op(
                block,
                "unary.f32",
                Attr::ReadNone,
                self.s.t.f32,
                6,
                &[value],
            )
        }

        fn thread(&mut self, block: usize) -> V {
            self.s.op(
                block,
                "flattenedThreadIdInGroup.i32",
                Attr::ReadNone,
                self.s.t.i32,
                96,
                &[],
            )
        }

        fn split(&mut self, block: usize, taken: usize, other: usize) {
            let thread = self.thread(block);
            let cond = self.s.m.cmp(block, pred::NE, thread, self.zero);
            self.s.m.terminate(block, Term::CondBr(cond, taken, other));
        }

        fn diamond(&mut self) -> [usize; 3] {
            let entry = self.s.entry;
            let blocks = [
                self.s.m.new_block(),
                self.s.m.new_block(),
                self.s.m.new_block(),
            ];
            self.split(entry, blocks[0], blocks[1]);
            self.s.m.terminate(blocks[0], Term::Br(blocks[2]));
            self.s.m.terminate(blocks[1], Term::Br(blocks[2]));
            blocks
        }

        fn holds(&self, block: usize, v: V) -> bool {
            let V::Inst(id) = v else { return false };
            self.s.m.blocks[block].body.contains(&id)
        }

        fn sink(&mut self, exit_paths: bool, certain: bool) -> bool {
            let moved = self.s.m.sink_loads(ALL, exit_paths, certain);
            assert!(self.s.m.well_formed().is_ok());
            moved
        }
    }

    fn loads_in(m: &Module, block: usize) -> usize {
        m.blocks[block]
            .body
            .iter()
            .filter(|&&id| {
                matches!(&m.insts[id as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name.contains("rawBufferLoad"))
            })
            .count()
    }

    #[test]
    fn a_load_that_always_runs_sinks_to_the_join_that_reads_it() {
        let mut lab = lab();
        let entry = lab.s.entry;
        let load = lab.load(entry, lab.zero);
        let fields = lab.fields(entry, load, 3);
        let [_, _, join] = lab.diamond();
        lab.store(join, &fields);
        lab.s.m.terminate(join, Term::Ret);

        assert!(lab.sink(false, true));
        assert!(!lab.holds(entry, load));
        assert!(lab.holds(join, load));
        assert!(fields.iter().all(|&field| lab.holds(join, field)));
        assert!(!lab.sink(false, true));
    }

    #[test]
    fn the_sink_is_off_unless_asked_for() {
        let mut lab = lab();
        let entry = lab.s.entry;
        let load = lab.load(entry, lab.zero);
        let fields = lab.fields(entry, load, 3);
        let [_, _, join] = lab.diamond();
        lab.store(join, &fields);
        lab.s.m.terminate(join, Term::Ret);

        assert!(!lab.sink(true, false));
        assert!(lab.holds(entry, load));
    }

    #[test]
    fn a_load_whose_operands_would_stay_live_instead_is_left_alone() {
        let mut lab = lab();
        let entry = lab.s.entry;
        let index = lab.thread(entry);
        let load = lab.load(entry, index);
        let fields = lab.fields(entry, load, 1);
        let [_, _, join] = lab.diamond();
        lab.store(join, &fields);
        lab.s.m.terminate(join, Term::Ret);

        assert!(!lab.sink(false, true));
        assert!(lab.holds(entry, load));
    }

    #[test]
    fn a_load_never_sinks_into_a_loop_that_always_runs() {
        let mut lab = lab();
        let entry = lab.s.entry;
        let load = lab.load(entry, lab.zero);
        let fields = lab.fields(entry, load, 3);
        let (body, exit) = (lab.s.m.new_block(), lab.s.m.new_block());
        lab.s.m.terminate(entry, Term::Br(body));
        for &field in &fields {
            lab.magnitude(body, field);
        }
        lab.split(body, body, exit);
        lab.s.m.terminate(exit, Term::Ret);

        assert!(!lab.sink(true, true));
        assert!(lab.holds(entry, load));
    }

    #[test]
    fn a_write_on_the_way_keeps_the_load_where_it_is() {
        let mut lab = lab();
        let entry = lab.s.entry;
        let load = lab.load(entry, lab.zero);
        let fields = lab.fields(entry, load, 3);
        let [arm, _, join] = lab.diamond();
        lab.store(arm, &[]);
        lab.store(join, &fields);
        lab.s.m.terminate(join, Term::Ret);

        assert!(!lab.sink(true, true));
        assert!(lab.holds(entry, load));
    }

    #[test]
    fn a_reader_on_one_branch_only_waits_for_the_exit_path_mode() {
        let mut lab = lab();
        let entry = lab.s.entry;
        let load = lab.load(entry, lab.zero);
        let fields = lab.fields(entry, load, 3);
        let (reader, exit) = (lab.s.m.new_block(), lab.s.m.new_block());
        lab.split(entry, reader, exit);
        lab.store(reader, &fields);
        lab.s.m.terminate(reader, Term::Ret);
        lab.s.m.terminate(exit, Term::Ret);

        assert!(!lab.sink(false, true));
        assert!(lab.holds(entry, load));
        assert!(lab.sink(true, false));
        assert!(lab.holds(reader, load));
    }

    fn piped(mesh: bool, certain: bool) -> usize {
        let mut lab = lab();
        let entry = lab.s.entry;
        let load = lab.load(entry, lab.zero);
        let fields = lab.fields(entry, load, 3);
        let [left, right, join] = lab.diamond();
        let (near, far) = (lab.s.m.i32(4096), lab.s.m.i32(8192));
        let from_left = lab.load(left, near);
        let from_left = lab.fields(left, from_left, 1)[0];
        let from_right = lab.load(right, far);
        let from_right = lab.fields(right, from_right, 1)[0];
        let merged = lab.s.m.phi(join, lab.s.t.f32);
        lab.s
            .m
            .set_phi(merged, vec![(from_left, left), (from_right, right)]);
        lab.store(join, &[fields[0], fields[1], fields[2], merged]);
        lab.s.m.terminate(join, Term::Ret);
        let ctx = OptContext {
            is_mesh: mesh,
            host_wave: 32,
            ..OptContext::default()
        };
        let config = PassConfig {
            certain_sink: certain,
            ..PassConfig::resolve(ALL)
        };
        lab.s.m.run_passes(&config, &ctx);
        assert!(lab.s.m.verify().is_ok());
        loads_in(&lab.s.m, 0)
    }

    #[test]
    fn the_pipeline_sinks_certain_loads_only_for_a_mesh_shader_that_asks() {
        assert_eq!(piped(true, true), 0);
        assert_eq!(piped(false, true), 1);
        assert_eq!(piped(true, false), 1);
    }

    fn position(m: &Module, b: usize, v: V) -> usize {
        m.blocks[b]
            .body
            .iter()
            .position(|&id| V::Inst(id) == v)
            .unwrap()
    }

    #[test]
    fn share_only_matching_backedge_operands() {
        use super::super::{Bin, hot4k::XorPlacement};
        for other in [true, false] {
            let mut lab = lab();
            let [entry, header, body, latch, exit] = [
                lab.s.entry,
                lab.s.m.new_block(),
                lab.s.m.new_block(),
                lab.s.m.new_block(),
                lab.s.m.new_block(),
            ];
            let x = lab.thread(header);
            let y = lab.thread(header);
            let m = &mut lab.s.m;
            let test = m.cmp(body, pred::EQ, x, y);
            let xor = m.bin(latch, Bin::Xor, if other { lab.zero } else { y }, x);
            m.terminate(entry, Term::Br(header));
            m.terminate(header, Term::Br(body));
            m.terminate(body, Term::CondBr(test, exit, latch));
            m.terminate(latch, Term::Br(header));
            m.terminate(exit, Term::Ret);
            assert_eq!(m.share_latch_xor(XorPlacement::End), !other);
            assert!(m.well_formed().is_ok());
            if other {
                assert!(matches!(m.op_of(test), Some(Op::Cmp(pred::EQ, a, b)) if (*a, *b) == (x, y)));
            } else {
                assert!(position(m, header, xor) > position(m, header, y));
                assert!(matches!(m.op_of(test), Some(Op::Cmp(pred::EQ, a, b)) if *a == xor && *b == lab.zero));
            }
        }
    }

    #[test]
    fn local_arithmetic_respects_effects_and_preserves_order_at_a_shared_use() {
        use super::super::Bin;

        let mut lab = lab();
        let b = lab.s.entry;
        let load = lab.load(b, lab.zero);
        let field = lab.fields(b, load, 1)[0];
        let neg_zero = lab.s.m.f32(0x8000_0000);
        let nan = lab.s.m.f32(0x7fc0_1234);
        let x = lab.s.m.bin(b, Bin::Add, field, neg_zero);
        let y = lab.s.m.bin(b, Bin::Mul, x, nan);
        let marker = lab.thread(b);
        lab.store(b, &[field]);
        let write = V::Inst(*lab.s.m.blocks[b].body.last().unwrap());
        let next = lab.load(b, lab.zero);
        for _ in 0..80 {
            lab.thread(b);
        }
        let consumer = lab.magnitude(b, y);
        lab.store(b, &[consumer]);
        lab.s.m.terminate(b, Term::Ret);
        let m = &mut lab.s.m;
        m.local_arithmetic(0);
        assert!(m.well_formed().is_ok());
        let order = [load, marker, field, x, y, write, next, consumer];
        assert!(order.windows(2).all(|p| position(m, b, p[0]) < position(m, b, p[1])));
        assert!(matches!(m.op_of(x), Some(Op::Bin(Bin::Add, a, k, 0)) if *a == field && *k == neg_zero));
        assert!(matches!(m.op_of(y), Some(Op::Bin(Bin::Mul, a, k, 0)) if *a == x && *k == nan));
    }

    #[test]
    fn local_loads_stop_at_the_first_consumer_and_keep_their_address() {
        for pad in [0, 8, 48, usize::MAX] {
            let mut lab = lab();
            let b = lab.s.entry;
            let addr = lab.thread(b);
            let load = lab.load(b, addr);
            let field = lab.fields(b, load, 1)[0];
            for _ in 0..80 {
                lab.thread(b);
            }
            let first = lab.magnitude(b, field);
            let last = lab.magnitude(b, field);
            lab.store(b, &[first, last]);
            lab.s.m.terminate(b, Term::Ret);
            let before = position(&lab.s.m, b, load);
            lab.s.m.local_loads(pad);
            let m = &lab.s.m;
            assert!(m.well_formed().is_ok());
            let after = position(m, b, load);
            assert!(position(m, b, addr) < after);
            assert!(after < position(m, b, field));
            assert!(position(m, b, field) < position(m, b, first));
            if pad == usize::MAX {
                assert_eq!(after, before);
            } else {
                assert!(after > before);
            }
        }
    }

    #[test]
    fn local_loads_cannot_cross_writes_or_escape_a_small_block() {
        for count in [0, 80] {
            let mut lab = lab();
            let b = lab.s.entry;
            let load = lab.load(b, lab.zero);
            let field = lab.fields(b, load, 1)[0];
            let marker = lab.thread(b);
            let fill = lab.s.m.f32(1.0f32.to_bits());
            lab.store(b, &[fill]);
            let write = V::Inst(*lab.s.m.blocks[b].body.last().unwrap());
            for _ in 0..count {
                lab.thread(b);
            }
            lab.store(b, &[field]);
            lab.s.m.terminate(b, Term::Ret);
            let before = lab.s.m.blocks[b].body.clone();
            lab.s.m.local_loads(0);
            let m = &lab.s.m;
            assert!(m.well_formed().is_ok());
            assert!(position(m, b, load) < position(m, b, write));
            if count == 0 {
                assert_eq!(before, m.blocks[b].body);
            } else {
                assert!(position(m, b, marker) < position(m, b, load));
            }
        }
    }
}
