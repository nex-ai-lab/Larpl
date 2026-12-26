#![cfg_attr(not(test), allow(dead_code))]

use std::cell::RefCell;
use std::sync::Arc;

use crate::det::HashMap;

use super::opt::{OptContext, Tree, resolve};
use super::{Const, Module, Op, Term, TypeDef, V, for_each_operand, successors};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in crate::emit) enum Level {
    Group,
    Wave,
    Divergent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::emit) struct Scope {
    pub(super) host_tables: bool,
    pub(super) wave_is_group: bool,
}

impl Scope {
    pub(super) fn plain() -> Self {
        Self {
            host_tables: crate::emit::e3_uniform_viewid_enabled(),
            wave_is_group: false,
        }
    }

    pub(super) fn tables() -> Self {
        Self {
            host_tables: true,
            wave_is_group: false,
        }
    }

    /// Phase 2 Native PC SM 6.6 bindless scope: removes the legacy
    /// `t252`/`t253`/`t255` slot-table uniformity exception.
    pub(in crate::emit) fn pc_bindless() -> Self {
        Self {
            host_tables: false,
            wave_is_group: false,
        }
    }

    pub(super) fn of_context(ctx: &OptContext) -> Self {
        let threads = ctx
            .threads
            .map(|t| t[0].saturating_mul(t[1]).saturating_mul(t[2]))
            .unwrap_or(0);
        let wave = ctx.wave_size.unwrap_or(32).min(ctx.host_wave.max(32));
        Self {
            host_tables: true,
            wave_is_group: ctx.is_compute && threads > 0 && threads <= wave,
        }
    }
}

#[derive(Default)]
pub(super) struct UniformityCache(RefCell<Solutions>);

#[derive(Default)]
struct Solutions {
    image: Vec<u64>,
    probe: Vec<u64>,
    solved: Vec<Solved>,
}

struct Solved {
    scope: Scope,
    analysis: Arc<UniformAnalysis>,
    wave: Option<Vec<bool>>,
}

impl Solutions {
    fn sync(&mut self, m: &Module) {
        let mut probe = std::mem::take(&mut self.probe);
        m.image(&mut probe);
        if probe != self.image {
            self.solved.clear();
            std::mem::swap(&mut self.image, &mut probe);
        }
        self.probe = probe;
    }
}

fn value_word(v: V) -> u64 {
    match v {
        V::Global(i) => u64::from(i),
        V::Func(i) => 1 << 32 | u64::from(i),
        V::Const(i) => 2 << 32 | u64::from(i),
        V::Inst(i) => 3 << 32 | u64::from(i),
    }
}

fn push_text(out: &mut Vec<u64>, text: &str) {
    out.push(text.len() as u64);
    for chunk in text.as_bytes().chunks(8) {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        out.push(u64::from_le_bytes(word));
    }
}

fn push_values(out: &mut Vec<u64>, values: &[V]) {
    out.push(values.len() as u64);
    out.extend(values.iter().map(|&v| value_word(v)));
}

impl Module {
    fn image(&self, out: &mut Vec<u64>) {
        out.clear();
        out.push(self.types.len() as u64);
        for def in &self.types {
            match def {
                TypeDef::Void => out.push(0),
                TypeDef::Int(bits) => out.extend([1, u64::from(*bits)]),
                TypeDef::Float => out.push(2),
                TypeDef::Double => out.push(3),
                TypeDef::Half => out.push(4),
                TypeDef::Ptr(to, space) => out.extend([5, u64::from(to.0), u64::from(*space)]),
                TypeDef::Struct(name, fields) => {
                    out.push(6);
                    match name {
                        Some(name) => {
                            out.push(1);
                            push_text(out, name);
                        }
                        None => out.push(0),
                    }
                    out.push(fields.len() as u64);
                    out.extend(fields.iter().map(|t| u64::from(t.0)));
                }
                TypeDef::Array(len, of) => out.extend([7, u64::from(*len), u64::from(of.0)]),
                TypeDef::Vector(len, of) => out.extend([9, u64::from(*len), u64::from(of.0)]),
                TypeDef::Func(ret, params) => {
                    out.extend([8, u64::from(ret.0), params.len() as u64]);
                    out.extend(params.iter().map(|t| u64::from(t.0)));
                }
            }
        }
        out.push(self.consts.len() as u64);
        for (ty, value) in &self.consts {
            out.push(u64::from(ty.0));
            match value {
                Const::Int(x) => out.extend([0, *x as u64]),
                Const::Half(x) => out.extend([1, u64::from(*x)]),
                Const::Float(x) => out.extend([2, u64::from(*x)]),
                Const::Undef => out.push(3),
                Const::Aggregate(parts) => {
                    out.extend([4, parts.len() as u64]);
                    out.extend(parts.iter().map(|&part| u64::from(part)));
                }
            }
        }
        out.push(self.globals.len() as u64);
        for global in &self.globals {
            push_text(out, &global.name);
            out.extend([
                u64::from(global.ty.0),
                u64::from(global.ptr.0),
                u64::from(global.space),
                global.init.map_or(0, |init| u64::from(init) + 1),
            ]);
        }
        out.push(self.funcs.len() as u64);
        for func in &self.funcs {
            push_text(out, &func.name);
            out.extend([
                u64::from(func.ty.0),
                func.attr.map_or(0, |attr| attr as u64),
                u64::from(func.body),
            ]);
        }
        out.push(self.insts.len() as u64);
        for inst in &self.insts {
            out.push(u64::from(inst.ty.0));
            match &inst.op {
                Op::Bin(op, a, b, flags) => {
                    out.extend([*op as u64 | u64::from(*flags) << 8, value_word(*a), value_word(*b)]);
                }
                Op::Cast(op, v) => out.extend([1 << 32 | *op as u64, value_word(*v)]),
                Op::Cmp(pred, a, b) => {
                    out.extend([2 << 32 | u64::from(*pred), value_word(*a), value_word(*b)]);
                }
                Op::Select(c, t, f) => {
                    out.extend([3 << 32, value_word(*c), value_word(*t), value_word(*f)]);
                }
                Op::Extract(v, field) => out.extend([4 << 32 | u64::from(*field), value_word(*v)]),
                Op::Call(f, args) => {
                    out.push(5 << 32 | u64::from(*f));
                    push_values(out, args);
                }
                Op::Phi(incoming) => {
                    out.extend([6 << 32, incoming.len() as u64]);
                    for &(v, from) in incoming {
                        out.extend([value_word(v), from as u64]);
                    }
                }
                Op::Gep(ty, base, indices) => {
                    out.extend([7 << 32 | u64::from(ty.0), value_word(*base)]);
                    push_values(out, indices);
                }
                Op::Load(p) => out.extend([8 << 32, value_word(*p)]),
                Op::Store(p, v) => out.extend([9 << 32, value_word(*p), value_word(*v)]),
                Op::AtomicRmw(op, p, v) => {
                    out.extend([10 << 32 | *op as u64, value_word(*p), value_word(*v)]);
                }
                Op::CmpXchg(p, old, new) => {
                    out.extend([11 << 32, value_word(*p), value_word(*old), value_word(*new)]);
                }
            }
        }
        out.push(self.blocks.len() as u64);
        for block in &self.blocks {
            out.push(block.phis.len() as u64);
            out.extend(block.phis.iter().map(|&i| u64::from(i)));
            out.push(block.body.len() as u64);
            out.extend(block.body.iter().map(|&i| u64::from(i)));
            match block.term {
                None => out.push(0),
                Some(Term::Br(to)) => out.extend([1, to as u64]),
                Some(Term::CondBr(c, t, f)) => out.extend([2, value_word(c), t as u64, f as u64]),
                Some(Term::Ret) => out.push(3),
            }
        }
    }

    pub(in crate::emit) fn uniform_analysis(&self, scope: Scope) -> Arc<UniformAnalysis> {
        let mut solutions = self.uniform_solutions.0.borrow_mut();
        solutions.sync(self);
        if let Some(hit) = solutions.solved.iter().find(|s| s.scope == scope) {
            let analysis = Arc::clone(&hit.analysis);
            drop(solutions);
            if super::pass::verifying() {
                assert!(*analysis == UniformAnalysis::new(self, scope), "stale uniformity analysis");
            }
            return analysis;
        }
        drop(solutions);
        let analysis = Arc::new(UniformAnalysis::new(self, scope));
        self.uniform_solutions.0.borrow_mut().solved.push(Solved {
            scope,
            analysis: Arc::clone(&analysis),
            wave: None,
        });
        analysis
    }

    pub(super) fn wave_uniformity(
        &self,
        scope: Scope,
        derive: impl Fn(&Self, &UniformAnalysis) -> Vec<bool>,
    ) -> (Arc<UniformAnalysis>, Vec<bool>) {
        let analysis = self.uniform_analysis(scope);
        let known = self
            .uniform_solutions
            .0
            .borrow()
            .solved
            .iter()
            .find(|s| s.scope == scope)
            .and_then(|s| s.wave.clone());
        if let Some(wave) = known {
            if super::pass::verifying() {
                assert!(wave == derive(self, &analysis), "stale wave-uniform set");
            }
            return (analysis, wave);
        }
        let wave = derive(self, &analysis);
        if let Some(entry) = self.uniform_solutions.0.borrow_mut().solved.iter_mut().find(|s| s.scope == scope) {
            entry.wave = Some(wave.clone());
        }
        (analysis, wave)
    }
}

#[derive(PartialEq)]
struct Cycle {
    header: usize,
    parent: Option<usize>,
    depth: u32,
    member: Vec<bool>,
    latches: Vec<usize>,
    exits: Vec<(usize, usize)>,
    rets: Vec<usize>,
}

#[derive(Default, PartialEq)]
struct Spread {
    joins: Vec<usize>,
    cycles: Vec<usize>,
    headers: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Fork {
    Branch(usize),
    Exit(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    Pure,
    Uniform,
    Ballot,
    Copy,
    LaneAt,
    Reduce,
    Bits,
    RawLoad,
    Unary,
    Varying,
}

fn classify(name: &str) -> Class {
    let Some(short) = name.strip_prefix("dx.op.") else {
        return Class::Varying;
    };
    let family = short.split('.').next().unwrap_or(short);
    match family {
        "groupId" | "waveGetLaneCount" => Class::Uniform,
        "waveActiveBallot" => Class::Ballot,
        "waveReadLaneFirst" | "waveAnyTrue" | "waveAllTrue" | "waveActiveAllEqual" => Class::Copy,
        "waveReadLaneAt" => Class::LaneAt,
        "waveActiveOp" => Class::Reduce,
        "waveActiveBit" => Class::Bits,
        "rawBufferLoad" => Class::RawLoad,
        "unary" => Class::Unary,
        "unaryBits" | "binary" | "binaryWithTwoOuts" | "binaryWithCarryOrBorrow"
        | "tertiary" | "quaternary" | "makeDouble" | "splitDouble" | "isSpecialFloat"
        | "cbufferLoadLegacy" | "cbufferLoad" | "getDimensions" | "createHandle"
        | "createHandleFromBinding" | "createHandleFromHeap" | "annotateHandle" => Class::Pure,
        _ if family.starts_with("dot") || family.starts_with("legacyF") => Class::Pure,
        _ => Class::Varying,
    }
}

impl Class {
    fn for_call(self, m: &Module, args: &[V]) -> Self {
        if self != Self::Unary {
            return self;
        }
        if args
            .first()
            .and_then(|&op| m.int_k(op))
            .is_some_and(|(_, code)| matches!(code, 83..=86))
        {
            Self::Varying
        } else {
            Self::Pure
        }
    }
}

fn table_handle(m: &Module, args: &[V]) -> bool {
    args.get(1)
        .is_some_and(|&h| m.is_host_table_handle(h) || m.is_uniform_slot_table_handle(h))
}

fn lane_op(m: &Module, args: &[V]) -> Option<u64> {
    args.get(2).and_then(|&v| m.int_k(v)).map(|(_, x)| x)
}

fn rlf_source(m: &Module, v: V) -> Option<V> {
    let V::Inst(i) = v else { return None };
    let Op::Call(f, args) = &m.insts[i as usize].op else {
        return None;
    };
    if m.funcs[*f as usize].name.starts_with("dx.op.waveReadLaneFirst.") {
        args.get(1).copied()
    } else {
        None
    }
}

fn find_cycles(m: &Module, tree: &Tree) -> (Vec<Cycle>, Vec<Option<usize>>) {
    let n = m.blocks.len();
    let mut cycles: Vec<Cycle> = Vec::new();
    let mut innermost = vec![None; n];
    for &h in &tree.order {
        let mut latches: Vec<usize> = tree.preds[h]
            .iter()
            .copied()
            .filter(|&p| tree.dominates(h, p))
            .collect();
        latches.sort_unstable();
        latches.dedup();
        if latches.is_empty() {
            continue;
        }
        let mut member = vec![false; n];
        member[h] = true;
        let mut stack = latches.clone();
        while let Some(b) = stack.pop() {
            if !member[b] {
                member[b] = true;
                stack.extend(tree.preds[b].iter().copied());
            }
        }
        let id = cycles.len();
        let parent = innermost[h];
        let depth = parent.map_or(1, |p: usize| cycles[p].depth + 1);
        let mut exits = Vec::new();
        let mut rets = Vec::new();
        for &b in &tree.order {
            if !member[b] {
                continue;
            }
            innermost[b] = Some(id);
            match m.blocks[b].term {
                Some(Term::Ret) => rets.push(b),
                term => {
                    for &s in successors(term).iter() {
                        if !member[s] && !exits.contains(&(b, s)) {
                            exits.push((b, s));
                        }
                    }
                }
            }
        }
        cycles.push(Cycle {
            header: h,
            parent,
            depth,
            member,
            latches,
            exits,
            rets,
        });
    }
    (cycles, innermost)
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(in crate::emit) struct WriteClasses {
    pub raw_or_atomic: bool,
    pub typed_buffer: bool,
    pub texture: bool,
}

#[derive(PartialEq)]
pub(in crate::emit) struct UniformAnalysis {
    scope: Scope,
    store_free: bool,
    reducible: bool,
    order: Vec<usize>,
    idom: Vec<usize>,
    rank: Vec<usize>,
    preds: Vec<Vec<usize>>,
    owner: Vec<usize>,
    writes: WriteClasses,
    def: Vec<Level>,
    uses: Vec<Level>,
    vary: Vec<Option<usize>>,
    cycles: Vec<Cycle>,
    innermost: Vec<Option<usize>>,
    exit_level: Vec<Level>,
    join_level: Vec<Level>,
    spreads: HashMap<Fork, Spread>,
}

impl UniformAnalysis {
    pub(super) fn new(m: &Module, scope: Scope) -> Self {
        let blocks = m.blocks.len();
        let insts = m.insts.len();
        let mut ua = Self {
            scope,
            store_free: !m.has_any_buffer_stores(),
            reducible: true,
            order: Vec::new(),
            idom: Vec::new(),
            rank: vec![usize::MAX; blocks],
            preds: Vec::new(),
            owner: vec![usize::MAX; insts],
            writes: WriteClasses::default(),
            def: vec![Level::Group; insts],
            uses: Vec::new(),
            vary: vec![None; insts],
            cycles: Vec::new(),
            innermost: Vec::new(),
            exit_level: Vec::new(),
            join_level: vec![Level::Group; blocks],
            spreads: HashMap::default(),
        };
        if blocks == 0 {
            return ua;
        }
        let tree = m.dominator_tree();
        for (k, &b) in tree.order.iter().enumerate() {
            ua.rank[b] = k;
            for &i in &m.blocks[b].phis {
                ua.owner[i as usize] = b;
            }
            for &i in &m.blocks[b].body {
                ua.owner[i as usize] = b;
                match &m.insts[i as usize].op {
                    Op::AtomicRmw(..) | Op::CmpXchg(..) => ua.writes.raw_or_atomic = true,
                    Op::Store(ptr, _) if !m.is_lds_ptr(*ptr) => ua.writes.raw_or_atomic = true,
                    Op::Call(f, _) => {
                        let name = m.funcs[*f as usize].name.as_str();
                        if let Some(short) = name.strip_prefix("dx.op.") {
                            match short.split('.').next().unwrap_or(short) {
                                "rawBufferStore"
                                | "atomicBinOp"
                                | "atomicCompareExchange"
                                | "bufferUpdateCounter" => ua.writes.raw_or_atomic = true,
                                "bufferStore" => ua.writes.typed_buffer = true,
                                "textureStore" => ua.writes.texture = true,
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        for &b in &tree.order {
            for &s in successors(m.blocks[b].term).iter() {
                if ua.rank[s] <= ua.rank[b] && !tree.dominates(s, b) {
                    ua.reducible = false;
                }
            }
        }
        if ua.reducible {
            (ua.cycles, ua.innermost) = find_cycles(m, &tree);
        } else {
            ua.innermost.resize(blocks, None);
        }
        ua.exit_level = vec![Level::Group; ua.cycles.len()];
        ua.order = tree.order;
        ua.idom = tree.idom;
        ua.preds = tree.preds;
        let classes: Vec<_> = m.funcs.iter().map(|f| classify(&f.name)).collect();
        ua.find_vary(m, &classes);
        ua.solve(m, &classes);
        ua.collect_uses(m);
        ua
    }

    fn depth(&self, cycle: Option<usize>) -> u32 {
        cycle.map_or(0, |c| self.cycles[c].depth)
    }

    fn lift(&self, mut cycle: Option<usize>, block: usize) -> Option<usize> {
        while let Some(c) = cycle {
            if self.cycles[c].member[block] {
                return Some(c);
            }
            cycle = self.cycles[c].parent;
        }
        None
    }

    fn table_load(&self, m: &Module, args: &[V]) -> bool {
        self.scope.host_tables && table_handle(m, args)
    }

    fn steady(&self, m: &Module, classes: &[Class], i: u32, b: usize) -> bool {
        match &m.insts[i as usize].op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) | Op::Gep(..) => {
                true
            }
            Op::Load(p) => m.is_const_global_ptr(*p),
            Op::Call(f, args) => match classes[*f as usize].for_call(m, args) {
                Class::Pure | Class::Uniform => true,
                Class::RawLoad => self.store_free || table_handle(m, args),
                Class::Copy | Class::LaneAt => self.passes_through(args, b),
                Class::Reduce => matches!(lane_op(m, args), Some(2 | 3)) && self.passes_through(args, b),
                Class::Bits => matches!(lane_op(m, args), Some(0 | 1)) && self.passes_through(args, b),
                _ => false,
            },
            _ => false,
        }
    }

    fn passes_through(&self, args: &[V], b: usize) -> bool {
        args.get(1).is_some_and(|&v| self.at_raw(v, b) <= Level::Wave)
    }

    fn find_vary(&mut self, m: &Module, classes: &[Class]) -> bool {
        // Every varying definition is associated with a cycle.
        if self.cycles.is_empty() {
            return false;
        }
        let mut changed = false;
        for k in 0..self.order.len() {
            let b = self.order[k];
            for &i in &m.blocks[b].phis {
                changed |= self.vary[i as usize] != self.innermost[b];
                self.vary[i as usize] = self.innermost[b];
            }
            for &i in &m.blocks[b].body {
                let vary = if self.steady(m, classes, i, b) {
                    let mut deepest = None;
                    for_each_operand(&m.insts[i as usize].op, |v| {
                        if let V::Inst(o) = v {
                            let o = o as usize;
                            let c = if self.owner[o] == usize::MAX {
                                self.innermost[b]
                            } else {
                                self.lift(self.vary[o], b)
                            };
                            if self.depth(c) > self.depth(deepest) {
                                deepest = c;
                            }
                        }
                    });
                    deepest
                } else {
                    self.innermost[b]
                };
                changed |= self.vary[i as usize] != vary;
                self.vary[i as usize] = vary;
            }
        }
        changed
    }

    fn at_raw(&self, v: V, block: usize) -> Level {
        let V::Inst(k) = v else {
            return Level::Group;
        };
        let k = k as usize;
        let home = self.owner[k];
        if home == usize::MAX {
            return Level::Divergent;
        }
        let mut level = self.def[k];
        if level == Level::Divergent || home == block {
            return level;
        }
        let Some(varies) = self.vary[k] else {
            return level;
        };
        let limit = self.cycles[varies].depth;
        let mut cycle = self.innermost[home];
        while let Some(c) = cycle {
            let cy = &self.cycles[c];
            if cy.member[block] {
                break;
            }
            if cy.depth <= limit {
                level = level.max(self.exit_level[c]);
            }
            cycle = cy.parent;
        }
        level
    }

    fn solve(&mut self, m: &Module, classes: &[Class]) {
        loop {
            self.propagate(m, classes);
            let (joins, exits) = self.forks(m);
            let vary_changed = self.find_vary(m, classes);
            if !vary_changed && joins == self.join_level && exits == self.exit_level {
                break;
            }
            self.join_level = joins;
            self.exit_level = exits;
        }
    }

    fn propagate(&mut self, m: &Module, classes: &[Class]) {
        loop {
            let mut changed = false;
            for k in 0..self.order.len() {
                let b = self.order[k];
                let blk = &m.blocks[b];
                for &i in blk.phis.iter().chain(&blk.body) {
                    let level = self.define(m, classes, i, b);
                    if level > self.def[i as usize] {
                        self.def[i as usize] = level;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn define(&self, m: &Module, classes: &[Class], i: u32, b: usize) -> Level {
        let op = &m.insts[i as usize].op;
        if !self.reducible && (matches!(op, Op::Phi(_)) || !self.steady(m, classes, i, b)) {
            return Level::Divergent;
        }
        let at = |v: V| self.at_raw(v, b);
        match op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Extract(..) | Op::Gep(..) => {
                let mut level = Level::Group;
                for_each_operand(op, |v| level = level.max(at(v)));
                level
            }
            Op::Select(c, t, f) => {
                if t == f {
                    at(*t)
                } else if rlf_source(m, *t) == Some(*f) || rlf_source(m, *f) == Some(*t) {
                    at(*t).max(at(*f))
                } else {
                    at(*c).max(at(*t)).max(at(*f))
                }
            }
            Op::Load(p) => {
                if m.is_const_global_ptr(*p) {
                    at(*p)
                } else if matches!(m.types[m.type_of(*p).0 as usize], TypeDef::Ptr(_, 3)) {
                    at(*p).max(Level::Wave)
                } else {
                    Level::Divergent
                }
            }
            Op::Phi(incoming) => self.merge(incoming, b),
            Op::Call(f, args) => self.call(m, classes[*f as usize].for_call(m, args), args, b),
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Level::Divergent,
        }
    }

    fn merge(&self, incoming: &[(V, usize)], b: usize) -> Level {
        let mut level = Level::Group;
        let mut first = None;
        let mut same = true;
        for &(v, p) in incoming {
            if p >= self.rank.len() || self.rank[p] == usize::MAX {
                continue;
            }
            match first {
                None => first = Some(v),
                Some(f) => same &= f == v,
            }
            level = level.max(self.at_raw(v, b));
        }
        if same {
            level
        } else {
            level.max(self.join_level[b])
        }
    }

    fn call(&self, m: &Module, class: Class, args: &[V], b: usize) -> Level {
        let arg = |k: usize| args.get(k).map_or(Level::Divergent, |&v| self.at_raw(v, b));
        match class {
            Class::Pure => args.iter().fold(Level::Group, |l, &v| l.max(self.at_raw(v, b))),
            Class::Uniform => Level::Group,
            Class::Ballot => Level::Wave,
            Class::Copy => arg(1).min(Level::Wave),
            Class::LaneAt => {
                let value = arg(1);
                if value <= Level::Wave {
                    value
                } else if arg(2) <= Level::Wave {
                    Level::Wave
                } else {
                    Level::Divergent
                }
            }
            Class::Reduce if matches!(lane_op(m, args), Some(2 | 3)) => arg(1).min(Level::Wave),
            Class::Bits if matches!(lane_op(m, args), Some(0 | 1)) => arg(1).min(Level::Wave),
            Class::Reduce | Class::Bits => Level::Wave,
            Class::RawLoad => {
                let Some(&handle) = args.get(1) else {
                    return Level::Divergent;
                };
                let addr = args
                    .iter()
                    .skip(1)
                    .fold(Level::Group, |l, &v| l.max(self.at_raw(v, b)));
                if self.store_free || self.table_load(m, args) {
                    addr
                } else if m.is_uav_handle(handle) {
                    Level::Divergent
                } else {
                    addr.max(Level::Wave)
                }
            }
            Class::Varying => Level::Divergent,
            Class::Unary => unreachable!("call classification resolves unary opcodes"),
        }
    }

    fn forks(&mut self, m: &Module) -> (Vec<Level>, Vec<Level>) {
        let mut joins = self.join_level.clone();
        let mut exits = self.exit_level.clone();
        if !self.reducible {
            return (joins, exits);
        }
        for k in 0..self.order.len() {
            let d = self.order[k];
            let Some(Term::CondBr(c, t, f)) = m.blocks[d].term else {
                continue;
            };
            if t == f {
                continue;
            }
            let level = self.at_raw(c, d);
            if level == Level::Group {
                continue;
            }
            let spread = self.spread_of(m, Fork::Branch(d));
            raise(spread, level, &mut joins, &mut exits);
        }
        let mut deepest_first: Vec<usize> = (0..self.cycles.len()).collect();
        deepest_first.sort_by_key(|&c| std::cmp::Reverse(self.cycles[c].depth));
        for c in deepest_first {
            let level = exits[c];
            if level == Level::Group {
                continue;
            }
            let spread = self.spread_of(m, Fork::Exit(c));
            raise(spread, level, &mut joins, &mut exits);
        }
        (joins, exits)
    }

    fn spread_of(&mut self, m: &Module, fork: Fork) -> &Spread {
        if !self.spreads.contains_key(&fork) {
            let spread = self.spread(m, fork);
            self.spreads.insert(fork, spread);
        }
        &self.spreads[&fork]
    }

    fn spread(&self, m: &Module, fork: Fork) -> Spread {
        let n = m.blocks.len();
        let (starts, mut candidate) = match fork {
            Fork::Branch(d) => {
                let Some(Term::CondBr(_, t, f)) = m.blocks[d].term else {
                    return Spread::default();
                };
                (vec![(d, t), (d, f)], self.innermost[d])
            }
            Fork::Exit(c) => (self.cycles[c].exits.clone(), self.cycles[c].parent),
        };
        let none = u32::MAX;
        let mut label = vec![none; n];
        let mut into: HashMap<usize, Vec<u32>> = HashMap::default();
        let mut low = usize::MAX;
        for (k, &(s, x)) in starts.iter().enumerate() {
            low = low.min(self.rank[s]);
            if self.rank[x] > self.rank[s] {
                into.entry(x).or_default().push((n + k) as u32);
            }
        }
        let mut out = Spread::default();
        if low == usize::MAX {
            return out;
        }
        for &b in &self.order[low + 1..] {
            let mut first = none;
            let mut multi = false;
            let mut see = |l: u32| {
                if first == none {
                    first = l;
                } else if first != l {
                    multi = true;
                }
            };
            if let Some(labels) = into.get(&b) {
                labels.iter().for_each(|&l| see(l));
            }
            for &p in &self.preds[b] {
                if self.rank[p] < self.rank[b] && label[p] != none {
                    see(label[p]);
                }
            }
            if multi {
                label[b] = b as u32;
                out.joins.push(b);
            } else {
                label[b] = first;
            }
        }
        while let Some(c) = candidate {
            let cy = &self.cycles[c];
            let mut stay: Vec<u32> = cy
                .latches
                .iter()
                .map(|&t| label[t])
                .filter(|&l| l != none)
                .collect();
            let mut leave: Vec<u32> = cy
                .exits
                .iter()
                .map(|&(u, _)| label[u])
                .chain(cy.rets.iter().map(|&r| label[r]))
                .filter(|&l| l != none)
                .collect();
            for (k, &(s, x)) in starts.iter().enumerate() {
                if !cy.member[s] {
                    continue;
                }
                if x == cy.header {
                    stay.push((n + k) as u32);
                } else if !cy.member[x] {
                    leave.push((n + k) as u32);
                }
            }
            stay.sort_unstable();
            stay.dedup();
            leave.sort_unstable();
            leave.dedup();
            let mut all = stay.clone();
            all.extend_from_slice(&leave);
            all.sort_unstable();
            all.dedup();
            if !stay.is_empty() && !leave.is_empty() && all.len() >= 2 {
                out.cycles.push(c);
            }
            if stay.len() >= 2 {
                out.headers.push(cy.header);
            }
            candidate = cy.parent;
        }
        out
    }

    fn collect_uses(&mut self, m: &Module) {
        let mut uses = self.def.clone();
        for &b in &self.order {
            let blk = &m.blocks[b];
            let mut note = |v: V| {
                if let V::Inst(k) = v {
                    let level = self.at_raw(v, b);
                    let slot = &mut uses[k as usize];
                    *slot = (*slot).max(level);
                }
            };
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&m.insts[i as usize].op, &mut note);
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                note(c);
            }
        }
        self.uses = uses;
    }

    fn map(&self, level: Level) -> Level {
        if self.scope.wave_is_group && level == Level::Wave {
            Level::Group
        } else {
            level
        }
    }

    pub(in crate::emit) fn reducible(&self) -> bool {
        self.reducible
    }

    pub(in crate::emit) fn dominates(&self, a: usize, b: usize) -> bool {
        super::opt::dominates(&self.idom, a, b)
    }

    pub(in crate::emit) fn owner(&self, id: u32) -> usize {
        self.owner[id as usize]
    }

    pub(in crate::emit) fn write_classes(&self) -> WriteClasses {
        self.writes
    }

    pub(in crate::emit) fn reached(&self, v: V) -> bool {
        match v {
            V::Inst(k) => self.owner.get(k as usize).is_some_and(|&b| b != usize::MAX),
            _ => true,
        }
    }

    pub(super) fn defined_level(&self, v: V) -> Level {
        match v {
            V::Inst(_) if !self.reached(v) => Level::Divergent,
            V::Inst(k) => self.map(self.def[k as usize]),
            _ => Level::Group,
        }
    }

    pub(in crate::emit) fn at(&self, v: V, block: usize) -> Level {
        if block >= self.rank.len() {
            return Level::Divergent;
        }
        self.map(self.at_raw(v, block))
    }

    pub(super) fn level(&self, v: V) -> Level {
        match v {
            V::Inst(_) if !self.reached(v) => Level::Divergent,
            V::Inst(k) => self.map(self.uses[k as usize]),
            _ => Level::Group,
        }
    }

    pub(super) fn is_group(&self, v: V) -> bool {
        self.level(v) == Level::Group
    }

    pub(super) fn is_wave(&self, v: V) -> bool {
        self.level(v) <= Level::Wave
    }

    pub(super) fn is_group_at(&self, v: V, block: usize) -> bool {
        self.at(v, block) == Level::Group
    }

    pub(in crate::emit) fn is_wave_at(&self, v: V, block: usize) -> bool {
        self.at(v, block) <= Level::Wave
    }

    fn holds_at(&self, value: V, block: usize, level: Level) -> bool {
        !matches!(value, V::Inst(_)) || (self.reached(value) && self.at(value, block) <= level)
    }

    pub(super) fn resolves_at(&self, repl: &[Option<V>], v: V, block: usize, level: Level) -> bool {
        let value = resolve(repl, v);
        let mut link = v;
        while let V::Inst(id) = link
            && let Some(next) = repl[id as usize]
        {
            let home = self.owner[id as usize];
            if home != usize::MAX && !self.holds_at(value, home, Level::Wave) {
                return false;
            }
            link = next;
        }
        self.holds_at(value, block, level)
    }

    pub(super) fn keep_uniform_substitutions(&self, repl: &mut [Option<V>], substituted: &[u32]) {
        loop {
            let mut dropped = false;
            for &id in substituted {
                let home = self.owner[id as usize];
                if repl[id as usize].is_none() || home == usize::MAX {
                    continue;
                }
                let value = resolve(repl, V::Inst(id));
                if !self.holds_at(value, home, Level::Wave) {
                    repl[id as usize] = None;
                    dropped = true;
                }
            }
            if !dropped {
                break;
            }
        }
    }

    fn header_exit(&self, block: usize) -> Option<Level> {
        let c = self.innermost.get(block).copied().flatten()?;
        (self.cycles[c].header == block).then(|| self.exit_level[c])
    }
}

fn raise(spread: &Spread, level: Level, joins: &mut [Level], exits: &mut [Level]) {
    for &b in spread.joins.iter().chain(&spread.headers) {
        joins[b] = joins[b].max(level);
    }
    for &c in &spread.cycles {
        exits[c] = exits[c].max(level);
    }
}

#[cfg(test)]
pub(super) mod oracle {
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::fmt::Write;

    use super::super::uniformity::uniform;
    use super::super::{Const, Module, Op, TypeDef, V, for_each_operand};
    use super::{Level, Scope, UniformAnalysis, classify, rlf_source};

    const LEGACY_EXAMPLES: usize = 200;
    const FAMILY_EXAMPLES: usize = 12;

    #[derive(Default, Clone, Debug)]
    pub(crate) struct Row {
        pub(crate) level: Option<Level>,
        pub(crate) evaluations: u64,
        pub(crate) shaders: u64,
        pub(crate) compared: u64,
        pub(crate) both: u64,
        pub(crate) neither: u64,
        pub(crate) legacy_only: u64,
        pub(crate) legacy_only_roots: u64,
        pub(crate) legacy_only_causes: BTreeMap<String, u64>,
        pub(crate) legacy_cause_examples: BTreeMap<String, Vec<String>>,
        pub(crate) temporal: u64,
        pub(crate) new_only: u64,
        pub(crate) new_only_everywhere: u64,
        pub(crate) new_only_propagated: u64,
        pub(crate) new_only_roots: BTreeMap<String, u64>,
        pub(crate) unreached_claims: u64,
        pub(crate) legacy_examples: Vec<String>,
        pub(crate) legacy_all: Vec<String>,
        pub(crate) temporal_examples: Vec<String>,
        pub(crate) new_examples: BTreeMap<String, Vec<String>>,
        seen_in: Option<String>,
    }

    #[derive(Default, Debug)]
    pub(crate) struct Tally {
        pub(crate) shader: String,
        pub(crate) rows: BTreeMap<String, Row>,
        pub(crate) analyses: u64,
        pub(crate) irreducible: u64,
        pub(crate) levels: [u64; 3],
    }

    thread_local! {
        static SINK: RefCell<Option<Tally>> = const { RefCell::new(None) };
    }

    pub(crate) fn arm(shader: &str) {
        SINK.with(|s| {
            *s.borrow_mut() = Some(Tally {
                shader: shader.to_string(),
                ..Tally::default()
            })
        });
    }

    pub(crate) fn take() -> Option<Tally> {
        SINK.with(|s| s.borrow_mut().take())
    }

    pub(in crate::emit::bitcode) fn armed() -> bool {
        SINK.with(|s| s.borrow().is_some())
    }

    fn push_unique(list: &mut Vec<String>, cap: usize, item: String) {
        if list.len() < cap && !list.contains(&item) {
            list.push(item);
        }
    }

    impl Tally {
        pub(crate) fn merge(&mut self, other: Tally) {
            self.analyses += other.analyses;
            self.irreducible += other.irreducible;
            for (a, b) in self.levels.iter_mut().zip(other.levels) {
                *a += b;
            }
            for (name, row) in other.rows {
                let mine = self.rows.entry(name).or_default();
                mine.level = mine.level.or(row.level);
                mine.evaluations += row.evaluations;
                mine.shaders += row.shaders;
                mine.compared += row.compared;
                mine.both += row.both;
                mine.neither += row.neither;
                mine.legacy_only += row.legacy_only;
                mine.legacy_only_roots += row.legacy_only_roots;
                mine.temporal += row.temporal;
                mine.new_only += row.new_only;
                mine.new_only_everywhere += row.new_only_everywhere;
                mine.new_only_propagated += row.new_only_propagated;
                mine.unreached_claims += row.unreached_claims;
                for (family, count) in row.new_only_roots {
                    *mine.new_only_roots.entry(family).or_default() += count;
                }
                for (cause, count) in row.legacy_only_causes {
                    *mine.legacy_only_causes.entry(cause).or_default() += count;
                }
                for (cause, list) in row.legacy_cause_examples {
                    let dst = mine.legacy_cause_examples.entry(cause).or_default();
                    for e in list {
                        push_unique(dst, FAMILY_EXAMPLES, e);
                    }
                }
                for e in row.legacy_examples {
                    push_unique(&mut mine.legacy_examples, LEGACY_EXAMPLES, e);
                }
                mine.legacy_all.extend(row.legacy_all);
                for e in row.temporal_examples {
                    push_unique(&mut mine.temporal_examples, LEGACY_EXAMPLES, e);
                }
                for (family, list) in row.new_examples {
                    let dst = mine.new_examples.entry(family).or_default();
                    for e in list {
                        push_unique(dst, FAMILY_EXAMPLES, e);
                    }
                }
            }
        }

        pub(crate) fn legacy_table(&self) -> String {
            let mut out = String::from("routine\tshader\tblock\tvalue\tkind\trole\tcause\tinstruction\n");
            for (name, r) in &self.rows {
                let mut all = r.legacy_all.clone();
                all.sort();
                for e in all {
                    let _ = writeln!(out, "{name}\t{e}");
                }
            }
            out
        }

        pub(crate) fn render(&self) -> String {
            let mut out = String::new();
            let _ = writeln!(
                out,
                "analyses={} irreducible={} levels(group/wave/divergent)={:?}",
                self.analyses, self.irreducible, self.levels
            );
            let _ = writeln!(
                out,
                "| routine | claim | shaders | evaluations | compared | both | neither | legacy-only (roots) | temporal | new-only (roots/propagated) | new-only at every use |"
            );
            let _ = writeln!(out, "|---|---|---|---|---|---|---|---|---|---|---|");
            for (name, r) in &self.rows {
                let roots: u64 = r.new_only_roots.values().sum();
                let _ = writeln!(
                    out,
                    "| {name} | {:?} | {} | {} | {} | {} | {} | {} ({}) | {} | {} ({}/{}) | {} |",
                    r.level.unwrap_or(Level::Group),
                    r.shaders,
                    r.evaluations,
                    r.compared,
                    r.both,
                    r.neither,
                    r.legacy_only,
                    r.legacy_only_roots,
                    r.temporal,
                    r.new_only,
                    roots,
                    r.new_only_propagated,
                    r.new_only_everywhere
                );
            }
            for (name, r) in &self.rows {
                let _ = writeln!(out, "\n## {name}");
                let _ = writeln!(out, "new-only root families: {:?}", r.new_only_roots);
                let _ = writeln!(out, "legacy-only root causes: {:?}", r.legacy_only_causes);
                for (cause, list) in &r.legacy_cause_examples {
                    for e in list {
                        let _ = writeln!(out, "LEGACY-ROOT [{cause}] {e}");
                    }
                }
                if r.unreached_claims > 0 {
                    let _ = writeln!(out, "claims on unreached values (excluded): {}", r.unreached_claims);
                }
                for e in &r.legacy_examples {
                    let _ = writeln!(out, "LEGACY-ONLY {e}");
                }
                for e in r.temporal_examples.iter().take(50) {
                    let _ = writeln!(out, "TEMPORAL {e}");
                }
                let mut picked = 0;
                let mut round = 0;
                while picked < 50 {
                    let mut any = false;
                    for (family, list) in &r.new_examples {
                        if let Some(e) = list.get(round) {
                            any = true;
                            if picked < 50 {
                                let _ = writeln!(out, "NEW-ONLY [{family}] {e}");
                                picked += 1;
                            }
                        }
                    }
                    if !any {
                        break;
                    }
                    round += 1;
                }
            }
            out
        }
    }

    fn valued(m: &Module, i: usize) -> bool {
        !matches!(m.types[m.insts[i].ty.0 as usize], TypeDef::Void)
            && !matches!(m.insts[i].op, Op::Store(..))
    }

    fn operands(m: &Module, i: usize) -> Vec<usize> {
        let mut out = Vec::new();
        for_each_operand(&m.insts[i].op, |v| {
            if let V::Inst(k) = v {
                out.push(k as usize);
            }
        });
        out
    }

    fn describe(m: &Module, i: usize) -> String {
        match &m.insts[i].op {
            Op::Call(f, args) => format!("%{i} = call {}{:?}", m.funcs[*f as usize].name, args),
            op => format!("%{i} = {op:?}"),
        }
    }

    fn family(m: &Module, ua: &UniformAnalysis, i: usize) -> String {
        let op = &m.insts[i].op;
        let mut name = match op {
            Op::Phi(incoming) => {
                let b = ua.owner[i];
                let first = incoming.first().map(|x| x.0);
                if incoming.iter().all(|x| Some(x.0) == first) {
                    "phi.same".to_string()
                } else {
                    match ua.header_exit(b) {
                        Some(Level::Group) => "phi.header".to_string(),
                        Some(_) => "phi.header.divergent-exit".to_string(),
                        None => "phi.join".to_string(),
                    }
                }
            }
            Op::Call(f, args) => {
                let full = m.funcs[*f as usize].name.as_str();
                let short = full.strip_prefix("dx.op.").unwrap_or(full);
                let fam = short.split('.').next().unwrap_or(short);
                if fam == "rawBufferLoad" {
                    let kind = if ua.table_load(m, args) {
                        "table"
                    } else if ua.store_free {
                        "store-free"
                    } else if args.get(1).is_some_and(|&h| m.is_uav_handle(h)) {
                        "uav"
                    } else {
                        "srv"
                    };
                    format!("rawBufferLoad.{kind}")
                } else {
                    fam.to_string()
                }
            }
            Op::Load(p) if m.is_const_global_ptr(*p) => "load.const".to_string(),
            Op::Load(_) => "load.lds".to_string(),
            Op::Select(_, t, f) if t == f => "select.same".to_string(),
            Op::Select(_, t, f)
                if rlf_source(m, *t) == Some(*f) || rlf_source(m, *f) == Some(*t) =>
            {
                "select.rlf".to_string()
            }
            Op::Select(..) => "select".to_string(),
            Op::Bin(..) => "bin".to_string(),
            Op::Cast(..) => "cast".to_string(),
            Op::Cmp(..) => "cmp".to_string(),
            Op::Extract(..) => "extract".to_string(),
            Op::Gep(..) => "gep".to_string(),
            _ => "other".to_string(),
        };
        let mut undef = false;
        let mut global = false;
        for_each_operand(op, |v| match v {
            V::Const(c) if matches!(m.consts[c as usize].1, Const::Undef) => undef = true,
            V::Global(_) => global = true,
            _ => {}
        });
        if undef {
            name.push_str("+undef");
        }
        if global {
            name.push_str("+global");
        }
        name
    }

    fn cause(m: &Module, ua: &UniformAnalysis, i: usize, level: Level, claims: &[bool]) -> (String, String) {
        let b = ua.owner[i];
        let op = &m.insts[i].op;
        let mut temporal = None;
        for_each_operand(op, |v| {
            if temporal.is_none() && ua.defined_level(v) <= level && ua.at(v, b) > level {
                temporal = Some(v);
            }
        });
        if let Some(V::Inst(k)) = temporal {
            let k = k as usize;
            let source = vary_source(m, ua, k);
            let mut kind = format!(
                "{}:{}",
                if matches!(op, Op::Phi(_)) { "phi.temporal-incoming" } else { "temporal-operand" },
                family(m, ua, source)
            );
            if let Op::Call(..) = &m.insts[source].op
                && kind.contains("rawBufferLoad")
            {
                let home = ua.owner[source];
                let mut varies = false;
                for_each_operand(&m.insts[source].op, |v| {
                    if let V::Inst(o) = v
                        && ua.owner[o as usize] != usize::MAX
                        && ua.lift(ua.vary[o as usize], home).is_some_and(|c| !ua.cycles[c].member[b])
                    {
                        varies = true;
                    }
                });
                kind.push_str(if varies { ":address-varies" } else { ":address-steady" });
            }
            let mut via = format!(
                " [via %{k} in b{} def {:?} at use {:?}: {}",
                ua.owner[k],
                ua.defined_level(V::Inst(k as u32)),
                ua.at(V::Inst(k as u32), b),
                describe(m, k)
            );
            for_each_operand(&m.insts[k].op, |v| {
                if let V::Inst(o) = v {
                    let o = o as usize;
                    let _ = write!(via, " | %{o} b{} {:?}: {}", ua.owner[o], ua.defined_level(v), describe(m, o));
                }
            });
            let mut cycle = ua.innermost[ua.owner[k]];
            while let Some(c) = cycle {
                let cy = &ua.cycles[c];
                if cy.member[b] {
                    break;
                }
                let _ = write!(via, " | loop b{} depth {} exit {:?}", cy.header, cy.depth, ua.map(ua.exit_level[c]));
                cycle = cy.parent;
            }
            let _ = write!(via, " | varies at %{source}: {}", describe(m, source));
            via.push(']');
            return (kind, via);
        }
        if matches!(op, Op::Phi(_)) && ua.map(ua.join_level[b]) > level {
            let mut kind = match ua.header_exit(b) {
                Some(_) => "phi.header-join",
                None => "phi.join",
            }
            .to_string();
            let mut via = format!(" [join {:?}", ua.map(ua.join_level[b]));
            let mut on_claim = false;
            for &d in &ua.order {
                let Some(super::super::Term::CondBr(c, t, f)) = m.blocks[d].term else {
                    continue;
                };
                if t == f || ua.at(c, d) <= level {
                    continue;
                }
                if ua.spread(m, super::Fork::Branch(d)).joins.contains(&b) {
                    let legacy = match c {
                        V::Inst(x) => claims.get(x as usize).copied().unwrap_or(false),
                        _ => true,
                    };
                    let text = match c {
                        V::Inst(x) => describe(m, x as usize),
                        other => format!("{other:?}"),
                    };
                    on_claim |= legacy;
                    let _ = write!(via, " | fork b{d} cond {:?} legacy {legacy}: {text}", ua.at(c, d));
                }
            }
            for (c, cy) in ua.cycles.iter().enumerate() {
                if ua.map(ua.exit_level[c]) > level && ua.spread(m, super::Fork::Exit(c)).joins.contains(&b) {
                    let _ = write!(via, " | exits of loop b{} {:?}", cy.header, ua.map(ua.exit_level[c]));
                }
            }
            if on_claim {
                kind.push_str(":fork-on-legacy-claim");
            }
            via.push(']');
            return (kind, via);
        }
        let mut seen = Vec::new();
        for_each_operand(op, |v| {
            if let V::Inst(k) = v {
                seen.push(format!("%{k}:{:?}", ua.defined_level(v)));
            }
        });
        (
            format!("rule:{}", family(m, ua, i)),
            format!(" [new {:?}; operands {}]", ua.defined_level(V::Inst(i as u32)), seen.join(" ")),
        )
    }

    fn vary_source(m: &Module, ua: &UniformAnalysis, mut k: usize) -> usize {
        let classes: Vec<_> = m.funcs.iter().map(|f| classify(&f.name)).collect();
        loop {
            let b = ua.owner[k];
            if b == usize::MAX || !ua.steady(m, &classes, k as u32, b) {
                return k;
            }
            let Some(target) = ua.vary[k] else {
                return k;
            };
            let mut next = None;
            for_each_operand(&m.insts[k].op, |v| {
                if let V::Inst(o) = v
                    && next.is_none()
                    && ua.owner[o as usize] != usize::MAX
                    && ua.lift(ua.vary[o as usize], b) == Some(target)
                {
                    next = Some(o as usize);
                }
            });
            match next {
                Some(o) => k = o,
                None => return k,
            }
        }
    }

    fn with_tally(f: impl FnOnce(&mut Tally)) {
        SINK.with(|s| {
            if let Some(t) = s.borrow_mut().as_mut() {
                f(t);
            }
        });
    }

    fn row_of<'a>(t: &'a mut Tally, name: &str, level: Level) -> &'a mut Row {
        let shader = t.shader.clone();
        let row = t.rows.entry(name.to_string()).or_default();
        row.level = Some(level);
        row.evaluations += 1;
        if row.seen_in.as_deref() != Some(shader.as_str()) {
            row.seen_in = Some(shader);
            row.shaders += 1;
        }
        row
    }

    fn note_analysis(t: &mut Tally, m: &Module, ua: &UniformAnalysis) {
        t.analyses += 1;
        if !ua.reducible() {
            t.irreducible += 1;
        }
        for i in 0..m.insts.len() {
            if valued(m, i) && ua.reached(V::Inst(i as u32)) {
                t.levels[ua.defined_level(V::Inst(i as u32)) as usize] += 1;
            }
        }
    }

    pub(in crate::emit::bitcode) fn values(m: &Module, scope: Scope, rows: &[(&str, Level, &[bool])]) {
        if !armed() {
            return;
        }
        let ua = UniformAnalysis::new(m, scope);
        with_tally(|t| {
            note_analysis(t, m, &ua);
            let shader = t.shader.clone();
            for &(name, level, claims) in rows {
                let row = row_of(t, name, level);
                let n = m.insts.len();
                let mut legacy_only = vec![false; n];
                let mut new_only = vec![false; n];
                for i in 0..n {
                    if !valued(m, i) {
                        continue;
                    }
                    let v = V::Inst(i as u32);
                    let legacy = claims.get(i).copied().unwrap_or(false);
                    if !ua.reached(v) {
                        row.unreached_claims += u64::from(legacy);
                        continue;
                    }
                    let new = ua.defined_level(v) <= level;
                    row.compared += 1;
                    match (legacy, new) {
                        (true, true) => row.both += 1,
                        (false, false) => row.neither += 1,
                        (true, false) => {
                            row.legacy_only += 1;
                            legacy_only[i] = true;
                        }
                        (false, true) => {
                            row.new_only += 1;
                            row.new_only_everywhere += u64::from(ua.level(v) <= level);
                            new_only[i] = true;
                        }
                    }
                    if legacy && new && ua.level(v) > level {
                        row.temporal += 1;
                        let e = format!(
                            "{shader} b{} {} [def {:?}, all-uses {:?}]",
                            ua.owner[i],
                            describe(m, i),
                            ua.defined_level(v),
                            ua.level(v)
                        );
                        push_unique(&mut row.temporal_examples, LEGACY_EXAMPLES, e);
                    }
                }
                for i in 0..n {
                    if legacy_only[i] {
                        let root = !operands(m, i).iter().any(|&k| legacy_only[k]);
                        row.legacy_only_roots += u64::from(root);
                        let mut why = String::from("-");
                        if root {
                            let (w, via) = cause(m, &ua, i, level, claims);
                            why = w.clone();
                            *row.legacy_only_causes.entry(w.clone()).or_default() += 1;
                            let e = format!("{shader} b{} {}{via}", ua.owner[i], describe(m, i));
                            push_unique(row.legacy_cause_examples.entry(w).or_default(), FAMILY_EXAMPLES, e);
                        }
                        row.legacy_all.push(format!(
                            "{shader}\tb{}\t%{i}\t{}\t{}\t{why}\t{}",
                            ua.owner[i],
                            family(m, &ua, i),
                            if root { "root" } else { "propagated" },
                            describe(m, i)
                        ));
                        let e = format!(
                            "{shader} b{} {} [{} new {:?}]",
                            ua.owner[i],
                            describe(m, i),
                            if root { "root" } else { "propagated" },
                            ua.defined_level(V::Inst(i as u32))
                        );
                        push_unique(&mut row.legacy_examples, LEGACY_EXAMPLES, e);
                    }
                    if new_only[i] {
                        if operands(m, i).iter().any(|&k| new_only[k]) {
                            row.new_only_propagated += 1;
                            continue;
                        }
                        let fam = family(m, &ua, i);
                        *row.new_only_roots.entry(fam.clone()).or_default() += 1;
                        let e = format!(
                            "{shader} b{} {} [new {:?}]",
                            ua.owner[i],
                            describe(m, i),
                            ua.defined_level(V::Inst(i as u32))
                        );
                        push_unique(row.new_examples.entry(fam).or_default(), FAMILY_EXAMPLES, e);
                    }
                }
            }
        });
    }

    pub(in crate::emit::bitcode) fn sites(
        m: &Module,
        scope: Scope,
        name: &str,
        level: Level,
        sites: &[(V, usize, bool)],
    ) {
        if !armed() {
            return;
        }
        let ua = UniformAnalysis::new(m, scope);
        with_tally(|t| {
            let shader = t.shader.clone();
            let row = row_of(t, name, level);
            for &(v, b, legacy) in sites {
                if !ua.reached(v) || ua.rank.get(b).is_none_or(|&r| r == usize::MAX) {
                    row.unreached_claims += u64::from(legacy);
                    continue;
                }
                let new = ua.at(v, b) <= level;
                row.compared += 1;
                let text = match v {
                    V::Inst(i) => describe(m, i as usize),
                    other => format!("{other:?}"),
                };
                match (legacy, new) {
                    (true, true) => row.both += 1,
                    (false, false) => row.neither += 1,
                    (true, false) => {
                        row.legacy_only += 1;
                        row.legacy_only_roots += 1;
                        let e = format!("{shader} use b{b} {text} [new {:?}]", ua.at(v, b));
                        push_unique(&mut row.legacy_examples, LEGACY_EXAMPLES, e);
                        row.legacy_all.push(format!("{shader}\tuse b{b}\t{v:?}\tsite\troot\t-\t{text}"));
                    }
                    (false, true) => {
                        row.new_only += 1;
                        row.new_only_everywhere += 1;
                        let fam = match v {
                            V::Inst(i) => family(m, &ua, i as usize),
                            _ => "constant".to_string(),
                        };
                        *row.new_only_roots.entry(fam.clone()).or_default() += 1;
                        let e = format!("{shader} use b{b} {text} [new {:?}]", ua.at(v, b));
                        push_unique(row.new_examples.entry(fam).or_default(), FAMILY_EXAMPLES, e);
                    }
                }
            }
        });
    }

    pub(in crate::emit::bitcode) fn static_uniform(m: &Module, name: &str, depth: u32, seed: &[Option<bool>]) {
        if !armed() {
            return;
        }
        let mut memo = seed.to_vec();
        memo.resize(m.insts.len(), None);
        let reached = m.reached();
        let mut claims = vec![false; m.insts.len()];
        for (b, blk) in m.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                claims[i as usize] = uniform(m, V::Inst(i), &mut memo, depth);
            }
        }
        values(m, Scope::plain(), &[(name, Level::Group, claims.as_slice())]);
    }

    pub(in crate::emit::bitcode) fn fold(m: &Module, uni: &[bool], local: &[u32]) {
        if !armed() {
            return;
        }
        let mut claims = uni.to_vec();
        claims.resize(m.insts.len(), false);
        for &i in local {
            claims[i as usize] = true;
        }
        values(m, Scope::plain(), &[("fold_uniform_wave_reads", Level::Wave, claims.as_slice())]);
    }

    pub(in crate::emit::bitcode) fn d2(m: &Module, ctx: &super::OptContext, group: &[bool], wave: &[bool]) {
        values(
            m,
            Scope::of_context(ctx),
            &[("d2.uniformity.group", Level::Group, group), ("d2.uniformity.wave", Level::Wave, wave)],
        );
    }

    pub(in crate::emit::bitcode) fn lds_preload(m: &Module, claims: &[bool]) {
        values(m, Scope::tables(), &[("lds_preload", Level::Group, claims)]);
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Bin, Ty, pred};
    use super::*;

    fn module() -> Module {
        let mut m = Module::default();
        let void = m.void();
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        m.function("main", fty, None, true);
        m
    }

    fn dx(m: &mut Module, b: usize, name: &str, ret: Ty, opcode: u32, args: &[V]) -> V {
        let i32t = m.int(32);
        let mut params = vec![i32t];
        params.extend(args.iter().map(|&a| m.type_of(a)));
        let fty = m.func_ty(ret, params);
        let f = m.function(name, fty, Some(Attr::ReadNone), false);
        let mut all = vec![m.i32(opcode)];
        all.extend_from_slice(args);
        m.call(b, f, all)
    }

    fn thread(m: &mut Module, b: usize) -> V {
        let i32t = m.int(32);
        let zero = m.i32(0);
        dx(m, b, "dx.op.threadId.i32", i32t, 93, &[zero])
    }

    fn group(m: &mut Module, b: usize) -> V {
        let i32t = m.int(32);
        let zero = m.i32(0);
        dx(m, b, "dx.op.groupId.i32", i32t, 94, &[zero])
    }

    fn first_lane(m: &mut Module, b: usize, v: V) -> V {
        let i32t = m.int(32);
        dx(m, b, "dx.op.waveReadLaneFirst.i32", i32t, 118, &[v])
    }

    fn analyse(m: &Module) -> UniformAnalysis {
        UniformAnalysis::new(m, Scope::tables())
    }

    struct Counted {
        m: Module,
        counter: V,
        exit: usize,
        latch: usize,
        bound: V,
    }

    fn counted_loop(divergent_exit: bool, divergent_step: bool) -> Counted {
        let mut m = module();
        let i32t = m.int(32);
        let entry = m.new_block();
        let header = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();
        let n = group(&mut m, entry);
        let tid = thread(&mut m, entry);
        m.terminate(entry, Term::Br(header));
        let counter = m.phi(header, i32t);
        let bound = if divergent_exit { tid } else { n };
        let c = m.cmp(header, pred::IULT, counter, bound);
        m.terminate(header, Term::CondBr(c, latch, exit));
        let step = if divergent_step { tid } else { m.i32(1) };
        let next = m.bin(latch, Bin::Add, counter, step);
        m.terminate(latch, Term::Br(header));
        m.terminate(exit, Term::Ret);
        let zero = m.i32(0);
        m.set_phi(counter, vec![(zero, entry), (next, latch)]);
        Counted {
            m,
            counter,
            exit,
            latch,
            bound,
        }
    }

    #[test]
    fn loop_carried_uniform_counter() {
        let uniform = counted_loop(false, false);
        let ua = analyse(&uniform.m);
        assert_eq!(ua.defined_level(uniform.counter), Level::Group);
        assert_eq!(ua.level(uniform.counter), Level::Group);
        assert_eq!(ua.level(uniform.bound), Level::Group);
        assert!(ua.is_group(uniform.counter));

        let divergent_exit = counted_loop(true, false);
        let ua = analyse(&divergent_exit.m);
        assert_eq!(ua.defined_level(divergent_exit.counter), Level::Group);
        assert_eq!(ua.at(divergent_exit.counter, divergent_exit.latch), Level::Group);

        let stepped = counted_loop(false, true);
        let ua = analyse(&stepped.m);
        assert_eq!(ua.defined_level(stepped.counter), Level::Divergent);
    }

    fn diamond(cond: impl FnOnce(&mut Module, usize) -> V) -> (Module, V, V, V) {
        let mut m = module();
        let i32t = m.int(32);
        let entry = m.new_block();
        let left = m.new_block();
        let right = m.new_block();
        let join = m.new_block();
        let g = group(&mut m, entry);
        let c = cond(&mut m, entry);
        m.terminate(entry, Term::CondBr(c, left, right));
        m.terminate(left, Term::Br(join));
        m.terminate(right, Term::Br(join));
        let picked = m.phi(join, i32t);
        let same = m.phi(join, i32t);
        let one = m.i32(1);
        let two = m.i32(2);
        m.set_phi(picked, vec![(one, left), (two, right)]);
        m.set_phi(same, vec![(g, left), (g, right)]);
        m.terminate(join, Term::Ret);
        (m, picked, same, c)
    }

    #[test]
    fn divergent_branch_phi() {
        let (m, picked, same, _) = diamond(|m, b| {
            let tid = thread(m, b);
            let zero = m.i32(0);
            m.cmp(b, pred::EQ, tid, zero)
        });
        let ua = analyse(&m);
        assert_eq!(ua.defined_level(picked), Level::Divergent);
        assert_eq!(ua.defined_level(same), Level::Group);

        let (m, picked, _, c) = diamond(|m, b| {
            let tid = thread(m, b);
            let first = first_lane(m, b, tid);
            let zero = m.i32(0);
            m.cmp(b, pred::EQ, first, zero)
        });
        let ua = analyse(&m);
        assert_eq!(ua.defined_level(c), Level::Wave);
        assert_eq!(ua.defined_level(picked), Level::Wave);

        let (m, picked, same, _) = diamond(|m, b| {
            let g = group(m, b);
            let zero = m.i32(0);
            m.cmp(b, pred::EQ, g, zero)
        });
        let ua = analyse(&m);
        assert_eq!(ua.defined_level(picked), Level::Group);
        assert_eq!(ua.defined_level(same), Level::Group);
    }

    #[test]
    fn temporal_divergence_at_loop_exit() {
        for divergent in [true, false] {
            let Counted {
                mut m,
                counter,
                exit,
                ..
            } = counted_loop(divergent, false);
            let i32t = m.int(32);
            let header = 1;
            let k = group(&mut m, header);
            let five = m.i32(5);
            let fixed = m.bin(header, Bin::Add, k, five);
            let lcssa = m.phi(exit, i32t);
            m.set_phi(lcssa, vec![(counter, header)]);
            let after = m.bin(exit, Bin::Add, counter, five);
            let kept = m.bin(exit, Bin::Add, fixed, five);
            let ua = analyse(&m);
            let outside = if divergent { Level::Divergent } else { Level::Group };
            assert_eq!(ua.defined_level(counter), Level::Group);
            assert_eq!(ua.at(counter, header), Level::Group);
            assert!(ua.is_group_at(counter, header));
            assert_eq!(ua.at(counter, exit), outside);
            assert_eq!(ua.level(counter), outside);
            assert_eq!(ua.defined_level(lcssa), outside);
            assert_eq!(ua.defined_level(after), outside);
            assert_eq!(ua.defined_level(kept), Level::Group);
            assert_eq!(ua.level(fixed), Level::Group);
        }
    }

    #[test]
    fn wave_op_inside_loop_versus_after_it() {
        for divergent in [true, false] {
            let Counted {
                mut m,
                counter,
                exit,
                latch,
                ..
            } = counted_loop(divergent, false);
            let header = 1;
            let tid = thread(&mut m, header);
            let inside = first_lane(&mut m, header, tid);
            let g = group(&mut m, 0);
            let invariant = first_lane(&mut m, header, g);
            let carried = first_lane(&mut m, header, counter);
            let one = m.i32(1);
            let used = m.bin(latch, Bin::Add, inside, one);
            let after = first_lane(&mut m, exit, tid);
            let mixed = m.bin(exit, Bin::Add, inside, after);
            let ua = analyse(&m);
            let outside = if divergent { Level::Divergent } else { Level::Wave };
            assert_eq!(ua.defined_level(inside), Level::Wave);
            assert_eq!(ua.at(inside, latch), Level::Wave);
            assert_eq!(ua.defined_level(used), Level::Wave);
            assert_eq!(ua.at(inside, exit), outside);
            assert_eq!(ua.defined_level(after), Level::Wave);
            assert_eq!(ua.defined_level(mixed), outside);
            assert_eq!(ua.level(inside), outside);
            assert!(ua.is_wave_at(inside, latch));
            assert_eq!(ua.is_wave(inside), !divergent);
            assert_eq!(ua.defined_level(invariant), Level::Group);
            assert_eq!(ua.at(invariant, exit), Level::Group);
            assert_eq!(ua.defined_level(carried), Level::Group);
            let carried_outside = if divergent { Level::Divergent } else { Level::Group };
            assert_eq!(ua.at(carried, exit), carried_outside);
        }
    }

    fn bind_table(m: &mut Module, b: usize, register: u32) -> V {
        use crate::emit::shader::ROOT_CBV_SPACE;
        let i32t = m.int(32);
        let i8t = m.int(8);
        let handle_ty = m.named_struct("dx.types.Handle", vec![]);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let lower = m.i32(register);
        let space = m.i32(ROOT_CBV_SPACE);
        let class = m.i8(0);
        let bind = m.aggregate(bind_ty, &[lower, lower, space, class]);
        let zero = m.i32(0);
        let no = m.bool(false);
        let raw = dx(m, b, "dx.op.createHandleFromBinding", handle_ty, 217, &[bind, zero, no]);
        let kind = m.i32(11);
        let props = m.aggregate(props_ty, &[kind, zero]);
        dx(m, b, "dx.op.annotateHandle", handle_ty, 216, &[raw, props])
    }

    fn raw_load(m: &mut Module, b: usize, handle: V, index: V) -> V {
        let i32t = m.int(32);
        let undef = m.undef(i32t);
        let mask = m.i8(1);
        let align = m.i32(4);
        let ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        dx(m, b, "dx.op.rawBufferLoad.i32", ret, 139, &[handle, index, undef, mask, align])
    }

    fn raw_store(m: &mut Module, b: usize, handle: V, index: V, load: V) {
        let i32t = m.int(32);
        let void = m.void();
        let undef = m.undef(i32t);
        let word = m.extract(b, load, 0);
        dx(m, b, "dx.op.rawBufferStore.i32", void, 140, &[handle, index, undef, word]);
    }

    fn table_module(register: u32) -> (Module, V) {
        let mut m = module();
        let b = m.new_block();
        let handle = bind_table(&mut m, b, register);
        let index = group(&mut m, b);
        let load = raw_load(&mut m, b, handle, index);
        raw_store(&mut m, b, handle, index, load);
        m.terminate(b, Term::Ret);
        (m, load)
    }

    #[test]
    fn slot_table_load_gated_by_its_flag() {
        use crate::emit::shader::SLOT_TABLES;
        use crate::emit::with_e3_uniform_viewid;
        let (m, load) = table_module(SLOT_TABLES as u32);
        let legacy = |on: bool| {
            with_e3_uniform_viewid(on, || {
                let mut memo = vec![None; m.insts.len()];
                super::super::uniformity::uniform(&m, load, &mut memo, 16)
            })
        };
        let plain = |on: bool| with_e3_uniform_viewid(on, || UniformAnalysis::new(&m, Scope::plain()).defined_level(load));
        assert!(!legacy(false));
        assert!(legacy(true));
        assert_eq!(plain(false), Level::Wave);
        assert_eq!(plain(true), Level::Group);
        assert_eq!(analyse(&m).defined_level(load), Level::Group);

        let (m, load) = table_module(SLOT_TABLES as u32 + 7);
        for on in [false, true] {
            assert_eq!(
                with_e3_uniform_viewid(on, || UniformAnalysis::new(&m, Scope::plain()).defined_level(load)),
                Level::Wave
            );
        }
    }

    #[test]
    fn table_load_stays_steady_across_a_divergent_exit_with_its_flag_off() {
        use crate::emit::shader::SLOT_TABLES;
        use crate::emit::with_e3_uniform_viewid;
        for (register, outside) in [(SLOT_TABLES as u32, Level::Wave), (SLOT_TABLES as u32 + 7, Level::Divergent)] {
            let Counted { mut m, exit, .. } = counted_loop(true, false);
            let header = 1;
            let handle = bind_table(&mut m, 0, register);
            let index = group(&mut m, 0);
            let load = raw_load(&mut m, header, handle, index);
            raw_store(&mut m, exit, handle, index, load);
            let ua = with_e3_uniform_viewid(false, || UniformAnalysis::new(&m, Scope::plain()));
            assert_eq!(ua.defined_level(load), Level::Wave);
            assert_eq!(ua.at(load, exit), outside);
        }
    }

    #[test]
    fn single_wave_group_maps_wave_to_group() {
        let mut m = module();
        let b = m.new_block();
        let tid = thread(&mut m, b);
        let first = first_lane(&mut m, b, tid);
        m.terminate(b, Term::Ret);
        let narrow = Scope {
            host_tables: true,
            wave_is_group: true,
        };
        assert_eq!(UniformAnalysis::new(&m, narrow).level(first), Level::Group);
        assert_eq!(analyse(&m).level(first), Level::Wave);
        assert_eq!(UniformAnalysis::new(&m, narrow).level(tid), Level::Divergent);
    }

    #[test]
    fn select_between_value_and_its_first_lane() {
        let mut m = module();
        let b = m.new_block();
        let tid = thread(&mut m, b);
        let g = group(&mut m, b);
        let zero = m.i32(0);
        let c = m.cmp(b, pred::EQ, tid, zero);
        let g_first = first_lane(&mut m, b, g);
        let kept = m.select(b, c, g, g_first);
        let t_first = first_lane(&mut m, b, tid);
        let mixed = m.select(b, c, tid, t_first);
        let plain = m.select(b, c, g, zero);
        m.terminate(b, Term::Ret);
        let ua = analyse(&m);
        assert_eq!(ua.level(kept), Level::Group);
        assert_eq!(ua.level(mixed), Level::Divergent);
        assert_eq!(ua.level(plain), Level::Divergent);
    }

    #[test]
    fn irreducible_cycles_fall_back_to_divergent_phis() {
        let mut m = module();
        let i32t = m.int(32);
        let entry = m.new_block();
        let a = m.new_block();
        let b = m.new_block();
        let exit = m.new_block();
        let g = group(&mut m, entry);
        let zero = m.i32(0);
        let c = m.cmp(entry, pred::EQ, g, zero);
        m.terminate(entry, Term::CondBr(c, a, b));
        let p = m.phi(a, i32t);
        m.terminate(a, Term::CondBr(c, b, exit));
        m.terminate(b, Term::Br(a));
        m.set_phi(p, vec![(zero, entry), (g, b)]);
        let sum = m.bin(exit, Bin::Add, g, g);
        m.terminate(exit, Term::Ret);
        let ua = analyse(&m);
        assert!(!ua.reducible());
        assert_eq!(ua.level(p), Level::Divergent);
        assert_eq!(ua.level(sum), Level::Group);
    }

    #[test]
    #[ignore]
    fn corpus_oracle() {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        use std::path::PathBuf;
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let Ok(dir) = std::env::var("LARP_UNIFORM_ORACLE_CORPUS") else {
            return;
        };
        let out = PathBuf::from(std::env::var("LARP_UNIFORM_ORACLE_OUT").expect("LARP_UNIFORM_ORACLE_OUT"));
        let threads: usize = std::env::var("LARP_UNIFORM_ORACLE_THREADS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8);
        crate::emit::set_host_max_wave(32);
        crate::emit::set_host_nvidia(true);
        crate::emit::set_host_blackwell(true);
        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("dxbc"))
            .collect();
        files.sort();
        let next = AtomicUsize::new(0);
        let total = Mutex::new(oracle::Tally::default());
        let lines = Mutex::new(Vec::new());
        std::thread::scope(|s| {
            for _ in 0..threads {
                std::thread::Builder::new()
                    .stack_size(256 << 20)
                    .spawn_scoped(s, || {
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            let Some(path) = files.get(i) else { break };
                            let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
                            let bytes = std::fs::read(path).unwrap();
                            oracle::arm(&stem);
                            let result = catch_unwind(AssertUnwindSafe(|| crate::emit::translate(&bytes)));
                            let tally = oracle::take().unwrap_or_default();
                            let line = match result {
                                Ok(Ok(o)) => format!("{stem}\tOK\t{}\t{}", o.dxil.len(), blake3::hash(&o.dxil).to_hex()),
                                Ok(Err(e)) => format!("{stem}\tERR\t0\t{e}"),
                                Err(_) => format!("{stem}\tPANIC\t0\t-"),
                            };
                            total.lock().unwrap().merge(tally);
                            lines.lock().unwrap().push(line);
                        }
                    })
                    .unwrap();
            }
        });
        let mut lines = lines.into_inner().unwrap();
        lines.sort();
        std::fs::create_dir_all(&out).unwrap();
        std::fs::write(out.join("hashes.tsv"), lines.join("\n") + "\n").unwrap();
        let total = total.into_inner().unwrap();
        std::fs::write(out.join("oracle.md"), total.render()).unwrap();
        std::fs::write(out.join("legacy-only.tsv"), total.legacy_table()).unwrap();
        eprintln!("ORACLE shaders={} analyses={}", lines.len(), total.analyses);
    }
}
