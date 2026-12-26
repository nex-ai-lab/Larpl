use super::pressure::post_dominators;
use super::wavec_barriers::{LdsRegion, TidVal};
use super::*;
use crate::emit::bitcode::{LdsState, Rmw};

const MAX_SLOTS: usize = 16;
const SYNC_AND_TGSM: u32 = 9;

#[derive(Clone, Copy)]
enum Access {
    Read(u32),
    Write(u32),
    Update(u32),
}

impl Access {
    fn read(self) -> Option<u32> {
        match self {
            Self::Read(k) | Self::Update(k) => Some(k),
            Self::Write(_) => None,
        }
    }

    fn write(self) -> Option<u32> {
        match self {
            Self::Write(k) | Self::Update(k) => Some(k),
            Self::Read(_) => None,
        }
    }
}

struct DynamicWrite {
    block: Option<usize>,
    region: LdsRegion,
    conditional: bool,
}

impl DynamicWrite {
    fn may_cover(&self, tree: &Tree, read: usize, slot: u32) -> bool {
        let Some(block) = self.block else { return false };
        // The first visit to a dominator necessarily precedes the write, even in a loop.
        if !matches!(self.region, LdsRegion::Top) && read != block && tree.dominates(read, block) {
            return false;
        }
        region_holds(&self.region, slot) && (!self.conditional || tree.dominates(block, read))
    }
}

struct Accesses {
    by_block: Vec<Vec<Access>>,
    dynamic: Vec<DynamicWrite>,
    minima: HashMap<u32, u32>,
}

struct Slots(Vec<u32>);

impl Slots {
    fn bit(&self, k: u32) -> Option<usize> {
        self.0.binary_search(&k).ok()
    }

    fn set(&self, state: &mut [u64], k: u32) {
        if let Some(i) = self.bit(k) {
            state[i / 64] |= 1 << (i % 64);
        }
    }

    fn has(&self, state: &[u64], k: u32) -> bool {
        self.bit(k).is_some_and(|i| state[i / 64] & (1 << (i % 64)) != 0)
    }
}

fn region_holds(region: &LdsRegion, k: u32) -> bool {
    match region {
        LdsRegion::Exact(bits) => bits.get(k as usize / 64).is_some_and(|w| w & (1 << (k % 64)) != 0),
        LdsRegion::Interval(lo, hi) => (*lo..=*hi).contains(&k),
        LdsRegion::Top => true,
    }
}

fn postdominates(ipdom: &[usize], j: usize, mut b: usize) -> bool {
    loop {
        if b == j {
            return true;
        }
        match ipdom.get(b) {
            Some(&next) if next != b && next != usize::MAX => b = next,
            _ => return false,
        }
    }
}

impl Module {
    pub(super) fn pass_lds_init(&mut self, ctx: &OptContext) -> bool {
        if !ctx.is_compute || self.blocks.is_empty() {
            return false;
        }
        let LdsState::Valid { global, dwords } = self.resolve_lds_state() else {
            return false;
        };
        let tree = self.dominator_tree();
        let group = match ctx.threads {
            // Pairing already halves NumThreads and spells lane B as lane A + 32.
            Some(t) if ctx.host_wave == 32 && (!self.lane_pairs || t == [32, 1, 1]) => t.iter().product(),
            _ => 0,
        };
        let Some(accesses) = self.lds_slot_accesses(&tree, global, dwords, group) else {
            return false;
        };
        let slots = self.unwritten_lds_reads(ctx, &tree, &accesses, group);
        if slots.is_empty() || slots.len() > MAX_SLOTS {
            return false;
        }
        let shared = slots.iter().any(|&k| {
            accesses.by_block.iter().flatten().any(|a| a.write() == Some(k))
                || accesses.dynamic.iter().any(|w| region_holds(&w.region, k))
        });
        self.init_lds_slots_at_entry(global, &slots, shared, &accesses.minima);
        true
    }

    // Guarded DS instructions keep the inactive address in the other select arm.
    fn lds_index_range(
        &self,
        index: V,
        guard: Option<V>,
        group: u32,
        depth: u8,
        selected: &mut bool,
    ) -> (u32, u32) {
        const UNKNOWN: (u32, u32) = (0, u32::MAX);
        if let Some((32, n)) = self.int_k(index) {
            return (n as u32, n as u32);
        }
        let V::Inst(i) = index else { return UNKNOWN };
        if depth == 0 {
            return UNKNOWN;
        }
        let mut bounds = |v| self.lds_index_range(v, guard, group, depth - 1, selected);
        match self.insts[i as usize].op {
            Op::Select(c, yes, _) if guard.is_some_and(|g| self.wc_implies(g, c)) => {
                let range = bounds(yes);
                *selected = true;
                range
            }
            Op::Bin(Bin::Add, a, b, _) => {
                let (al, ah) = bounds(a);
                let (bl, bh) = bounds(b);
                ah.checked_add(bh).map_or(UNKNOWN, |hi| (al + bl, hi))
            }
            Op::Bin(Bin::Or, a, b, _) => (bounds(a).0.max(bounds(b).0), u32::MAX),
            Op::Bin(Bin::LShr, a, b, _) => {
                let Some((32, n @ 0..32)) = self.int_k(b) else { return UNKNOWN };
                let (lo, hi) = bounds(a);
                (lo >> n, hi >> n)
            }
            _ => self.wc_u32_interval(index, group, depth).unwrap_or(UNKNOWN),
        }
    }

    // The same predicate selects both the active byte address and the load result.
    fn masked_lds_read(&self, b: usize, load: u32, index: V) -> Option<u32> {
        let op = |v| match v {
            V::Inst(i) => Some(&self.insts[i as usize].op),
            _ => None,
        };
        let Op::Select(valid, raw, _) = *op(index)? else { return None };
        let Op::Bin(Bin::LShr, bytes, shift, _) = *op(raw)? else { return None };
        let Op::Select(active, addr, _) = *op(bytes)? else { return None };
        let (32, offset) = self.int_k(addr)? else { return None };
        if self.int_k(shift) != Some((32, 2)) {
            return None;
        }
        self.blocks[b].body.iter().any(|&id| {
            matches!(self.insts[id as usize].op, Op::Select(c, value, _) if c == active
                && matches!(op(value), Some(Op::Select(g, V::Inst(i), _)) if *g == valid && *i == load))
        }).then_some((offset >> 2) as u32)
    }

    fn lds_slot_accesses(&self, tree: &Tree, global: V, dwords: u32, group: u32) -> Option<Accesses> {
        let mut by_block = vec![Vec::new(); self.blocks.len()];
        let mut dynamic = Vec::new();
        let mut minima = HashMap::default();
        let mut literals = HashMap::default();
        let mut uses = None;
        for &b in &tree.order {
            let guard = match tree.preds[b].as_slice() {
                &[p] => match self.blocks[p].term {
                    Some(Term::CondBr(c, t, f)) if t == b && f != b => Some(c),
                    _ => None,
                },
                _ => None,
            };
            for &id in &self.blocks[b].body {
                let (ptr, access, writes): (V, fn(u32) -> Access, bool) = match self.insts[id as usize].op {
                    Op::Load(p) => (p, Access::Read, false),
                    Op::Store(p, _) => (p, Access::Write, true),
                    Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, _, _) => (p, Access::Update, true),
                    _ => continue,
                };
                if !self.wc_is_lds_ptr(ptr) {
                    continue;
                }
                let index = self.wc_lds_gep(ptr, global)?;
                if matches!(self.insts[id as usize].op, Op::AtomicRmw(Rmw::Add, ..))
                    && uses.get_or_insert_with(|| self.operand_use_counts())[id as usize] == 0
                {
                    // A discarded fetch-add is neither an observed value nor an initializer.
                    let region = match self.int_k(index) {
                        Some((32, k)) if k < u64::from(dwords) => LdsRegion::Interval(k as u32, k as u32),
                        Some(_) => return None,
                        None => self.wc_lds_store_region(index, None, None, group),
                    };
                    dynamic.push(DynamicWrite { block: None, region, conditional: false });
                    continue;
                }
                match self.int_k(index) {
                    Some((32, k)) if k < u64::from(dwords) => {
                        let slot = k as u32;
                        by_block[b].push(access(slot));
                        if let Op::Store(_, v) = self.insts[id as usize].op
                            && let Some((32, value)) = self.int_k(v)
                        {
                            literals.entry(slot).or_insert(value as u32);
                        }
                    }
                    Some(_) => return None,
                    None if writes => {
                        let mut selected = false;
                        let (lo, hi) = self.lds_index_range(index, guard, group, 10, &mut selected);
                        let structural = guard.is_some_and(|c| {
                            let mut memo = HashMap::default();
                            if lo == hi
                                && matches!(self.insts[id as usize].op, Op::Store(..))
                                && let V::Inst(i) = c
                                && let Op::Bin(Bin::And, x, y, _) = self.insts[i as usize].op
                            {
                                return [x, y].iter().any(|&v| self.thread_structural(v, 32, &mut memo));
                            }
                            self.thread_structural(c, 32, &mut memo)
                        });
                        if lo == hi && lo < dwords && !structural {
                            by_block[b].push(access(lo));
                            if matches!(self.insts[id as usize].op, Op::AtomicRmw(Rmw::UMin, ..)) {
                                minima.insert(lo, literals.get(&lo).copied().unwrap_or(u32::MAX));
                            }
                            continue;
                        }
                        // Paired conditional scatters can involve distinct active masks for A and B.
                        let region = if self.lane_pairs && guard.is_some() && lo != hi {
                            LdsRegion::Top
                        } else {
                            match self.wc_lds_store_region(index, None, None, group) {
                                LdsRegion::Top => LdsRegion::Interval(lo, hi),
                                r => r,
                            }
                        };
                        let conditional = selected && !structural && !self.lane_pairs;
                        dynamic.push(DynamicWrite { block: Some(b), region, conditional });
                    }
                    None => {
                        if let Some(slot) = self.masked_lds_read(b, id, index)
                            && slot < dwords
                        {
                            by_block[b].push(Access::Read(slot));
                        }
                    }
                }
            }
        }
        Some(Accesses { by_block, dynamic, minima })
    }

    fn unwritten_lds_reads(&self, ctx: &OptContext, tree: &Tree, accesses: &Accesses, group: u32) -> Vec<u32> {
        let mut candidates: Vec<u32> = accesses.by_block.iter().flatten().filter_map(|a| a.read()).collect();
        candidates.sort_unstable();
        candidates.dedup();
        if candidates.is_empty() {
            return candidates;
        }
        let uniform = UniformAnalysis::new(self, Scope::of_context(ctx));
        if !uniform.reducible() {
            return Vec::new();
        }
        let slots = Slots(candidates);
        let ipdom = post_dominators(self, tree);
        let full = self.full_blocks(tree, &ipdom, &uniform);
        let mut joined = vec![Vec::new(); self.blocks.len()];
        for &w in &tree.order {
            let written: Vec<u32> = accesses.by_block[w]
                .iter()
                .filter_map(|a| a.write())
                .filter(|&k| slots.bit(k).is_some())
                .collect();
            if !written.is_empty()
                && let Some(j) = self.write_join(tree, &ipdom, &full, w, group)
            {
                joined[j].extend(written);
            }
        }
        let words = slots.0.len().div_ceil(64);
        let mut out: Vec<Option<Vec<u64>>> = vec![None; self.blocks.len()];
        let entry_state = |b: usize, out: &[Option<Vec<u64>>]| -> Option<Vec<u64>> {
            let mut state = if b == 0 {
                vec![0; words]
            } else {
                let mut met: Option<Vec<u64>> = None;
                for p in tree.preds[b].iter().filter_map(|&p| out[p].as_ref()) {
                    met = Some(match met {
                        None => p.clone(),
                        Some(m) => m.iter().zip(p).map(|(a, b)| a & b).collect(),
                    });
                }
                met?
            };
            for &k in &joined[b] {
                slots.set(&mut state, k);
            }
            Some(state)
        };
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &tree.order {
                let Some(mut state) = entry_state(b, &out) else { continue };
                for k in accesses.by_block[b].iter().filter_map(|a| a.write()) {
                    slots.set(&mut state, k);
                }
                if out[b].as_ref() != Some(&state) {
                    out[b] = Some(state);
                    changed = true;
                }
            }
        }
        let mut unwritten = Vec::new();
        for &b in &tree.order {
            let Some(mut state) = entry_state(b, &out) else { continue };
            for &a in &accesses.by_block[b] {
                if let Some(k) = a.read()
                    && !slots.has(&state, k)
                    && !accesses.dynamic.iter().any(|w| w.may_cover(tree, b, k))
                {
                    unwritten.push(k);
                }
                if let Some(k) = a.write() {
                    slots.set(&mut state, k);
                }
            }
        }
        unwritten.sort_unstable();
        unwritten.dedup();
        unwritten
    }

    fn full_blocks(&self, tree: &Tree, ipdom: &[usize], uniform: &UniformAnalysis) -> Vec<bool> {
        let mut full = vec![false; self.blocks.len()];
        let mut memo = HashMap::default();
        full[0] = true;
        for &b in &tree.order[1..] {
            let d = tree.idom[b];
            full[b] = (full[d] && postdominates(ipdom, b, d))
                || match *tree.preds[b].as_slice() {
                    [p] => {
                        full[p]
                            && match self.blocks[p].term {
                                Some(Term::Br(_)) => true,
                                Some(Term::CondBr(c, _, _)) => {
                                    uniform.is_group_at(c, p) || self.read_only_uniform(c, 32, &mut memo)
                                }
                                _ => false,
                            }
                    }
                    _ => false,
                };
        }
        full
    }

    fn write_join(&self, tree: &Tree, ipdom: &[usize], full: &[bool], w: usize, group: u32) -> Option<usize> {
        let mut conds = Vec::new();
        let mut memo = HashMap::default();
        let mut a = w;
        while a != 0 {
            let d = tree.idom[a];
            if postdominates(ipdom, a, d) {
                a = d;
                continue;
            }
            let [p] = *tree.preds[a].as_slice() else { break };
            let Some(Term::CondBr(c, t, f)) = self.blocks[p].term else { break };
            // A lane witnessing !arg also witnesses the false edge of a single-wave vote.
            let c = match self.dx_family(c) {
                Some(("waveAllTrue", [_, arg])) if group == 32 && f == a => *arg,
                _ => c,
            };
            if t == f || !self.thread_structural(c, 16, &mut memo) {
                break;
            }
            conds.push((c, t == a));
            a = p;
        }
        if conds.is_empty() || !full[a] || !self.some_thread_takes(&conds, group) {
            return None;
        }
        let mut j = ipdom[a];
        while j < self.blocks.len() {
            if postdominates(ipdom, j, w) && tree.rpo[j] > tree.rpo[w] && tree.dominates(a, j) {
                return Some(j);
            }
            j = ipdom[j];
        }
        None
    }

    fn some_thread_takes(&self, conds: &[(V, bool)], group: u32) -> bool {
        group == 0
            || (0..group).any(|t| {
                conds.iter().all(|&(c, sense)| match self.wc_eval_tid_expr(c, t, 24) {
                    Some(TidVal::I1(taken)) => taken == sense,
                    _ => true,
                })
            })
    }

    fn thread_structural(&self, v: V, depth: u8, memo: &mut HashMap<V, bool>) -> bool {
        let V::Inst(i) = v else {
            return matches!(v, V::Const(_));
        };
        if let Some(&known) = memo.get(&v) {
            return known;
        }
        let structural = depth > 0
            && match &self.insts[i as usize].op {
                Op::Bin(Bin::Add, a, b, _) if self.dispatch_offset(*a, *b) || self.dispatch_offset(*b, *a) => true,
                Op::Bin(_, a, b, _) | Op::Cmp(_, a, b) => {
                    self.thread_structural(*a, depth - 1, memo) && self.thread_structural(*b, depth - 1, memo)
                }
                Op::Select(c, a, b) => [*c, *a, *b].iter().all(|&x| self.thread_structural(x, depth - 1, memo)),
                Op::Cast(_, a) => self.thread_structural(*a, depth - 1, memo),
                Op::Call(f, args) => {
                    let name = self.wc_dx_name(*f);
                    match name.split('.').next().unwrap_or(name) {
                        "flattenedThreadIdInGroup" | "threadIdInGroup" | "threadId" | "groupId"
                        | "waveGetLaneIndex" => true,
                        "waveReadLaneFirst" | "unary" | "unaryBits" | "binary" | "tertiary" | "quaternary" => {
                            args.iter().all(|&x| self.thread_structural(x, depth - 1, memo))
                        }
                        _ => false,
                    }
                }
                _ => false,
            };
        memo.insert(v, structural);
        structural
    }

    fn dx_family(&self, v: V) -> Option<(&str, &[V])> {
        let V::Inst(i) = v else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else { return None };
        let name = self.wc_dx_name(*f);
        Some((name.split('.').next().unwrap_or(name), args))
    }

    fn dispatch_offset(&self, group: V, offset: V) -> bool {
        let V::Inst(i) = offset else { return false };
        matches!(self.dx_family(group), Some(("groupId", _)))
            && matches!(self.insts[i as usize].op, Op::Extract(row, _)
                if matches!(self.dx_family(row), Some(("cbufferLoadLegacy", args))
                    if args.get(2).is_some_and(|&r| self.int_k(r).is_some())))
    }

    fn read_only_uniform(&self, v: V, depth: u8, memo: &mut HashMap<V, bool>) -> bool {
        let V::Inst(i) = v else {
            return matches!(v, V::Const(_));
        };
        if let Some(&known) = memo.get(&v) {
            return known;
        }
        let uniform = depth > 0
            && match &self.insts[i as usize].op {
                Op::Bin(_, a, b, _) | Op::Cmp(_, a, b) => {
                    self.read_only_uniform(*a, depth - 1, memo) && self.read_only_uniform(*b, depth - 1, memo)
                }
                Op::Select(c, a, b) => [*c, *a, *b].iter().all(|&x| self.read_only_uniform(x, depth - 1, memo)),
                Op::Cast(_, a) | Op::Extract(a, _) => self.read_only_uniform(*a, depth - 1, memo),
                Op::Call(..) => match self.dx_family(v) {
                    Some(("groupId", _)) => true,
                    Some((
                        "cbufferLoadLegacy" | "annotateHandle" | "createHandleFromBinding" | "createHandleFromHeap"
                        | "unary" | "unaryBits" | "binary" | "tertiary" | "quaternary",
                        args,
                    )) => args.iter().all(|&x| self.read_only_uniform(x, depth - 1, memo)),
                    Some(("rawBufferLoad" | "bufferLoad", args)) => {
                        args.get(1).is_some_and(|&h| !self.is_uav_handle(h))
                            && args.iter().all(|&x| self.read_only_uniform(x, depth - 1, memo))
                    }
                    _ => false,
                },
                _ => false,
            };
        memo.insert(v, uniform);
        uniform
    }

    fn init_lds_slots_at_entry(&mut self, global: V, slots: &[u32], shared: bool, minima: &HashMap<u32, u32>) {
        let start = self.blocks[0].body.len();
        for &k in slots {
            let index = self.i32(k);
            let ptr = self.element(0, global, index);
            let initial = self.i32(minima.get(&k).copied().unwrap_or(0));
            self.store(0, ptr, initial);
        }
        if shared && !self.entry_barrier_leads(start) {
            let (void, i32t) = (self.void(), self.int(32));
            let ty = self.func_ty(void, vec![i32t, i32t]);
            let barrier = self.function("dx.op.barrier", ty, Some(Attr::NoDuplicate), false);
            let (op, mode) = (self.i32(80), self.i32(SYNC_AND_TGSM));
            self.call(0, barrier, vec![op, mode]);
        }
        let fresh: Vec<u32> = self.blocks[0].body.drain(start..).collect();
        self.blocks[0].body.splice(0..0, fresh);
    }

    fn entry_barrier_leads(&self, end: usize) -> bool {
        for &id in &self.blocks[0].body[..end] {
            if let Some(mode) = self.barrier_mode(id) {
                return mode & SYNC_AND_TGSM == SYNC_AND_TGSM;
            }
            if let Op::Load(p) | Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, _, _) =
                self.insts[id as usize].op
                && self.wc_is_lds_ptr(p)
            {
                return false;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Kit {
        m: Module,
        entry: usize,
        lds: V,
        sink: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let (void, i32t) = (m.void(), m.int(32));
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let entry = m.new_block();
        let arr = m.array(64, i32t);
        let lds = m.global("lds", arr, 3);
        let sink_ty = m.func_ty(void, vec![i32t, i32t]);
        let sink = m.function("dx.op.bufferStore.i32", sink_ty, Some(Attr::NoUnwind), false);
        Kit { m, entry, lds, sink }
    }

    fn ctx() -> OptContext {
        OptContext {
            is_compute: true,
            threads: Some([64, 1, 1]),
            wave_size: Some(32),
            host_wave: 32,
            total_lds_dwords: 64,
            ..OptContext::default()
        }
    }

    fn dx(m: &mut Module, b: usize, name: &str, attr: Attr, args: &[u32]) -> V {
        let i32t = m.int(32);
        let ty = m.func_ty(i32t, vec![i32t; args.len()]);
        let f = m.function(&format!("dx.op.{name}"), ty, Some(attr), false);
        let args = args.iter().map(|&a| m.i32(a)).collect();
        m.call(b, f, args)
    }

    fn tid(m: &mut Module, b: usize) -> V {
        dx(m, b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, &[96])
    }

    fn data(m: &mut Module, b: usize) -> V {
        let t = tid(m, b);
        let i32t = m.int(32);
        let ty = m.func_ty(i32t, vec![i32t, i32t]);
        let f = m.function("dx.op.bufferLoad.i32", ty, Some(Attr::ReadOnly), false);
        let op = m.i32(68);
        m.call(b, f, vec![op, t])
    }

    fn barrier(m: &mut Module, b: usize) {
        let (void, i32t) = (m.void(), m.int(32));
        let ty = m.func_ty(void, vec![i32t, i32t]);
        let f = m.function("dx.op.barrier", ty, Some(Attr::NoDuplicate), false);
        let (op, mode) = (m.i32(80), m.i32(SYNC_AND_TGSM));
        m.call(b, f, vec![op, mode]);
    }

    fn store(k: &mut Kit, b: usize, slot: u32, value: u32) {
        let (index, value) = (k.m.i32(slot), k.m.i32(value));
        let ptr = k.m.element(b, k.lds, index);
        k.m.store(b, ptr, value);
    }

    fn read_out(k: &mut Kit, b: usize, slot: u32) {
        let index = k.m.i32(slot);
        let ptr = k.m.element(b, k.lds, index);
        let value = k.m.load(b, ptr);
        let zero = k.m.i32(0);
        k.m.call(b, k.sink, vec![zero, value]);
    }

    fn guarded_write(k: &mut Kit, cond: V, slot: u32) -> usize {
        let (write, join) = (k.m.new_block(), k.m.new_block());
        k.m.terminate(k.entry, Term::CondBr(cond, write, join));
        store(k, write, slot, 7);
        k.m.terminate(write, Term::Br(join));
        join
    }

    fn entry_zero_slots(m: &Module) -> Vec<u32> {
        let LdsState::Valid { global, .. } = m.resolve_lds_state() else { return Vec::new() };
        m.blocks[0]
            .body
            .iter()
            .filter_map(|&id| match m.insts[id as usize].op {
                Op::Store(p, v) if m.int_k(v) == Some((32, 0)) => {
                    m.wc_lds_gep(p, global).and_then(|i| m.int_k(i)).map(|(_, k)| k as u32)
                }
                _ => None,
            })
            .collect()
    }

    fn barrier_blocks(m: &Module) -> Vec<usize> {
        (0..m.blocks.len())
            .flat_map(|b| m.blocks[b].body.iter().filter(|&&id| m.barrier_mode(id).is_some()).map(move |_| b))
            .collect()
    }

    fn thread_zero_init_behind(k: &mut Kit, guard: impl FnOnce(&mut Module, usize) -> V) {
        let entry = k.entry;
        let (exit, body) = (k.m.new_block(), k.m.new_block());
        let gone = guard(&mut k.m, entry);
        k.m.terminate(entry, Term::CondBr(gone, exit, body));
        k.m.terminate(exit, Term::Ret);
        let t = tid(&mut k.m, body);
        let zero = k.m.i32(0);
        let first = k.m.cmp(body, pred::EQ, t, zero);
        let (write, join) = (k.m.new_block(), k.m.new_block());
        k.m.terminate(body, Term::CondBr(first, write, join));
        store(k, write, 0, 7);
        k.m.terminate(write, Term::Br(join));
        barrier(&mut k.m, join);
        read_out(k, join, 0);
        k.m.terminate(join, Term::Ret);
    }

    fn srv_word(m: &mut Module, b: usize, index: V) -> V {
        let i32t = m.int(32);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let (raw, none) = (m.i32(11), m.i32(0));
        let props = m.aggregate(props_ty, &[raw, none]);
        let heap = dx(m, b, "createHandleFromHeap", Attr::ReadNone, &[218, 3, 0, 0]);
        let annotate_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
        let annotate = m.function("dx.op.annotateHandle", annotate_ty, Some(Attr::ReadNone), false);
        let op = m.i32(216);
        let srv = m.call(b, annotate, vec![op, heap, props]);
        let load_ty = m.func_ty(i32t, vec![i32t; 4]);
        let load = m.function("dx.op.rawBufferLoad.i32", load_ty, Some(Attr::ReadOnly), false);
        let op = m.i32(139);
        m.call(b, load, vec![op, srv, index, none])
    }

    fn cbuffer_word(m: &mut Module, b: usize) -> V {
        let i32t = m.int(32);
        let row_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let ty = m.func_ty(row_ty, vec![i32t; 3]);
        let f = m.function("dx.op.cbufferLoadLegacy.i32", ty, Some(Attr::ReadOnly), false);
        let args = [59, 0, 1].iter().map(|&a| m.i32(a)).collect();
        let row = m.call(b, f, args);
        m.extract(b, row, 0)
    }

    #[test]
    fn unwritten_const_lds_read_zero_initialized_at_entry_without_barrier() {
        let mut k = kit();
        let entry = k.entry;
        tid(&mut k.m, entry);
        read_out(&mut k, entry, 15);
        k.m.terminate(entry, Term::Ret);
        assert!(k.m.pass_lds_init(&ctx()));
        assert_eq!(entry_zero_slots(&k.m), [15]);
        assert!(barrier_blocks(&k.m).is_empty(), "every thread reads back only its own zero");
        let zeroed = k.m.blocks[0].body.iter().position(|&id| matches!(k.m.insts[id as usize].op, Op::Store(..)));
        let read = k.m.blocks[0].body.iter().position(|&id| matches!(k.m.insts[id as usize].op, Op::Load(_)));
        assert!(zeroed.unwrap() < read.unwrap());
    }

    #[test]
    fn cond_written_const_lds_read_zero_initialized_at_entry() {
        let mut k = kit();
        let entry = k.entry;
        barrier(&mut k.m, entry);
        let x = data(&mut k.m, entry);
        let zero = k.m.i32(0);
        let cond = k.m.cmp(entry, pred::NE, x, zero);
        let join = guarded_write(&mut k, cond, 2);
        barrier(&mut k.m, join);
        read_out(&mut k, join, 2);
        k.m.terminate(join, Term::Ret);
        assert!(k.m.pass_lds_init(&ctx()));
        assert_eq!(entry_zero_slots(&k.m), [2]);
        assert_eq!(barrier_blocks(&k.m), [0, join], "the entry barrier is reused");
    }

    #[test]
    fn thread_zero_init_after_divergent_early_out_zero_initialized_at_entry() {
        let mut k = kit();
        thread_zero_init_behind(&mut k, |m, b| {
            let x = data(m, b);
            let zero = m.i32(0);
            m.cmp(b, pred::EQ, x, zero)
        });
        let join = k.m.blocks.len() - 1;
        assert!(k.m.pass_lds_init(&ctx()));
        assert_eq!(entry_zero_slots(&k.m), [0]);
        assert_eq!(barrier_blocks(&k.m), [0, join]);
    }

    #[test]
    fn thread_zero_init_after_read_only_uniform_early_out_gets_no_extra_init() {
        let mut k = kit();
        thread_zero_init_behind(&mut k, |m, b| {
            let index = m.i32(136);
            let flags = srv_word(m, b, index);
            let one = m.i32(1);
            let bit = m.bin(b, Bin::And, flags, one);
            m.cmp(b, pred::EQ, bit, one)
        });
        assert!(!k.m.pass_lds_init(&ctx()));
    }

    #[test]
    fn thread_zero_init_after_per_thread_srv_early_out_zero_initialized_at_entry() {
        let mut k = kit();
        thread_zero_init_behind(&mut k, |m, b| {
            let t = tid(m, b);
            let flags = srv_word(m, b, t);
            let zero = m.i32(0);
            m.cmp(b, pred::EQ, flags, zero)
        });
        assert!(k.m.pass_lds_init(&ctx()));
        assert_eq!(entry_zero_slots(&k.m), [0]);
    }

    #[test]
    fn already_initialized_lds_gets_no_extra_init() {
        let mut k = kit();
        let entry = k.entry;
        let t = tid(&mut k.m, entry);
        let zero = k.m.i32(0);
        let first = k.m.cmp(entry, pred::EQ, t, zero);
        let join = guarded_write(&mut k, first, 0);
        barrier(&mut k.m, join);
        read_out(&mut k, join, 0);
        k.m.terminate(join, Term::Ret);
        let before = k.m.insts.len();
        assert!(!k.m.pass_lds_init(&ctx()));
        assert_eq!(k.m.insts.len(), before);
    }

    #[test]
    fn dispatch_thread_zero_init_gets_no_extra_init() {
        let mut k = kit();
        let entry = k.entry;
        let t = tid(&mut k.m, entry);
        let g = dx(&mut k.m, entry, "groupId.i32", Attr::ReadNone, &[94, 0]);
        let (six, zero) = (k.m.i32(6), k.m.i32(0));
        let base = k.m.bin(entry, Bin::Shl, g, six);
        let dispatch = k.m.bin(entry, Bin::Add, base, t);
        let first = k.m.cmp(entry, pred::EQ, dispatch, zero);
        let join = guarded_write(&mut k, first, 1);
        barrier(&mut k.m, join);
        read_out(&mut k, join, 1);
        k.m.terminate(join, Term::Ret);
        assert!(!k.m.pass_lds_init(&ctx()));
    }

    #[test]
    fn cbuffer_offset_dispatch_thread_zero_init_gets_no_extra_init() {
        let mut k = kit();
        let entry = k.entry;
        let t = tid(&mut k.m, entry);
        let g = dx(&mut k.m, entry, "groupId.i32", Attr::ReadNone, &[94, 0]);
        let offset = cbuffer_word(&mut k.m, entry);
        let (six, zero) = (k.m.i32(6), k.m.i32(0));
        let group = k.m.bin(entry, Bin::Add, g, offset);
        let base = k.m.bin(entry, Bin::Shl, group, six);
        let dispatch = k.m.bin(entry, Bin::Add, base, t);
        let first = k.m.cmp(entry, pred::EQ, zero, dispatch);
        let join = guarded_write(&mut k, first, 1);
        barrier(&mut k.m, join);
        read_out(&mut k, join, 1);
        k.m.terminate(join, Term::Ret);
        assert!(!k.m.pass_lds_init(&ctx()));
    }

    #[test]
    fn cbuffer_flag_skipping_thread_zero_init_zero_initialized_at_entry() {
        let mut k = kit();
        let entry = k.entry;
        let t = tid(&mut k.m, entry);
        let flag = cbuffer_word(&mut k.m, entry);
        let zero = k.m.i32(0);
        let on = k.m.cmp(entry, pred::NE, flag, zero);
        let first = k.m.cmp(entry, pred::EQ, t, zero);
        let both = k.m.bin(entry, Bin::And, on, first);
        let join = guarded_write(&mut k, both, 1);
        barrier(&mut k.m, join);
        read_out(&mut k, join, 1);
        k.m.terminate(join, Term::Ret);
        assert!(k.m.pass_lds_init(&ctx()));
        assert_eq!(entry_zero_slots(&k.m), [1]);
    }

    #[test]
    fn slot_a_thread_indexed_write_may_cover_gets_no_extra_init() {
        let mut k = kit();
        let entry = k.entry;
        let t = tid(&mut k.m, entry);
        let x = data(&mut k.m, entry);
        let zero = k.m.i32(0);
        let cond = k.m.cmp(entry, pred::NE, x, zero);
        let (write, join) = (k.m.new_block(), k.m.new_block());
        k.m.terminate(entry, Term::CondBr(cond, write, join));
        let ptr = k.m.element(write, k.lds, t);
        let one = k.m.i32(1);
        k.m.store(write, ptr, one);
        k.m.terminate(write, Term::Br(join));
        barrier(&mut k.m, join);
        read_out(&mut k, join, 3);
        k.m.terminate(join, Term::Ret);
        assert!(!k.m.pass_lds_init(&ctx()));
    }

    #[test]
    fn dynamic_write_keeps_wrapping_add_but_excludes_disjoint_slots() {
        for (op, masked, init) in [(Bin::Add, false, false), (Bin::Add, true, true), (Bin::Or, false, true)] {
            let mut k = kit();
            let b = k.entry;
            let x = data(&mut k.m, b);
            let mask = k.m.i32(7);
            let offset = if masked { k.m.bin(b, Bin::And, x, mask) } else { x };
            let eight = k.m.i32(8);
            let index = k.m.bin(b, op, eight, offset);
            let ptr = k.m.element(b, k.lds, index);
            k.m.store(b, ptr, x);
            read_out(&mut k, b, 3);
            k.m.terminate(b, Term::Ret);
            assert_eq!(k.m.pass_lds_init(&ctx()), init);
            assert!(barrier_blocks(&k.m).is_empty());
        }
    }

    #[test]
    fn a_later_dynamic_write_cannot_cover_the_first_read() {
        let mut k = kit();
        let b = k.entry;
        let t = tid(&mut k.m, b);
        read_out(&mut k, b, 3);
        let later = k.m.new_block();
        k.m.terminate(b, Term::Br(later));
        barrier(&mut k.m, later);
        let ptr = k.m.element(later, k.lds, t);
        k.m.store(later, ptr, t);
        k.m.terminate(later, Term::Ret);
        assert!(k.m.pass_lds_init(&ctx()));
        assert_eq!(entry_zero_slots(&k.m), [3]);
        assert_eq!(barrier_blocks(&k.m), [b, later]);
    }

    #[test]
    fn paired_lane_b_writes_do_not_cover_lane_a() {
        let mut k = kit();
        k.m.lane_pairs = true;
        let b = k.entry;
        let lane = dx(&mut k.m, b, "waveGetLaneIndex", Attr::ReadOnly, &[111]);
        let half = k.m.i32(32);
        let high = k.m.bin(b, Bin::Add, lane, half);
        let ptr = k.m.element(b, k.lds, high);
        k.m.store(b, ptr, lane);
        barrier(&mut k.m, b);
        read_out(&mut k, b, 2);
        read_out(&mut k, b, 34);
        k.m.terminate(b, Term::Ret);
        assert!(k.m.pass_lds_init(&OptContext { threads: Some([32, 1, 1]), ..ctx() }));
        assert_eq!(entry_zero_slots(&k.m), [2]);
    }

    #[test]
    fn guarded_byte_address_resolves_on_its_executing_edge() {
        let mut k = kit();
        let b = k.entry;
        let x = data(&mut k.m, b);
        let (zero, two, four) = (k.m.i32(0), k.m.i32(2), k.m.i32(4));
        let c = k.m.cmp(b, pred::NE, x, zero);
        let addr = k.m.select(b, c, zero, x);
        let bytes = k.m.bin(b, Bin::Add, addr, four);
        let slot = k.m.bin(b, Bin::LShr, bytes, two);
        let (write, join) = (k.m.new_block(), k.m.new_block());
        k.m.terminate(b, Term::CondBr(c, write, join));
        let ptr = k.m.element(write, k.lds, slot);
        k.m.atomic(write, Rmw::UMin, ptr, x);
        k.m.terminate(write, Term::Br(join));
        barrier(&mut k.m, join);
        read_out(&mut k, join, 1);
        k.m.terminate(join, Term::Ret);
        assert!(k.m.pass_lds_init(&ctx()));
        assert_eq!(barrier_blocks(&k.m), [b, join]);
        assert!(k.m.blocks[b].body.iter().any(|&id| matches!(
            k.m.insts[id as usize].op,
            Op::Store(_, v) if k.m.int_k(v) == Some((32, u64::from(u32::MAX)))
        )));
    }

    #[test]
    fn masked_counter_read_requires_the_active_address_and_result_to_agree() {
        for same in [false, true] {
            let mut k = kit();
            let b = k.entry;
            let x = data(&mut k.m, b);
            let (zero, two, four, limit) = (k.m.i32(0), k.m.i32(2), k.m.i32(4), k.m.i32(64));
            let active = k.m.cmp(b, pred::NE, x, zero);
            let other = k.m.cmp(b, pred::EQ, x, zero);
            let bytes = k.m.select(b, active, four, x);
            let raw = k.m.bin(b, Bin::LShr, bytes, two);
            let valid = k.m.cmp(b, pred::IULT, raw, limit);
            let slot = k.m.select(b, valid, raw, zero);
            let ptr = k.m.element(b, k.lds, slot);
            let loaded = k.m.load(b, ptr);
            let safe = k.m.select(b, valid, loaded, zero);
            let value = k.m.select(b, if same { active } else { other }, safe, x);
            k.m.call(b, k.sink, vec![zero, value]);
            k.m.terminate(b, Term::Ret);
            assert_eq!(k.m.pass_lds_init(&ctx()), same);
            if same {
                assert_eq!(entry_zero_slots(&k.m), [1]);
            }
        }
    }

    #[test]
    fn lane_zero_init_in_a_single_wave_cannot_be_bypassed_by_all_lanes_being_nonzero() {
        let mut k = kit();
        let b = k.entry;
        let lane = dx(&mut k.m, b, "waveGetLaneIndex", Attr::ReadOnly, &[111]);
        let zero = k.m.i32(0);
        let first = k.m.cmp(b, pred::EQ, lane, zero);
        let others = k.m.cmp(b, pred::NE, lane, zero);
        let (i1t, i32t) = (k.m.int(1), k.m.int(32));
        let ty = k.m.func_ty(i1t, vec![i32t, i1t]);
        let vote = k.m.function("dx.op.waveAllTrue", ty, Some(Attr::NoUnwind), false);
        let code = k.m.i32(114);
        let skip = k.m.call(b, vote, vec![code, others]);
        let (test, write, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(b, Term::CondBr(skip, join, test));
        k.m.terminate(test, Term::CondBr(first, write, join));
        store(&mut k, write, 3, 17);
        k.m.terminate(write, Term::Br(join));
        barrier(&mut k.m, join);
        read_out(&mut k, join, 3);
        k.m.terminate(join, Term::Ret);
        assert!(!k.m.pass_lds_init(&OptContext { threads: Some([32, 1, 1]), ..ctx() }));
    }

    #[test]
    fn entry_zero_init_survives_the_full_pipeline() {
        let mut k = kit();
        let entry = k.entry;
        let x = data(&mut k.m, entry);
        let zero = k.m.i32(0);
        let cond = k.m.cmp(entry, pred::NE, x, zero);
        let join = guarded_write(&mut k, cond, 2);
        barrier(&mut k.m, join);
        read_out(&mut k, join, 2);
        k.m.terminate(join, Term::Ret);
        k.m.optimise_with(ALL | D2, &ctx());
        assert_eq!(entry_zero_slots(&k.m), [2]);
        let entry_barrier = k.m.blocks[0].body.iter().position(|&id| k.m.barrier_mode(id).is_some());
        let zeroed = k.m.blocks[0].body.iter().position(|&id| matches!(k.m.insts[id as usize].op, Op::Store(..)));
        assert!(zeroed.unwrap() < entry_barrier.unwrap());
        assert!(k.m.blocks.iter().skip(1).all(|b| b.body.iter().all(|&id| {
            !matches!(k.m.insts[id as usize].op, Op::Store(_, v) if k.m.int_k(v) == Some((32, 0)))
        })));
    }
}
