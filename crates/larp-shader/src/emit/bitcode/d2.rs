//! Title-neutral D2 lifting passes over DXIL bitcode modules (`emit::bitcode::opt`):
//!
//! - [`super::opt::BARRIER`] (D2-1, bit 256): barrier necessity and uniform-reachability
//!   refinement for compute shaders.
//! - [`super::opt::LDSRANGE`] (D2-2, bit 512): proof-based LDS index range analysis and
//!   redundant bounds-check / clamp elimination.
//! - [`super::opt::WAVESPLIT`] (D2-3, bit 1024): wave64 split-wave uniform operation
//!   specialization and uniform cross-half exchange elimination.
//! - [`super::opt::DESCHOIST`] (D2-4, bit 2048): targeted descriptor/address
//!   materialization hoisting (with occupancy cap), adjacent scalar SRV load merging,
//!   and uniform guarding of `SLOT_SHIFTS` loads for in-heap buffers.
//! - [`super::opt::MEMFENCE`] (D2-5, bit 4096): effect-aware memory-barrier coalescing.
//!
//! Every pass here is 100% title-neutral (zero shader hashes or title constants) and
//! strictly preserves exact shader semantics and DXIL validity.

mod vote_lut;

use crate::det::{HashMap, HashSet};

use super::opt::{Effect, OptContext, Tree, map_operands, mask, resolve};
use super::uniform_analysis::{Level, Scope, UniformAnalysis};
use super::{Bin, Cast, Const, Module, Op, Term, TypeDef, V, for_each_operand, pred, successors};
use crate::emit::shader::{FLAT_TABLE_SPACE, PROMO_CBV_SPACE, ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES};

// DXIL barrier mode bits (`dx.op.barrier`, opcode 80).
const BARRIER_SYNC: u32 = 1;
const BARRIER_UAV_GLOBAL: u32 = 2;
const BARRIER_UAV_GROUP: u32 = 4;
const BARRIER_TGSM: u32 = 8;

// DXIL opcodes referenced structurally.
const DXOP_CBUFFER_LOAD_LEGACY: u64 = 59;
const DXOP_GET_DIMENSIONS: u64 = 72;
#[allow(dead_code)]
const DXOP_BARRIER: u64 = 80;
const DXOP_GROUP_ID: u64 = 94;
const DXOP_THREAD_ID_IN_GROUP: u64 = 95;
const DXOP_FLATTENED_TID: u64 = 96;
const DXOP_WAVE_LANE_INDEX: u64 = 111;
const DXOP_WAVE_ANY_TRUE: u64 = 113;
const DXOP_WAVE_ACTIVE_BALLOT: u64 = 116;
const DXOP_WAVE_READ_LANE_AT: u64 = 117;
const DXOP_WAVE_READ_LANE_FIRST: u64 = 118;
const DXOP_WAVE_ACTIVE_OP: u64 = 119;
const DXOP_WAVE_ACTIVE_BIT: u64 = 120;
const DXOP_RAW_BUFFER_LOAD: u64 = 139;
const DXOP_ANNOTATE_HANDLE: u64 = 216;
const DXOP_CREATE_HANDLE_BINDING: u64 = 217;
const DXOP_CREATE_HANDLE_HEAP: u64 = 218;
const DXOP_COUNTBITS: u64 = 31;
const DXOP_UMAX: u64 = 39;
const DXOP_UMIN: u64 = 40;

// Occupancy-protective hoisting caps for D2-4 (`DESCHOIST`).
const MAX_LOOP_LIVE_IN: usize = 48;
const MAX_HOIST_PER_LOOP: usize = 16;

// ---- Structural classification helpers ----

impl Module {
    fn dx_name(&self, f: u32) -> &str {
        let name = self.funcs.get(f as usize).map_or("", |func| func.name.as_str());
        name.strip_prefix("dx.op.").unwrap_or(name)
    }

    fn call_opcode(&self, args: &[V]) -> Option<u64> {
        self.int_k(*args.first()?).map(|(_, k)| k)
    }

    /// Returns `(kind, components)` from `dx.op.annotateHandle`, if `h` is one.
    pub(super) fn handle_annotation(&self, h: V) -> Option<(i64, i64)> {
        let V::Inst(a) = h else { return None };
        let Op::Call(f, args) = &self.insts[a as usize].op else {
            return None;
        };
        if self.funcs.get(*f as usize).is_none_or(|func| func.name != "dx.op.annotateHandle") {
            return None;
        }
        let V::Const(props) = *args.get(2)? else {
            return None;
        };
        let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
            return None;
        };
        match (
            &self.consts[*fields.first()? as usize].1,
            &self.consts[*fields.get(1)? as usize].1,
        ) {
            (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
            _ => None,
        }
    }

    fn is_slot_memory_handle(&self, h: V) -> bool {
        let V::Inst(a_id) = h else {
            return false;
        };
        let Op::Call(fa, a_args) = &self.insts[a_id as usize].op else {
            return false;
        };
        if self.funcs.get(*fa as usize).is_none_or(|f| f.name != "dx.op.annotateHandle") {
            return false;
        }
        let Some(&V::Inst(b_id)) = a_args.get(1) else {
            return false;
        };
        let Op::Call(fb, b_args) = &self.insts[b_id as usize].op else {
            return false;
        };
        if self.funcs.get(*fb as usize).is_none_or(|f| f.name != "dx.op.createHandleFromBinding") {
            return false;
        }
        let Some(&V::Const(bind)) = b_args.get(1) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
            return false;
        };
        let field = |n: usize| match self.consts.get(*fields.get(n)? as usize)?.1 {
            Const::Int(x) => Some(x as u64 & 0xffff_ffff),
            _ => None,
        };
        let mem = u64::from(crate::emit::shader::SLOT_MEMORY);
        field(2) == Some(u64::from(ROOT_CBV_SPACE))
            && field(3) == Some(0)
            && field(0).is_some_and(|lo| lo <= mem)
            && field(1).is_some_and(|hi| mem <= hi)
    }

    pub(in crate::emit) fn is_uav_handle(&self, h: V) -> bool {
        // Conservative: if annotation is missing, assume it could be a UAV.
        self.handle_annotation(h)
            .is_none_or(|(kind, _)| kind & 0x1000 != 0)
    }

    fn is_rov_handle(&self, h: V) -> bool {
        self.handle_annotation(h)
            .is_some_and(|(kind, _)| kind & 0x2000 != 0)
    }

    fn base_global(&self, mut ptr: V) -> Option<u32> {
        for _ in 0..8 {
            match ptr {
                V::Global(g) => return Some(g),
                V::Inst(i) => match &self.insts[i as usize].op {
                    Op::Gep(_, base, _) => ptr = *base,
                    _ => return None,
                },
                _ => return None,
            }
        }
        None
    }

    pub(in crate::emit) fn is_lds_ptr(&self, ptr: V) -> bool {
        self.base_global(ptr).is_some_and(|g| {
            let gl = &self.globals[g as usize];
            gl.space == 3 && gl.init.is_none()
        })
    }

    pub(in crate::emit) fn is_const_global_ptr(&self, ptr: V) -> bool {
        self.base_global(ptr)
            .is_some_and(|g| self.globals[g as usize].init.is_some())
    }

    fn set_barrier_mode(&mut self, i: u32, new_mode: u32) {
        let k = self.i32(new_mode);
        if let Op::Call(_, args) = &mut self.insts[i as usize].op
            && args.len() == 2
        {
            args[1] = k;
        }
    }

    fn mem_summary(&self, reached: &[bool], effects: &[Effect]) -> MemSummary {
        let mut s = MemSummary::default();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                let eff = self.inst_mem_effect(i, effects);
                s.has_lds_read |= eff.lds_read;
                s.has_lds_write |= eff.lds_write;
                s.has_uav_read |= eff.uav_read;
                s.has_uav_write |= eff.uav_write;
                s.has_rovs |= eff.rov;
                s.has_atomics |= eff.lds_atomic || eff.uav_atomic;
                s.has_other_writes |= eff.other_write;
            }
        }
        s
    }

    fn inst_mem_effect(&self, i: u32, effects: &[Effect]) -> InstMemEffect {
        let mut e = InstMemEffect::default();
        match &self.insts[i as usize].op {
            Op::Load(p) => {
                if self.is_lds_ptr(*p) {
                    e.lds_read = true;
                } else if !self.is_const_global_ptr(*p) {
                    e.uav_read = true;
                }
            }
            Op::Store(p, _) => {
                if self.is_lds_ptr(*p) {
                    e.lds_write = true;
                } else {
                    e.uav_write = true;
                }
            }
            Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, _, _) => {
                if self.is_lds_ptr(*p) {
                    e.lds_atomic = true;
                    e.lds_read = true;
                    e.lds_write = true;
                } else {
                    e.uav_atomic = true;
                    e.uav_read = true;
                    e.uav_write = true;
                }
            }
            Op::Call(f, args) => {
                let name = self.dx_name(*f);
                if name == "barrier" {
                    return e;
                }
                if name.starts_with("atomic") {
                    e.uav_atomic = true;
                    e.uav_read = true;
                    e.uav_write = true;
                    if args.get(1).is_some_and(|&h| self.is_rov_handle(h)) {
                        e.rov = true;
                    }
                    return e;
                }
                if name.starts_with("rawBufferStore")
                    || name.starts_with("bufferStore")
                    || name.starts_with("textureStore")
                {
                    e.uav_write = true;
                    if args.get(1).is_some_and(|&h| self.is_rov_handle(h)) {
                        e.rov = true;
                    }
                    return e;
                }
                if name.starts_with("rawBufferLoad")
                    || name.starts_with("bufferLoad")
                    || name.starts_with("textureLoad")
                    || name.starts_with("sample")
                    || name.starts_with("textureGather")
                {
                    if let Some(&h) = args.get(1) {
                        if self.is_rov_handle(h) {
                            e.rov = true;
                            e.uav_read = true;
                        } else if self.is_uav_handle(h) {
                            e.uav_read = true;
                        }
                    } else {
                        e.uav_read = true;
                    }
                    return e;
                }
                if name.starts_with("storeOutput")
                    || name.starts_with("emit")
                    || name.starts_with("cut")
                    || name == "discard"
                    || name == "setMeshOutputCounts"
                {
                    e.other_write = true;
                    return e;
                }
                if effects[*f as usize] == Effect::Writes {
                    // Conservative for any unrecognized writing call.
                    e.uav_write = true;
                    e.other_write = true;
                }
            }
            _ => {}
        }
        e
    }

    /// Computes immediate post-dominators on reachable blocks using a virtual
    /// exit node at index `n = self.blocks.len()`.
    /// Blocks that cannot reach any `Ret` (e.g. infinite loops) get `ipdom = n`.
    fn post_dominators(&self, reached: &[bool]) -> Vec<usize> {
        let n = self.blocks.len();
        let vexit = n;
        // Reverse adjacency: edges from `s` -> `b` (and `vexit` -> `b` for Ret blocks).
        let mut rsuccs: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        let mut rpreds: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            match blk.term {
                Some(Term::Ret) | None => {
                    rsuccs[vexit].push(b);
                    rpreds[b].push(vexit);
                }
                Some(Term::Br(t)) => {
                    rsuccs[t].push(b);
                    rpreds[b].push(t);
                }
                Some(Term::CondBr(_, t, f)) => {
                    rsuccs[t].push(b);
                    rpreds[b].push(t);
                    if f != t {
                        rsuccs[f].push(b);
                        rpreds[b].push(f);
                    }
                }
            }
        }
        // Reverse postorder on the reverse CFG starting from `vexit`.
        let mut seen = vec![false; n + 1];
        let mut post = Vec::new();
        let mut stack = vec![(vexit, 0usize)];
        seen[vexit] = true;
        while let Some(top) = stack.last_mut() {
            let (u, k) = *top;
            top.1 += 1;
            match rsuccs[u].get(k) {
                Some(&v) if !seen[v] => {
                    seen[v] = true;
                    stack.push((v, 0));
                }
                Some(_) => {}
                None => {
                    post.push(u);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let mut rpo = vec![usize::MAX; n + 1];
        for (i, &u) in post.iter().enumerate() {
            rpo[u] = i;
        }
        let mut ipdom = vec![usize::MAX; n + 1];
        ipdom[vexit] = vexit;
        let mut changed = true;
        while changed {
            changed = false;
            for &u in &post[1..] {
                let mut new = usize::MAX;
                for &p in &rpreds[u] {
                    if ipdom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while rpo[x] > rpo[y] {
                            x = ipdom[x];
                        }
                        while rpo[y] > rpo[x] {
                            y = ipdom[y];
                        }
                    }
                    new = x;
                }
                if ipdom[u] != new {
                    ipdom[u] = new;
                    changed = true;
                }
            }
        }
        for b in 0..n {
            if ipdom[b] == usize::MAX {
                ipdom[b] = vexit;
            }
        }
        ipdom
    }

    /// Finds natural loops from back-edges `latch -> header` where `header`
    /// dominates `latch`.
    fn d2_natural_loops(&self, tree: &Tree) -> Vec<NaturalLoop> {
        let mut by_header: HashMap<usize, Vec<usize>> = HashMap::default();
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if tree.dominates(s, b) {
                    by_header.entry(s).or_default().push(b);
                }
            }
        }
        let mut headers: Vec<usize> = by_header.keys().copied().collect();
        headers.sort_by_key(|&h| tree.rpo[h]);
        let mut loops = Vec::with_capacity(headers.len());
        for header in headers {
            let latches = by_header.remove(&header).unwrap_or_default();
            let mut body = HashSet::default();
            body.insert(header);
            let mut work = Vec::new();
            for &latch in &latches {
                if body.insert(latch) {
                    work.push(latch);
                }
            }
            while let Some(u) = work.pop() {
                for &p in &tree.preds[u] {
                    if body.insert(p) {
                        work.push(p);
                    }
                }
            }
            let outside_preds: Vec<usize> = tree.preds[header]
                .iter()
                .copied()
                .filter(|p| !body.contains(p))
                .collect();
            let preheader = match outside_preds.as_slice() {
                [pre]
                    if tree.dominates(*pre, header)
                        && matches!(self.blocks[*pre].term, Some(Term::Br(h)) if h == header) =>
                {
                    Some(*pre)
                }
                _ => None,
            };
            loops.push(NaturalLoop {
                header,
                latches,
                body,
                preheader,
            });
        }
        loops
    }

    /// Conservative uniformity analysis for SSA values and basic blocks.
    fn uniformity(&self, tree: &Tree, ctx: &OptContext) -> Uniformity {
        self.uniformity_from(tree, ctx, &self.uniform_analysis(Scope::of_context(ctx)))
    }

    fn uniformity_from(&self, tree: &Tree, ctx: &OptContext, unified: &UniformAnalysis) -> Uniformity {
        let n_blocks = self.blocks.len();
        let n_insts = self.insts.len();
        let reached = self.reached();
        let ipdom = self.post_dominators(&reached);
        let loops = self.d2_natural_loops(tree);
        let vexit = n_blocks;

        // Single-wave thread groups make WaveUniform identical to GroupUniform.
        let threads_total = ctx
            .threads
            .map(|t| t[0].saturating_mul(t[1]).saturating_mul(t[2]))
            .unwrap_or(0);
        let guaranteed_wave = ctx.wave_size.unwrap_or(32).min(ctx.host_wave.max(32));
        let single_wave_group =
            ctx.is_compute && threads_total > 0 && threads_total <= guaranteed_wave;

        let proven = |i: u32, level: Level| !unified.reached(V::Inst(i)) || unified.level(V::Inst(i)) <= level;
        let mut val_group = vec![false; n_insts];
        let mut val_wave = vec![false; n_insts];
        let mut block_div_group = vec![false; n_blocks];
        let mut block_div_wave = vec![false; n_blocks];
        let mut block_ever_div_group = vec![false; n_blocks];
        let mut block_ever_div_wave = vec![false; n_blocks];

        let is_g = |val_group: &[bool], v: V| match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(i) => val_group[i as usize],
        };
        let is_w = |val_wave: &[bool], v: V| match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(i) => val_wave[i as usize],
        };

        // Fixed-point: start optimistic for blocks (`div = false`), refine values,
        // then mark blocks affected by non-uniform branches. Monotone: once a
        // block becomes divergent it stays divergent, and values are recomputed
        // conservatively from scratch each round.
        let mut settled = false;
        for _ in 0..8 {
            let mut next_g = vec![false; n_insts];
            let mut next_w = vec![false; n_insts];

            // Propagate value uniformity in RPO (up to 4 inner rounds for loops).
            for _ in 0..4 {
                let mut val_changed = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        let Op::Phi(inc) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let g = !inc.is_empty()
                            && !block_div_group[b]
                            && inc
                                .iter()
                                .all(|&(v, from)| !block_div_group[from] && is_g(&next_g, v));
                        let w = g
                            || (!inc.is_empty()
                                && !block_div_wave[b]
                                && inc
                                    .iter()
                                    .all(|&(v, from)| !block_div_wave[from] && is_w(&next_w, v)));
                        let g = (g || (single_wave_group && w)) && proven(p, Level::Group);
                        let w = w && proven(p, Level::Wave);
                        if next_g[p as usize] != g {
                            next_g[p as usize] = g;
                            val_changed = true;
                        }
                        if next_w[p as usize] != w {
                            next_w[p as usize] = w;
                            val_changed = true;
                        }
                    }
                    for &i in &self.blocks[b].body {
                        let (g, w) = self.inst_uniformity(i, &next_g, &next_w, single_wave_group);
                        let (g, w) = (g && proven(i, Level::Group), w && proven(i, Level::Wave));
                        if next_g[i as usize] != g {
                            next_g[i as usize] = g;
                            val_changed = true;
                        }
                        if next_w[i as usize] != w {
                            next_w[i as usize] = w;
                            val_changed = true;
                        }
                    }
                }
                if !val_changed {
                    break;
                }
            }

            // Recompute divergent blocks from non-uniform branches.
            let mut next_div_g = vec![false; n_blocks];
            let mut next_div_w = vec![false; n_blocks];
            let mut next_ever_g = vec![false; n_blocks];
            let mut next_ever_w = vec![false; n_blocks];

            let mark_region = |div: &mut [bool], ever: &mut [bool], d: usize, stop: usize| {
                let mut stack: Vec<usize> = successors(self.blocks[d].term).to_vec();
                let mut seen_r = vec![false; n_blocks];
                while let Some(u) = stack.pop() {
                    if u == stop || seen_r[u] {
                        continue;
                    }
                    seen_r[u] = true;
                    div[u] = true;
                    for &s in successors(self.blocks[u].term).iter() {
                        if !seen_r[s] {
                            stack.push(s);
                        }
                    }
                }
                // `ever`: every block reachable from `d` after taking the divergent branch.
                let mut stack_e: Vec<usize> = successors(self.blocks[d].term).to_vec();
                while let Some(u) = stack_e.pop() {
                    if ever[u] {
                        continue;
                    }
                    ever[u] = true;
                    for &s in successors(self.blocks[u].term).iter() {
                        if !ever[s] {
                            stack_e.push(s);
                        }
                    }
                }
            };

            for &d in &tree.order {
                let Some(Term::CondBr(c, t, f)) = self.blocks[d].term else {
                    continue;
                };
                if t == f {
                    continue;
                }
                let stop = ipdom[d];
                if !is_g(&next_g, c) {
                    mark_region(&mut next_div_g, &mut next_ever_g, d, stop);
                }
                if !is_w(&next_w, c) {
                    mark_region(&mut next_div_w, &mut next_ever_w, d, stop);
                }
            }

            // Loops with any non-uniform latch or exiting branch mark the entire
            // loop body divergent (conservative against per-lane loop exits).
            for lp in &loops {
                let mut loop_div_g = false;
                let mut loop_div_w = false;
                for &b in &lp.body {
                    let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                        continue;
                    };
                    let exits_or_latches =
                        !lp.body.contains(&t) || !lp.body.contains(&f) || lp.latches.contains(&b);
                    if exits_or_latches {
                        if !is_g(&next_g, c) || next_div_g[b] {
                            loop_div_g = true;
                        }
                        if !is_w(&next_w, c) || next_div_w[b] {
                            loop_div_w = true;
                        }
                    }
                }
                if loop_div_g {
                    for &b in &lp.body {
                        next_div_g[b] = true;
                        next_ever_g[b] = true;
                    }
                }
                if loop_div_w {
                    for &b in &lp.body {
                        next_div_w[b] = true;
                        next_ever_w[b] = true;
                    }
                }
            }
            let _ = vexit;

            let same = next_div_g == block_div_group
                && next_div_w == block_div_wave
                && next_g == val_group
                && next_w == val_wave;
            val_group = next_g;
            val_wave = next_w;
            block_div_group = next_div_g;
            block_div_wave = next_div_w;
            block_ever_div_group = next_ever_g;
            block_ever_div_wave = next_ever_w;
            if same {
                settled = true;
                break;
            }
        }
        if !settled {
            val_group.fill(false);
            val_wave.fill(false);
            for div in [
                &mut block_div_group,
                &mut block_div_wave,
                &mut block_ever_div_group,
                &mut block_ever_div_wave,
            ] {
                div.fill(true);
            }
        }

        #[cfg(test)]
        super::uniform_analysis::oracle::d2(self, ctx, &val_group, &val_wave);
        Uniformity {
            val_group,
            val_wave,
            block_div_group,
            block_div_wave,
            block_ever_div_group,
            block_ever_div_wave,
        }
    }

    pub(super) fn is_host_table_handle(&self, h: V) -> bool {
        let V::Inst(a) = h else { return false };
        let Op::Call(fa, a_args) = &self.insts[a as usize].op else {
            return false;
        };
        if self.funcs.get(*fa as usize).is_none_or(|func| func.name != "dx.op.annotateHandle") {
            return false;
        }
        let Some(&V::Inst(b)) = a_args.get(1) else {
            return false;
        };
        let Op::Call(fb, b_args) = &self.insts[b as usize].op else {
            return false;
        };
        if self.funcs.get(*fb as usize).is_none_or(|func| func.name != "dx.op.createHandleFromBinding") {
            return false;
        }
        let Some(&V::Const(bind)) = b_args.get(1) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
            return false;
        };
        let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
            Const::Int(x) => Some(x as u64 & 0xffff_ffff),
            _ => None,
        };
        let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES].map(u64::from);
        let is_root_table = field(0).is_some_and(|s| tables.contains(&s))
            && field(2) == Some(u64::from(ROOT_CBV_SPACE))
            && field(3) == Some(0);
        let is_uldc_cbv = matches!(
            field(2),
            Some(s) if s == u64::from(FLAT_TABLE_SPACE) || s == u64::from(PROMO_CBV_SPACE)
        ) && field(3) == Some(2);
        is_root_table || is_uldc_cbv
    }

    fn inst_uniformity(
        &self,
        i: u32,
        g: &[bool],
        w: &[bool],
        single_wave_group: bool,
    ) -> (bool, bool) {
        let is_g = |v: V| match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(k) => g[k as usize],
        };
        let is_w = |v: V| match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(k) => w[k as usize],
        };
        let all_g = |op: &Op| {
            let mut ok = true;
            for_each_operand(op, |v| ok &= is_g(v));
            ok
        };
        let all_w = |op: &Op| {
            let mut ok = true;
            for_each_operand(op, |v| ok &= is_w(v));
            ok
        };
        let op = &self.insts[i as usize].op;
        let (ug, uw) = match op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => (all_g(op), all_w(op)),
            Op::Load(p) if self.is_const_global_ptr(*p) => (is_g(*p), is_w(*p)),
            Op::Call(f, args) => {
                let name = self.dx_name(*f);
                let opcode = self.call_opcode(args);
                if (name.starts_with("groupId") && opcode == Some(DXOP_GROUP_ID))
                    || name == "waveGetLaneCount"
                {
                    (true, true)
                } else if (name.starts_with("cbufferLoadLegacy")
                    && args.len() == 3
                    && opcode == Some(DXOP_CBUFFER_LOAD_LEGACY))
                    || (name == "getDimensions" && opcode == Some(DXOP_GET_DIMENSIONS))
                    || (name == "createHandleFromBinding"
                        && opcode == Some(DXOP_CREATE_HANDLE_BINDING))
                    || (name == "createHandleFromHeap" && opcode == Some(DXOP_CREATE_HANDLE_HEAP))
                    || (name == "annotateHandle" && opcode == Some(DXOP_ANNOTATE_HANDLE))
                    || ((name.starts_with("unary")
                        || name.starts_with("binary")
                        || name.starts_with("tertiary")
                        || name.starts_with("quaternary")
                        || name.starts_with("legacyF")
                        || name.starts_with("dot")
                        || name == "makeDouble.f64"
                        || name == "splitDouble.f64"
                        || name.starts_with("isSpecialFloat"))
                        && self.funcs.get(*f as usize).is_some_and(|func| func.attr == Some(super::Attr::ReadNone)))
                {
                    (all_g(op), all_w(op))
                } else if name.starts_with("rawBufferLoad")
                    && args.len() >= 3
                    && opcode == Some(DXOP_RAW_BUFFER_LOAD)
                    && !self.is_uav_handle(args[1])
                    && !self.is_slot_memory_handle(args[1])
                {
                    // Read-only SRV load (`!is_uav_handle`) at a group-uniform handle and address
                    // is immutable across the entire dispatch and therefore group-uniform.
                    let g_ok = is_g(args[1]) && is_g(args[2]);
                    let w_ok = is_w(args[1]) && is_w(args[2]);
                    (g_ok, w_ok)
                } else if (name.starts_with("waveReadLaneFirst")
                    && args.len() == 2
                    && opcode == Some(DXOP_WAVE_READ_LANE_FIRST))
                    || (name == "waveActiveBallot" && opcode == Some(DXOP_WAVE_ACTIVE_BALLOT))
                    || (name == "waveAnyTrue" && opcode == Some(DXOP_WAVE_ANY_TRUE))
                    || (name.starts_with("waveActiveOp") && opcode == Some(DXOP_WAVE_ACTIVE_OP))
                    || (name.starts_with("waveActiveBit") && opcode == Some(DXOP_WAVE_ACTIVE_BIT))
                {
                    // Same across all active lanes of a wave (not necessarily across waves).
                    (false, true)
                } else if name.starts_with("waveReadLaneAt")
                    && args.len() == 3
                    && opcode == Some(DXOP_WAVE_READ_LANE_AT)
                {
                    (false, is_w(args[2]))
                } else {
                    (false, false)
                }
            }
            _ => (false, false),
        };
        (ug || (single_wave_group && uw), uw || ug)
    }

    /// Removes instructions flagged in `removed` or replaced in `repl`, and
    /// rewrites all remaining operands and branch conditions.
    fn apply_rewrites(&mut self, repl: &[Option<V>], removed: &[bool]) {
        for blk in &mut self.blocks {
            blk.phis
                .retain(|&p| repl[p as usize].is_none() && !removed[p as usize]);
            blk.body
                .retain(|&i| repl[i as usize].is_none() && !removed[i as usize]);
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(repl, v));
            }
        }
    }

    // =========================================================================
    // Pass D2-1: BARRIER (bit 128)
    // =========================================================================
    pub(super) fn pass_barrier(&mut self, ctx: &OptContext) -> bool {
        if (!ctx.is_compute && !ctx.is_mesh) || self.blocks.is_empty() {
            return false;
        }
        let has_barrier = self
            .blocks
            .iter()
            .any(|blk| blk.body.iter().any(|&i| self.barrier_mode(i).is_some()));
        if !has_barrier {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let reached = self.reached();
        let summary = self.mem_summary(&reached, &effects);
        let unif = self.uniformity(&tree, ctx);

        let threads_total = ctx
            .threads
            .map(|t| t[0].saturating_mul(t[1]).saturating_mul(t[2]))
            .unwrap_or(0);
        let guaranteed_wave = ctx.wave_size.unwrap_or(32).min(ctx.host_wave.max(32));
        let single_wave_group = threads_total > 0 && threads_total <= guaranteed_wave;

        let mut removed = vec![false; self.insts.len()];
        let mut changed = false;

        // Helper: true iff a UAV read `inst_idx` in block `b` is strictly
        // consumed by block `b`'s conditional branch terminator via strictly
        // data-dependent ALU/extract/cast/cmp ops inside `b`. Such a load must
        // retire (scoreboard wait) before any thread can leave block `b`, and
        // cannot be sunk past `b`'s terminator, so it cannot race WAR with a
        // UAV write after a barrier in a later block.
        let retired_by_block_condbr = |b: usize, inst_idx: u32| -> bool {
            let Some(Term::CondBr(V::Inst(cond), _, _)) = self.blocks[b].term else {
                return false;
            };
            let mut in_block = HashSet::default();
            for &bi in &self.blocks[b].body {
                in_block.insert(bi);
            }
            let mut work = vec![cond];
            let mut seen = HashSet::default();
            seen.insert(cond);
            while let Some(cur) = work.pop() {
                if cur == inst_idx {
                    return true;
                }
                if !in_block.contains(&cur) {
                    continue;
                }
                let mut push_v = |v: V| {
                    if let V::Inst(k) = v
                        && seen.insert(k)
                    {
                        work.push(k);
                    }
                };
                match &self.insts[cur as usize].op {
                    Op::Extract(v, _) | Op::Cast(_, v) => push_v(*v),
                    Op::Cmp(_, a, b_op) => {
                        push_v(*a);
                        push_v(*b_op);
                    }
                    Op::Bin(op, a, b_op, _)
                        if matches!(
                            op,
                            Bin::Add
                                | Bin::Sub
                                | Bin::Xor
                                | Bin::Shl
                                | Bin::LShr
                                | Bin::AShr
                        ) =>
                    {
                        push_v(*a);
                        push_v(*b_op);
                    }
                    _ => {}
                }
            }
            false
        };

        // Forward-union reachability over the CFG: whether any UAV write (or
        // UAV atomic/ROV — NOT addrspace(3) LDS atomic!), LDS write, or
        // unretired UAV read can execute on ANY path from entry before reaching
        // each block/instruction.
        let n_blocks = self.blocks.len();
        let mut uav_in = vec![false; n_blocks];
        let mut uav_out = vec![false; n_blocks];
        let mut lds_in = vec![false; n_blocks];
        let mut lds_out = vec![false; n_blocks];
        let mut unret_read_in = vec![false; n_blocks];
        let mut unret_read_out = vec![false; n_blocks];
        let mut settled = false;
        for _ in 0..32 {
            let mut df_changed = false;
            for &b in &tree.order {
                let new_uav_in = tree.preds[b].iter().any(|&p| uav_out[p]);
                let new_lds_in = tree.preds[b].iter().any(|&p| lds_out[p]);
                let new_unret_in = tree.preds[b].iter().any(|&p| unret_read_out[p]);
                let mut cur_uav = new_uav_in;
                let mut cur_lds = new_lds_in;
                let mut cur_unret = new_unret_in;
                for &i in &self.blocks[b].body {
                    let eff = self.inst_mem_effect(i, &effects);
                    cur_uav |= eff.uav_write || eff.uav_atomic || eff.rov;
                    cur_lds |= eff.lds_write;
                    if eff.uav_read && !retired_by_block_condbr(b, i) {
                        cur_unret = true;
                    }
                }
                if new_uav_in != uav_in[b]
                    || cur_uav != uav_out[b]
                    || new_lds_in != lds_in[b]
                    || cur_lds != lds_out[b]
                    || new_unret_in != unret_read_in[b]
                    || cur_unret != unret_read_out[b]
                {
                    uav_in[b] = new_uav_in;
                    uav_out[b] = cur_uav;
                    lds_in[b] = new_lds_in;
                    lds_out[b] = cur_lds;
                    unret_read_in[b] = new_unret_in;
                    unret_read_out[b] = cur_unret;
                    df_changed = true;
                }
            }
            if !df_changed {
                settled = true;
                break;
            }
        }
        if !settled {
            uav_in.fill(true);
            lds_in.fill(true);
            unret_read_in.fill(true);
        }

        // Backward-union reachability over the CFG: whether any UAV read
        // (acquire fence) or UAV write (WAR fence) can execute on ANY path
        // strictly after a barrier to exit.
        let mut uav_rd_after_in = vec![false; n_blocks];
        let mut uav_rd_after_out = vec![false; n_blocks];
        let mut uav_wr_after_in = vec![false; n_blocks];
        let mut uav_wr_after_out = vec![false; n_blocks];
        let mut bwd_settled = false;
        for _ in 0..32 {
            let mut df_changed = false;
            for &b in tree.order.iter().rev() {
                let succs = successors(self.blocks[b].term);
                let new_rd_out = succs.into_iter().any(|&s| uav_rd_after_in[s]);
                let new_wr_out = succs.into_iter().any(|&s| uav_wr_after_in[s]);
                let mut cur_rd = new_rd_out;
                let mut cur_wr = new_wr_out;
                for &i in self.blocks[b].body.iter().rev() {
                    let eff = self.inst_mem_effect(i, &effects);
                    cur_rd |= eff.uav_read || eff.uav_atomic || eff.rov;
                    cur_wr |= eff.uav_write || eff.uav_atomic || eff.rov;
                }
                if new_rd_out != uav_rd_after_out[b]
                    || cur_rd != uav_rd_after_in[b]
                    || new_wr_out != uav_wr_after_out[b]
                    || cur_wr != uav_wr_after_in[b]
                {
                    uav_rd_after_out[b] = new_rd_out;
                    uav_rd_after_in[b] = cur_rd;
                    uav_wr_after_out[b] = new_wr_out;
                    uav_wr_after_in[b] = cur_wr;
                    df_changed = true;
                }
            }
            if !df_changed {
                bwd_settled = true;
                break;
            }
        }
        if !bwd_settled {
            uav_rd_after_out.fill(true);
            uav_wr_after_out.fill(true);
        }

        // Step 1: Classify individual barriers by resource-class necessity and
        // single-wave lockstep guarantee.
        for &b in &tree.order {
            let body = self.blocks[b].body.clone();
            // Precompute per-instruction suffix flags (strictly after `pos`).
            let mut rd_after = vec![false; body.len()];
            let mut wr_after = vec![false; body.len()];
            let mut suf_rd = uav_rd_after_out[b];
            let mut suf_wr = uav_wr_after_out[b];
            for pos in (0..body.len()).rev() {
                rd_after[pos] = suf_rd;
                wr_after[pos] = suf_wr;
                let eff = self.inst_mem_effect(body[pos], &effects);
                suf_rd |= eff.uav_read || eff.uav_atomic || eff.rov;
                suf_wr |= eff.uav_write || eff.uav_atomic || eff.rov;
            }
            let mut cur_uav = uav_in[b];
            let mut cur_lds = lds_in[b];
            // Inside the same block `b`, any UAV read before a barrier is not
            // yet retired by `b`'s terminator, so track it conservatively here.
            let mut cur_unret = unret_read_in[b];
            for (pos, i) in body.into_iter().enumerate() {
                let Some(mut mode) = self.barrier_mode(i) else {
                    let eff = self.inst_mem_effect(i, &effects);
                    cur_uav |= eff.uav_write || eff.uav_atomic || eff.rov;
                    cur_lds |= eff.lds_write;
                    cur_unret |= eff.uav_read;
                    continue;
                };
                let orig = mode;
                // Strip fence bits for resource classes proven never written
                // on any path reaching this barrier.
                if !summary.has_lds_write || !cur_lds {
                    mode &= !BARRIER_TGSM;
                }
                if !summary.has_rovs
                    && (!summary.has_uav_write || !cur_uav)
                    && !rd_after[pos]
                    && !(cur_unret && wr_after[pos])
                {
                    mode &= !(BARRIER_UAV_GLOBAL | BARRIER_UAV_GROUP);
                }
                // A pure compute shader with zero LDS writes, zero UAV writes, zero
                // ROVs, and zero other writes has no inter-thread data flow to sync.
                // (On mesh shaders, keep BARRIER_SYNC intact to preserve ordering
                // around `setMeshOutputCounts` while still stripping unused UAV/TGSM
                // memory fences and redundant adjacent/dominated barriers.)
                if ctx.is_compute
                    && !summary.has_lds_write
                    && !summary.has_uav_write
                    && !summary.has_rovs
                    && !summary.has_other_writes
                    && !unif.block_div_group[b]
                {
                    mode &= !BARRIER_SYNC;
                }
                // Single-wave group with zero prior divergence: host wave width
                // guarantees execution scope without a full group sync when no
                // cross-group UAV fence is requested.
                if ctx.is_compute
                    && single_wave_group
                    && !unif.block_ever_div_group[b]
                    && (mode & BARRIER_SYNC != 0)
                    && (mode & (BARRIER_UAV_GLOBAL | BARRIER_UAV_GROUP) == 0)
                    && !summary.has_rovs
                {
                    if threads_total == 1 {
                        mode &= !BARRIER_TGSM;
                    }
                    if mode & BARRIER_TGSM == 0 {
                        mode &= !BARRIER_SYNC;
                    }
                }

                // DXIL forbids `dx.op.barrier(80, BARRIER_SYNC)` with zero
                // memory-fence bits (`_g` or `_u`): if execution sync must
                // remain, keep the original memory-fence bits intact.
                if mode == BARRIER_SYNC {
                    mode = orig;
                }

                if mode == 0 {
                    removed[i as usize] = true;
                    changed = true;
                } else if mode != orig {
                    self.set_barrier_mode(i, mode);
                    changed = true;
                }
            }
        }

        // Step 2: Merge strictly adjacent barriers within the same block (with
        // zero intervening memory/effect/wave ops).
        for &b in &tree.order {
            let body = self.blocks[b].body.clone();
            let mut prev_bar: Option<(u32, u32)> = None;
            for i in body {
                if removed[i as usize] {
                    continue;
                }
                if let Some(mode) = self.barrier_mode(i) {
                    if let Some((prev_i, prev_mode)) = prev_bar {
                        let combined = prev_mode | mode;
                        if combined != prev_mode {
                            self.set_barrier_mode(prev_i, combined);
                        }
                        removed[i as usize] = true;
                        prev_bar = Some((prev_i, combined));
                        changed = true;
                    } else {
                        prev_bar = Some((i, mode));
                    }
                    continue;
                }
                // Any non-pure instruction breaks strict barrier adjacency.
                let is_pure = match &self.insts[i as usize].op {
                    Op::Bin(..)
                    | Op::Cast(..)
                    | Op::Cmp(..)
                    | Op::Select(..)
                    | Op::Extract(..)
                    | Op::Gep(..) => true,
                    Op::Load(p) => self.is_const_global_ptr(*p),
                    Op::Call(f, _) => effects[*f as usize] == Effect::Pure,
                    _ => false,
                };
                if !is_pure {
                    prev_bar = None;
                }
            }
        }

        // Step 3: Forward intersection dataflow over the CFG to eliminate
        // barriers dominated on ALL incoming paths by another barrier with no
        // intervening LDS/UAV/atomic/effect dependency. Loop-carried barriers
        // stay conservative because the loop back-edge kills available bits.
        let n_blocks = self.blocks.len();
        let all_bits = BARRIER_SYNC | BARRIER_UAV_GLOBAL | BARRIER_UAV_GROUP | BARRIER_TGSM;
        let mut avail_in = vec![0u32; n_blocks];
        let mut avail_out = vec![all_bits; n_blocks];
        avail_out[0] = 0;

        let step_inst = |avail: u32, i: u32, removed: &[bool]| -> u32 {
            if removed[i as usize] {
                return avail;
            }
            if let Some(mode) = self.barrier_mode(i) {
                return avail | mode;
            }
            let eff = self.inst_mem_effect(i, &effects);
            if eff.lds_atomic || eff.uav_atomic || eff.rov || eff.other_write {
                return 0;
            }
            let mut next = avail;
            if eff.lds_read || eff.lds_write {
                next &= !(BARRIER_SYNC | BARRIER_TGSM);
            }
            if eff.uav_read || eff.uav_write {
                next &= !(BARRIER_SYNC | BARRIER_UAV_GLOBAL | BARRIER_UAV_GROUP);
            }
            next
        };

        let mut settled = false;
        for _ in 0..16 {
            let mut df_changed = false;
            for &b in &tree.order {
                let new_in = if b == 0 || tree.preds[b].is_empty() {
                    0
                } else {
                    tree.preds[b]
                        .iter()
                        .fold(all_bits, |acc, &p| acc & avail_out[p])
                };
                let mut cur = new_in;
                for &i in &self.blocks[b].body {
                    cur = step_inst(cur, i, &removed);
                }
                if new_in != avail_in[b] || cur != avail_out[b] {
                    avail_in[b] = new_in;
                    avail_out[b] = cur;
                    df_changed = true;
                }
            }
            if !df_changed {
                settled = true;
                break;
            }
        }
        if !settled {
            avail_in.fill(0);
        }

        for &b in &tree.order {
            // Keep divergent blocks conservative.
            if unif.block_div_group[b] {
                continue;
            }
            let mut cur = avail_in[b];
            let body = self.blocks[b].body.clone();
            for i in body {
                if removed[i as usize] {
                    continue;
                }
                if let Some(mode) = self.barrier_mode(i) {
                    let needed = mode & !cur;
                    if needed == 0 {
                        removed[i as usize] = true;
                        changed = true;
                        continue;
                    }
                    cur |= mode;
                } else {
                    cur = step_inst(cur, i, &removed);
                }
            }
        }

        if changed {
            let repl = vec![None; self.insts.len()];
            self.apply_rewrites(&repl, &removed);
        }
        changed
    }

    // =========================================================================
    // Pass D2-2: LDSRANGE (bit 256)
    // =========================================================================
    pub(super) fn pass_ldsrange(&mut self, ctx: &OptContext) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let n_insts = self.insts.len();
        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut changed = false;

        let threads = ctx.threads;
        let max_wave = ctx.wave_size.unwrap_or(ctx.host_wave.max(32)).max(32) as u64;

        // Scoped ranges for SSA instructions during dominator-tree walk.
        let mut ranges: HashMap<V, URange> = HashMap::default();
        let yes = self.bool(true);
        let no = self.bool(false);

        enum Step {
            Enter(usize),
            Leave(Vec<(V, Option<URange>)>),
        }
        let mut steps = vec![Step::Enter(0)];

        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(undo) => {
                    for (v, old) in undo.into_iter().rev() {
                        match old {
                            Some(r) => {
                                ranges.insert(v, r);
                            }
                            None => {
                                ranges.remove(&v);
                            }
                        }
                    }
                    continue;
                }
            };

            let mut undo: Vec<(V, Option<URange>)> = Vec::new();

            // Dominator branch-condition refinement: single predecessor with CondBr.
            if let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.refine_from_cond(c, b == t, &mut ranges, &mut undo, 4);
            }

            let mut set_range = |ranges: &mut HashMap<V, URange>, v: V, r: URange| {
                let prev = ranges.insert(v, r);
                undo.push((v, prev));
            };

            // Phis: union incoming ranges when all incoming values already have
            // known ranges (acyclic joins); loop phis stay full-width unless
            // refined by a dominating guard.
            let phis = self.blocks[b].phis.clone();
            for p in phis {
                let Some(bits) = self.int_bits(self.insts[p as usize].ty) else {
                    continue;
                };
                let Op::Phi(inc) = &self.insts[p as usize].op else {
                    continue;
                };
                let mut acc: Option<URange> = None;
                let mut all_known = !inc.is_empty();
                for &(v, _) in inc {
                    let v = resolve(&repl, v);
                    if let Some(r) = self.range_of(v, &ranges) {
                        acc = Some(match acc {
                            None => r,
                            Some(a) => a.union(r),
                        });
                    } else {
                        all_known = false;
                        break;
                    }
                }
                let r = if all_known {
                    acc.unwrap_or_else(|| URange::full(bits))
                } else {
                    self.counted_range(p, b, bits).unwrap_or_else(|| URange::full(bits))
                };
                set_range(&mut ranges, V::Inst(p), r);
            }

            let body = self.blocks[b].body.clone();
            for i in body {
                let inst_ty = self.insts[i as usize].ty;
                let op = self.insts[i as usize].op.clone();
                match op {
                    Op::Cmp(p, a, b_val) if (pred::EQ..=pred::IULE).contains(&p) => {
                        let (a, b_val) = (resolve(&repl, a), resolve(&repl, b_val));
                        if let (Some(ra), Some(rb)) =
                            (self.range_of(a, &ranges), self.range_of(b_val, &ranges))
                            && let Some(holds) = eval_ucmp_range(p, ra, rb)
                        {
                            repl[i as usize] = Some(if holds { yes } else { no });
                            changed = true;
                            continue;
                        }
                    }
                    Op::Call(f, ref args) if self.dx_name(f) == "binary.i32" && args.len() == 3 => {
                        let opcode = self.call_opcode(args);
                        let a = resolve(&repl, args[1]);
                        let b_val = resolve(&repl, args[2]);
                        if let (Some(ra), Some(rb)) =
                            (self.range_of(a, &ranges), self.range_of(b_val, &ranges))
                        {
                            if opcode == Some(DXOP_UMIN) {
                                if ra.hi <= rb.lo {
                                    repl[i as usize] = Some(a);
                                    changed = true;
                                    continue;
                                }
                                if rb.hi <= ra.lo {
                                    repl[i as usize] = Some(b_val);
                                    changed = true;
                                    continue;
                                }
                            } else if opcode == Some(DXOP_UMAX) {
                                if ra.lo >= rb.hi {
                                    repl[i as usize] = Some(a);
                                    changed = true;
                                    continue;
                                }
                                if rb.lo >= ra.hi {
                                    repl[i as usize] = Some(b_val);
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                    _ => {}
                }

                if let Some(bits) = self.int_bits(inst_ty) {
                    let r = self.compute_inst_range(i, bits, &repl, &ranges, threads, max_wave);
                    set_range(&mut ranges, V::Inst(i), r);
                }
            }

            steps.push(Step::Leave(undo));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }

        if changed {
            let removed = vec![false; n_insts];
            self.apply_rewrites(&repl, &removed);
        }
        changed
    }

    fn counted_range(&self, p: u32, header: usize, bits: u32) -> Option<URange> {
        let Op::Phi(inc) = &self.insts[p as usize].op else {
            return None;
        };
        let &[x, y] = &inc[..] else {
            return None;
        };
        [(x, y), (y, x)].into_iter().find_map(|((start, _), (next, latch))| {
            let (_, first) = self.int_k(start)?;
            let V::Inst(n) = next else {
                return None;
            };
            let Op::Bin(Bin::Add, a, k, _) = self.insts[n as usize].op else {
                return None;
            };
            let step = if a == V::Inst(p) {
                self.int_k(k)?.1
            } else if k == V::Inst(p) {
                self.int_k(a)?.1
            } else {
                return None;
            };
            let Some(Term::CondBr(V::Inst(c), taken, not_taken)) = self.blocks[latch].term else {
                return None;
            };
            let Op::Cmp(pr, l, r) = self.insts[c as usize].op else {
                return None;
            };
            let (_, end) = self.int_k(r)?;
            let leaves_when = match pr {
                pred::EQ => true,
                pred::NE => false,
                _ => return None,
            };
            let (leaves, stays) = if leaves_when { (taken, not_taken) } else { (not_taken, taken) };
            let counts = l == next
                && stays == header
                && leaves != header
                && step > 0
                && end > first
                && (end - first).is_multiple_of(step);
            counts.then(|| URange::interval(bits, first, end - step))
        })
    }

    fn range_of(&self, v: V, ranges: &HashMap<V, URange>) -> Option<URange> {
        if let Some((bits, k)) = self.int_k(v) {
            return Some(URange::constant(bits, k));
        }
        ranges.get(&v).copied()
    }

    fn refine_from_cond(
        &self,
        cond: V,
        holds: bool,
        ranges: &mut HashMap<V, URange>,
        undo: &mut Vec<(V, Option<URange>)>,
        depth: u32,
    ) {
        if depth == 0 {
            return;
        }
        let V::Inst(i) = cond else { return };
        match self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b, _) if holds => {
                self.refine_from_cond(a, true, ranges, undo, depth - 1);
                self.refine_from_cond(b, true, ranges, undo, depth - 1);
            }
            Op::Bin(Bin::Or, a, b, _) if !holds => {
                self.refine_from_cond(a, false, ranges, undo, depth - 1);
                self.refine_from_cond(b, false, ranges, undo, depth - 1);
            }
            Op::Cmp(p, a, b) if (pred::EQ..=pred::IULE).contains(&p) => {
                let eff_p = if holds { p } else { invert_ucmp(p) };
                let (var, k_bits, k, pred_eff) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((bits, k))) => (a, bits, k, eff_p),
                    (Some((bits, k)), None) => (b, bits, k, swap_ucmp(eff_p)),
                    _ => return,
                };
                let cur = self
                    .range_of(var, ranges)
                    .unwrap_or_else(|| URange::full(k_bits));
                let refined = match pred_eff {
                    pred::IULT if k > 0 => cur.intersect(URange::interval(k_bits, 0, k - 1)),
                    pred::IULE => cur.intersect(URange::interval(k_bits, 0, k)),
                    pred::IUGE => cur.intersect(URange::interval(k_bits, k, mask(k_bits))),
                    pred::IUGT if k < mask(k_bits) => {
                        cur.intersect(URange::interval(k_bits, k + 1, mask(k_bits)))
                    }
                    pred::EQ => cur.intersect(URange::constant(k_bits, k)),
                    _ => None,
                };
                if let Some(nr) = refined
                    && nr != cur
                {
                    let prev = ranges.insert(var, nr);
                    undo.push((var, prev));
                }
            }
            _ => {}
        }
    }

    fn compute_inst_range(
        &self,
        i: u32,
        bits: u32,
        repl: &[Option<V>],
        ranges: &HashMap<V, URange>,
        threads: Option<[u32; 3]>,
        max_wave: u64,
    ) -> URange {
        let full = URange::full(bits);
        let get = |v: V| -> URange {
            let v = resolve(repl, v);
            self.range_of(v, ranges)
                .unwrap_or_else(|| URange::full(self.int_bits(self.type_of(v)).unwrap_or(bits)))
        };
        let m = mask(bits);
        match &self.insts[i as usize].op {
            Op::Bin(op, a, b, _) => {
                let (ra, rb) = (get(*a), get(*b));
                match op {
                    Bin::Add => {
                        if u128::from(ra.hi) + u128::from(rb.hi) <= u128::from(m) {
                            URange::interval(bits, ra.lo + rb.lo, ra.hi + rb.hi)
                        } else {
                            full
                        }
                    }
                    Bin::Sub => {
                        if ra.lo >= rb.hi {
                            URange::interval(bits, ra.lo - rb.hi, ra.hi - rb.lo)
                        } else {
                            full
                        }
                    }
                    Bin::Mul => {
                        if u128::from(ra.hi) * u128::from(rb.hi) <= u128::from(m) {
                            URange::interval(bits, ra.lo * rb.lo, ra.hi * rb.hi)
                        } else {
                            full
                        }
                    }
                    Bin::And => {
                        let kz = (ra.known_zeros | rb.known_zeros) & m;
                        let ko = ra.known_ones & rb.known_ones & m;
                        let max_by_bits = m & !kz;
                        let hi = ra.hi.min(rb.hi).min(max_by_bits);
                        let lo = ko.min(hi);
                        URange {
                            bits,
                            lo,
                            hi,
                            known_zeros: kz | known_zeros_from_hi(bits, hi),
                            known_ones: ko,
                        }
                    }
                    Bin::Or => {
                        let pos_a = m & !ra.known_zeros;
                        let pos_b = m & !rb.known_zeros;
                        if (pos_a & pos_b) == 0 {
                            // Disjoint bits: exact sum!
                            URange {
                                bits,
                                lo: ra.lo + rb.lo,
                                hi: (ra.hi + rb.hi).min(m),
                                known_zeros: (ra.known_zeros & rb.known_zeros) & m,
                                known_ones: (ra.known_ones | rb.known_ones) & m,
                            }
                        } else {
                            let kz = (ra.known_zeros & rb.known_zeros) & m;
                            let ko = (ra.known_ones | rb.known_ones) & m;
                            let hi = (m & !kz).min(m);
                            let lo = ra.lo.max(rb.lo).max(ko).min(hi);
                            URange {
                                bits,
                                lo,
                                hi,
                                known_zeros: kz,
                                known_ones: ko,
                            }
                        }
                    }
                    Bin::Shl => {
                        if rb.lo == rb.hi && rb.lo < u64::from(bits) {
                            let s = rb.lo as u32;
                            if (u128::from(ra.hi) << s) <= u128::from(m) {
                                let lo = ra.lo << s;
                                let hi = ra.hi << s;
                                let low_zeros = if s == 0 { 0 } else { (1u64 << s) - 1 };
                                URange {
                                    bits,
                                    lo,
                                    hi,
                                    known_zeros: ((ra.known_zeros << s)
                                        | low_zeros
                                        | known_zeros_from_hi(bits, hi))
                                        & m,
                                    known_ones: (ra.known_ones << s) & m,
                                }
                            } else {
                                let low_zeros = if s == 0 { 0 } else { (1u64 << s) - 1 };
                                URange {
                                    bits,
                                    lo: 0,
                                    hi: m & !low_zeros,
                                    known_zeros: ((ra.known_zeros << s) | low_zeros) & m,
                                    known_ones: (ra.known_ones << s) & m,
                                }
                            }
                        } else {
                            full
                        }
                    }
                    Bin::LShr => {
                        if rb.lo == rb.hi && rb.lo < u64::from(bits) {
                            let s = rb.lo as u32;
                            let lo = ra.lo >> s;
                            let hi = ra.hi >> s;
                            let high_zeros = m & !(m >> s);
                            URange {
                                bits,
                                lo,
                                hi,
                                known_zeros: ((ra.known_zeros >> s)
                                    | high_zeros
                                    | known_zeros_from_hi(bits, hi))
                                    & m,
                                known_ones: (ra.known_ones >> s) & m,
                            }
                        } else {
                            URange::interval(bits, 0, ra.hi)
                        }
                    }
                    Bin::UDiv if rb.lo >= 1 => URange::interval(bits, ra.lo / rb.hi, ra.hi / rb.lo),
                    Bin::URem if rb.lo >= 1 => {
                        URange::interval(bits, 0, ra.hi.min(rb.hi.saturating_sub(1)))
                    }
                    _ => full,
                }
            }
            Op::Cast(Cast::ZExt, x) => {
                let rx = get(*x);
                URange::interval(bits, rx.lo, rx.hi)
            }
            Op::Cast(Cast::Trunc, x) => {
                let rx = get(*x);
                if rx.hi <= m {
                    URange::interval(bits, rx.lo, rx.hi)
                } else {
                    full
                }
            }
            Op::Select(c, t, f) => {
                let mut rt = get(*t);
                let mut rf = get(*f);
                // Recognize inline bounds-clamp select: `select (x < K), x, fallback`.
                let c = resolve(repl, *c);
                let (t_r, f_r) = (resolve(repl, *t), resolve(repl, *f));
                if let V::Inst(ci) = c
                    && let Op::Cmp(p, ca, cb) = self.insts[ci as usize].op
                    && (pred::IUGT..=pred::IULE).contains(&p)
                    && let Some((_, k)) = self.int_k(cb)
                {
                    if ca == t_r {
                        if p == pred::IULT && k > 0 {
                            rt.hi = rt.hi.min(k - 1);
                            rt.lo = rt.lo.min(rt.hi);
                        } else if p == pred::IULE {
                            rt.hi = rt.hi.min(k);
                            rt.lo = rt.lo.min(rt.hi);
                        }
                    }
                    if ca == f_r {
                        if p == pred::IUGE && k > 0 {
                            rf.hi = rf.hi.min(k - 1);
                            rf.lo = rf.lo.min(rf.hi);
                        } else if p == pred::IUGT {
                            rf.hi = rf.hi.min(k);
                            rf.lo = rf.lo.min(rf.hi);
                        }
                    }
                }
                rt.union(rf)
            }
            Op::Call(f, args) => {
                let name = self.dx_name(*f);
                let opcode = self.call_opcode(args);
                if name == "flattenedThreadIdInGroup.i32" && opcode == Some(DXOP_FLATTENED_TID) {
                    if let Some(t) = threads {
                        let total = u64::from(t[0]) * u64::from(t[1]) * u64::from(t[2]);
                        if total >= 1 {
                            return URange::interval(bits, 0, (total - 1).min(m));
                        }
                    }
                } else if name == "threadIdInGroup.i32"
                    && opcode == Some(DXOP_THREAD_ID_IN_GROUP)
                    && let Some(t) = threads
                    && let Some((_, comp)) = args.get(1).and_then(|&v| self.int_k(v))
                    && (comp as usize) < 3
                {
                    let dim = u64::from(t[comp as usize]);
                    if dim >= 1 {
                        return URange::interval(bits, 0, (dim - 1).min(m));
                    }
                } else if name == "waveGetLaneIndex" && opcode == Some(DXOP_WAVE_LANE_INDEX) {
                    return URange::interval(bits, 0, max_wave.saturating_sub(1).min(m));
                } else if name == "binary.i32" && args.len() == 3 {
                    let ra = get(args[1]);
                    let rb = get(args[2]);
                    if opcode == Some(DXOP_UMIN) {
                        return URange::interval(bits, ra.lo.min(rb.lo), ra.hi.min(rb.hi));
                    }
                    if opcode == Some(DXOP_UMAX) {
                        return URange::interval(bits, ra.lo.max(rb.lo), ra.hi.max(rb.hi));
                    }
                } else if name == "unaryBits.i32"
                    && args.len() == 2
                    && opcode == Some(DXOP_COUNTBITS)
                {
                    return URange::interval(bits, 0, 32);
                }
                full
            }
            _ => full,
        }
    }

    // =========================================================================
    // Pass D2-3: WAVESPLIT (bit 512)
    // =========================================================================
    pub(super) fn pass_wavesplit(&mut self, ctx: &OptContext) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let unified = self.uniform_analysis(Scope::of_context(ctx));
        let unif = self.uniformity_from(&tree, ctx, &unified);
        let n_insts = self.insts.len();
        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut substituted: Vec<u32> = Vec::new();
        let mut removed = vec![false; n_insts];
        let mut changed = false;

        let threads_total = ctx
            .threads
            .map(|t| t[0].saturating_mul(t[1]).saturating_mul(t[2]))
            .unwrap_or(0);
        // Exact known full-wave mask when every lane in the wave is active:
        // only when host wave size is unambiguously known and divides group size.
        let full_wave_dwords: Option<(u32, u32)> = if ctx.is_compute && threads_total > 0 {
            if (ctx.wave_size == Some(32) || (ctx.wave_size.is_none() && ctx.host_wave == 32))
                && threads_total.is_multiple_of(32)
            {
                Some((u32::MAX, 0))
            } else if ctx.wave_size == Some(64)
                && ctx.host_wave >= 64
                && threads_total.is_multiple_of(64)
            {
                Some((u32::MAX, u32::MAX))
            } else {
                None
            }
        } else {
            None
        };

        let is_wave_unif = |v: V| match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(k) => unif.val_wave[k as usize],
        };
        let is_group_unif = |v: V| match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(k) => unif.val_group[k as usize],
        };

        // Step 1: Specialize wave intrinsics on proven WaveUniform operands.
        // Track uniform ballot folds (ballot_inst -> (pred, d0, d1)) so downstream
        // `Extract(ballot, k)` instructions fold without creating invalid aggregates.
        let mut ballot_zero: HashSet<u32> = HashSet::default();
        let mut ballot_full: HashMap<u32, (V, u32, u32)> = HashMap::default();
        let mut ballot_from_live: HashMap<u32, (V, V)> = HashMap::default();

        for &b in &tree.order {
            let mut live_true_ballot: Option<V> = None;
            let body = self.blocks[b].body.clone();
            for i in body {
                let op = self.insts[i as usize].op.clone();
                match op {
                    Op::Call(f, args) => {
                        let name = self.dx_name(f);
                        let opcode = self.call_opcode(&args);
                        // Specialize uniform wave intrinsics:
                        // readfirstlane / readLaneAt / waveAnyTrue / AND|OR / MIN|MAX of uniform -> uniform.
                        if (name.starts_with("waveReadLaneFirst")
                            && args.len() == 2
                            && opcode == Some(DXOP_WAVE_READ_LANE_FIRST))
                            || (name.starts_with("waveReadLaneAt")
                                && args.len() == 3
                                && opcode == Some(DXOP_WAVE_READ_LANE_AT))
                            || (name == "waveAnyTrue"
                                && args.len() == 2
                                && opcode == Some(DXOP_WAVE_ANY_TRUE))
                            || (name.starts_with("waveActiveBit")
                                && args.len() == 3
                                && opcode == Some(DXOP_WAVE_ACTIVE_BIT)
                                && matches!(self.int_k(args[2]), Some((_, 0 | 1))))
                            || (name.starts_with("waveActiveOp")
                                && args.len() == 4
                                && opcode == Some(DXOP_WAVE_ACTIVE_OP)
                                && matches!(self.int_k(args[2]), Some((_, 2 | 3))))
                        {
                            let x = resolve(&repl, args[1]);
                            if is_wave_unif(x) {
                                repl[i as usize] = Some(x);
                                substituted.push(i);
                                changed = true;
                            }
                        }
                        // waveActiveBallot(pred) specialization
                        else if name == "waveActiveBallot"
                            && args.len() == 2
                            && opcode == Some(DXOP_WAVE_ACTIVE_BALLOT)
                        {
                            let p = resolve(&repl, args[1]);
                            if self.int_k(p).is_some_and(|(_, k)| k == 0) {
                                ballot_zero.insert(i);
                            } else if is_wave_unif(p) && unified.resolves_at(&repl, args[1], b, Level::Wave) {
                                if !unif.block_ever_div_wave[b]
                                    && let Some((d0, d1)) = full_wave_dwords
                                {
                                    ballot_full.insert(i, (p, d0, d1));
                                } else if self.int_k(p).is_some_and(|(_, k)| k != 0) {
                                    live_true_ballot = Some(V::Inst(i));
                                } else if let Some(live_b) = live_true_ballot {
                                    ballot_from_live.insert(i, (p, live_b));
                                }
                            }
                        }
                    }
                    Op::Extract(agg, lane) => {
                        let agg = resolve(&repl, agg);
                        if let V::Inst(bi) = agg {
                            if ballot_zero.contains(&bi) {
                                let z = self.i32(0);
                                repl[i as usize] = Some(z);
                                changed = true;
                            } else if let Some(&(p, d0, d1)) = ballot_full.get(&bi) {
                                let mask_word = match lane {
                                    0 => d0,
                                    1 => d1,
                                    _ => 0,
                                };
                                if mask_word == 0 {
                                    let z = self.i32(0);
                                    repl[i as usize] = Some(z);
                                    changed = true;
                                } else if self.int_k(p).is_some_and(|(_, k)| k != 0) {
                                    let k = self.i32(mask_word);
                                    repl[i as usize] = Some(k);
                                    changed = true;
                                } else {
                                    let k = self.i32(mask_word);
                                    let z = self.i32(0);
                                    self.insts[i as usize].op = Op::Select(p, k, z);
                                    changed = true;
                                }
                            } else if let Some(&(p, live_b)) = ballot_from_live.get(&bi) {
                                // Replace `Extract(ballot(u), lane)` in place using `live_b`:
                                // materialize `Extract(live_b, lane)` right before `i` via
                                // a new instruction inserted at `i`? Even simpler: keep `i`
                                // only if we can insert cleanly; do that in a block rewrite pass.
                                let _ = (p, live_b);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Handle `ballot_from_live` extractions by inserting `Extract(live_b, lane)` +
        // `Select(p, extracted, 0)` cleanly at the exact position of the original Extract.
        if !ballot_from_live.is_empty() {
            for &b in &tree.order {
                let old_body = std::mem::take(&mut self.blocks[b].body);
                let mut new_body = Vec::with_capacity(old_body.len());
                for i in old_body {
                    if let Op::Extract(agg, lane) = self.insts[i as usize].op
                        && let V::Inst(bi) = resolve(&repl, agg)
                        && let Some(&(p, live_b)) = ballot_from_live.get(&bi)
                    {
                        let ty = self.insts[i as usize].ty;
                        let ext_id = self.insts.len() as u32;
                        self.insts.push(super::Inst {
                            ty,
                            op: Op::Extract(live_b, lane),
                        });
                        repl.push(None);
                        removed.push(false);
                        let z = self.i32(0);
                        self.insts[i as usize].op = Op::Select(p, V::Inst(ext_id), z);
                        new_body.push(ext_id);
                        new_body.push(i);
                        changed = true;
                        continue;
                    }
                    new_body.push(i);
                }
                self.blocks[b].body = new_body;
            }
        }

        // Step 2: Eliminate wave64 split-wave LDS cross-half exchange sequences
        // (`exchange_halves`) when the exchanged value `mine` is proven
        // `GroupUniform` and the block is group-uniformly reached (`!div_group`).
        //
        // Exact pattern emitted by `lower.rs::exchange_halves`:
        //   store(lds[pair + half], mine)        where pair is internal exchange slot (>= title_lds_dwords)
        //   barrier(SYNC | TGSM)                 (mode == 9)
        //   lo = load(lds[pair])
        //   hi = load(lds[pair + 1])
        //   barrier(SYNC | TGSM)                 (mode == 9)
        if ctx.is_compute && ctx.total_lds_dwords > ctx.title_lds_dwords {
            for &b in &tree.order {
                if unif.block_div_group[b] {
                    continue;
                }
                let body = self.blocks[b].body.clone();
                let mut pos = 0usize;
                while pos < body.len() {
                    let st_i = body[pos];
                    let Op::Store(st_ptr, mine_raw) = self.insts[st_i as usize].op else {
                        pos += 1;
                        continue;
                    };
                    let mine = resolve(&repl, mine_raw);
                    if !self.is_lds_ptr(st_ptr)
                        || !is_group_unif(mine)
                        || !unified.resolves_at(&repl, mine_raw, b, Level::Group)
                    {
                        pos += 1;
                        continue;
                    }
                    let Some(pair_val) = self.exchange_store_pair(st_ptr, ctx.title_lds_dwords)
                    else {
                        pos += 1;
                        continue;
                    };
                    // Scan forward within the same block for:
                    //   bar1 (mode 9), load lo (pair_val), load hi (pair_val + 1), bar2 (mode 9)
                    // with only pure GEPs / Adds / Constants in between.
                    let mut k = pos + 1;
                    let mut bar1 = None;
                    let mut lo_load = None;
                    let mut hi_load = None;
                    let mut bar2 = None;
                    let mut aborted = false;
                    while k < body.len() && k <= pos + 16 {
                        let cur = body[k];
                        if removed[cur as usize] {
                            k += 1;
                            continue;
                        }
                        if let Some(m) = self.barrier_mode(cur) {
                            if m == (BARRIER_SYNC | BARRIER_TGSM) {
                                if bar1.is_none() {
                                    bar1 = Some(cur);
                                } else if lo_load.is_some() && hi_load.is_some() {
                                    bar2 = Some(cur);
                                    break;
                                } else {
                                    aborted = true;
                                    break;
                                }
                            } else {
                                aborted = true;
                                break;
                            }
                        } else if let Op::Load(lp) = self.insts[cur as usize].op {
                            if bar1.is_some() && self.is_lds_ptr(lp) {
                                if lo_load.is_none() && self.lds_gep_index(lp) == Some(pair_val) {
                                    lo_load = Some(cur);
                                } else if hi_load.is_none()
                                    && self.is_index_plus_one(self.lds_gep_index(lp), pair_val)
                                {
                                    hi_load = Some(cur);
                                } else {
                                    aborted = true;
                                    break;
                                }
                            } else {
                                aborted = true;
                                break;
                            }
                        } else if matches!(
                            self.insts[cur as usize].op,
                            Op::Gep(..) | Op::Bin(Bin::Add, ..)
                        ) {
                            // Pure address math for the exchange loads.
                        } else {
                            aborted = true;
                            break;
                        }
                        k += 1;
                    }
                    if !aborted
                        && let (Some(b1), Some(lo), Some(hi), Some(b2)) =
                            (bar1, lo_load, hi_load, bar2)
                    {
                        repl[lo as usize] = Some(mine);
                        repl[hi as usize] = Some(mine);
                        removed[st_i as usize] = true;
                        removed[b1 as usize] = true;
                        removed[b2 as usize] = true;
                        changed = true;
                        pos = k + 1;
                        continue;
                    }
                    pos += 1;
                }
            }
        }

        if changed {
            unified.keep_uniform_substitutions(&mut repl, &substituted);
            self.apply_rewrites(&repl, &removed);
        }
        changed
    }

    pub(super) fn lds_gep_index(&self, ptr: V) -> Option<V> {
        let V::Inst(i) = ptr else { return None };
        let Op::Gep(_, base, idx) = &self.insts[i as usize].op else {
            return None;
        };
        if !self.is_lds_ptr(*base) || idx.len() != 2 {
            return None;
        }
        Some(idx[1])
    }

    /// Checks whether `st_ptr` is `gep(lds, 0, add(pair, half))` where `pair`
    /// is derived from a constant slot `>= title_lds_dwords`.
    fn exchange_store_pair(&self, st_ptr: V, title_lds_dwords: u32) -> Option<V> {
        let idx = self.lds_gep_index(st_ptr)?;
        let V::Inst(add_i) = idx else { return None };
        let Op::Bin(Bin::Add, a, b, _) = self.insts[add_i as usize].op else {
            return None;
        };
        let is_internal_pair = |p: V| -> bool {
            let V::Inst(pi) = p else { return false };
            if let Op::Bin(Bin::Add, x, y, _) = self.insts[pi as usize].op {
                self.int_k(x)
                    .is_some_and(|(_, k)| k >= u64::from(title_lds_dwords))
                    || self
                        .int_k(y)
                        .is_some_and(|(_, k)| k >= u64::from(title_lds_dwords))
            } else {
                false
            }
        };
        if is_internal_pair(a) {
            Some(a)
        } else if is_internal_pair(b) {
            Some(b)
        } else {
            None
        }
    }

    fn is_index_plus_one(&self, idx: Option<V>, base: V) -> bool {
        let Some(V::Inst(i)) = idx else { return false };
        if let Op::Bin(Bin::Add, a, b, _) = self.insts[i as usize].op {
            if (a == base && self.int_k(b).is_some_and(|(_, k)| k == 1))
                || (b == base && self.int_k(a).is_some_and(|(_, k)| k == 1))
            {
                return true;
            }
            // Match constant-folded `(x + k) + 1 -> x + (k + 1)`.
            let split_const = |x: V, y: V| -> Option<(V, u64)> {
                if let Some((_, k)) = self.int_k(y) {
                    Some((x, k))
                } else if let Some((_, k)) = self.int_k(x) {
                    Some((y, k))
                } else {
                    None
                }
            };
            if let V::Inst(bi) = base
                && let Op::Bin(Bin::Add, ba, bb, _) = self.insts[bi as usize].op
                && let (Some((iv, ik)), Some((bv, bk))) = (split_const(a, b), split_const(ba, bb))
            {
                return iv == bv && ik == bk.wrapping_add(1);
            }
        }
        false
    }

    // =========================================================================
    // Pass D2-4: DESCHOIST (bit 2048)
    // =========================================================================
    pub(super) fn pass_deschoist(&mut self, ctx: &OptContext, pressure_v2: bool) -> bool {
        use crate::emit::by_hash::tune_table::D2DeschoistMode;
        if self.blocks.is_empty() {
            return false;
        }
        if matches!(
            crate::emit::by_hash::tune_table::current_tune().and_then(|tv| tv.d2_deschoist),
            Some(D2DeschoistMode::Off)
        ) {
            return false;
        }
        let mut changed = false;
        changed |= self.deschoist_loops(ctx, pressure_v2);
        changed |= self.deschoist_merge_srv_loads(ctx);
        if crate::emit::e3_load_vec_wide_enabled() {
            changed |= self.pass_guard_in_heap_shifts(ctx);
        }
        changed
    }

    /// Guards unconditional `SLOT_SHIFTS` (`t253`) global loads behind a
    /// wave-uniform `!in_heap` branch when the loaded shift is only consumed by
    /// `select(in_heap, in_heap_offset, shift)`. Runs after CSE/LICM/load-merging
    /// so deduplicated and hoisted shift loads skip VRAM/L2 traffic for every
    /// `BYTES_IN_HEAP` buffer.
    #[allow(dead_code)]
    pub(super) fn pass_guard_in_heap_shifts(&mut self, ctx: &OptContext) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let mut changed = false;
        for _ in 0..64 {
            if !self.guard_one_in_heap_shift(ctx) {
                break;
            }
            changed = true;
        }
        changed
    }

    #[allow(dead_code)]
    fn is_slot_shifts_handle(&self, h: V) -> bool {
        let V::Inst(a) = h else { return false };
        let Op::Call(fa, a_args) = &self.insts[a as usize].op else {
            return false;
        };
        if self.funcs.get(*fa as usize).is_none_or(|func| func.name != "dx.op.annotateHandle") {
            return false;
        }
        let Some(&V::Inst(b)) = a_args.get(1) else {
            return false;
        };
        let Op::Call(fb, b_args) = &self.insts[b as usize].op else {
            return false;
        };
        if self.funcs.get(*fb as usize).is_none_or(|func| func.name != "dx.op.createHandleFromBinding") {
            return false;
        }
        let Some(&V::Const(bind)) = b_args.get(1) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
            return false;
        };
        let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
            Const::Int(x) => Some(x as u64 & 0xffff_ffff),
            _ => None,
        };
        field(0) == Some(u64::from(SLOT_SHIFTS))
            && field(2) == Some(u64::from(ROOT_CBV_SPACE))
            && field(3) == Some(0)
    }

    #[allow(dead_code)]
    fn guard_one_in_heap_shift(&mut self, ctx: &OptContext) -> bool {
        let tree = self.dominator_tree();
        let unif = self.uniformity(&tree, ctx);
        let n_insts = self.insts.len();
        let mut use_count = vec![0u32; n_insts];
        let mut def_block = vec![usize::MAX; n_insts];
        let mut def_pos = vec![usize::MAX; n_insts];
        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                def_block[p as usize] = b;
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(u) = v {
                        use_count[u as usize] = use_count[u as usize].saturating_add(1);
                    }
                });
            }
            for (pos, &i) in self.blocks[b].body.iter().enumerate() {
                def_block[i as usize] = b;
                def_pos[i as usize] = pos;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        use_count[u as usize] = use_count[u as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), ..)) = self.blocks[b].term {
                use_count[u as usize] = use_count[u as usize].saturating_add(1);
            }
        }

        for &b in &tree.order {
            let body = &self.blocks[b].body;
            for (sel_pos, &sel_i) in body.iter().enumerate() {
                let Op::Select(cond, offset_v, shift_v) = self.insts[sel_i as usize].op else {
                    continue;
                };
                let cond_unif = match cond {
                    V::Inst(ci) => unif.val_wave[ci as usize],
                    _ => false,
                };
                if !cond_unif {
                    continue;
                }
                // P2 fix: `shift_at` can emit either `Bitcast(Extract(ld, 0))` (f32 load) or
                // direct `Extract(ld, 0)` (i32 load). Match both with identical single-use checks.
                let V::Inst(top_i) = shift_v else { continue };
                if def_block[top_i as usize] != b || use_count[top_i as usize] != 1 {
                    continue;
                }
                let (ext_i, maybe_bc) = match self.insts[top_i as usize].op {
                    Op::Cast(Cast::Bitcast, V::Inst(ei)) => {
                        if def_block[ei as usize] != b || use_count[ei as usize] != 1 {
                            continue;
                        }
                        (ei, Some(top_i))
                    }
                    Op::Extract(_, 0) => (top_i, None),
                    _ => continue,
                };
                let Op::Extract(V::Inst(ld_i), 0) = self.insts[ext_i as usize].op else {
                    continue;
                };
                if def_block[ld_i as usize] != b || use_count[ld_i as usize] != 1 {
                    continue;
                }
                let Op::Call(f, args) = &self.insts[ld_i as usize].op else {
                    continue;
                };
                if !self.dx_name(*f).starts_with("rawBufferLoad")
                    || args.len() < 3
                    || !self.is_slot_shifts_handle(args[1])
                {
                    continue;
                }
                // Collect `ld_i`, `ext_i`, optional `bc_i` plus any single-use pure address
                // math in `b` that feeds only this `t253` load chain.
                let mut move_set: HashSet<u32> = HashSet::from_iter([ld_i, ext_i]);
                if let Some(bc_i) = maybe_bc {
                    move_set.insert(bc_i);
                }
                let mut work = vec![ld_i];
                while let Some(cur) = work.pop() {
                    let mut ops = Vec::new();
                    for_each_operand(&self.insts[cur as usize].op, |v| {
                        if let V::Inst(u) = v {
                            ops.push(u);
                        }
                    });
                    for u in ops {
                        if def_block[u as usize] != b
                            || def_pos[u as usize] >= sel_pos
                            || use_count[u as usize] != 1
                            || move_set.contains(&u)
                        {
                            continue;
                        }
                        let pure_addr = match &self.insts[u as usize].op {
                            Op::Bin(..) | Op::Cast(..) => true,
                            Op::Call(cf, cargs) => {
                                self.dx_name(*cf) == "binary.i32"
                                    && self.call_opcode(cargs) == Some(DXOP_UMIN)
                            }
                            _ => false,
                        };
                        if pure_addr {
                            move_set.insert(u);
                            work.push(u);
                        }
                    }
                }
                // Split block `b`:
                //   head (`b`): instructions before `sel_pos` not in `move_set`, CondBr(cond, join, slow)
                //   `slow`:     instructions in `move_set` (in original order), Br(join)
                //   `join`:     phi [ offset_v, b ], [ shift_v, slow ] replacing `sel_i`,
                //               instructions after `sel_pos`, original terminator of `b`.
                let orig_body = std::mem::take(&mut self.blocks[b].body);
                let orig_term = self.blocks[b].term.take();
                let slow = self.new_block();
                let join = self.new_block();

                let mut head_body = Vec::with_capacity(sel_pos);
                let mut slow_body = Vec::with_capacity(move_set.len());
                for &inst in &orig_body[..sel_pos] {
                    if move_set.contains(&inst) {
                        slow_body.push(inst);
                    } else {
                        head_body.push(inst);
                    }
                }
                let tail_body = orig_body[sel_pos + 1..].to_vec();

                self.blocks[b].body = head_body;
                self.terminate(b, Term::CondBr(cond, join, slow));

                self.blocks[slow].body = slow_body;
                self.terminate(slow, Term::Br(join));

                let ty = self.insts[sel_i as usize].ty;
                let phi = self.phi(join, ty);
                self.set_phi(phi, vec![(offset_v, b), (shift_v, slow)]);
                self.blocks[join].body = tail_body;
                self.blocks[join].term = orig_term;

                // Update incoming edges of original successors from `b` -> `join`.
                for &succ in successors(orig_term).iter() {
                    let phis = self.blocks[succ].phis.clone();
                    for p in phis {
                        if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                            for (_, from) in inc.iter_mut() {
                                if *from == b {
                                    *from = join;
                                }
                            }
                        }
                    }
                }
                // Replace all uses of `sel_i` with `phi`.
                let mut repl = vec![None; self.insts.len()];
                repl[sel_i as usize] = Some(phi);
                let removed = vec![false; self.insts.len()];
                self.apply_rewrites(&repl, &removed);
                return true;
            }
        }
        false
    }

    fn deschoist_loops(&mut self, ctx: &OptContext, pressure_v2: bool) -> bool {
        let tree = self.dominator_tree();
        let loops = self.d2_natural_loops(&tree);
        if loops.is_empty() {
            return false;
        }
        let effects = self.effects();
        let unif = self.uniformity(&tree, ctx);

        // Map each instruction to its defining block.
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }

        let mut changed = false;
        for lp in &loops {
            let Some(pre) = lp.preheader else {
                continue;
            };
            // Occupancy check: count distinct SSA values defined outside the loop
            // and used inside it. Skip hoisting if register pressure is already high.
            let mut live_in: HashSet<u32> = HashSet::default();
            for &b in &lp.body {
                for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    for_each_operand(&self.insts[i as usize].op, |v| {
                        if let V::Inst(u) = v
                            && def_block[u as usize] != usize::MAX
                            && !lp.body.contains(&def_block[u as usize])
                        {
                            live_in.insert(u);
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(u), ..)) = self.blocks[b].term
                    && def_block[u as usize] != usize::MAX
                    && !lp.body.contains(&def_block[u as usize])
                {
                    live_in.insert(u);
                }
            }
            let cliff = self.cliff_cap.is_some();
            // Precedence: explicit sm_120 cliff cap > per-hash `pressure_hoist` > global switch.
            let tune_ph = crate::emit::by_hash::tune_table::current_tune()
                .and_then(|tv| tv.pressure_hoist);
            let pressure_hoist = super::opt::resolve_pressure_hoist(
                cliff,
                tune_ph,
                crate::emit::w32_pressure_hoist_enabled(),
                false,
            );
            let v2 = pressure_v2 && pressure_hoist && !cliff;
            let mut live_cost = 0;
            if let Some(cap) = self.cliff_cap {
                live_cost = live_in.iter().map(|&i| self.cliff_width(i)).sum();
                if live_cost >= cap {
                    continue;
                }
            }
            if live_in.len() > MAX_LOOP_LIVE_IN {
                continue;
            }
            let loop_insts: usize = if pressure_hoist {
                lp.body.iter().map(|&b| self.blocks[b].body.len()).sum()
            } else {
                0
            };
            let short_of_mega = v2 && loop_insts < super::opt::MEGA_LOOP_INSTS;
            if pressure_hoist && !short_of_mega && loop_insts >= 400 && live_in.len() >= 28 {
                continue;
            }
            // Blackwell sm_120 UR0..UR62 headroom cap: never push loop uniform live-ins past 44 URs.
            const MAX_BLACKWELL_UR: usize = 44;
            let ur_width = |m: &Self, u: u32| -> usize {
                match m.types.get(m.insts[u as usize].ty.0 as usize) {
                    Some(TypeDef::Struct(_, fields)) => fields.len().clamp(1, 4),
                    Some(TypeDef::Int(64)) | Some(TypeDef::Double) => 2,
                    _ => 1,
                }
            };
            let ur_live_in: usize = live_in
                .iter()
                .filter(|&&u| unif.val_group[u as usize] || unif.val_wave[u as usize])
                .map(|&u| ur_width(self, u))
                .sum();
            let enforce_ur_budget =
                cliff || crate::emit::e3_gfx_uldc_s3_enabled() || crate::emit::e3_load_vec_wide_enabled();
            let mut ur_budget_used = ur_live_in;
            if enforce_ur_budget && ur_budget_used >= MAX_BLACKWELL_UR {
                continue;
            }
            let max_hoist = MAX_HOIST_PER_LOOP;

            // Compute loop exit blocks (blocks inside the loop that have a successor outside).
            let exit_blocks: Vec<usize> = lp
                .body
                .iter()
                .copied()
                .filter(|&b| {
                    successors(self.blocks[b].term)
                        .iter()
                        .any(|s| !lp.body.contains(s))
                })
                .collect();

            // Blocks in RPO order belonging to this loop.
            let loop_blocks: Vec<usize> = tree
                .order
                .iter()
                .copied()
                .filter(|b| lp.body.contains(b))
                .collect();

            let mut hoisted_count = 0usize;
            let mut hoisted_set: HashSet<u32> = HashSet::default();
            let mut hoisted_order: Vec<u32> = Vec::new();
            let simulate = pressure_hoist && !short_of_mega;
            let mut sim_def_block = if simulate { Some(def_block.clone()) } else { None };

            // Iteratively hoist invariant descriptor handles, resource-size queries,
            // cbuffer loads, and uniform pure address arithmetic feeding them.
            for _ in 0..4 {
                if hoisted_count >= max_hoist {
                    break;
                }
                let mut round_hoisted = false;
                for &b in &loop_blocks {
                    if hoisted_count >= max_hoist {
                        break;
                    }
                    let guaranteed_exec =
                        b == lp.header || exit_blocks.iter().all(|&ex| tree.dominates(b, ex));
                    if let Some(ref mut sim_def) = sim_def_block {
                        let body_snapshot = self.blocks[b].body.clone();
                        for i in body_snapshot {
                            if hoisted_set.contains(&i) || hoisted_order.len() >= 64 {
                                continue;
                            }
                            let is_anchor = matches!(
                                &self.insts[i as usize].op,
                                Op::Call(..) | Op::Extract(..)
                            );
                            let inst_ur_cost = if enforce_ur_budget
                                && (is_anchor || cliff)
                                && (unif.val_group[i as usize] || unif.val_wave[i as usize])
                            {
                                ur_width(self, i)
                            } else {
                                0
                            };
                            if self.cliff_cap.is_none_or(|cap| guaranteed_exec
                                && live_cost + self.cliff_width(i) <= cap)
                                && (!is_anchor || hoisted_count < max_hoist)
                                && (!enforce_ur_budget
                                    || ur_budget_used + inst_ur_cost <= MAX_BLACKWELL_UR)
                                && self.can_hoist_inst(
                                    i,
                                    guaranteed_exec,
                                    pre,
                                    &lp.body,
                                    sim_def,
                                    &tree,
                                    &effects,
                                    &unif,
                                )
                            {
                                if cliff {
                                    live_cost += self.cliff_width(i);
                                }
                                sim_def[i as usize] = pre;
                                hoisted_set.insert(i);
                                hoisted_order.push(i);
                                if is_anchor {
                                    hoisted_count += 1;
                                }
                                ur_budget_used += inst_ur_cost;
                                round_hoisted = true;
                            }
                        }
                    } else {
                        let old_body = std::mem::take(&mut self.blocks[b].body);
                        let mut kept = Vec::with_capacity(old_body.len());
                        for i in old_body {
                            let inst_ur_cost = if enforce_ur_budget
                                && (unif.val_group[i as usize] || unif.val_wave[i as usize])
                            {
                                ur_width(self, i)
                            } else {
                                0
                            };
                            if hoisted_count < max_hoist
                                && (!enforce_ur_budget
                                    || ur_budget_used + inst_ur_cost <= MAX_BLACKWELL_UR)
                                && self.can_hoist_inst(
                                    i,
                                    guaranteed_exec,
                                    pre,
                                    &lp.body,
                                    &def_block,
                                    &tree,
                                    &effects,
                                    &unif,
                                )
                            {
                                self.blocks[pre].body.push(i);
                                def_block[i as usize] = pre;
                                hoisted_set.insert(i);
                                hoisted_count += 1;
                                ur_budget_used += inst_ur_cost;
                                round_hoisted = true;
                                changed = true;
                            } else {
                                kept.push(i);
                            }
                        }
                        self.blocks[b].body = kept;
                    }
                }
                if !round_hoisted {
                    break;
                }
            }
            if simulate && !hoisted_order.is_empty() {
                // Prune orphan pure integer arithmetic hoists (`add %base, const`, `lshr`, `shl`)
                // that do NOT transitively feed any hoisted handle, getDimensions, or CBV load.
                let mut useful: HashSet<u32> = HashSet::default();
                let mut work: Vec<u32> = Vec::new();
                for &i in &hoisted_order {
                    let is_anchor = matches!(
                        &self.insts[i as usize].op,
                        Op::Call(..) | Op::Extract(..)
                    );
                    if is_anchor && useful.insert(i) {
                        work.push(i);
                    }
                }
                while let Some(u) = work.pop() {
                    for_each_operand(&self.insts[u as usize].op, |v| {
                        if let V::Inst(op_id) = v
                            && hoisted_set.contains(&op_id)
                            && useful.insert(op_id)
                        {
                            work.push(op_id);
                        }
                    });
                }
                if !useful.is_empty() {
                    for &b in &loop_blocks {
                        self.blocks[b].body.retain(|i| !useful.contains(i));
                    }
                    for i in hoisted_order {
                        if useful.contains(&i) {
                            self.blocks[pre].body.push(i);
                            def_block[i as usize] = pre;
                            changed = true;
                        }
                    }
                }
            }
        }
        changed
    }

    #[allow(clippy::too_many_arguments)]
    fn can_hoist_inst(
        &self,
        i: u32,
        guaranteed_exec: bool,
        pre: usize,
        loop_body: &HashSet<usize>,
        def_block: &[usize],
        tree: &Tree,
        effects: &[Effect],
        unif: &Uniformity,
    ) -> bool {
        let inst = &self.insts[i as usize];
        // Never hoist void instructions.
        if self.types[inst.ty.0 as usize] == TypeDef::Void {
            return false;
        }
        // Categorize whether this instruction is a targeted descriptor/address/size op.
        let eligible = match &inst.op {
            Op::Call(f, args) => {
                if effects[*f as usize] != Effect::Pure {
                    return false;
                }
                let name = self.dx_name(*f);
                let opcode = self.call_opcode(args);
                if name == "createHandleFromBinding"
                    && opcode == Some(DXOP_CREATE_HANDLE_BINDING)
                {
                    true
                } else if (name == "createHandleFromHeap"
                    && opcode == Some(DXOP_CREATE_HANDLE_HEAP))
                    || (name == "annotateHandle" && opcode == Some(DXOP_ANNOTATE_HANDLE))
                {
                    guaranteed_exec
                } else if (name == "getDimensions" && opcode == Some(DXOP_GET_DIMENSIONS))
                    || (name.starts_with("cbufferLoadLegacy")
                        && args.len() == 3
                        && opcode == Some(DXOP_CBUFFER_LOAD_LEGACY))
                {
                    let handles_only = matches!(
                        crate::emit::by_hash::tune_table::current_tune()
                            .and_then(|tv| tv.d2_deschoist),
                        Some(crate::emit::by_hash::tune_table::D2DeschoistMode::HandlesOnly)
                    );
                    guaranteed_exec && !handles_only
                } else {
                    false
                }
            }
            Op::Extract(agg, _) => {
                // Only hoist extracts of hoisted/invariant cbuffer or getDimensions calls.
                matches!(
                    *agg,
                    V::Inst(a) if !loop_body.contains(&def_block[a as usize])
                ) && unif.val_wave[i as usize]
            }
            Op::Bin(op, ..) => {
                // Non-trapping uniform integer address/index arithmetic.
                let safe_op = matches!(
                    op,
                    Bin::Add
                        | Bin::Sub
                        | Bin::Mul
                        | Bin::And
                        | Bin::Or
                        | Bin::Xor
                        | Bin::Shl
                        | Bin::LShr
                        | Bin::AShr
                );
                safe_op && self.int_bits(inst.ty).is_some() && unif.val_wave[i as usize]
            }
            Op::Cast(Cast::Bitcast | Cast::ZExt | Cast::SExt | Cast::Trunc, _) => {
                unif.val_wave[i as usize]
            }
            Op::Gep(..) => unif.val_wave[i as usize],
            _ => false,
        };
        if !eligible {
            return false;
        }
        // Every SSA operand must be defined outside the loop and dominate `pre`.
        let mut all_inv = true;
        for_each_operand(&inst.op, |v| {
            if let V::Inst(u) = v {
                let db = def_block[u as usize];
                if db == usize::MAX || loop_body.contains(&db) || !tree.dominates(db, pre) {
                    all_inv = false;
                }
            }
        });
        all_inv
    }

    /// Merges adjacent scalar `dx.op.rawBufferLoad.*(139, handle, off, undef, 1, 4)`
    /// loads from the same read-only SRV handle within a straight-line basic block
    /// when alignment and non-wrapping semantics are exact.
    fn deschoist_merge_srv_loads(&mut self, _ctx: &OptContext) -> bool {
        let effects = self.effects();
        let tree = self.dominator_tree();

        // Identify any `rawBufferLoad` whose tiled-status field (index 4) is extracted:
        // those must never be merged.
        let mut has_status_extract: HashSet<u32> = HashSet::default();
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                if let Op::Extract(V::Inst(src), 4) = self.insts[i as usize].op {
                    has_status_extract.insert(src);
                }
            }
        }

        let mut changed = false;
        let mut repl_extract: HashMap<u32, (V, u32)> = HashMap::default();
        let mut removed_loads: HashSet<u32> = HashSet::default();
        // Loom C65B: `(load_inst, anchor_inst)` pairs where `load_inst` must be
        // hoisted immediately before `anchor_inst` in its block to preserve SSA
        // dominance when merging out-of-order adjacent SRV loads (`off+4` before `off+0`).
        let mut hoist_before: Vec<(usize, u32, u32)> = Vec::new();

        #[derive(Clone)]
        struct ScalarLoad {
            inst: u32,
            func: u32,
            handle: V,
            base: Option<V>,
            shift: Option<V>,
            offset: u32,
            width: u8,
            clamped: bool,
            pos: usize,
        }

        for &b in &tree.order {
            let body = self.blocks[b].body.clone();
            let mut inst_pos: HashMap<u32, usize> = HashMap::with_capacity_and_hasher(body.len(), Default::default());
            for (pos, &inst) in body.iter().enumerate() {
                inst_pos.insert(inst, pos);
            }
            // Partition the block at any call with `Effect::Writes` (barrier/UAV store/atomic).
            // Loom C65B: `Op::Store`/`Op::AtomicRmw`/`Op::CmpXchg` in DXIL only touch local
            // `alloca` or LDS (`addrspace(3)`), never read-only SRV buffers, so they do not
            // break SRV load coalescing.
            let mut segment: Vec<ScalarLoad> = Vec::new();
            let flush = |m: &mut Module,
                         seg: &mut Vec<ScalarLoad>,
                         inst_pos: &HashMap<u32, usize>,
                         repl_extract: &mut HashMap<u32, (V, u32)>,
                         removed_loads: &mut HashSet<u32>,
                         hoist_before: &mut Vec<(usize, u32, u32)>,
                         changed: &mut bool| {
                // Sort candidate order by `(offset, pos)` so ascending runs start at the
                // lowest byte offset even when the shader emitted `off+4` before `off+0`.
                let mut order: Vec<usize> = (0..seg.len()).collect();
                order.sort_by_key(|&k| (seg[k].offset, seg[k].pos));
                let mut used = vec![false; seg.len()];
                for &idx in &order {
                    if used[idx] {
                        continue;
                    }
                    let first = seg[idx].clone();
                    // Check alignment and non-wrapping guarantee:
                    // - Unclamped constant offset (`base == None, shift == None`):
                    //   non-wrapping if `off + 12 <= 0x7fff_ffbc`.
                    // - Unclamped dynamic base (`shift == None`): only merge within the
                    //   same 16-byte aligned window when `bv` is proven 16-byte aligned.
                    let max_n: usize = if first.clamped {
                        let shift_max = match first.shift {
                            None => Some(0),
                            Some(s) if m.is_slot_shifts_val(s) => Some(12),
                            Some(s) => m.u32_max_bound(s, 8).map(u64::from),
                        };
                        match shift_max {
                            Some(sm) if first.offset.is_multiple_of(4) => (1..=4u32)
                                .rev()
                                .find(|&n| m.raw_run_in_range(first.base, first.offset, 4 * (n - 1), sm))
                                .map_or(1, |n| n as usize),
                            _ => 1,
                        }
                    } else if first.shift.is_none() {
                        match first.base {
                            None if first.offset <= 0x7fff_ffb0 => 4,
                            Some(bv) if m.is_16byte_aligned(bv, 0) && first.offset.is_multiple_of(4) => {
                                let rem = 16 - (first.offset % 16);
                                (rem / 4) as usize
                            }
                            _ => 1,
                        }
                    } else {
                        1
                    };
                    if max_n <= usize::from(first.width) {
                        continue;
                    }
                    // Precompute the earliest position in block `b` to which `first.inst`
                    // can legally be hoisted without violating SSA dominance of its operands.
                    let mut min_hoist_pos = 0usize;
                    for_each_operand(&m.insts[first.inst as usize].op, |v| {
                        if let V::Inst(op_i) = v
                            && let Some(&op_pos) = inst_pos.get(&op_i)
                        {
                            min_hoist_pos = min_hoist_pos.max(op_pos + 1);
                        }
                    });
                    // Loom C64/C65B: merge adjacent scalar/vec2/vec3 SRV loads (`x1+x1`,
                    // `x2+x2 -> x4`, `x2+x1 -> x3`, `x1+x2 -> x3`, `x3+x1 -> x4`),
                    // including out-of-order adjacent loads when `first.inst` can hoist
                    // before the earliest merged load.
                    let mut group: Vec<(usize, u32)> = vec![(idx, 0)];
                    let mut cur_dwords = usize::from(first.width);
                    let mut earliest_pos = first.pos;
                    let mut earliest_inst = first.inst;
                    while cur_dwords < max_n {
                        let Some(want_off) = first.offset.checked_add((cur_dwords * 4) as u32) else {
                            break;
                        };
                        let rem_dwords = max_n - cur_dwords;
                        let found = order.iter().copied().find(|&j| {
                            !used[j]
                                && j != idx
                                && seg[j].func == first.func
                                && seg[j].handle == first.handle
                                && seg[j].base == first.base
                                && seg[j].shift == first.shift
                                && seg[j].clamped == first.clamped
                                && seg[j].offset == want_off
                                && usize::from(seg[j].width) <= rem_dwords
                                && (seg[j].pos > first.pos || seg[j].pos >= min_hoist_pos)
                        });
                        if let Some(j) = found {
                            if seg[j].pos < earliest_pos {
                                earliest_pos = seg[j].pos;
                                earliest_inst = seg[j].inst;
                            }
                            group.push((j, cur_dwords as u32));
                            cur_dwords += usize::from(seg[j].width);
                        } else {
                            break;
                        }
                    }
                    if group.len() >= 2 {
                        let width = cur_dwords as u8;
                        let new_mask = m.i8((1u8 << width) - 1);
                        if let Op::Call(_, args) = &mut m.insts[first.inst as usize].op {
                            args[4] = new_mask;
                        }
                        if earliest_pos < first.pos {
                            hoist_before.push((b, first.inst, earliest_inst));
                        }
                        used[idx] = true;
                        for &(g_idx, base_lane) in group.iter().skip(1) {
                            used[g_idx] = true;
                            let dead_load = seg[g_idx].inst;
                            repl_extract.insert(dead_load, (V::Inst(first.inst), base_lane));
                            removed_loads.insert(dead_load);
                        }
                        *changed = true;
                    }
                }
                seg.clear();
            };

            for (pos, &i) in body.iter().enumerate() {
                if let Op::Call(f, args) = &self.insts[i as usize].op {
                    if effects[*f as usize] == Effect::Writes {
                        flush(
                            self,
                            &mut segment,
                            &inst_pos,
                            &mut repl_extract,
                            &mut removed_loads,
                            &mut hoist_before,
                            &mut changed,
                        );
                        continue;
                    }
                    let name = self.dx_name(*f);
                    if name.starts_with("rawBufferLoad")
                        && args.len() == 6
                        && self.call_opcode(args) == Some(DXOP_RAW_BUFFER_LOAD)
                        && !has_status_extract.contains(&i)
                        && !self.is_uav_handle(args[1])
                        && matches!(args[3], V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef))
                        && let Some(width) = self.int_k(args[4]).and_then(|(_, k)| match k {
                            1 => Some(1u8),
                            3 => Some(2u8),
                            7 => Some(3u8),
                            _ => None,
                        })
                        && self.int_k(args[5]).is_some_and(|(_, k)| matches!(k, 4 | 8 | 16))
                    {
                        let off_v = args[2];
                        let (base, shift, offset, clamped) = self.decompose_byte_offset(off_v);
                        segment.push(ScalarLoad {
                            inst: i,
                            func: *f,
                            handle: args[1],
                            base,
                            shift,
                            offset,
                            width,
                            clamped,
                            pos,
                        });
                    }
                }
            }
            flush(
                self,
                &mut segment,
                &inst_pos,
                &mut repl_extract,
                &mut removed_loads,
                &mut hoist_before,
                &mut changed,
            );
        }

        if changed {
            // Loom C65B: apply out-of-order load hoists before rewriting/dropping
            // merged loads so every `Extract` remains dominated by the wide load.
            for (b, load_inst, anchor_inst) in hoist_before {
                let body = &mut self.blocks[b].body;
                if let Some(old_pos) = body.iter().position(|&x| x == load_inst) {
                    body.remove(old_pos);
                    if let Some(anchor_pos) = body.iter().position(|&x| x == anchor_inst) {
                        body.insert(anchor_pos, load_inst);
                    } else {
                        body.insert(old_pos, load_inst);
                    }
                }
            }
            // Rewrite every `Extract(old_load, lane)` -> `Extract(wide_load, base_lane + lane)`.
            for inst in &mut self.insts {
                if let Op::Extract(V::Inst(src), lane) = inst.op
                    && lane < 4
                    && let Some(&(new_src, base_lane)) = repl_extract.get(&src)
                {
                    inst.op = Op::Extract(new_src, base_lane + lane);
                }
            }
            // Drop merged loads that no instruction references anymore.
            let mut still_used: HashSet<u32> = HashSet::default();
            for blk in &self.blocks {
                for &i in blk.phis.iter().chain(&blk.body) {
                    if removed_loads.contains(&i) {
                        continue;
                    }
                    for_each_operand(&self.insts[i as usize].op, |v| {
                        if let V::Inst(u) = v {
                            still_used.insert(u);
                        }
                    });
                }
            }
            for blk in &mut self.blocks {
                blk.body
                    .retain(|&i| !removed_loads.contains(&i) || still_used.contains(&i));
            }
        }
        changed
    }

    fn decompose_byte_offset(&self, mut v: V) -> (Option<V>, Option<V>, u32, bool) {
        let mut clamped = false;
        let mut shift = None;
        // 1. Peel `UMin(off, 0x7fff_ffc0)` clamp that `Shader::op` adds to every raw buffer offset.
        if let V::Inst(i) = v
            && let Op::Call(f, args) = &self.insts[i as usize].op
            && self.dx_name(*f) == "binary.i32"
            && self.call_opcode(args) == Some(DXOP_UMIN)
            && args.len() == 3
            && self.int_k(args[2]).is_some_and(|(_, k)| k == 0x7fff_ffc0)
        {
            clamped = true;
            v = args[1];
        }
        // 2. Peel overflow-guarded view-shift add:
        //    `sum = add(addr, s); ovf = icmp ult(sum, s); select(ovf, addr, sum)`
        if let V::Inst(i) = v
            && let Op::Select(V::Inst(ci), a_orig, V::Inst(sum_i)) = self.insts[i as usize].op
            && let Op::Bin(Bin::Add, x, y, _) = self.insts[sum_i as usize].op
            && let Op::Cmp(pred::IULT, V::Inst(sum_c), rhs) = self.insts[ci as usize].op
            && sum_c == sum_i
        {
            let matched_shift = if x == a_orig && (rhs == y || rhs == a_orig) {
                Some(y)
            } else if y == a_orig && (rhs == x || rhs == a_orig) {
                Some(x)
            } else {
                None
            };
            if let Some(s) = matched_shift {
                shift = Some(s);
                v = a_orig;
            }
        }
        // 3. Peel small positive constant offsets (`add(base, k)` or `or(aligned_base, k)`).
        let mut offset = 0u32;
        for _ in 0..4 {
            if let Some((_, k)) = self.int_k(v) {
                if k <= 0x1000_0000
                    && let Some(total) = offset.checked_add(k as u32)
                {
                    return (None, shift, total, clamped);
                }
                break;
            }
            let V::Inst(i) = v else { break };
            match self.insts[i as usize].op {
                Op::Bin(Bin::Add, a, b, _) => {
                    if let Some((_, k)) = self.int_k(b)
                        && k <= 0x1000_0000
                        && let Some(total) = offset.checked_add(k as u32)
                    {
                        offset = total;
                        v = a;
                        continue;
                    }
                    if let Some((_, k)) = self.int_k(a)
                        && k <= 0x1000_0000
                        && let Some(total) = offset.checked_add(k as u32)
                    {
                        offset = total;
                        v = b;
                        continue;
                    }
                    break;
                }
                Op::Bin(Bin::Or, a, b, _) => {
                    if let Some((_, k)) = self.int_k(b)
                        && k < 16
                        && self.is_16byte_aligned(a, 0)
                        && let Some(total) = offset.checked_add(k as u32)
                    {
                        offset = total;
                        v = a;
                        continue;
                    }
                    if let Some((_, k)) = self.int_k(a)
                        && k < 16
                        && self.is_16byte_aligned(b, 0)
                        && let Some(total) = offset.checked_add(k as u32)
                    {
                        offset = total;
                        v = b;
                        continue;
                    }
                    break;
                }
                _ => break,
            }
        }
        (Some(v), shift, offset, clamped)
    }

    fn is_16byte_aligned(&self, v: V, depth: u8) -> bool {
        if depth >= 6 {
            return false;
        }
        if let Some((_, k)) = self.int_k(v) {
            return k % 16 == 0;
        }
        let V::Inst(i) = v else { return false };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Shl, _, s, _) => self.int_k(s).is_some_and(|(_, k)| k >= 4),
            Op::Bin(Bin::And, a, b, _) => {
                self.int_k(a).is_some_and(|(_, k)| k & 15 == 0)
                    || self.int_k(b).is_some_and(|(_, k)| k & 15 == 0)
            }
            Op::Bin(Bin::Mul, a, b, _) => {
                self.int_k(a).is_some_and(|(_, k)| k % 16 == 0)
                    || self.int_k(b).is_some_and(|(_, k)| k % 16 == 0)
            }
            Op::Bin(Bin::Add | Bin::Sub | Bin::Or, a, b, _) => {
                self.is_16byte_aligned(a, depth + 1) && self.is_16byte_aligned(b, depth + 1)
            }
            Op::Select(_, t, f) => {
                self.is_16byte_aligned(t, depth + 1) && self.is_16byte_aligned(f, depth + 1)
            }
            _ => false,
        }
    }

    // =========================================================================
    // Pass D2-5: MEMFENCE (bit 2048)
    // =========================================================================

    /// Pure-native Compare-Cascade-to-Constant-LUT pass:
    /// Collapses dense small-domain (`0..N`, `N <= 64`, `cases >= 6`) compare cascades — both
    /// CFG `phi i32` chains (e.g. `f0c91b4d`, `940c2635` 27-way `MAT_FLAGS` switches) and
    /// linearized `select i32` chains — into a deduplicated `constant_global`
    /// `[N x i32]` lookup table with bounds-clamped `gep`+`load`+`select`.
    /// Proven bit-exact over all `2^32` keys via exhaustive symbolic evaluation over `0..N` plus
    /// out-of-range sentinel `N`.
    pub(super) fn pass_compare_cascade_lut(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let mut changed = false;
        let mut lut_cache: HashMap<Vec<u32>, V> = HashMap::default();
        let mut lut_seq: u32 = 0;

        changed |= self.fold_cfg_compare_cascades(&mut lut_cache, &mut lut_seq);
        changed |= self.fold_select_compare_cascades(&mut lut_cache, &mut lut_seq);
        changed
    }

    fn get_or_make_lut(&mut self, table: &[u32], cache: &mut HashMap<Vec<u32>, V>, seq: &mut u32) -> V {
        if let Some(&gv) = cache.get(table) {
            return gv;
        }
        let i32t = self.int(32);
        let elems: Vec<V> = table.iter().map(|&w| self.i32(w)).collect();
        let arr = self.array(table.len() as u32, i32t);
        let init = self.aggregate(arr, &elems);
        let mut name = format!("lut.{}", *seq);
        while self.globals.iter().any(|g| g.name == name) {
            *seq += 1;
            name = format!("lut.{}", *seq);
        }
        *seq += 1;
        let gv = self.constant_global(&name, init);
        cache.insert(table.to_vec(), gv);
        gv
    }

    /// Replace all uses of instruction `old_id` across blocks/phis/terminators with `new_v`.
    fn replace_inst_uses(&mut self, old_id: u32, new_v: V) {
        let old_v = V::Inst(old_id);
        let sub = |x: &mut V| {
            if *x == old_v {
                *x = new_v;
            }
        };
        for inst in &mut self.insts {
            match &mut inst.op {
                Op::Bin(_, a, b, _) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
                    sub(a);
                    sub(b);
                }
                Op::Cast(_, a) | Op::Extract(a, _) | Op::Load(a) => sub(a),
                Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
                    sub(a);
                    sub(b);
                    sub(c);
                }
                Op::Call(_, args) => {
                    for a in args {
                        sub(a);
                    }
                }
                Op::Phi(inc) => {
                    for (a, _) in inc {
                        sub(a);
                    }
                }
                Op::Gep(_, base, idxs) => {
                    sub(base);
                    for a in idxs {
                        sub(a);
                    }
                }
            }
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, _, _)) = &mut blk.term {
                sub(c);
            }
        }
    }

    fn is_i32_ty(&self, ty: super::Ty) -> bool {
        matches!(self.types.get(ty.0 as usize), Some(TypeDef::Int(32)))
    }

    fn is_i1_ty(&self, ty: super::Ty) -> bool {
        matches!(self.types.get(ty.0 as usize), Some(TypeDef::Int(1)))
    }

    fn cmp_key_eq_ne(&self, v: V) -> Option<(V, u32, bool)> {
        let V::Inst(id) = v else { return None };
        let Op::Cmp(p, a, b) = self.insts[id as usize].op else { return None };
        let is_eq = match p {
            pred::EQ => true,
            pred::NE => false,
            _ => return None,
        };
        if !self.is_i32_ty(self.type_of(a)) {
            return None;
        }
        if let Some(k) = self.int_value(a) && (0..64).contains(&k) {
            Some((b, k as u32, is_eq))
        } else if let Some(k) = self.int_value(b) && (0..64).contains(&k) {
            Some((a, k as u32, is_eq))
        } else {
            None
        }
    }

    /// Evaluate a pure `i1`/`i32` expression built from `Cmp(EQ|NE, key, K)`, `Bin(And|Or|Xor)`,
    /// `Select`, and constants inside `allowed_blocks` (or any defining pure inst in same block).
    /// Returns `Some(val)` for a concrete `k_val` (where `k_val == u32::MAX` means "any key != all K").
    fn eval_pure_key_expr(
        &self,
        v: V,
        key: V,
        k_val: u32,
        ext_bools: &[V],
        b_mask: u32,
        fallback_v: Option<V>,
        memo: &mut HashMap<u32, Option<u64>>,
        depth: u16,
    ) -> Option<u64> {
        // Return encoding: for i1 -> 0/1; for i32 -> low 32 bits; sentinel `u64::MAX` -> `fallback_v`.
        if let Some(c) = self.int_value(v) {
            return Some((c as u32) as u64);
        }
        if fallback_v == Some(v) {
            return Some(u64::MAX);
        }
        if let Some(pos) = ext_bools.iter().position(|&eb| eb == v) {
            return Some(((b_mask >> pos) & 1) as u64);
        }
        if depth == 0 {
            return None;
        }
        let V::Inst(id) = v else { return None };
        if let Some(&cached) = memo.get(&id) {
            return cached;
        }
        let res = match self.insts[id as usize].op {
            Op::Cmp(p, a, b) => {
                let (ek, ck, is_eq) = self.cmp_key_eq_ne(v)?;
                let _ = (p, a, b);
                if ek != key {
                    None
                } else {
                    let eq = k_val == ck;
                    Some(u64::from(if is_eq { eq } else { !eq }))
                }
            }
            Op::Bin(op, a, b, _) if self.is_i1_ty(self.insts[id as usize].ty) => {
                let va = self.eval_pure_key_expr(a, key, k_val, ext_bools, b_mask, fallback_v, memo, depth - 1)?;
                let vb = self.eval_pure_key_expr(b, key, k_val, ext_bools, b_mask, fallback_v, memo, depth - 1)?;
                let (ba, bb) = (va != 0, vb != 0);
                let out = match op {
                    Bin::And => ba && bb,
                    Bin::Or => ba || bb,
                    Bin::Xor => ba ^ bb,
                    _ => return None,
                };
                Some(u64::from(out))
            }
            Op::Select(c, t, f) => {
                let vc = self.eval_pure_key_expr(c, key, k_val, ext_bools, b_mask, fallback_v, memo, depth - 1)?;
                if vc != 0 {
                    self.eval_pure_key_expr(t, key, k_val, ext_bools, b_mask, fallback_v, memo, depth - 1)
                } else {
                    self.eval_pure_key_expr(f, key, k_val, ext_bools, b_mask, fallback_v, memo, depth - 1)
                }
            }
            _ => None,
        };
        memo.insert(id, res);
        res
    }

    /// Collect all `Cmp(EQ|NE, key, K)` keys referenced in pure expression `v`.
    fn collect_expr_keys(&self, v: V, key: V, out: &mut Vec<u32>, seen: &mut HashSet<u32>, depth: u8) -> bool {
        if self.int_value(v).is_some() {
            return true;
        }
        if depth == 0 {
            return false;
        }
        let V::Inst(id) = v else { return false };
        if !seen.insert(id) {
            return true;
        }
        match self.insts[id as usize].op {
            Op::Cmp(..) => {
                if let Some((ek, ck, _)) = self.cmp_key_eq_ne(v) && ek == key {
                    out.push(ck);
                    true
                } else {
                    false
                }
            }
            Op::Bin(Bin::And | Bin::Or | Bin::Xor, a, b, _) if self.is_i1_ty(self.insts[id as usize].ty) => {
                self.collect_expr_keys(a, key, out, seen, depth - 1)
                    && self.collect_expr_keys(b, key, out, seen, depth - 1)
            }
            Op::Select(c, t, f) => {
                self.collect_expr_keys(c, key, out, seen, depth - 1)
                    && self.collect_expr_keys(t, key, out, seen, depth - 1)
                    && self.collect_expr_keys(f, key, out, seen, depth - 1)
            }
            _ => false,
        }
    }

    fn fold_cfg_compare_cascades(&mut self, lut_cache: &mut HashMap<Vec<u32>, V>, lut_seq: &mut u32) -> bool {
        let nb = self.blocks.len();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
        for (b, blk) in self.blocks.iter().enumerate() {
            match blk.term {
                Some(Term::Br(t)) => preds[t].push(b),
                Some(Term::CondBr(_, t, f)) => {
                    preds[t].push(b);
                    if f != t {
                        preds[f].push(b);
                    }
                }
                _ => {}
            }
        }
        // Build inst -> owning block map and inst use-counts to guarantee zero escaping values
        // from intermediate blocks we bypass.
        let mut inst_block: Vec<Option<usize>> = vec![None; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &id in &blk.phis {
                inst_block[id as usize] = Some(b);
            }
            for &id in &blk.body {
                inst_block[id as usize] = Some(b);
            }
        }
        let mut changed = false;
        let mut visited_heads: HashSet<usize> = HashSet::default();

        for head in 0..nb {
            if visited_heads.contains(&head) {
                continue;
            }
            let Some(Term::CondBr(c0, t0, f0)) = self.blocks[head].term else { continue };
            let Some((key, k0, eq0)) = self.cmp_key_eq_ne(c0) else { continue };

            // Determine join block from the first matched arm.
            let (m0, n0) = if eq0 { (t0, f0) } else { (f0, t0) };
            let is_empty_tramp = |b: usize| -> Option<usize> {
                let blk = &self.blocks[b];
                if blk.phis.is_empty() && blk.body.is_empty() && preds[b].len() == 1 {
                    if let Some(Term::Br(dst)) = blk.term {
                        return Some(dst);
                    }
                }
                None
            };
            let (join, first_pred) = if let Some(dst) = is_empty_tramp(m0) {
                (dst, m0)
            } else {
                (m0, head)
            };
            if self.blocks[join].phis.len() != 1 {
                continue;
            }
            let phi_id = self.blocks[join].phis[0];
            if !self.is_i32_ty(self.insts[phi_id as usize].ty) {
                continue;
            }
            let Op::Phi(ref inc_vec) = self.insts[phi_id as usize].op else { continue };
            if inc_vec.len() < 6 {
                continue;
            }
            let inc_map: HashMap<usize, V> = inc_vec.iter().map(|&(v, b)| (b, v)).collect();
            let Some(&first_val) = inc_map.get(&first_pred) else { continue };
            let Some(first_c) = self.int_value(first_val) else { continue };

            // Walk the chain from `n0`.
            let mut cases: Vec<(u32, u32)> = vec![(k0, first_c as u32)];
            let mut chain_exit_preds: HashSet<usize> = HashSet::default();
            chain_exit_preds.insert(first_pred);
            let mut bypass_blocks: HashSet<usize> = HashSet::default();
            if first_pred != head {
                bypass_blocks.insert(first_pred);
            }

            let mut cur = n0;
            let mut tail_val: Option<V> = None;
            let mut ok = true;
            let mut steps = 0usize;
            while steps < 64 {
                steps += 1;
                if cur == join {
                    ok = false;
                    break;
                }
                if preds[cur].len() != 1 || !self.blocks[cur].phis.is_empty() {
                    ok = false;
                    break;
                }
                bypass_blocks.insert(cur);
                match self.blocks[cur].term {
                    Some(Term::Br(dst)) if dst == join => {
                        if let Some(&tv) = inc_map.get(&cur) {
                            chain_exit_preds.insert(cur);
                            tail_val = Some(tv);
                        } else {
                            ok = false;
                        }
                        break;
                    }
                    Some(Term::CondBr(ci, ti, fi)) => {
                        if let Some((ki_v, ki, eqi)) = self.cmp_key_eq_ne(ci)
                            && ki_v == key
                            && self.blocks[cur].body.len() == 1
                            && V::Inst(self.blocks[cur].body[0]) == ci
                        {
                            let (mi, ni) = if eqi { (ti, fi) } else { (fi, ti) };
                            let pred_for_join = if mi == join {
                                cur
                            } else if is_empty_tramp(mi) == Some(join) {
                                bypass_blocks.insert(mi);
                                mi
                            } else {
                                ok = false;
                                break;
                            };
                            let Some(&mv) = inc_map.get(&pred_for_join) else {
                                ok = false;
                                break;
                            };
                            let Some(mc) = self.int_value(mv) else {
                                ok = false;
                                break;
                            };
                            cases.push((ki, mc as u32));
                            chain_exit_preds.insert(pred_for_join);
                            cur = ni;
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok || tail_val.is_none() || cases.len() < 6 {
                continue;
            }
            let tail_v = tail_val.unwrap();

            // Verify tail block has zero side effects and zero values escaping outside `bypass_blocks` + `phi_id`.
            let mut tail_keys: Vec<u32> = Vec::new();
            let mut key_seen: HashSet<u32> = HashSet::default();
            if !self.collect_expr_keys(tail_v, key, &mut tail_keys, &mut key_seen, 32) {
                continue;
            }
            let mut pure_bypass = true;
            for &bb in &bypass_blocks {
                for &id in &self.blocks[bb].body {
                    if !matches!(self.insts[id as usize].op, Op::Cmp(..) | Op::Bin(..) | Op::Select(..)) {
                        pure_bypass = false;
                        break;
                    }
                }
                if !pure_bypass {
                    break;
                }
            }
            if !pure_bypass {
                continue;
            }
            // Check no instruction outside `bypass_blocks` (except `phi_id`) uses any inst defined in `bypass_blocks`.
            let mut escapes = false;
            for (b, blk) in self.blocks.iter().enumerate() {
                if bypass_blocks.contains(&b) {
                    continue;
                }
                for &id in blk.phis.iter().chain(blk.body.iter()) {
                    if id == phi_id {
                        continue;
                    }
                    let uses_bypass = |v: V| matches!(v, V::Inst(u) if inst_block.get(u as usize).copied().flatten().is_some_and(|ub| bypass_blocks.contains(&ub)));
                    let hit = match &self.insts[id as usize].op {
                        Op::Bin(_, x, y, _) | Op::Cmp(_, x, y) | Op::Store(x, y) | Op::AtomicRmw(_, x, y) => uses_bypass(*x) || uses_bypass(*y),
                        Op::Cast(_, x) | Op::Extract(x, _) | Op::Load(x) => uses_bypass(*x),
                        Op::Select(x, y, z) | Op::CmpXchg(x, y, z) => uses_bypass(*x) || uses_bypass(*y) || uses_bypass(*z),
                        Op::Call(_, args) => args.iter().any(|&x| uses_bypass(x)),
                        Op::Phi(inc) => inc.iter().any(|&(x, _)| uses_bypass(x)),
                        Op::Gep(_, base, idxs) => uses_bypass(*base) || idxs.iter().any(|&x| uses_bypass(x)),
                    };
                    if hit {
                        escapes = true;
                        break;
                    }
                }
                if let Some(Term::CondBr(c, _, _)) = blk.term {
                    if matches!(c, V::Inst(u) if inst_block.get(u as usize).copied().flatten().is_some_and(|ub| bypass_blocks.contains(&ub))) {
                        escapes = true;
                    }
                }
                if escapes {
                    break;
                }
            }
            if escapes {
                continue;
            }

            // Compute table domain [0..=max_k] with max_k < 64.
            let max_k = cases.iter().map(|&(k, _)| k).chain(tail_keys.iter().copied()).max().unwrap_or(0);
            if max_k >= 64 {
                continue;
            }
            let n_entries = (max_k + 1) as usize;
            let mut eval_memo = HashMap::default();
            let Some(def_raw) = self.eval_pure_key_expr(tail_v, key, u32::MAX, &[], 0, None, &mut eval_memo, 32) else {
                continue;
            };
            if def_raw == u64::MAX {
                continue;
            }
            let default_val = def_raw as u32;
            let mut table = vec![default_val; n_entries];
            let mut table_ok = true;
            for k in 0..n_entries as u32 {
                // First matching case in chain order wins; otherwise tail_v evaluated at k!
                if let Some(&(_, cv)) = cases.iter().find(|&&(ck, _)| ck == k) {
                    table[k as usize] = cv;
                } else {
                    eval_memo.clear();
                    if let Some(tv) = self.eval_pure_key_expr(tail_v, key, k, &[], 0, None, &mut eval_memo, 32)
                        && tv != u64::MAX
                    {
                        table[k as usize] = tv as u32;
                    } else {
                        table_ok = false;
                        break;
                    }
                }
            }
            if !table_ok {
                continue;
            }

            // Emit LUT lookup at the end of `head` and redirect `head -> join`!
            let gv = self.get_or_make_lut(&table, lut_cache, lut_seq);
            let n_const = self.i32(n_entries as u32);
            let zero = self.i32(0);
            let def_c = self.i32(default_val);
            let in_range = self.cmp(head, pred::IULT, key, n_const);
            let idx = self.select(head, in_range, key, zero);
            let ptr = self.element(head, gv, idx);
            let loaded = self.load(head, ptr);
            let res = self.select(head, in_range, loaded, def_c);
            self.blocks[head].term = Some(Term::Br(join));

            // Update `phi_id` in `join`.
            let remaining: Vec<(V, usize)> = if let Op::Phi(inc) = &self.insts[phi_id as usize].op {
                inc.iter().copied().filter(|&(_, pb)| !chain_exit_preds.contains(&pb)).collect()
            } else {
                unreachable!()
            };
            if remaining.is_empty() {
                self.blocks[join].phis.clear();
                self.replace_inst_uses(phi_id, res);
            } else {
                let mut new_inc = remaining;
                new_inc.push((res, head));
                self.insts[phi_id as usize].op = Op::Phi(new_inc);
            }
            visited_heads.insert(head);
            for &bb in &bypass_blocks {
                visited_heads.insert(bb);
                self.blocks[bb].body.clear();
                self.blocks[bb].term = None;
            }
            changed = true;
        }
        changed
    }

    fn fold_select_compare_cascades(&mut self, lut_cache: &mut HashMap<Vec<u32>, V>, lut_seq: &mut u32) -> bool {
        let mut changed = false;
        let nb = self.blocks.len();
        for b in 0..nb {
            // Find maximal chains of `Select` i32 instructions inside block `b`.
            let body = self.blocks[b].body.clone();
            let in_block: HashSet<u32> = body.iter().copied().collect();
            // Track instructions already subsumed into a folded cascade so we always fold
            // maximal cascades without letting unrelated downstream selects hide a cascade root!
            let mut folded_insts: HashSet<u32> = HashSet::default();
            for &root_id in body.iter().rev() {
                if folded_insts.contains(&root_id) || !self.is_i32_ty(self.insts[root_id as usize].ty) {
                    continue;
                }
                if !matches!(self.insts[root_id as usize].op, Op::Select(..)) {
                    continue;
                }
                // Count chain length of nested i32 selects in `b` first (cheap prefilter >= 6).
                let mut sel_count = 0usize;
                let mut stack = vec![root_id];
                let mut seen_sel = HashSet::default();
                let mut key: Option<V> = None;
                let mut keys: Vec<u32> = Vec::new();
                let mut ext_bools: Vec<V> = Vec::new();
                let mut fallback_v: Option<V> = None;
                let mut valid = true;

                while let Some(cur_id) = stack.pop() {
                    if !seen_sel.insert(cur_id) {
                        continue;
                    }
                    if seen_sel.len() > 1024 {
                        valid = false;
                        break;
                    }
                    match self.insts[cur_id as usize].op {
                        Op::Select(c, t, f) if self.is_i32_ty(self.insts[cur_id as usize].ty) => {
                            sel_count += 1;
                            if let V::Inst(ci) = c && in_block.contains(&ci) {
                                stack.push(ci);
                            } else if self.int_value(c).is_none() {
                                if !ext_bools.contains(&c) {
                                    ext_bools.push(c);
                                }
                            }
                            for arm in [t, f] {
                                if self.int_value(arm).is_some() {
                                    continue;
                                }
                                if let V::Inst(ai) = arm
                                    && in_block.contains(&ai)
                                    && matches!(self.insts[ai as usize].op, Op::Select(..))
                                {
                                    stack.push(ai);
                                } else if fallback_v.is_none() || fallback_v == Some(arm) {
                                    fallback_v = Some(arm);
                                } else {
                                    valid = false;
                                }
                            }
                        }
                        Op::Select(c, t, f) if self.is_i1_ty(self.insts[cur_id as usize].ty) => {
                            for op_v in [c, t, f] {
                                if self.int_value(op_v).is_some() {
                                    continue;
                                }
                                if let V::Inst(oi) = op_v
                                    && in_block.contains(&oi)
                                    && matches!(
                                        self.insts[oi as usize].op,
                                        Op::Cmp(..) | Op::Bin(Bin::And | Bin::Or | Bin::Xor, _, _, _) | Op::Select(..)
                                    )
                                {
                                    stack.push(oi);
                                } else if !ext_bools.contains(&op_v) {
                                    ext_bools.push(op_v);
                                }
                            }
                        }
                        Op::Bin(Bin::And | Bin::Or | Bin::Xor, a, bb, _) if self.is_i1_ty(self.insts[cur_id as usize].ty) => {
                            for op_v in [a, bb] {
                                if self.int_value(op_v).is_some() {
                                    continue;
                                }
                                if let V::Inst(oi) = op_v
                                    && in_block.contains(&oi)
                                    && matches!(
                                        self.insts[oi as usize].op,
                                        Op::Cmp(..) | Op::Bin(Bin::And | Bin::Or | Bin::Xor, _, _, _) | Op::Select(..)
                                    )
                                {
                                    stack.push(oi);
                                } else if !ext_bools.contains(&op_v) {
                                    ext_bools.push(op_v);
                                }
                            }
                        }
                        Op::Cmp(..) => {
                            if let Some((ek, ck, _)) = self.cmp_key_eq_ne(V::Inst(cur_id)) {
                                match key {
                                    None => key = Some(ek),
                                    Some(k0) if k0 == ek => {}
                                    _ => {
                                        if !ext_bools.contains(&V::Inst(cur_id)) {
                                            ext_bools.push(V::Inst(cur_id));
                                        }
                                        continue;
                                    }
                                }
                                keys.push(ck);
                            } else if !ext_bools.contains(&V::Inst(cur_id)) {
                                ext_bools.push(V::Inst(cur_id));
                            }
                        }
                        _ => {
                            valid = false;
                            break;
                        }
                    }
                    if ext_bools.len() > 3 || !valid {
                        valid = false;
                        break;
                    }
                }
                if !valid || sel_count < 6 || keys.len() < 6 {
                    continue;
                }
                let Some(key_v) = key else { continue };
                let max_k = keys.iter().copied().max().unwrap_or(0);
                if max_k >= 64 {
                    continue;
                }
                let n_entries = (max_k + 1) as usize;
                let n_rows = 1usize << ext_bools.len();
                let mut active_rows: Vec<usize> = Vec::new();
                let mut active_table: Option<(Vec<u64>, u64)> = None;
                let mut inactive_val: Option<u64> = None;
                let mut eval_ok = true;
                let mut memo = HashMap::default();

                for row in 0..n_rows {
                    let mut row_tbl = Vec::with_capacity(n_entries);
                    for k in 0..n_entries as u32 {
                        memo.clear();
                        let Some(val) = self.eval_pure_key_expr(
                            V::Inst(root_id),
                            key_v,
                            k,
                            &ext_bools,
                            row as u32,
                            fallback_v,
                            &mut memo,
                            512,
                        ) else {
                            eval_ok = false;
                            break;
                        };
                        row_tbl.push(val);
                    }
                    if !eval_ok {
                        break;
                    }
                    memo.clear();
                    let Some(other_val) = self.eval_pure_key_expr(
                        V::Inst(root_id),
                        key_v,
                        u32::MAX,
                        &ext_bools,
                        row as u32,
                        fallback_v,
                        &mut memo,
                        64,
                    ) else {
                        eval_ok = false;
                        break;
                    };
                    let all_same = row_tbl.iter().all(|&x| x == other_val);
                    if all_same {
                        match inactive_val {
                            None => inactive_val = Some(other_val),
                            Some(iv) if iv == other_val => {}
                            _ => {
                                eval_ok = false;
                                break;
                            }
                        }
                    } else {
                        active_rows.push(row);
                        match &active_table {
                            None => active_table = Some((row_tbl, other_val)),
                            Some((t0, o0)) if *t0 == row_tbl && *o0 == other_val => {}
                            _ => {
                                eval_ok = false;
                                break;
                            }
                        }
                    }
                }
                if !eval_ok || active_rows.is_empty() {
                    continue;
                }
                let (tbl_raw, other_raw) = active_table.unwrap();
                // Every entry of the LUT itself must be a concrete u32 constant (not symbolic fallback_v).
                if tbl_raw.iter().any(|&x| x == u64::MAX) {
                    continue;
                }
                let table_u32: Vec<u32> = tbl_raw.iter().map(|&x| x as u32).collect();
                let gv = self.get_or_make_lut(&table_u32, lut_cache, lut_seq);

                // Find exact insertion point (at `root_id` in `self.blocks[b].body`) so `key_v`,
                // `ext_bools`, and `fallback_v` all dominate the LUT lookup.
                let Some(root_pos) = self.blocks[b].body.iter().position(|&id| id == root_id) else {
                    continue;
                };
                let pre_len = self.blocks[b].body.len();
                let n_const = self.i32(n_entries as u32);
                let zero = self.i32(0);
                let in_range = self.cmp(b, pred::IULT, key_v, n_const);
                let idx = self.select(b, in_range, key_v, zero);
                let ptr = self.element(b, gv, idx);
                let loaded = self.load(b, ptr);
                let other_v = if other_raw == u64::MAX {
                    fallback_v.unwrap()
                } else {
                    self.i32(other_raw as u32)
                };
                let lut_res = self.select(b, in_range, loaded, other_v);

                let final_res = if active_rows.len() == n_rows {
                    lut_res
                } else {
                    // Build exact boolean formula for `active_rows` over `ext_bools` (len <= 2).
                    let t_bool = self.bool(true);
                    let mut cond: Option<V> = None;
                    for &row in &active_rows {
                        let mut term: Option<V> = None;
                        for (bit_i, &eb) in ext_bools.iter().enumerate() {
                            let lit = if (row >> bit_i) & 1 != 0 {
                                eb
                            } else {
                                self.bin(b, Bin::Xor, eb, t_bool)
                            };
                            term = Some(match term {
                                None => lit,
                                Some(prev) => self.bin(b, Bin::And, prev, lit),
                            });
                        }
                        let term = term.unwrap();
                        cond = Some(match cond {
                            None => term,
                            Some(prev) => self.bin(b, Bin::Or, prev, term),
                        });
                    }
                    let inact_v = match inactive_val.unwrap() {
                        u64::MAX => fallback_v.unwrap(),
                        c => self.i32(c as u32),
                    };
                    self.select(b, cond.unwrap(), lut_res, inact_v)
                };

                // Splice newly appended instructions right before `root_pos`!
                let added: Vec<u32> = self.blocks[b].body.drain(pre_len..).collect();
                self.blocks[b].body.splice(root_pos..root_pos, added);
                self.replace_inst_uses(root_id, final_res);
                folded_insts.extend(seen_sel.iter().copied());
                changed = true;
            }
        }
        changed
    }

    pub(super) fn pass_memfence(&mut self, _ctx: &OptContext) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let reached = self.reached();
        let summary = self.mem_summary(&reached, &effects);
        let mut removed = vec![false; self.insts.len()];
        let mut changed = false;

        // Step 1: Strip read-only resource-class bits from memory-only barriers
        // (mode & BARRIER_SYNC == 0). Never modify execution syncs here.
        if !summary.has_rovs {
            for &b in &tree.order {
                let body = self.blocks[b].body.clone();
                for i in body {
                    let Some(mut mode) = self.barrier_mode(i) else {
                        continue;
                    };
                    if mode & BARRIER_SYNC != 0 {
                        continue;
                    }
                    let orig = mode;
                    if !summary.has_lds_write {
                        mode &= !BARRIER_TGSM;
                    }
                    if !summary.has_uav_write && !summary.has_uav_read {
                        mode &= !(BARRIER_UAV_GLOBAL | BARRIER_UAV_GROUP);
                    }
                    if mode == 0 {
                        removed[i as usize] = true;
                        changed = true;
                    } else if mode != orig {
                        self.set_barrier_mode(i, mode);
                        changed = true;
                    }
                }
            }
        }

        // Step 2: Within straight-line basic blocks, coalesce adjacent
        // memory-only barriers with no intervening memory ops of their classes.
        // Never cross atomics, outputs, discard, ROVs, or external sync.
        for &b in &tree.order {
            let body = self.blocks[b].body.clone();
            // `(inst, mode, is_mem_only)`
            let mut prev: Option<(u32, u32, bool)> = None;
            let mut dirty_mask: u32 = 0;

            for i in body {
                if removed[i as usize] {
                    continue;
                }
                if let Some(mode) = self.barrier_mode(i) {
                    let is_mem_only = (mode & BARRIER_SYNC) == 0;
                    if is_mem_only {
                        if let Some((prev_i, prev_mode, prev_mem_only)) = prev {
                            let prev_fence = prev_mode & !BARRIER_SYNC;
                            if prev_mem_only
                                && (mode & dirty_mask) == 0
                                && (prev_fence & dirty_mask) == 0
                            {
                                // Neither barrier's memory class was touched between them:
                                // coalesce into `prev_i`.
                                let combined = prev_fence | mode;
                                if combined != prev_fence {
                                    self.set_barrier_mode(prev_i, combined);
                                }
                                removed[i as usize] = true;
                                prev = Some((prev_i, combined, true));
                                changed = true;
                                continue;
                            }
                            if (mode & !prev_fence) == 0 && (mode & dirty_mask) == 0 {
                                // `prev` already fenced all of `mode`'s classes and none
                                // of those classes were accessed since `prev`.
                                removed[i as usize] = true;
                                changed = true;
                                continue;
                            }
                        }
                        prev = Some((i, mode, true));
                        dirty_mask = 0;
                    } else {
                        // Execution sync barrier: never modify/coalesce it, but record
                        // its fence bits so an immediately following redundant
                        // memory-only barrier can be dropped.
                        prev = Some((i, mode, false));
                        dirty_mask = 0;
                    }
                    continue;
                }

                let eff = self.inst_mem_effect(i, &effects);
                if eff.lds_atomic || eff.uav_atomic || eff.rov || eff.other_write {
                    // Hard fence boundary: NEVER coalesce across atomics, ROVs,
                    // outputs, or discard.
                    prev = None;
                    dirty_mask = 0;
                    continue;
                }
                if eff.lds_read || eff.lds_write {
                    dirty_mask |= BARRIER_TGSM;
                }
                if eff.uav_read || eff.uav_write {
                    dirty_mask |= BARRIER_UAV_GLOBAL | BARRIER_UAV_GROUP;
                }
            }
        }

        if changed {
            let repl = vec![None; self.insts.len()];
            self.apply_rewrites(&repl, &removed);
        }
        changed
    }
}

// ---- Data structures ----

#[derive(Default, Clone, Copy)]
struct MemSummary {
    has_lds_read: bool,
    has_lds_write: bool,
    has_uav_read: bool,
    has_uav_write: bool,
    has_rovs: bool,
    has_atomics: bool,
    has_other_writes: bool,
}

#[derive(Default, Clone, Copy)]
struct InstMemEffect {
    lds_read: bool,
    lds_write: bool,
    lds_atomic: bool,
    uav_read: bool,
    uav_write: bool,
    uav_atomic: bool,
    rov: bool,
    other_write: bool,
}

struct NaturalLoop {
    header: usize,
    latches: Vec<usize>,
    body: HashSet<usize>,
    preheader: Option<usize>,
}

struct Uniformity {
    val_group: Vec<bool>,
    val_wave: Vec<bool>,
    block_div_group: Vec<bool>,
    #[allow(dead_code)]
    block_div_wave: Vec<bool>,
    block_ever_div_group: Vec<bool>,
    block_ever_div_wave: Vec<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct URange {
    bits: u32,
    lo: u64,
    hi: u64,
    known_zeros: u64,
    known_ones: u64,
}

impl URange {
    fn full(bits: u32) -> Self {
        let m = mask(bits);
        Self {
            bits,
            lo: 0,
            hi: m,
            known_zeros: 0,
            known_ones: 0,
        }
    }

    fn constant(bits: u32, k: u64) -> Self {
        let m = mask(bits);
        let k = k & m;
        Self {
            bits,
            lo: k,
            hi: k,
            known_zeros: m & !k,
            known_ones: k,
        }
    }

    fn interval(bits: u32, lo: u64, hi: u64) -> Self {
        let m = mask(bits);
        let lo = lo.min(m);
        let hi = hi.min(m).max(lo);
        Self {
            bits,
            lo,
            hi,
            known_zeros: known_zeros_from_hi(bits, hi),
            known_ones: if lo == hi { lo } else { 0 },
        }
    }

    fn union(self, other: Self) -> Self {
        let lo = self.lo.min(other.lo);
        let hi = self.hi.max(other.hi);
        Self {
            bits: self.bits,
            lo,
            hi,
            known_zeros: (self.known_zeros & other.known_zeros)
                | known_zeros_from_hi(self.bits, hi),
            known_ones: self.known_ones & other.known_ones,
        }
    }

    fn intersect(self, other: Self) -> Option<Self> {
        let lo = self.lo.max(other.lo);
        let hi = self.hi.min(other.hi);
        if lo > hi {
            return None;
        }
        Some(Self {
            bits: self.bits,
            lo,
            hi,
            known_zeros: (self.known_zeros
                | other.known_zeros
                | known_zeros_from_hi(self.bits, hi))
                & mask(self.bits),
            known_ones: (self.known_ones | other.known_ones) & mask(self.bits),
        })
    }
}

fn known_zeros_from_hi(bits: u32, hi: u64) -> u64 {
    let m = mask(bits);
    if hi == 0 {
        return m;
    }
    let lead = hi.leading_zeros();
    let keep = if lead == 0 {
        u64::MAX
    } else {
        u64::MAX >> lead
    };
    m & !keep
}

fn invert_ucmp(p: u8) -> u8 {
    match p {
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        _ => p,
    }
}

fn swap_ucmp(p: u8) -> u8 {
    match p {
        pred::IUGT => pred::IULT,
        pred::IULT => pred::IUGT,
        pred::IUGE => pred::IULE,
        pred::IULE => pred::IUGE,
        _ => p,
    }
}

fn eval_ucmp_range(p: u8, a: URange, b: URange) -> Option<bool> {
    match p {
        pred::IULT => {
            if a.hi < b.lo {
                Some(true)
            } else if a.lo >= b.hi {
                Some(false)
            } else {
                None
            }
        }
        pred::IULE => {
            if a.hi <= b.lo {
                Some(true)
            } else if a.lo > b.hi {
                Some(false)
            } else {
                None
            }
        }
        pred::IUGT => {
            if a.lo > b.hi {
                Some(true)
            } else if a.hi <= b.lo {
                Some(false)
            } else {
                None
            }
        }
        pred::IUGE => {
            if a.lo >= b.hi {
                Some(true)
            } else if a.hi < b.lo {
                Some(false)
            } else {
                None
            }
        }
        pred::EQ => {
            if a.hi < b.lo || b.hi < a.lo {
                Some(false)
            } else if a.lo == a.hi && b.lo == b.hi && a.lo == b.lo {
                Some(true)
            } else {
                None
            }
        }
        pred::NE => eval_ucmp_range(pred::EQ, a, b).map(|e| !e),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::opt::{
        BARRIER, DEAD, DESCHOIST, FOLD, LDSRANGE, MEMFENCE, WAVESPLIT,
    };
    use crate::emit::bitcode::{Attr, Rmw};

    const BASE_OPTS: u32 = DEAD | FOLD | crate::emit::bitcode::opt::REUSE | crate::emit::bitcode::opt::FACTS | crate::emit::bitcode::opt::LOADS | crate::emit::bitcode::opt::FIRST;

    fn module_with_a_call_dropped_by_dead_code_elimination() -> (crate::emit::shader::Shader, u32) {
        use crate::emit::shader::Shader;
        let mut s = Shader::new(false);
        let entry = s.entry;
        let header = s.m.new_block();
        let exit = s.m.new_block();
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let end = s.m.i32(4);
        let V::Inst(dead) = s.op(entry, "unaryBits.i32", Attr::ReadNone, s.t.i32, 31, &[one]) else { unreachable!() };
        s.m.terminate(entry, Term::Br(header));
        let iv = s.m.phi(header, s.t.i32);
        let next = s.m.bin(header, Bin::Add, iv, one);
        s.m.set_phi(iv, vec![(zero, entry), (next, header)]);
        let more = s.m.cmp(header, pred::IULT, next, end);
        s.m.terminate(header, Term::CondBr(more, header, exit));
        s.m.terminate(exit, Term::Ret);
        s.m.drop_dead();
        assert!(!s.m.blocks[entry].body.contains(&dead));
        assert!(matches!(s.m.insts[dead as usize].op, Op::Call(f, _) if f as usize >= s.m.funcs.len()));
        (s, dead)
    }

    #[test]
    fn deschoist_ignores_calls_removed_by_dead_code_elimination() {
        let (mut s, _) = module_with_a_call_dropped_by_dead_code_elimination();
        let ctx = compute_ctx([64, 1, 1], Some(32), 32);
        s.m.deschoist_loops(&ctx, false);
        assert!(s.m.well_formed().is_ok());
    }

    #[test]
    fn handle_helpers_read_calls_dropped_by_dead_code_elimination_as_unknown() {
        let (s, dead) = module_with_a_call_dropped_by_dead_code_elimination();
        let Op::Call(f, _) = s.m.insts[dead as usize].op else { unreachable!() };
        assert_eq!(s.m.dx_name(f), "");
        assert_eq!(s.m.handle_annotation(V::Inst(dead)), None);
        assert!(!s.m.is_host_table_handle(V::Inst(dead)));
        assert!(!s.m.is_slot_shifts_handle(V::Inst(dead)));
        let n = s.m.insts.len();
        assert_eq!(s.m.inst_uniformity(dead, &vec![true; n], &vec![true; n], false), (false, false));
    }

    fn module_with_a_dead_call_and_a_live_call(live: &str, live_opcode: u32) -> (crate::emit::shader::Shader, u32, u32) {
        use crate::emit::shader::Shader;
        let mut s = Shader::new(false);
        let entry = s.entry;
        let header = s.m.new_block();
        let exit = s.m.new_block();
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let V::Inst(dead) = s.op(entry, "unaryBits.i32", Attr::ReadNone, s.t.i32, 31, &[one]) else { unreachable!() };
        let live_args: &[V] = if live_opcode == 31 { &[one] } else { &[] };
        let end = s.op(entry, live, Attr::ReadNone, s.t.i32, live_opcode, live_args);
        s.m.terminate(entry, Term::Br(header));
        let iv = s.m.phi(header, s.t.i32);
        let next = s.m.bin(header, Bin::Add, iv, one);
        s.m.set_phi(iv, vec![(zero, entry), (next, header)]);
        let more = s.m.cmp(header, pred::IULT, next, end);
        s.m.terminate(header, Term::CondBr(more, header, exit));
        s.m.terminate(exit, Term::Ret);
        s.m.drop_dead();
        assert!(!s.m.placed()[dead as usize]);
        assert!(s.m.well_formed().is_ok());
        let V::Inst(live) = end else { unreachable!() };
        (s, dead, live)
    }

    fn reads_as_unknown(s: &crate::emit::shader::Shader, dead: u32) -> bool {
        let Op::Call(f, _) = s.m.insts[dead as usize].op else { unreachable!() };
        let n = s.m.insts.len();
        s.m.dx_name(f).is_empty() && s.m.inst_uniformity(dead, &vec![true; n], &vec![true; n], false) == (false, false)
    }

    #[test]
    fn dead_call_reads_as_unknown_when_its_old_id_now_names_a_live_function() {
        let (s, dead, live) = module_with_a_dead_call_and_a_live_call("waveGetLaneCount", 112);
        let Op::Call(f, _) = s.m.insts[live as usize].op else { unreachable!() };
        assert_eq!(s.m.dx_name(f), "waveGetLaneCount");
        assert!(reads_as_unknown(&s, dead));
    }

    #[test]
    fn dead_call_reads_as_unknown_when_no_function_is_dropped() {
        let (s, dead, live) = module_with_a_dead_call_and_a_live_call("unaryBits.i32", 31);
        let Op::Call(f, _) = s.m.insts[live as usize].op else { unreachable!() };
        assert_eq!(s.m.dx_name(f), "unaryBits.i32");
        assert!(reads_as_unknown(&s, dead));
    }

    fn compute_ctx(threads: [u32; 3], wave_size: Option<u32>, host_wave: u32) -> OptContext {
        OptContext {
            is_compute: true,
            is_mesh: false,
            pc_mode: false,
            threads: Some(threads),
            wave_size,
            host_wave,
            title_lds_dwords: 64,
            total_lds_dwords: 128,
        }
    }

    fn base_module() -> (Module, usize) {
        let mut m = Module::default();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        (m, b)
    }

    fn count_barriers(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| m.barrier_mode(i).is_some())
            .count()
    }

    #[test]
    fn d2_1_barrier_removes_redundant_and_preserves_lds_dataflow() {
        let (mut m, b) = base_module();
        let i32t = m.int(32);
        let void = m.void();
        let arr = m.array(64, i32t);
        let lds = m.global("lds", arr, 3);
        let bty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(bty);
        let bar = m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);

        let (op80, m_sync, zero, one) = (m.i32(80), m.i32(1 | 8), m.i32(0), m.i32(1));
        let p0 = m.element(b, lds, zero);
        m.store(b, p0, one);
        // Two consecutive barriers with nothing between them -> second is redundant!
        m.call(b, bar, vec![op80, m_sync]);
        m.call(b, bar, vec![op80, m_sync]);
        let v = m.load(b, p0);
        // Barrier after LDS read and before next write must stay!
        m.call(b, bar, vec![op80, m_sync]);
        m.store(b, p0, v);
        m.terminate(b, Term::Ret);

        let ctx = compute_ctx([64, 1, 1], Some(32), 32);
        m.optimise_with(BASE_OPTS | BARRIER, &ctx);
        assert_eq!(
            count_barriers(&m),
            2,
            "redundant barrier gone; dataflow barriers kept"
        );
        m.write();
    }

    fn single_wave_barrier_modes(threads: [u32; 3]) -> Vec<u32> {
        let (mut m, b) = base_module();
        let i32t = m.int(32);
        let void = m.void();
        let arr = m.array(64, i32t);
        let lds = m.global("lds", arr, 3);
        let bty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(bty);
        let bar = m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);

        let (op80, m_sync, zero, one) = (m.i32(80), m.i32(1 | 8), m.i32(0), m.i32(1));
        let p0 = m.element(b, lds, zero);
        m.store(b, p0, one);
        m.call(b, bar, vec![op80, m_sync]);
        let v = m.load(b, p0);
        m.store(b, p0, v);
        m.terminate(b, Term::Ret);

        let ctx = compute_ctx(threads, Some(32), 32);
        m.optimise_with(BASE_OPTS | BARRIER, &ctx);
        let modes = m.blocks[b].body.iter().filter_map(|&i| m.barrier_mode(i)).collect();
        m.write();
        modes
    }

    #[test]
    fn d2_1_barrier_single_wave_keeps_sync_beside_an_lds_fence() {
        assert_eq!(single_wave_barrier_modes([32, 1, 1]), [BARRIER_SYNC | BARRIER_TGSM]);
    }

    #[test]
    fn d2_1_barrier_single_thread_group_drops_the_lds_barrier() {
        assert_eq!(single_wave_barrier_modes([1, 1, 1]), Vec::<u32>::new());
    }

    fn barrier_modes_before_uav_read(mode: u32, passes: u32) -> Vec<u32> {
        let (mut m, b) = base_module();
        let i32t = m.int(32);
        let void = m.void();
        let arr = m.array(64, i32t);
        let lds = m.global("lds", arr, 3);
        let bty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(bty);
        let bar = m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
        let rty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(rty);
        let uav_load = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);

        let (op80, fence, zero, one) = (m.i32(80), m.i32(mode), m.i32(0), m.i32(1));
        let p0 = m.element(b, lds, zero);
        m.store(b, p0, one);
        m.call(b, bar, vec![op80, fence]);
        let seen = m.call(b, uav_load, vec![zero, zero]);
        let p1 = m.element(b, lds, one);
        m.store(b, p1, seen);
        m.terminate(b, Term::Ret);

        let ctx = compute_ctx([64, 1, 1], Some(32), 32);
        m.optimise_with(BASE_OPTS | passes, &ctx);
        let modes = m.blocks[b].body.iter().filter_map(|&i| m.barrier_mode(i)).collect();
        m.write();
        modes
    }

    #[test]
    fn d2_1_barrier_keeps_uav_fence_before_uav_reads_without_uav_writes() {
        let mode = BARRIER_SYNC | BARRIER_TGSM | BARRIER_UAV_GLOBAL;
        assert_eq!(barrier_modes_before_uav_read(mode, BARRIER), [mode]);
    }

    #[test]
    fn memory_only_uav_fence_before_uav_reads_survives_without_uav_writes() {
        for passes in [BARRIER, MEMFENCE, BARRIER | MEMFENCE] {
            assert_eq!(barrier_modes_before_uav_read(BARRIER_UAV_GLOBAL, passes), [BARRIER_UAV_GLOBAL]);
        }
    }

    #[test]
    fn d2_2_ldsrange_eliminates_proven_bounds_check_and_keeps_dynamic() {
        let (mut m, b) = base_module();
        let i32t = m.int(32);
        let arr = m.array(64, i32t);
        let lds = m.global("lds", arr, 3);
        let fty = m.func_ty(i32t, vec![i32t]);
        m.ptr(fty);
        let flat = m.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            fty,
            Some(Attr::ReadNone),
            false,
        );
        let rty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(rty);
        let dyn_load = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);

        // Proven in-bounds: tid in [0, 63] -> (tid << 2) >> 2 in [0, 63] < 64.
        let op96 = m.i32(96);
        let tid = m.call(b, flat, vec![op96]);
        let two = m.i32(2);
        let byte_off = m.bin(b, Bin::Shl, tid, two);
        let idx = m.bin(b, Bin::LShr, byte_off, two);
        let limit = m.i32(64);
        let last = m.i32(63);
        let inside = m.cmp(b, pred::IULT, idx, limit);
        let clamped = m.select(b, inside, idx, last);
        let p = m.element(b, lds, clamped);
        let loaded = m.load(b, p);
        let zero = m.i32(0);
        let guarded_read = m.select(b, inside, loaded, zero);

        // Unproven dynamic index: MUST keep clamp!
        let dyn_idx = m.call(b, dyn_load, vec![zero, zero]);
        let dyn_in = m.cmp(b, pred::IULT, dyn_idx, limit);
        let dyn_clamped = m.select(b, dyn_in, dyn_idx, last);
        let p2 = m.element(b, lds, dyn_clamped);
        m.store(b, p2, guarded_read);
        m.terminate(b, Term::Ret);

        let ctx = compute_ctx([64, 1, 1], Some(32), 32);
        m.optimise_with(BASE_OPTS | LDSRANGE, &ctx);

        let cmps = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Cmp(..)))
            .count();
        let selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count();
        assert_eq!(
            cmps, 1,
            "proven LDS bounds check removed; dynamic check preserved"
        );
        assert_eq!(
            selects, 1,
            "proven clamp & zero-select removed; dynamic clamp preserved"
        );
        m.write();
    }

    fn clamps_left_in_a_counted_loop(end: u32) -> usize {
        let (mut m, pre) = base_module();
        let i32t = m.int(32);
        let arr = m.array(64, i32t);
        let lds = m.global("lds", arr, 3);
        let fty = m.func_ty(i32t, vec![i32t]);
        m.ptr(fty);
        let flat = m.function("dx.op.flattenedThreadIdInGroup.i32", fty, Some(Attr::ReadNone), false);
        let op96 = m.i32(96);
        let tid = m.call(pre, flat, vec![op96]);
        let seven = m.i32(7);
        let low = m.bin(pre, Bin::And, tid, seven);
        let head = m.new_block();
        let exit = m.new_block();
        m.terminate(pre, Term::Br(head));
        let iv = m.phi(head, i32t);
        let (zero, two, three) = (m.i32(0), m.i32(2), m.i32(3));
        let row = m.bin(head, Bin::Shl, iv, three);
        let idx = m.bin(head, Bin::Add, row, low);
        let limit = m.i32(64);
        let inside = m.cmp(head, pred::IULT, idx, limit);
        let clamped = m.select(head, inside, idx, zero);
        let p = m.element(head, lds, clamped);
        m.store(head, p, zero);
        let next = m.bin(head, Bin::Add, iv, two);
        m.set_phi(iv, vec![(zero, pre), (next, head)]);
        let end = m.i32(end);
        let done = m.cmp(head, pred::EQ, next, end);
        m.terminate(head, Term::CondBr(done, exit, head));
        m.terminate(exit, Term::Ret);
        let ctx = compute_ctx([64, 1, 1], Some(32), 32);
        m.optimise_with(BASE_OPTS | LDSRANGE, &ctx);
        m.write();
        m.insts
            .iter()
            .enumerate()
            .filter(|(i, inst)| {
                matches!(inst.op, Op::Select(..)) && m.blocks.iter().any(|b| b.body.contains(&(*i as u32)))
            })
            .count()
    }

    #[test]
    fn ldsrange_drops_a_clamp_whose_index_a_counted_loop_keeps_inside() {
        assert_eq!(clamps_left_in_a_counted_loop(8), 0);
    }

    #[test]
    fn ldsrange_keeps_a_clamp_when_the_loop_count_can_pass_its_end_or_the_array() {
        assert_eq!(clamps_left_in_a_counted_loop(7), 1);
        assert_eq!(clamps_left_in_a_counted_loop(10), 1);
    }

    fn query_calls_left(drop: bool) -> Vec<String> {
        let (mut m, b) = base_module();
        let (i32t, i1t, void) = (m.int(32), m.int(1), m.void());
        let arr = m.array(4, i32t);
        let lds = m.global("lds", arr, 3);
        let state_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(state_ty);
        let state = m.function("dx.op.rayQuery_StateScalar.i32", state_ty, Some(Attr::NoUnwind), false);
        let proceed_ty = m.func_ty(i1t, vec![i32t, i32t]);
        m.ptr(proceed_ty);
        let proceed = m.function("dx.op.rayQuery_Proceed.i1", proceed_ty, Some(Attr::NoUnwind), false);
        let abort_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(abort_ty);
        let abort = m.function("dx.op.rayQuery_Abort", abort_ty, Some(Attr::NoUnwind), false);
        let (rq, zero) = (m.i32(7), m.i32(0));
        let (op_proceed, op_abort, op_read, op_unread) = (m.i32(180), m.i32(181), m.i32(209), m.i32(210));
        m.call(b, proceed, vec![op_proceed, rq]);
        let read = m.call(b, state, vec![op_read, rq]);
        m.call(b, state, vec![op_unread, rq]);
        m.call(b, abort, vec![op_abort, rq]);
        let p = m.element(b, lds, zero);
        m.store(b, p, read);
        m.terminate(b, Term::Ret);
        crate::emit::with_unread_query_state_drop(drop, || m.drop_dead());
        m.write();
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, args) => Some(format!("{} {:?}", m.dx_name(*f), m.call_opcode(args))),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_ray_query_state_read_nothing_uses_is_dropped_and_the_rest_of_the_query_stays() {
        let kept = ["rayQuery_Proceed.i1 Some(180)", "rayQuery_StateScalar.i32 Some(209)", "rayQuery_Abort Some(181)"];
        assert_eq!(query_calls_left(true), kept);
        let mut whole = kept.to_vec();
        whole.insert(2, "rayQuery_StateScalar.i32 Some(210)");
        assert_eq!(query_calls_left(false), whole);
    }

    fn two_guarded_stores(same_test: bool, read_between: bool) -> (Module, [usize; 4]) {
        let (mut m, b) = base_module();
        let i32t = m.int(32);
        let arr = m.array(8, i32t);
        let lds = m.global("lds", arr, 3);
        let gid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(gid_ty);
        let gid_fn = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);
        let (op, zero, one, two) = (m.i32(94), m.i32(0), m.i32(1), m.i32(2));
        let gid = m.call(b, gid_fn, vec![op, zero]);
        let first = m.cmp(b, pred::IULT, gid, one);
        let other = m.cmp(b, pred::IULT, gid, two);
        let (arm, join, next_arm, end) = (m.new_block(), m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(first, arm, join));
        let p = m.element(arm, lds, one);
        m.store(arm, p, zero);
        m.terminate(arm, Term::Br(join));
        let q = m.element(join, lds, two);
        let x = if read_between { m.load(join, p) } else { m.bin(join, Bin::Add, gid, two) };
        m.terminate(join, Term::CondBr(if same_test { first } else { other }, next_arm, end));
        m.store(next_arm, q, x);
        m.terminate(next_arm, Term::Br(end));
        m.terminate(end, Term::Ret);
        (m, [b, arm, join, next_arm])
    }

    fn stores_in(m: &Module, block: usize) -> usize {
        m.blocks[block].body.iter().filter(|&&i| matches!(m.insts[i as usize].op, Op::Store(..))).count()
    }

    #[test]
    fn stores_under_one_test_gather_in_the_last_arm_when_nothing_between_them_reads_memory() {
        let (mut m, [b, arm, join, next_arm]) = two_guarded_stores(true, false);
        assert!(m.gather_guarded_stores());
        assert!(matches!(m.blocks[b].term, Some(Term::Br(to)) if to == join));
        assert_eq!((stores_in(&m, arm), stores_in(&m, next_arm)), (0, 2));
        let Op::Store(_, first_stored) = m.insts[m.blocks[next_arm].body[1] as usize].op else { unreachable!() };
        assert_eq!(m.int_k(first_stored).map(|(_, k)| k), Some(0));
        for (same_test, read_between) in [(false, false), (true, true)] {
            let (mut m, [b, arm, _, next_arm]) = two_guarded_stores(same_test, read_between);
            assert!(!m.gather_guarded_stores());
            assert!(matches!(m.blocks[b].term, Some(Term::CondBr(..))));
            assert_eq!((stores_in(&m, arm), stores_in(&m, next_arm)), (1, 1));
        }
    }

    #[test]
    fn a_value_set_under_a_test_is_fixed_where_that_test_holds_and_nowhere_else() {
        let (mut m, b) = base_module();
        let i32t = m.int(32);
        let gid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(gid_ty);
        let gid_fn = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);
        let (op, zero, one, base, step) = (m.i32(94), m.i32(0), m.i32(1), m.i32(2048), m.i32(64));
        let gid = m.call(b, gid_fn, vec![op, zero]);
        let (p, q) = (m.cmp(b, pred::IULT, gid, one), m.cmp(b, pred::IULT, gid, base));
        let set_under = m.bin(b, Bin::And, p, q);
        let asked_under = m.bin(b, Bin::And, p, q);
        let elsewhere = m.bin(b, Bin::And, q, q);
        let at = m.select(b, set_under, base, gid);
        let by = m.select(b, set_under, step, gid);
        let sum = m.bin(b, Bin::Add, at, by);
        let moved = m.select(b, asked_under, sum, gid);
        assert_eq!(m.fixed_when(asked_under, at), Some(2048));
        assert_eq!(m.fixed_when(asked_under, moved), Some(2112));
        assert_eq!(m.fixed_when(elsewhere, at), None);
        assert_eq!(m.fixed_when(asked_under, gid), None);
        let loose = m.bin(b, Bin::Add, at, gid);
        assert_eq!(m.fixed_when(asked_under, loose), None);
    }

    #[test]
    fn wavesplit_matches_wave_any_by_name_and_opcode() {
        for (name, code, fold) in [
            ("dx.op.waveAnyTrue", 113, true),
            ("dx.op.waveAnyTrue", 114, false),
            ("dx.op.waveAllTrue", 114, false),
        ] {
            let (mut m, b) = base_module();
            let (i32t, i1t) = (m.int(32), m.int(1));
            let ty = m.func_ty(i1t, vec![i32t, i1t]);
            m.ptr(ty);
            let vote = m.function(name, ty, Some(Attr::NoUnwind), false);
            let (op, yes) = (m.i32(code), m.bool(true));
            let v = m.call(b, vote, vec![op, yes]);
            let (a, z) = (m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(v, a, z));
            m.terminate(a, Term::Ret);
            m.terminate(z, Term::Ret);
            let ctx = compute_ctx([64, 1, 1], Some(32), 32);
            m.optimise_with(WAVESPLIT, &ctx);
            let Some(Term::CondBr(result, ..)) = m.blocks[b].term else { unreachable!() };
            assert_eq!(result, if fold { yes } else { v }, "{name} {code}");
        }
    }

    #[test]
    fn d2_3_wavesplit_folds_uniform_readfirstlane_and_preserves_nonuniform() {
        let (mut m, b) = base_module();
        let i32t = m.int(32);
        let arr = m.array(64, i32t);
        let lds = m.global("lds", arr, 3);
        let gid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(gid_ty);
        let gid_fn = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);
        let rfl_fn = m.function(
            "dx.op.waveReadLaneFirst.i32",
            gid_ty,
            Some(Attr::NoUnwind),
            false,
        );
        let tid_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(tid_ty);
        let tid_fn = m.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            tid_ty,
            Some(Attr::ReadNone),
            false,
        );

        let (op94, op96, op118, zero, one) = (m.i32(94), m.i32(96), m.i32(118), m.i32(0), m.i32(1));
        let gid = m.call(b, gid_fn, vec![op94, zero]);
        let uniform_expr = m.bin(b, Bin::Add, gid, one);
        let rfl_uniform = m.call(b, rfl_fn, vec![op118, uniform_expr]);

        let tid = m.call(b, tid_fn, vec![op96]);
        let rfl_nonuniform = m.call(b, rfl_fn, vec![op118, tid]);

        let p0 = m.element(b, lds, zero);
        let p1 = m.element(b, lds, one);
        m.store(b, p0, rfl_uniform);
        m.store(b, p1, rfl_nonuniform);
        m.terminate(b, Term::Ret);

        let ctx = compute_ctx([64, 1, 1], Some(32), 32);
        m.optimise_with(BASE_OPTS | WAVESPLIT, &ctx);

        let rfl_left = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| {
                matches!(m.insts[i as usize].op, Op::Call(f, _) if m.dx_name(f).starts_with("waveReadLaneFirst"))
            })
            .count();
        assert_eq!(
            rfl_left, 1,
            "uniform readfirstlane folded; non-uniform kept"
        );
        m.write();
    }

    #[test]
    fn d2_3_wavesplit_eliminates_uniform_split_exchange() {
        let (mut m, b) = base_module();
        let i32t = m.int(32);
        let void = m.void();
        let arr = m.array(128, i32t);
        let lds = m.global("lds", arr, 3);
        let bty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(bty);
        let bar = m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
        let gid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(gid_ty);
        let gid_fn = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);
        let tid_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(tid_ty);
        let tid_fn = m.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            tid_ty,
            Some(Attr::ReadNone),
            false,
        );

        let (op80, m9, op94, op96) = (m.i32(80), m.i32(9), m.i32(94), m.i32(96));
        let (zero, one, five, six, slot) = (m.i32(0), m.i32(1), m.i32(5), m.i32(6), m.i32(64));
        let tid = m.call(b, tid_fn, vec![op96]);
        let wave = m.bin(b, Bin::LShr, tid, six);
        let twice = m.bin(b, Bin::Shl, wave, one);
        let pair = m.bin(b, Bin::Add, slot, twice);
        let half = m.bin(b, Bin::LShr, tid, five);
        let idx = m.bin(b, Bin::Add, pair, half);
        let mine = m.call(b, gid_fn, vec![op94, zero]);
        let p_st = m.element(b, lds, idx);
        m.store(b, p_st, mine);
        m.call(b, bar, vec![op80, m9]);
        let k1 = m.bin(b, Bin::Add, pair, one);
        let p0 = m.element(b, lds, pair);
        let p1 = m.element(b, lds, k1);
        let lo = m.load(b, p0);
        let hi = m.load(b, p1);
        m.call(b, bar, vec![op80, m9]);
        let sum = m.bin(b, Bin::Add, lo, hi);
        let out_p = m.element(b, lds, zero);
        m.store(b, out_p, sum);
        m.terminate(b, Term::Ret);

        let ctx = compute_ctx([64, 1, 1], Some(32), 32);
        m.optimise_with(BASE_OPTS | WAVESPLIT, &ctx);
        assert_eq!(
            count_barriers(&m),
            0,
            "uniform exchange barriers eliminated"
        );
        m.write();
    }

    #[test]
    fn d2_3_wavesplit_keeps_an_exchange_of_a_first_lane_read_that_left_a_divergent_loop() {
        let (mut m, entry) = base_module();
        let i32t = m.int(32);
        let void = m.void();
        let arr = m.array(128, i32t);
        let lds = m.global("lds", arr, 3);
        let bty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(bty);
        let bar = m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
        let rfl_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(rfl_ty);
        let rfl_fn = m.function("dx.op.waveReadLaneFirst.i32", rfl_ty, Some(Attr::NoUnwind), false);
        let tid_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(tid_ty);
        let tid_fn = m.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            tid_ty,
            Some(Attr::ReadNone),
            false,
        );

        let (op80, m9, op96, op118) = (m.i32(80), m.i32(9), m.i32(96), m.i32(118));
        let (zero, one, five, six, slot) = (m.i32(0), m.i32(1), m.i32(5), m.i32(6), m.i32(64));
        let tid = m.call(entry, tid_fn, vec![op96]);
        let body = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(body));
        let i = m.phi(body, i32t);
        let first = m.call(body, rfl_fn, vec![op118, tid]);
        let mine = m.call(body, rfl_fn, vec![op118, first]);
        let next = m.bin(body, Bin::Add, i, one);
        let more = m.cmp(body, pred::IULT, i, tid);
        m.terminate(body, Term::CondBr(more, body, exit));
        m.set_phi(i, vec![(zero, entry), (next, body)]);
        let wave = m.bin(exit, Bin::LShr, tid, six);
        let twice = m.bin(exit, Bin::Shl, wave, one);
        let pair = m.bin(exit, Bin::Add, slot, twice);
        let half = m.bin(exit, Bin::LShr, tid, five);
        let idx = m.bin(exit, Bin::Add, pair, half);
        let p_st = m.element(exit, lds, idx);
        m.store(exit, p_st, mine);
        m.call(exit, bar, vec![op80, m9]);
        let k1 = m.bin(exit, Bin::Add, pair, one);
        let p0 = m.element(exit, lds, pair);
        let p1 = m.element(exit, lds, k1);
        let lo = m.load(exit, p0);
        let hi = m.load(exit, p1);
        m.call(exit, bar, vec![op80, m9]);
        let sum = m.bin(exit, Bin::Add, lo, hi);
        let out_p = m.element(exit, lds, zero);
        m.store(exit, out_p, sum);
        m.terminate(exit, Term::Ret);

        let ctx = compute_ctx([32, 1, 1], Some(32), 32);
        m.pass_wavesplit(&ctx);
        assert_eq!(count_barriers(&m), 2);
        m.write();
    }

    fn deschoisted(pad: usize, pressure: bool, v2: bool) -> [bool; 4] {
        let (mut m, pre) = base_module();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let pure = m.function("dx.op.pure.i32", fty, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let heap_ty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
        m.ptr(heap_ty);
        let heap = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let gid_fn = m.function("dx.op.groupId.i32", fty, Some(Attr::ReadNone), false);
        let (zero, one, three, limit, op218, no) =
            (m.i32(0), m.i32(1), m.i32(3), m.i32(4), m.i32(218), m.bool(false));
        let yes = m.bool(true);
        let op94 = m.i32(DXOP_GROUP_ID as u32);
        let gid = m.call(pre, gid_fn, vec![op94, zero]);
        let live: Vec<V> = (0..30)
            .map(|k| {
                let k = m.i32(k);
                m.call(pre, reads, vec![gid, k])
            })
            .collect();
        let head = m.new_block();
        let exit = m.new_block();
        m.terminate(pre, Term::Br(head));
        let iv = m.phi(head, i32t);
        let acc = m.phi(head, i32t);
        let constant = m.call(head, heap, vec![op218, zero, no, no]);
        let slot = m.bin(head, Bin::Add, gid, three);
        let computed = m.call(head, heap, vec![op218, slot, no, no]);
        let divergent = m.call(head, heap, vec![op218, live[0], no, yes]);
        let mut t = m.call(head, pure, vec![acc, constant]);
        for v in live.iter().copied().chain([computed, divergent]) {
            t = m.call(head, pure, vec![t, v]);
        }
        let orphan = m.bin(head, Bin::Shl, gid, one);
        t = m.bin(head, Bin::Xor, t, orphan);
        for _ in 0..pad {
            t = m.bin(head, Bin::Xor, t, iv);
        }
        let next = m.bin(head, Bin::Add, iv, one);
        m.set_phi(iv, vec![(zero, pre), (next, head)]);
        m.set_phi(acc, vec![(zero, pre), (t, head)]);
        let cont = m.cmp(head, pred::IULT, next, limit);
        m.terminate(head, Term::CondBr(cont, head, exit));
        m.terminate(exit, Term::Ret);
        let ctx = compute_ctx([64, 1, 1], Some(32), 32);
        crate::emit::with_w32_pressure_hoist(pressure, || m.deschoist_loops(&ctx, v2));
        [constant, computed, divergent, orphan].map(|v| matches!(v, V::Inst(u) if m.blocks[pre].body.contains(&u)))
    }

    #[test]
    fn deschoist_v1_restraint_skips_every_handle_of_a_crowded_loop() {
        assert_eq!(deschoisted(600, false, false), [true; 4]);
        assert_eq!(deschoisted(600, true, false), [false; 4]);
        assert_eq!(deschoisted(crate::emit::bitcode::opt::MEGA_LOOP_INSTS, true, false), [false; 4]);
    }

    #[test]
    fn deschoist_v2_leaves_loops_short_of_mega_to_the_plain_hoist() {
        assert_eq!(deschoisted(600, true, true), deschoisted(600, false, false));
    }

    #[test]
    fn deschoist_v1_prunes_orphan_arithmetic_that_v2_short_loops_keep() {
        assert_eq!(deschoisted(0, true, false), [true, true, true, false]);
        assert_eq!(deschoisted(0, false, false), [true; 4]);
        assert_eq!(deschoisted(0, true, true), [true; 4]);
    }

    #[test]
    fn deschoist_v2_keeps_the_v1_restraint_on_a_crowded_mega_loop() {
        let mega = crate::emit::bitcode::opt::MEGA_LOOP_INSTS;
        assert_eq!(deschoisted(mega, true, true), deschoisted(mega, true, false));
    }

    #[test]
    fn d2_4_deschoist_hoists_loop_invariant_handle_and_merges_srv_loads() {
        let (mut m, pre) = base_module();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let i1t = m.int(1);
        let i8p = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);

        let ch_ty = m.func_ty(handle_ty, vec![i32t, i32t, i1t, i1t]);
        m.ptr(ch_ty);
        let ch_fn = m.function(
            "dx.op.createHandleFromHeap",
            ch_ty,
            Some(Attr::ReadNone),
            false,
        );
        let ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(ann_ty);
        let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(load_ty);
        let load_fn = m.function(
            "dx.op.rawBufferLoad.f32",
            load_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let arr = m.array(64, f32t);
        let lds = m.global("lds", arr, 3);

        let head = m.new_block();
        let exit = m.new_block();
        let (zero, one, four, eight) = (m.i32(0), m.i32(1), m.i32(4), m.i32(8));
        m.terminate(pre, Term::Br(head));

        let iv = m.phi(head, i32t);
        // Loop-invariant heap handle + annotation inside the loop header.
        let op218 = m.i32(218);
        let no = m.bool(false);
        let h_raw = m.call(head, ch_fn, vec![op218, zero, no, no]);
        let op216 = m.i32(216);
        let k11 = m.i32(11);
        let props = m.aggregate(props_ty, &[k11, zero]);
        let h = m.call(head, ann_fn, vec![op216, h_raw, props]);
        // Two adjacent scalar SRV loads at constant byte offsets 0 and 4.
        let op139 = m.i32(139);
        let undef = m.undef(i32t);
        let mask1 = m.i8(1);
        let l0 = m.call(head, load_fn, vec![op139, h, zero, undef, mask1, four]);
        let l1 = m.call(head, load_fn, vec![op139, h, four, undef, mask1, four]);
        let x0 = m.extract(head, l0, 0);
        let x1 = m.extract(head, l1, 0);
        let sum = m.bin(head, Bin::Add, x0, x1);
        let ptr = m.element(head, lds, iv);
        m.store(head, ptr, sum);
        let next = m.bin(head, Bin::Add, iv, one);
        let cont = m.cmp(head, pred::IULT, next, eight);
        m.terminate(head, Term::CondBr(cont, head, exit));
        m.set_phi(iv, vec![(zero, pre), (next, head)]);
        m.terminate(exit, Term::Ret);

        let ctx = compute_ctx([64, 1, 1], Some(32), 32);
        m.optimise_with(BASE_OPTS | DESCHOIST, &ctx);

        // Handle + annotation should now live in `pre`, not `head`.
        let pre_handles = m.blocks[pre]
            .body
            .iter()
            .filter(|&&i| {
                matches!(m.insts[i as usize].op, Op::Call(f, _) if m.dx_name(f) == "createHandleFromHeap" || m.dx_name(f) == "annotateHandle")
            })
            .count();
        assert_eq!(
            pre_handles, 2,
            "invariant handle + annotation hoisted to preheader"
        );

        let head_loads = m.blocks[head]
            .body
            .iter()
            .filter(|&&i| {
                matches!(m.insts[i as usize].op, Op::Call(f, _) if m.dx_name(f) == "rawBufferLoad.f32")
            })
            .count();
        assert_eq!(
            head_loads, 1,
            "two adjacent scalar SRV loads merged into one"
        );
        m.write();
    }

    #[test]
    fn d2_5_memfence_coalesces_adjacent_and_never_crosses_atomics() {
        let (mut m, b) = base_module();
        let i32t = m.int(32);
        let void = m.void();
        let arr = m.array(64, i32t);
        let lds = m.global("lds", arr, 3);
        let bty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(bty);
        let bar = m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);

        let (op80, m_tgsm, m_uav, zero, one) = (m.i32(80), m.i32(8), m.i32(2), m.i32(0), m.i32(1));
        let p0 = m.element(b, lds, zero);
        m.store(b, p0, one);
        // Adjacent memory-only barriers: UAV fence stripped (no UAV writes in shader),
        // and duplicate TGSM fences coalesce into one!
        m.call(b, bar, vec![op80, m_uav]);
        m.call(b, bar, vec![op80, m_tgsm]);
        m.call(b, bar, vec![op80, m_tgsm]);
        // Atomic boundary: fence after atomic MUST NOT coalesce with fence before atomic!
        let _ = m.atomic(b, Rmw::Add, p0, one);
        m.call(b, bar, vec![op80, m_tgsm]);
        m.terminate(b, Term::Ret);

        let ctx = compute_ctx([64, 1, 1], Some(32), 32);
        m.optimise_with(FOLD | DEAD | MEMFENCE, &ctx);
        assert_eq!(
            count_barriers(&m),
            2,
            "UAV fence removed, duplicate TGSM coalesced, post-atomic fence kept"
        );
        m.write();
    }

    #[test]
    fn d2_4_guard_in_heap_shifts_sinks_t253_load_behind_branch() {
        let (mut m, b) = base_module();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let i1t = m.int(1);
        let i8p = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);

        let cb_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(cb_ty);
        let cb_fn = m.function("dx.op.createHandleFromBinding", cb_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(ann_ty);
        let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(load_ty);
        let load_fn = m.function("dx.op.rawBufferLoad.f32", load_ty, Some(Attr::ReadOnly), false);
        let gid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(gid_ty);
        let gid_fn = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);
        let arr = m.array(4, i32t);
        let lds = m.global("lds", arr, 3);

        let (zero, one, four, k11, k253, k94, k139, k216, k217) = (
            m.i32(0),
            m.i32(1),
            m.i32(4),
            m.i32(11),
            m.i32(u32::from(SLOT_SHIFTS)),
            m.i32(94),
            m.i32(139),
            m.i32(216),
            m.i32(217),
        );
        let (zero8, mask1, no, undef) = (m.i8(0), m.i8(1), m.bool(false), m.undef(i32t));
        let k31 = m.i32(31);
        let k2 = m.i32(2);
        let entry = m.call(b, gid_fn, vec![k94, zero]);
        let flag = m.bin(b, Bin::LShr, entry, k31);
        let in_heap = m.cmp(b, pred::NE, flag, zero);
        let offset = m.bin(b, Bin::Shl, entry, four);

        let bind = m.aggregate(bind_ty, &[k253, k253, one, zero8]);
        let h_raw = m.call(b, cb_fn, vec![k217, bind, k253, no]);
        let props = m.aggregate(props_ty, &[k11, zero]);
        let h = m.call(b, ann_fn, vec![k216, h_raw, props]);
        let byte = m.bin(b, Bin::Shl, entry, k2);
        let ret = m.call(b, load_fn, vec![k139, h, byte, undef, mask1, four]);
        let f = m.extract(b, ret, 0);
        let shift = m.cast(b, Cast::Bitcast, f, i32t);
        let chosen = m.select(b, in_heap, offset, shift);
        let p0 = m.element(b, lds, zero);
        m.store(b, p0, chosen);
        m.terminate(b, Term::Ret);

        let ctx = compute_ctx([64, 1, 1], Some(32), 32);
        assert!(m.pass_guard_in_heap_shifts(&ctx));
        assert!(
            matches!(m.blocks[b].term, Some(Term::CondBr(..))),
            "entry block split with wave-uniform CondBr"
        );
        let entry_loads = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Call(f, _) if m.dx_name(f) == "rawBufferLoad.f32"))
            .count();
        assert_eq!(entry_loads, 0, "t253 load sunk out of the fast path");
        m.write();
    }

    #[test]
    fn d2_1_strips_uav_fence_on_barrier_before_exit_only_uav_store() {
        let (mut m, entry) = base_module();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i8p = m.ptr(i8t);
        let voidt = m.void();
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bar_ty = m.func_ty(voidt, vec![i32t, i32t]);
        m.ptr(bar_ty);
        let bar_fn = m.function("dx.op.barrier", bar_ty, Some(Attr::NoDuplicate), false);
        let ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(ann_ty);
        let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let st_ty = m.func_ty(voidt, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(st_ty);
        let st_fn = m.function("dx.op.rawBufferStore.i32", st_ty, None, false);

        let arr = m.array(4, i32t);
        let lds = m.global("lds", arr, 3);
        let (zero, four, k11, k80, k140, k216) = (
            m.i32(0),
            m.i32(4),
            m.i32(11),
            m.i32(80),
            m.i32(140),
            m.i32(216),
        );
        let (k_uav_kind, mask1, undef_h, undef_i) = (
            m.i32(0x100b),
            m.i8(1),
            m.undef(handle_ty),
            m.undef(i32t),
        );
        let p0 = m.element(entry, lds, zero);
        m.store(entry, p0, zero);
        let bar = m.call(entry, bar_fn, vec![k80, k11]);
        let _ld = m.load(entry, p0);
        // Exit-only UAV store AFTER the barrier.
        let props = m.aggregate(props_ty, &[k_uav_kind, zero]);
        let h = m.call(entry, ann_fn, vec![k216, undef_h, props]);
        m.call(entry, st_fn, vec![k140, h, zero, undef_i, zero, undef_i, undef_i, undef_i, mask1, four]);
        m.terminate(entry, Term::Ret);

        let ctx = compute_ctx([256, 1, 1], Some(32), 32);
        assert!(m.pass_barrier(&ctx));
        let V::Inst(bi) = bar else { unreachable!() };
        assert_eq!(m.barrier_mode(bi), Some(BARRIER_SYNC | BARRIER_TGSM));
        m.write();
    }

    fn shifted_clamped_scalar_srv_loads(bounded: bool) -> Vec<Option<(u32, u64)>> {
        let (mut m, b) = base_module();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let i8p = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(ann_ty);
        let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(load_ty);
        let load_fn = m.function("dx.op.rawBufferLoad.f32", load_ty, Some(Attr::ReadOnly), false);
        let umin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(umin_ty);
        let umin_fn = m.function("dx.op.binary.i32", umin_ty, Some(Attr::ReadNone), false);
        let gid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(gid_ty);
        let gid_fn = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);

        let (zero, one, four, eight, k11, k40, k94, k139, k216, clamp) = (
            m.i32(0),
            m.i32(1),
            m.i32(4),
            m.i32(8),
            m.i32(11),
            m.i32(40),
            m.i32(94),
            m.i32(139),
            m.i32(216),
            m.i32(0x7fff_ffc0),
        );
        let (mask1, undef_i, undef_h) = (m.i8(1), m.undef(i32t), m.undef(handle_ty));
        let props = m.aggregate(props_ty, &[k11, zero]);
        let h = m.call(b, ann_fn, vec![k216, undef_h, props]);
        let mut base = m.call(b, gid_fn, vec![k94, zero]);
        let mut shift = m.call(b, gid_fn, vec![k94, one]);
        if bounded {
            let (low, twelve) = (m.i32(0xFFFF), m.i32(12));
            base = m.bin(b, Bin::And, base, low);
            shift = m.bin(b, Bin::And, shift, twelve);
        }
        let emit_shifted = |m: &mut Module, addr: V| {
            let sum = m.bin(b, Bin::Add, addr, shift);
            let ovf = m.cmp(b, pred::IULT, sum, shift);
            let grd = m.select(b, ovf, addr, sum);
            let clm = m.call(b, umin_fn, vec![k40, grd, clamp]);
            let r = m.call(b, load_fn, vec![k139, h, clm, undef_i, mask1, four]);
            m.extract(b, r, 0)
        };
        let a4 = m.bin(b, Bin::Add, base, four);
        let a8 = m.bin(b, Bin::Add, base, eight);
        let _x0 = emit_shifted(&mut m, base);
        let _x1 = emit_shifted(&mut m, a4);
        let _x2 = emit_shifted(&mut m, a8);
        m.terminate(b, Term::Ret);

        let ctx = compute_ctx([64, 1, 1], Some(32), 32);
        m.deschoist_merge_srv_loads(&ctx);
        m.write();
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, args) if m.dx_name(*f) == "rawBufferLoad.f32" => Some(m.int_k(args[4])),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn d2_4_merges_shifted_clamped_scalar_srv_loads_proven_in_range() {
        assert_eq!(shifted_clamped_scalar_srv_loads(true), vec![Some((8, 7))]);
    }

    #[test]
    fn d2_4_keeps_shifted_clamped_scalar_srv_loads_that_may_saturate() {
        assert_eq!(shifted_clamped_scalar_srv_loads(false), vec![Some((8, 1)); 3]);
    }

    #[test]
    fn d2_4_c65b_merges_out_of_order_srv_loads_across_lds_store() {
        let (mut m, b) = base_module();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let i8p = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(ann_ty);
        let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(load_ty);
        let load_fn = m.function("dx.op.rawBufferLoad.f32", load_ty, Some(Attr::ReadOnly), false);
        let lds_arr = m.array(64, f32t);
        let lds = m.global("lds", lds_arr, 3);

        let (zero, four, k11, k139, k216) = (m.i32(0), m.i32(4), m.i32(11), m.i32(139), m.i32(216));
        let (mask1, undef_i, undef_h) = (m.i8(1), m.undef(i32t), m.undef(handle_ty));
        let props = m.aggregate(props_ty, &[k11, zero]);
        let h = m.call(b, ann_fn, vec![k216, undef_h, props]);

        // Emit `off = 4` FIRST, then an LDS `Op::Store`, then `off = 0`.
        let r1 = m.call(b, load_fn, vec![k139, h, four, undef_i, mask1, four]);
        let x1 = m.extract(b, r1, 0);
        let slot = m.element(b, lds, zero);
        m.store(b, slot, x1);
        let r0 = m.call(b, load_fn, vec![k139, h, zero, undef_i, mask1, four]);
        let _x0 = m.extract(b, r0, 0);
        m.terminate(b, Term::Ret);

        let ctx = compute_ctx([64, 1, 1], Some(32), 32);
        assert!(m.deschoist_merge_srv_loads(&ctx));
        let loads: Vec<u32> = m.blocks[b]
            .body
            .iter()
            .copied()
            .filter(|&i| matches!(m.insts[i as usize].op, Op::Call(f, _) if m.dx_name(f) == "rawBufferLoad.f32"))
            .collect();
        assert_eq!(loads.len(), 1, "out-of-order loads across LDS store merged into one vec2 load");
        if let Op::Call(_, args) = &m.insts[loads[0] as usize].op {
            assert_eq!(m.int_k(args[4]), Some((8, 3)));
            assert_eq!(args[2], zero);
        }
        // Verify SSA dominance: wide load precedes `x1 = extract(wide_load, 1)`.
        let V::Inst(x1_i) = x1 else { unreachable!() };
        let load_pos = m.blocks[b].body.iter().position(|&i| i == loads[0]).unwrap();
        let x1_pos = m.blocks[b].body.iter().position(|&i| i == x1_i).unwrap();
        assert!(load_pos < x1_pos, "hoisted wide load must dominate its earlier extract");
        assert!(matches!(m.insts[x1_i as usize].op, Op::Extract(V::Inst(src), 1) if src == loads[0]));
        m.write();
    }


    #[test]
    fn compare_cascade_lut_collapses_cfg_phi_chain_and_deduplicates() {
        // Build a 7-case CFG `icmp ne K, key` -> `phi i32` cascade with a 2-case tail select
        // (`K in 0..=8`, out-of-range -> 99), and verify exact LUT entries + block collapse.
        let (mut m, head) = base_module();
        let i32t = m.int(32);
        let rty = m.func_ty(i32t, vec![i32t]);
        m.ptr(rty);
        let tid_fn = m.function("dx.op.flattenedThreadIdInGroup.i32", rty, Some(Attr::ReadNone), false);
        let op96 = m.i32(96);
        let key = m.call(head, tid_fn, vec![op96]);

        let expected: [(u32, u32); 7] = [
            (0, 10),
            (1, 20),
            (2, 40),
            (3, 80),
            (4, 160),
            (5, 320),
            (6, 640),
        ];
        let join = m.new_block();
        let mut inc: Vec<(V, usize)> = Vec::new();
        let mut cur = head;
        for &(k, val) in &expected {
            let ck = m.i32(k);
            let ne = m.cmp(cur, pred::NE, ck, key);
            let hit = m.new_block();
            let next = m.new_block();
            m.terminate(cur, Term::CondBr(ne, next, hit));
            m.terminate(hit, Term::Br(join));
            let cv = m.i32(val);
            inc.push((cv, hit));
            cur = next;
        }
        // Tail block handles k == 7 -> 777, k == 8 -> 888, else 99.
        let c7 = m.i32(7);
        let c8 = m.i32(8);
        let v7 = m.i32(777);
        let v8 = m.i32(888);
        let vdef = m.i32(99);
        let eq7 = m.cmp(cur, pred::EQ, key, c7);
        let eq8 = m.cmp(cur, pred::EQ, key, c8);
        let s8 = m.select(cur, eq8, v8, vdef);
        let s7 = m.select(cur, eq7, v7, s8);
        m.terminate(cur, Term::Br(join));
        inc.push((s7, cur));

        let phi = m.phi(join, i32t);
        m.set_phi(phi, inc);
        // Sink phi to an LDS store so DCE keeps the LUT lookup alive.
        let arr = m.array(4, i32t);
        let lds = m.global("lds", arr, 3);
        let z = m.i32(0);
        let ptr = m.element(join, lds, z);
        m.store(join, ptr, phi);
        m.terminate(join, Term::Ret);

        assert!(m.pass_compare_cascade_lut(), "CFG compare cascade should fold to LUT");
        // Verify constant global [9 x i32] was created with exact values.
        let lut_g = m.globals.iter().find(|g| g.name == "lut.0").expect("lut.0 created");
        let init_idx = lut_g.init.expect("lut.0 has initializer");
        let Const::Aggregate(elems) = &m.consts[init_idx as usize].1 else {
            panic!("expected aggregate constant for lut.0");
        };
        let got: Vec<u32> = elems
            .iter()
            .map(|&v| m.int_value(V::Const(v)).expect("const elem") as u32)
            .collect();
        assert_eq!(got, vec![10, 20, 40, 80, 160, 320, 640, 777, 888]);
        assert!(m.blocks[join].phis.is_empty(), "join phi should be replaced");
        m.write();
    }

    #[test]
    fn compare_cascade_lut_collapses_guarded_select_chain_bit_exact() {
        // Build a guarded 7-case linearized `select i32` chain over `key` with external guard `g`.
        let (mut m, b) = base_module();
        let i32t = m.int(32);
        let rty = m.func_ty(i32t, vec![i32t]);
        m.ptr(rty);
        let tid_fn = m.function("dx.op.flattenedThreadIdInGroup.i32", rty, Some(Attr::ReadNone), false);
        let op96 = m.i32(96);
        let tid = m.call(b, tid_fn, vec![op96]);
        let seven = m.i32(7);
        let key = m.bin(b, Bin::And, tid, seven);
        let c32 = m.i32(32);
        let g = m.cmp(b, pred::IULT, tid, c32);
        let z = m.i32(0);
        let mut acc = z;
        let vals = [11u32, 22, 33, 44, 55, 66, 77];
        for (k, &val) in vals.iter().enumerate() {
            let ck = m.i32(k as u32);
            let eq = m.cmp(b, pred::EQ, key, ck);
            let cond = m.bin(b, Bin::And, eq, g);
            let cv = m.i32(val);
            acc = m.select(b, cond, cv, acc);
        }
        let arr = m.array(4, i32t);
        let lds = m.global("lds", arr, 3);
        let ptr = m.element(b, lds, z);
        m.store(b, ptr, acc);
        m.terminate(b, Term::Ret);

        assert!(m.pass_compare_cascade_lut(), "linearized select cascade should fold to LUT");
        let lut_g = m.globals.iter().find(|g| g.name == "lut.0").expect("lut.0 created");
        let init_idx = lut_g.init.expect("lut.0 has initializer");
        let Const::Aggregate(elems) = &m.consts[init_idx as usize].1 else {
            panic!("expected aggregate constant for lut.0");
        };
        let got: Vec<u32> = elems
            .iter()
            .map(|&v| m.int_value(V::Const(v)).expect("const elem") as u32)
            .collect();
        assert_eq!(got, vec![11, 22, 33, 44, 55, 66, 77]);
        m.write();
    }

    #[test]
    fn d2_1_lds_atomic_narrows_barrier_11_to_9_while_uav_atomic_keeps_11() {
        // Case A: addrspace(3) LDS atomicrmw + barrier(11) + exit UAV store -> narrows to barrier(9).
        {
            let (mut m, entry) = base_module();
            let i32t = m.int(32);
            let i8t = m.int(8);
            let i8p = m.ptr(i8t);
            let voidt = m.void();
            let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
            let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let bar_ty = m.func_ty(voidt, vec![i32t, i32t]);
            m.ptr(bar_ty);
            let bar_fn = m.function("dx.op.barrier", bar_ty, Some(Attr::NoDuplicate), false);
            let ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
            m.ptr(ann_ty);
            let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let st_ty = m.func_ty(voidt, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
            m.ptr(st_ty);
            let st_fn = m.function("dx.op.rawBufferStore.i32", st_ty, None, false);

            let arr = m.array(64, i32t);
            let lds = m.global("lds", arr, 3);
            let (zero, one, four, k11, k80, k140, k216) = (
                m.i32(0), m.i32(1), m.i32(4), m.i32(11), m.i32(80), m.i32(140), m.i32(216),
            );
            let (k_uav_kind, mask1, undef_h, undef_i) = (
                m.i32(0x100b), m.i8(1), m.undef(handle_ty), m.undef(i32t),
            );
            let p0 = m.element(entry, lds, zero);
            let _ = m.atomic(entry, Rmw::Add, p0, one);
            let bar = m.call(entry, bar_fn, vec![k80, k11]);
            let _ld = m.load(entry, p0);
            let props = m.aggregate(props_ty, &[k_uav_kind, zero]);
            let h = m.call(entry, ann_fn, vec![k216, undef_h, props]);
            m.call(entry, st_fn, vec![k140, h, zero, undef_i, zero, undef_i, undef_i, undef_i, mask1, four]);
            m.terminate(entry, Term::Ret);

            let ctx = compute_ctx([256, 1, 1], Some(32), 32);
            assert!(m.pass_barrier(&ctx));
            let V::Inst(bi) = bar else { unreachable!() };
            assert_eq!(m.barrier_mode(bi), Some(BARRIER_SYNC | BARRIER_TGSM));
            m.write();
        }

        // Case B: addrspace(1) global/non-LDS atomicrmw + barrier(11) -> strictly keeps barrier(11).
        {
            let (mut m, entry) = base_module();
            let i32t = m.int(32);
            let voidt = m.void();
            let bar_ty = m.func_ty(voidt, vec![i32t, i32t]);
            m.ptr(bar_ty);
            let bar_fn = m.function("dx.op.barrier", bar_ty, Some(Attr::NoDuplicate), false);

            let arr = m.array(64, i32t);
            let g1 = m.global("uav_mem", arr, 1);
            let lds = m.global("lds", arr, 3);
            let (zero, one, k11, k80) = (m.i32(0), m.i32(1), m.i32(11), m.i32(80));
            let p_lds = m.element(entry, lds, zero);
            m.store(entry, p_lds, one);
            let p_uav = m.element(entry, g1, zero);
            let _ = m.atomic(entry, Rmw::Add, p_uav, one);
            let bar = m.call(entry, bar_fn, vec![k80, k11]);
            let _ = m.load(entry, p_lds);
            m.terminate(entry, Term::Ret);

            let ctx = compute_ctx([256, 1, 1], Some(32), 32);
            m.pass_barrier(&ctx);
            let V::Inst(bi) = bar else { unreachable!() };
            assert_eq!(m.barrier_mode(bi), Some(BARRIER_SYNC | BARRIER_UAV_GLOBAL | BARRIER_TGSM));
            m.write();
        }

        // Case C: dx.op.atomicBinOp (UAV atomic) + barrier(11) -> strictly keeps barrier(11).
        {
            let (mut m, entry) = base_module();
            let i32t = m.int(32);
            let i8t = m.int(8);
            let i8p = m.ptr(i8t);
            let voidt = m.void();
            let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
            let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let bar_ty = m.func_ty(voidt, vec![i32t, i32t]);
            m.ptr(bar_ty);
            let bar_fn = m.function("dx.op.barrier", bar_ty, Some(Attr::NoDuplicate), false);
            let ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
            m.ptr(ann_ty);
            let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let atm_ty = m.func_ty(i32t, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t]);
            m.ptr(atm_ty);
            let atm_fn = m.function("dx.op.atomicBinOp.i32", atm_ty, None, false);

            let arr = m.array(64, i32t);
            let lds = m.global("lds", arr, 3);
            let (zero, one, k11, k78, k80, k216) = (
                m.i32(0), m.i32(1), m.i32(11), m.i32(78), m.i32(80), m.i32(216),
            );
            let (k_uav_kind, undef_h, undef_i) = (m.i32(0x100b), m.undef(handle_ty), m.undef(i32t));
            let p_lds = m.element(entry, lds, zero);
            m.store(entry, p_lds, one);
            let props = m.aggregate(props_ty, &[k_uav_kind, zero]);
            let h = m.call(entry, ann_fn, vec![k216, undef_h, props]);
            let _ = m.call(entry, atm_fn, vec![k78, h, zero, zero, undef_i, undef_i, one]);
            let bar = m.call(entry, bar_fn, vec![k80, k11]);
            let _ = m.load(entry, p_lds);
            m.terminate(entry, Term::Ret);

            let ctx = compute_ctx([256, 1, 1], Some(32), 32);
            m.pass_barrier(&ctx);
            let V::Inst(bi) = bar else { unreachable!() };
            assert_eq!(m.barrier_mode(bi), Some(BARRIER_SYNC | BARRIER_UAV_GLOBAL | BARRIER_TGSM));
            m.write();
        }
    }

    #[test]
    fn d2_1_barrier_war_uav_read_retired_by_branch_vs_unretired() {
        let build = |retire_before_bar: bool| -> Option<u32> {
            let (mut m, b0) = base_module();
            let b1 = m.new_block();
            let b2 = m.new_block();
            let i32t = m.int(32);
            let i8t = m.int(8);
            let i8p = m.ptr(i8t);
            let voidt = m.void();
            let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
            let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let res_ty = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
            let bar_ty = m.func_ty(voidt, vec![i32t, i32t]);
            m.ptr(bar_ty);
            let bar_fn = m.function("dx.op.barrier", bar_ty, Some(Attr::NoDuplicate), false);
            let ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
            m.ptr(ann_ty);
            let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let ld_ty = m.func_ty(res_ty, vec![i32t, handle_ty, i32t, i32t]);
            m.ptr(ld_ty);
            let ld_fn = m.function("dx.op.bufferLoad.i32", ld_ty, Some(Attr::ReadOnly), false);
            let st_ty = m.func_ty(voidt, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t]);
            m.ptr(st_ty);
            let st_fn = m.function("dx.op.bufferStore.i32", st_ty, None, false);

            let arr = m.array(64, i32t);
            let lds = m.global("lds", arr, 3);
            let (zero, one, k11, k68, k69, k80, k216) = (
                m.i32(0), m.i32(1), m.i32(11), m.i32(68), m.i32(69), m.i32(80), m.i32(216),
            );
            let (k_uav_kind, mask1, undef_h, undef_i) = (
                m.i32(0x100a), m.i8(1), m.undef(handle_ty), m.undef(i32t),
            );
            let props = m.aggregate(props_ty, &[k_uav_kind, zero]);
            let h = m.call(b0, ann_fn, vec![k216, undef_h, props]);
            let r = m.call(b0, ld_fn, vec![k68, h, zero, undef_i]);
            let v = m.extract(b0, r, 0);
            if retire_before_bar {
                let c = m.cmp(b0, pred::IUGT, v, zero);
                m.terminate(b0, Term::CondBr(c, b1, b2));
            } else {
                m.terminate(b0, Term::Br(b1));
            }
            let p0 = m.element(b1, lds, zero);
            let _ = m.atomic(b1, Rmw::Add, p0, one);
            let bar = m.call(b1, bar_fn, vec![k80, k11]);
            let _ = m.load(b1, p0);
            m.call(b1, st_fn, vec![k69, h, zero, undef_i, v, v, v, v, mask1]);
            m.terminate(b1, Term::Ret);
            m.terminate(b2, Term::Ret);

            let ctx = compute_ctx([256, 1, 1], Some(32), 32);
            m.pass_barrier(&ctx);
            let V::Inst(bi) = bar else { unreachable!() };
            let mode = m.barrier_mode(bi);
            m.write();
            mode
        };

        assert_eq!(build(true), Some(BARRIER_SYNC | BARRIER_TGSM), "retired UAV load before LDS atomic + barrier narrows to 9");
        assert_eq!(build(false), Some(BARRIER_SYNC | BARRIER_UAV_GLOBAL | BARRIER_TGSM), "unretired UAV load before UAV store keeps 11 (WAR guard)");
    }
}
