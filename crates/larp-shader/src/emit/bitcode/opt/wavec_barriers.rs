//! Wave C pure-native barrier & serial-LDS elimination passes (`LARP_WAVEC_BARRIERS`).
//!
//! All transformations are general, barrier- and LDS-hazard-checked DXIL IR rewrites
//! (verified via `dxv`, targeted IR unit tests, and corpus audits):
//! 1. **Pass 1 (`hoist_uniform_lane0_broadcasts`):** Elides cross-half `only_lo`
//!    `waveReadLaneFirst` LDS exchanges when the lane-0 expression is workgroup-uniform
//!    and pure/read-only before any UAV write (e.g., `191ecaed` L233 -> 0 barriers, 0 LDS).
//! 2. **Pass 2 (`simplify_monotonic_wave64_any_true`):** Elides cross-half `waveAnyTrue`
//!    exchanges when the predicate is either a single-thread test `tid == C` (`(tid>>6)==(C>>6)`)
//!    or a conjunction of monotonic non-wrapping upper bounds whose simultaneous minimum
//!    occurs at `console_lane == 0` (e.g., `191ecaed` L255, `eae3498e` L1995, `b8f3f797` L2077,
//!    `1f1fbd86` L163/L169/L1829/L2264/L2268).
//! 3. **Pass 3 (`lower_idempotent_epilogue_elect`):** Lowers cross-half `waveAnyTrue` +
//!    `FirstbitLo` lane-election pairs guarding only an idempotent epilogue UAV atomic or
//!    constant-mask bit-OR/AND RMW directly to host-Wave32 (e.g., `191ecaed` L12685 & L12736).
//! 4. **Pass 4 (`elide_single_thread_first_reads`):** Elides cross-half guarded
//!    `v_readfirstlane_b32` exchanges when the guard is a single-thread predicate `tid == C`
//!    and all transitive observable uses are gated by the same single-thread predicate
//!    (e.g., `eae3498e` L2066/L2075, `b8f3f797` L2231/L2258).
//! 5. **Pass 5 (`parallelize_serial_lds_clears`):** Rewrites `if (tid == 0) { lds[LO..LO+N] = K; }`
//!    followed by a group barrier into parallel strided writes across the workgroup
//!    (e.g., `eae3498e` & `b8f3f797`: 800 serial thread-0 LDS stores -> 1 parallel store/thread).
//! 6. **Pass 6 (`optimize_cross_half_exchanges`):**
//!    - 6A: Hoists loop-invariant cross-half `waveActiveBallot` exchanges into loop preheaders
//!      (piggybacking on an existing preheader barrier for zero extra barriers when present).
//!    - 6B: Same-block CSE of identical cross-half `waveActiveBallot`/`waveAnyTrue`/`waveActiveOp`.
//!    - 6C: Same-block fusion of consecutive data-independent cross-half exchanges into a single
//!      batched LDS store + single `barrier(9)` + batched loads (`1f1fbd86` B1259 `4 -> 1`).
//!    - 6D: Lowers loop cross-half `Countbits(waveActiveBallot(c))` stores into pre-zeroed
//!      user LDS directly to host-Wave32 `if (lane == 0) atomicrmw add @lds[idx], popcnt`
//!      (`eae3498e` L1948 -> 0 loop barriers!).
//! 7. **Pass 7 (`eliminate_redundant_tgsm_barriers`):** Exact one-at-a-time LDS dataflow &
//!    concrete thread-evaluated (`0..G`) disjoint-write hazard check removing provably redundant
//!    TGSM-only `barrier(9)` calls (dead leading/trailing, single-thread regions, disjoint
//!    write-only phases like `a25ed0e3` `4 -> 1`, disjoint title vs exchange LDS slots, and
//!    redundant `gone_slot` trailing barriers).

use super::*;
use crate::det::{HashMap, HashSet};
use crate::emit::bitcode::{LdsState, Rmw};

const BARRIER_SYNC: u32 = 1;
const BARRIER_TGSM: u32 = 8;

/// Identified cross-half exchange in a single basic block.
#[derive(Clone)]
struct HalfExchange {
    block: usize,
    kind: HalfExchangeKind,
    /// Instructions forming the store side (in block order) before `bar_inst`.
    store_insts: Vec<u32>,
    /// The `dx.op.barrier(80, 9)` instruction.
    bar_inst: u32,
    /// Load instructions immediately using the two halves.
    lo_load: u32,
    hi_load: Option<u32>,
    /// Optional trailing slot-reuse barrier (e.g., `gone_slot`).
    trailing_bar: Option<u32>,
    /// Optional `or(lo_load, hi_load)` instruction for `WaveAnyTrue`.
    or_inst: Option<u32>,
    /// Optional `icmp ne (or_inst, 0)` instruction for `WaveAnyTrue`.
    ne_inst: Option<u32>,
    /// True if `lo_ptr` and `hi_ptr` are the two halves of ONE 64-lane console wave
    /// (as opposed to a workgroup-wide >2-wave reduction).
    is_console_wave_pair: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum HalfExchangeKind {
    WaveAnyTrue(V),
    WaveBallot(V),
    WaveActiveOp { name: String, op_code: u64, sop: u64, val: V },
}

/// Abstract LDS slot region for sound hazard analysis.
#[derive(Clone, Debug)]
pub(super) enum LdsRegion {
    /// Exact set of accessed LDS dword indices (for `G <= 1024`).
    Exact(Vec<u64>),
    /// Closed interval `[lo, hi]` of LDS dword indices.
    Interval(u32, u32),
    /// Unknown (conservative — overlaps everything).
    Top,
}

impl LdsRegion {
    fn exact_single(idx: u32) -> Self {
        let word = (idx / 64) as usize;
        let mut bits = vec![0u64; word + 1];
        bits[word] = 1u64 << (idx % 64);
        Self::Exact(bits)
    }

    fn overlaps(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Top, _) | (_, Self::Top) => true,
            (Self::Interval(a0, a1), Self::Interval(b0, b1)) => *a0 <= *b1 && *b0 <= *a1,
            (Self::Exact(a), Self::Exact(b)) => a.iter().zip(b.iter()).any(|(x, y)| (x & y) != 0),
            (Self::Exact(bits), Self::Interval(lo, hi))
            | (Self::Interval(lo, hi), Self::Exact(bits)) => {
                if bits.is_empty() || lo > hi {
                    return false;
                }
                let w0 = (*lo / 64) as usize;
                let w1 = ((*hi / 64) as usize).min(bits.len().saturating_sub(1));
                if w0 > w1 {
                    return false;
                }
                for w in w0..=w1 {
                    let word = bits.get(w).copied().unwrap_or(0);
                    if word == 0 {
                        continue;
                    }
                    let base = (w as u32) * 64;
                    let start = lo.saturating_sub(base);
                    let end = (hi - base).min(63);
                    let width = end - start + 1;
                    let mask = if width >= 64 {
                        u64::MAX
                    } else {
                        ((1u64 << width) - 1) << start
                    };
                    if (word & mask) != 0 {
                        return true;
                    }
                }
                false
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AccessKind {
    Read,
    Write { const_val: Option<u32> },
    Atomic { rmw: Rmw, result_used: bool },
}

#[derive(Clone, Debug)]
struct LdsAccess {
    kind: AccessKind,
    region: LdsRegion,
    /// If `Some(t0)`, ONLY thread `t0` executes this write (or observes this read).
    single_thread: Option<u32>,
}

/// Known per-thread expression classification for exact concrete evaluation.
#[derive(Clone, Copy, Debug)]
pub(super) enum TidVal {
    I32(u32),
    I1(bool),
}

enum MonotonicTerm {
    Uniform(V),
    AlwaysTrueAtLane0,
    UpperBound {
        base: V,
        wave_shift: Option<(u32, Option<u32>)>,
        bound: V,
        is_float: bool,
    },
}

struct GuardedFirstReadMatch {
    src_val: V,
    res_inst: u32,
    remove_insts: Vec<(usize, u32)>,
}

#[derive(Clone, Copy, Default)]
struct WcMemEffect {
    lds_read: bool,
    lds_write: bool,
    lds_atomic: bool,
    uav_write: bool,
    uav_atomic: bool,
    rov: bool,
}

impl Module {
    /// Primary Wave C pure-native barrier & serial-LDS elimination pipeline.
    pub(super) fn pass_wavec_barriers(&mut self, ctx: &OptContext) -> bool {
        if !ctx.is_compute || ctx.host_wave != 32 || self.lane_pairs || self.blocks.is_empty() {
            return false;
        }
        let mut changed = false;
        changed |= self.hoist_uniform_lane0_broadcasts(ctx);
        changed |= self.simplify_monotonic_wave64_any_true(ctx);
        changed |= self.simplify_workgroup_single_thread_any_true(ctx);
        changed |= self.lower_idempotent_epilogue_elect(ctx);
        changed |= self.elide_single_thread_first_reads(ctx);
        changed |= self.parallelize_serial_lds_clears(ctx);
        changed |= self.optimize_cross_half_exchanges(ctx);
        changed |= self.eliminate_redundant_tgsm_barriers(ctx);
        changed |= self.compact_exchange_only_lds(ctx);
        changed
    }

    /// Post-cleanup pass run after `merge` / `prune` / `drop_dead` / `simplify_cfg`.
    pub(super) fn pass_wavec_barriers_post(&mut self, ctx: &OptContext) -> bool {
        if !ctx.is_compute || ctx.host_wave != 32 || self.lane_pairs || self.blocks.is_empty() {
            return false;
        }
        let mut changed = false;
        changed |= self.simplify_monotonic_wave64_any_true(ctx);
        changed |= self.simplify_workgroup_single_thread_any_true(ctx);
        changed |= self.optimize_cross_half_exchanges(ctx);
        changed |= self.eliminate_redundant_tgsm_barriers(ctx);
        changed |= self.compact_exchange_only_lds(ctx);
        changed
    }

    // ---------------------------------------------------------------------
    // Common IR helpers
    // ---------------------------------------------------------------------

    fn wc_insert_inst(&mut self, block: usize, pos: usize, ty: Ty, op: Op) -> V {
        let id = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        self.blocks[block].body.insert(pos, id);
        V::Inst(id)
    }

    fn wc_resize_lds_global(&mut self, global_idx: u32, new_dwords: u32) -> bool {
        if new_dwords == 0 || new_dwords > 8192 {
            return false;
        }
        let i32t = self.int(32);
        let new_arr_ty = self.array(new_dwords, i32t);
        let new_ptr_ty = self.ptr_in(new_arr_ty, 3);
        let g = &mut self.globals[global_idx as usize];
        g.ty = new_arr_ty;
        g.ptr = new_ptr_ty;
        let target_global = V::Global(global_idx);
        for inst in &mut self.insts {
            if let Op::Gep(ref mut ty, ptr, _) = inst.op
                && ptr == target_global
            {
                *ty = new_arr_ty;
            }
        }
        true
    }

    fn wc_dx_func(&mut self, name: &str, attr: Attr, ret: Ty, params: &[Ty]) -> u32 {
        let i32t = self.int(32);
        let mut sig = Vec::with_capacity(1 + params.len());
        sig.push(i32t);
        sig.extend_from_slice(params);
        let fty = self.func_ty(ret, sig);
        let full = format!("dx.op.{name}");
        let V::Func(id) = self.function(&full, fty, Some(attr), false) else {
            unreachable!()
        };
        id
    }

    pub(super) fn wc_is_lds_ptr(&self, ptr: V) -> bool {
        matches!(self.types[self.type_of(ptr).0 as usize], TypeDef::Ptr(_, 3))
    }

    fn wc_mem_effect(&self, i: u32, effects: &[Effect]) -> WcMemEffect {
        let mut e = WcMemEffect::default();
        match &self.insts[i as usize].op {
            Op::Load(p) => {
                if self.wc_is_lds_ptr(*p) {
                    e.lds_read = true;
                }
            }
            Op::Store(p, _) => {
                if self.wc_is_lds_ptr(*p) {
                    e.lds_write = true;
                } else {
                    e.uav_write = true;
                }
            }
            Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, _, _) => {
                if self.wc_is_lds_ptr(*p) {
                    e.lds_atomic = true;
                    e.lds_read = true;
                    e.lds_write = true;
                } else {
                    e.uav_atomic = true;
                    e.uav_write = true;
                }
            }
            Op::Call(f, _) => {
                let name = self.wc_dx_name(*f);
                if name == "barrier" {
                    return e;
                }
                if name.starts_with("atomic") {
                    e.uav_atomic = true;
                    e.uav_write = true;
                    return e;
                }
                if name.starts_with("rawBufferStore")
                    || name.starts_with("bufferStore")
                    || name.starts_with("textureStore")
                {
                    e.uav_write = true;
                    return e;
                }
                if self.class(effects, i) == Effect::Writes {
                    e.uav_write = true;
                    e.rov = true;
                }
            }
            _ => {}
        }
        e
    }

    pub(super) fn wc_dx_name(&self, f: u32) -> &str {
        let name = self.func_name(f);
        name.strip_prefix("dx.op.").unwrap_or(name)
    }

    fn wc_call_info(&self, v: V) -> Option<(&str, &[V])> {
        let V::Inst(i) = v else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        Some((self.wc_dx_name(*f), args.as_slice()))
    }

    fn wc_strip_not(&self, mut v: V) -> (V, bool) {
        let mut neg = false;
        for _ in 0..8 {
            let V::Inst(i) = v else { break };
            match &self.insts[i as usize].op {
                Op::Bin(Bin::Xor, a, b, _) => {
                    if self.int_k(*b) == Some((1, 1)) {
                        v = *a;
                        neg = !neg;
                        continue;
                    }
                    if self.int_k(*a) == Some((1, 1)) {
                        v = *b;
                        neg = !neg;
                        continue;
                    }
                    break;
                }
                _ => break,
            }
        }
        (v, neg)
    }

    /// True if `v` evaluates identically to `FlattenedThreadIdInGroup()` (for all threads in group).
    fn wc_is_tid(&self, v: V) -> bool {
        let V::Inst(i) = v else { return false };
        match &self.insts[i as usize].op {
            Op::Call(f, _) if self.wc_dx_name(*f) == "flattenedThreadIdInGroup.i32" => true,
            Op::Bin(Bin::And, a, b, _) => {
                // `tid & 1023` (or `tid & ((1<<k)-1)` with k >= 10) is identity for any D3D12 CS group (max 1024 threads).
                let is_full_mask = |m: u64| m >= 1023 && ((m + 1) & m) == 0;
                (self.wc_is_tid(*a) && self.int_k(*b).is_some_and(|(bits, m)| bits == 32 && is_full_mask(m)))
                    || (self.wc_is_tid(*b) && self.int_k(*a).is_some_and(|(bits, m)| bits == 32 && is_full_mask(m)))
            }
            Op::Bin(Bin::Add, a, b, _) | Op::Bin(Bin::Or, a, b, _) => {
                let is_lane = |x: V| matches!(self.wc_call_info(x), Some(("waveGetLaneIndex", _)));
                let is_wave_base = |x: V| {
                    let V::Inst(xi) = x else { return false };
                    let Op::Bin(Bin::And, p, q, _) = &self.insts[xi as usize].op else {
                        return false;
                    };
                    let (src, mask) = match (self.int_k(*p), self.int_k(*q)) {
                        (_, Some((32, m))) => (*p, m),
                        (Some((32, m)), _) => (*q, m),
                        _ => return false,
                    };
                    if mask as u32 != 0xFFFF_FFE0 {
                        return false;
                    }
                    matches!(
                        self.wc_call_info(src),
                        Some(("waveReadLaneFirst.i32", [_, arg])) if self.wc_is_tid(*arg)
                    )
                };
                (is_lane(*a) && is_wave_base(*b)) || (is_lane(*b) && is_wave_base(*a))
            }
            _ => false,
        }
    }

    /// True if `v` evaluates identically to `tid & 63` (console lane index `0..63`).
    fn wc_is_console_lane(&self, v: V) -> bool {
        let V::Inst(i) = v else { return false };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b, _) => {
                (self.wc_is_tid(*a) && self.int_k(*b) == Some((32, 63)))
                    || (self.wc_is_tid(*b) && self.int_k(*a) == Some((32, 63)))
            }
            Op::Bin(Bin::Add, a, b, _) => {
                // Fast syntactic check for `(((tid >> 3) & 7) << 3) + (lane & 7)` == `tid & 63`
                let is_lo3 = |x: V| -> bool {
                    let V::Inst(xi) = x else { return false };
                    matches!(
                        &self.insts[xi as usize].op,
                        Op::Bin(Bin::And, p, q, _)
                            if (self.int_k(*q) == Some((32, 7)) && (matches!(self.wc_call_info(*p), Some(("waveGetLaneIndex", _))) || self.wc_is_tid(*p)))
                                || (self.int_k(*p) == Some((32, 7)) && (matches!(self.wc_call_info(*q), Some(("waveGetLaneIndex", _))) || self.wc_is_tid(*q)))
                    )
                };
                let is_hi3 = |x: V| -> bool {
                    let V::Inst(xi) = x else { return false };
                    let Op::Bin(Bin::Shl, p, q, _) = &self.insts[xi as usize].op else { return false };
                    if self.int_k(*q) != Some((32, 3)) { return false; }
                    let V::Inst(pi) = *p else { return false };
                    let Op::Bin(Bin::And, r, s, _) = &self.insts[pi as usize].op else { return false };
                    let shifted = if self.int_k(*s) == Some((32, 7)) {
                        *r
                    } else if self.int_k(*r) == Some((32, 7)) {
                        *s
                    } else {
                        return false;
                    };
                    let V::Inst(si) = shifted else { return false };
                    matches!(
                        &self.insts[si as usize].op,
                        Op::Bin(Bin::LShr, t, k, _) if self.int_k(*k) == Some((32, 3)) && self.wc_is_tid(*t)
                    )
                };
                if (is_lo3(*a) && is_hi3(*b)) || (is_lo3(*b) && is_hi3(*a)) {
                    return true;
                }
                let is_lo = |x: V| -> Option<V> {
                    let ("binary.i32", [op, lhs, rhs]) = self.wc_call_info(x)? else {
                        return None;
                    };
                    if self.int_k(*op) != Some((32, 40)) {
                        return None;
                    }
                    if self.int_k(*rhs) == Some((32, 32)) && self.wc_is_console_lane(*lhs) {
                        return Some(*lhs);
                    }
                    if self.int_k(*lhs) == Some((32, 32)) && self.wc_is_console_lane(*rhs) {
                        return Some(*rhs);
                    }
                    None
                };
                let is_hi = |x: V, c: V| -> bool {
                    let Some(("binary.i32", [op, lhs, rhs])) = self.wc_call_info(x) else {
                        return false;
                    };
                    if self.int_k(*op) != Some((32, 40)) {
                        return false;
                    }
                    let sel = if self.int_k(*rhs) == Some((32, 32)) {
                        *lhs
                    } else if self.int_k(*lhs) == Some((32, 32)) {
                        *rhs
                    } else {
                        return false;
                    };
                    let V::Inst(si) = sel else { return false };
                    let Op::Select(cond, t_v, f_v) = &self.insts[si as usize].op else {
                        return false;
                    };
                    let V::Inst(ci) = *cond else { return false };
                    let Op::Cmp(p, ca, cb) = &self.insts[ci as usize].op else {
                        return false;
                    };
                    let lt32 = (*p == pred::IULT && *ca == c && self.int_k(*cb) == Some((32, 32)))
                        || (*p == pred::IUGT && self.int_k(*ca) == Some((32, 32)) && *cb == c);
                    if !lt32 || self.int_k(*t_v) != Some((32, 0)) {
                        return false;
                    }
                    let V::Inst(fi) = *f_v else { return false };
                    matches!(
                        &self.insts[fi as usize].op,
                        Op::Bin(Bin::Sub, sa, sb, _) if *sa == c && self.int_k(*sb) == Some((32, 32))
                    )
                };
                if let Some(c) = is_lo(*a) && is_hi(*b, c) {
                    return true;
                }
                if let Some(c) = is_lo(*b) && is_hi(*a, c) {
                    return true;
                }
                false
            }
            _ => false,
        }
    }

    /// True if `v` evaluates identically to `console_lane == 0` (i.e. `(tid & 63) == 0`).
    fn wc_is_console_lane0(&self, v: V) -> bool {
        let (base, neg) = self.wc_strip_not(v);
        if neg {
            return false;
        }
        let V::Inst(i) = base else { return false };
        match &self.insts[i as usize].op {
            Op::Cmp(pred::EQ, a, b) => {
                (self.wc_is_console_lane(*a) && self.int_k(*b) == Some((32, 0)))
                    || (self.wc_is_console_lane(*b) && self.int_k(*a) == Some((32, 0)))
            }
            Op::Bin(Bin::And, a, b, _) => self.wc_is_console_lane0(*a) && self.wc_is_console_lane0(*b),
            _ => false,
        }
    }

    /// If `v` is a single-thread predicate (`tid == C`, closed under `and` / `select(P, Q, false)`),
    /// returns `Some(C)`. If `exact_only` is true, requires exact equivalence to `tid == C`.
    fn wc_single_thread_pred(&self, v: V, exact_only: bool) -> Option<u32> {
        let (base, neg) = self.wc_strip_not(v);
        if neg {
            return None;
        }
        let V::Inst(i) = base else { return None };
        match &self.insts[i as usize].op {
            Op::Cmp(pred::EQ, a, b) => {
                if self.wc_is_tid(*a)
                    && let Some((32, c)) = self.int_k(*b)
                {
                    return Some(c as u32);
                }
                if self.wc_is_tid(*b)
                    && let Some((32, c)) = self.int_k(*a)
                {
                    return Some(c as u32);
                }
                None
            }
            Op::Bin(Bin::And, a, b, _) => {
                if exact_only {
                    let ta = self.wc_single_thread_pred(*a, true);
                    let tb = self.wc_single_thread_pred(*b, true);
                    if ta.is_some() && ta == tb {
                        return ta;
                    }
                    return None;
                }
                self.wc_single_thread_pred(*a, false)
                    .or_else(|| self.wc_single_thread_pred(*b, false))
            }
            Op::Select(c, t_v, f_v) if !exact_only => {
                if self.int_k(*f_v) == Some((1, 0)) {
                    self.wc_single_thread_pred(*c, false)
                        .or_else(|| self.wc_single_thread_pred(*t_v, false))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Extracts `index_v` if `ptr` is `getelementptr @lds, 0, idx`.
    pub(super) fn wc_lds_gep(&self, ptr: V, lds_global: V) -> Option<V> {
        let V::Inst(i) = ptr else { return None };
        let Op::Gep(_, base, idxs) = &self.insts[i as usize].op else {
            return None;
        };
        if *base != lds_global || idxs.len() != 2 || self.int_k(idxs[0]) != Some((32, 0)) {
            return None;
        }
        Some(idxs[1])
    }

    fn wc_def_blocks(&self) -> Vec<usize> {
        let mut def_blk = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &id in blk.phis.iter().chain(&blk.body) {
                def_blk[id as usize] = b;
            }
        }
        def_blk
    }

    fn wc_use_counts(&self) -> Vec<u32> {
        let mut uses = vec![0u32; self.insts.len()];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] = uses[u as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term {
                uses[c as usize] = uses[c as usize].saturating_add(1);
            }
        }
        uses
    }

    /// True if `v` is proven console-wave-uniform (identical across all 64 lanes of each
    /// console wave; i.e., may depend on `GroupId`, constants, CBV/uniform loads, and `tid >> 6`).
    fn wc_is_cw_uniform(&self, v: V, depth: u8, memo: &mut HashMap<V, bool>) -> bool {
        if let Some(&res) = memo.get(&v) {
            return res;
        }
        if depth == 0 {
            return false;
        }
        let res = match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(i) => match &self.insts[i as usize].op {
                Op::Bin(Bin::LShr, a, b, _) if self.wc_is_tid(*a) => {
                    self.int_k(*b).is_some_and(|(bits, k)| bits == 32 && k >= 6)
                }
                Op::Bin(_, a, b, _) | Op::Cmp(_, a, b) => {
                    self.wc_is_cw_uniform(*a, depth - 1, memo)
                        && self.wc_is_cw_uniform(*b, depth - 1, memo)
                }
                Op::Cast(_, a) | Op::Extract(a, _) => self.wc_is_cw_uniform(*a, depth - 1, memo),
                Op::Select(c, t, f) => {
                    self.wc_is_cw_uniform(*c, depth - 1, memo)
                        && self.wc_is_cw_uniform(*t, depth - 1, memo)
                        && self.wc_is_cw_uniform(*f, depth - 1, memo)
                }
                Op::Call(f, args) => {
                    let name = self.wc_dx_name(*f);
                    match name {
                        "groupId.i32" | "createHandleFromBinding" => true,
                        "createHandleFromHeap" | "annotateHandle" => {
                            args.get(1).is_some_and(|&a| self.wc_is_cw_uniform(a, depth - 1, memo))
                        }
                        "cbufferLoadLegacy.i32" | "cbufferLoadLegacy.f32" => {
                            args.iter().skip(1).all(|&a| self.wc_is_cw_uniform(a, depth - 1, memo))
                        }
                        n if n.starts_with("binary.")
                            || n.starts_with("unary.")
                            || n.starts_with("unaryBits.")
                            || n.starts_with("tertiary.")
                            || n.starts_with("rawBufferLoad.")
                            || n.starts_with("bufferLoad.")
                            || n.starts_with("textureLoad.")
                            || n.starts_with("isSpecialFloat.") =>
                        {
                            args.iter().skip(1).all(|&a| self.wc_is_cw_uniform(a, depth - 1, memo))
                        }
                        _ => false,
                    }
                }
                _ => false,
            },
        };
        memo.insert(v, res);
        res
    }

    /// Returns true if NO UAV store, UAV atomic, or ROV can execute on any path from entry
    /// reaching `(target_blk, target_pos)` (strictly before `target_pos` in `target_blk`).
    fn wc_no_prior_uav_write(&self, target_blk: usize, target_pos: usize) -> bool {
        let effects = self.effects();
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut wr_in = vec![false; n];
        let mut wr_out = vec![false; n];
        for _ in 0..32 {
            let mut chg = false;
            for &b in &tree.order {
                let ni = tree.preds[b].iter().any(|&p| wr_out[p]);
                let mut cur = ni;
                for &id in &self.blocks[b].body {
                    let eff = self.wc_mem_effect(id, &effects);
                    cur |= eff.uav_write || eff.uav_atomic || eff.rov;
                }
                if ni != wr_in[b] || cur != wr_out[b] {
                    wr_in[b] = ni;
                    wr_out[b] = cur;
                    chg = true;
                }
            }
            if !chg {
                break;
            }
        }
        if wr_in[target_blk] {
            return false;
        }
        for &id in &self.blocks[target_blk].body[..target_pos] {
            let eff = self.wc_mem_effect(id, &effects);
            if eff.uav_write || eff.uav_atomic || eff.rov {
                return false;
            }
        }
        true
    }

    fn wc_match_half_slot(&self, store_idx: V, lo_idx: V, hi_idx: Option<V>, group_size: u32) -> Option<(V, bool)> {
        let is_half = |v: V| -> bool {
            let V::Inst(i) = v else { return false };
            match &self.insts[i as usize].op {
                Op::Bin(Bin::LShr, a, b, _) => {
                    self.int_k(*b) == Some((32, 5))
                        && (self.wc_is_console_lane(*a)
                            || (group_size == 64 && self.wc_is_tid(*a)))
                }
                Op::Bin(Bin::And, a, b, _) => {
                    let check = |x: V, k: V| -> bool {
                        self.int_k(k) == Some((32, 1))
                            && matches!(
                                x,
                                V::Inst(xi) if matches!(
                                    self.insts[xi as usize].op,
                                    Op::Bin(Bin::LShr, t, k5, _)
                                        if self.int_k(k5) == Some((32, 5)) && self.wc_is_tid(t)
                                )
                            )
                    };
                    check(*a, *b) || check(*b, *a)
                }
                _ => false,
            }
        };
        let is_wave32_idx = |v: V| -> bool {
            let V::Inst(i) = v else { return false };
            matches!(
                &self.insts[i as usize].op,
                Op::Bin(Bin::LShr, a, b, _) if self.int_k(*b) == Some((32, 5)) && self.wc_is_tid(*a)
            )
        };

        let V::Inst(si) = store_idx else { return None };
        let Op::Bin(Bin::Add, sa, sb, _) = &self.insts[si as usize].op else {
            return None;
        };
        let base_opt = if is_half(*sb) {
            Some(*sa)
        } else if is_half(*sa) {
            Some(*sb)
        } else {
            None
        };
        if let Some(base) = base_opt
            && lo_idx == base
        {
            if let Some(hi) = hi_idx {
                let ok_hi = match (self.int_k(base), self.int_k(hi)) {
                    (Some((32, b)), Some((32, h))) => h == b + 1,
                    _ => {
                        if let V::Inst(hi_i) = hi {
                            match &self.insts[hi_i as usize].op {
                                Op::Bin(Bin::Add, ha, hb, _) => {
                                    (*ha == base && self.int_k(*hb) == Some((32, 1)))
                                        || (*hb == base && self.int_k(*ha) == Some((32, 1)))
                                        || self.wc_is_plus_one(base, hi)
                                }
                                _ => false,
                            }
                        } else {
                            false
                        }
                    }
                };
                if ok_hi {
                    return Some((base, true));
                }
            } else {
                return Some((base, true));
            }
        }

        let (k_const, wave_v) = if is_wave32_idx(*sb)
            && let Some((32, k)) = self.int_k(*sa)
        {
            (k as u32, *sb)
        } else if is_wave32_idx(*sa)
            && let Some((32, k)) = self.int_k(*sb)
        {
            (k as u32, *sa)
        } else {
            return None;
        };
        if let Some(hi) = hi_idx {
            if lo_idx == store_idx
                && let V::Inst(hi_i) = hi
                && let Op::Bin(Bin::Add, ha, hb, _) = &self.insts[hi_i as usize].op
            {
                let xor_v = if self.int_k(*ha) == Some((32, u64::from(k_const))) {
                    Some(*hb)
                } else if self.int_k(*hb) == Some((32, u64::from(k_const))) {
                    Some(*ha)
                } else {
                    None
                };
                if let Some(V::Inst(xi)) = xor_v
                    && let Op::Bin(Bin::Xor, xa, xb, _) = &self.insts[xi as usize].op
                    && ((*xa == wave_v && self.int_k(*xb) == Some((32, 1)))
                        || (*xb == wave_v && self.int_k(*xa) == Some((32, 1))))
                {
                    return Some((V::Const(0), true));
                }
            }
            if group_size == 64
                && self.int_k(lo_idx) == Some((32, u64::from(k_const)))
                && self.int_k(hi) == Some((32, u64::from(k_const + 1)))
            {
                return Some((lo_idx, true));
            }
        }
        None
    }

    fn wc_is_plus_one(&self, base: V, hi: V) -> bool {
        let split_add_k = |v: V| -> Option<(V, u32)> {
            let V::Inst(i) = v else { return None };
            let Op::Bin(Bin::Add, a, b, _) = &self.insts[i as usize].op else {
                return None;
            };
            if let Some((32, k)) = self.int_k(*b) {
                Some((*a, k as u32))
            } else if let Some((32, k)) = self.int_k(*a) {
                Some((*b, k as u32))
            } else {
                None
            }
        };
        if let (Some((ba, bk)), Some((ha, hk))) = (split_add_k(base), split_add_k(hi))
            && ba == ha
            && hk == bk.wrapping_add(1)
        {
            return true;
        }
        false
    }

    // ---------------------------------------------------------------------
    // Pass 1: Group-Uniform Lane-0 Broadcast Hoist (191ecaed L233)
    // ---------------------------------------------------------------------

    fn hoist_uniform_lane0_broadcasts(&mut self, ctx: &OptContext) -> bool {
        let LdsState::Valid { global: lds_global, .. } = self.resolve_lds_state() else {
            return false;
        };
        let group_size = ctx.threads.map_or(0, |t| t[0] * t[1] * t[2]);
        if group_size < 64 {
            return false;
        }
        let tree = self.dominator_tree();
        let def_blk = self.wc_def_blocks();
        let mut changed = false;

        for &b in &tree.order {
            let body = self.blocks[b].body.clone();
            let mut pos = 0;
            while pos < body.len() {
                let bar_inst = body[pos];
                if self.barrier_mode(bar_inst) != Some(BARRIER_SYNC | BARRIER_TGSM) {
                    pos += 1;
                    continue;
                }
                let mut entries: Vec<(u32, V, V)> = Vec::new(); // (store_id, base_idx, val_i)
                let mut first_store_pos = pos;
                let mut scan = pos;
                let mut ok = true;
                while scan > 0 {
                    scan -= 1;
                    let id = body[scan];
                    match &self.insts[id as usize].op {
                        Op::Store(ptr, val) => {
                            let Some(store_idx) = self.wc_lds_gep(*ptr, lds_global) else {
                                break;
                            };
                            let Some(("waveReadLaneFirst.i32", [_, inner])) = self.wc_call_info(*val) else {
                                break;
                            };
                            let V::Inst(si) = store_idx else {
                                ok = false;
                                break;
                            };
                            let Op::Bin(Bin::Add, sa, sb, _) = &self.insts[si as usize].op else {
                                ok = false;
                                break;
                            };
                            let is_half = |v: V| -> bool {
                                let V::Inst(hi) = v else { return false };
                                matches!(
                                    &self.insts[hi as usize].op,
                                    Op::Bin(Bin::LShr, a, k, _)
                                        if self.int_k(*k) == Some((32, 5))
                                            && (self.wc_is_console_lane(*a)
                                                || (group_size == 64 && self.wc_is_tid(*a)))
                                )
                            };
                            let base_i = if is_half(*sb) {
                                *sa
                            } else if is_half(*sa) {
                                *sb
                            } else {
                                ok = false;
                                break;
                            };
                            entries.push((id, base_i, *inner));
                            first_store_pos = scan;
                        }
                        Op::Gep(..) | Op::Bin(..) | Op::Cast(..) => {}
                        Op::Call(f, _) if self.wc_dx_name(*f) == "waveReadLaneFirst.i32" => {}
                        _ => break,
                    }
                }
                if !ok || entries.is_empty() {
                    pos += 1;
                    continue;
                }
                entries.reverse();

                let mut load_map: HashMap<V, Vec<u32>> = HashMap::default();
                let mut hi_used = false;
                let mut after_scan = pos + 1;
                while after_scan < body.len() {
                    let id = body[after_scan];
                    if self.barrier_mode(id).is_some() {
                        break;
                    }
                    match &self.insts[id as usize].op {
                        Op::Load(ptr) => {
                            if let Some(ld_idx) = self.wc_lds_gep(*ptr, lds_global) {
                                if entries.iter().any(|e| e.1 == ld_idx) {
                                    load_map.entry(ld_idx).or_default().push(id);
                                } else if entries.iter().any(|e| {
                                    self.wc_is_plus_one(e.1, ld_idx)
                                        || match ld_idx {
                                            V::Inst(k) => matches!(
                                                &self.insts[k as usize].op,
                                                Op::Bin(Bin::Add, a, b_op, _)
                                                    if (*a == e.1 && self.int_k(*b_op) == Some((32, 1)))
                                                        || (*b_op == e.1 && self.int_k(*a) == Some((32, 1)))
                                            ),
                                            _ => false,
                                        }
                                }) {
                                    hi_used = true;
                                    break;
                                }
                            }
                        }
                        Op::Store(ptr, _) | Op::AtomicRmw(_, ptr, _) => {
                            if self.wc_lds_gep(*ptr, lds_global).is_some() {
                                break;
                            }
                        }
                        _ => {}
                    }
                    after_scan += 1;
                }
                if hi_used || !entries.iter().all(|e| load_map.contains_key(&e.1)) {
                    pos += 1;
                    continue;
                }
                if !self.wc_no_prior_uav_write(b, first_store_pos) {
                    pos += 1;
                    continue;
                }

                let mut memo_u: HashMap<V, bool> = HashMap::default();
                let mut plan_nodes: Vec<u32> = Vec::new();
                let mut seen_nodes: HashSet<u32> = HashSet::default();
                let mut all_hoistable = true;
                for &(_, _, val_i) in &entries {
                    if !self.wc_check_lane0_pure(
                        val_i,
                        b,
                        &tree,
                        &def_blk,
                        &mut memo_u,
                        &mut seen_nodes,
                        &mut plan_nodes,
                        0,
                    ) {
                        all_hoistable = false;
                        break;
                    }
                }
                if !all_hoistable {
                    pos += 1;
                    continue;
                }

                let mut clone_map: HashMap<V, V> = HashMap::default();
                let mut inserted: Vec<u32> = Vec::new();
                let mut new_vals: Vec<(V, V)> = Vec::new();
                for &(_, base_i, val_i) in &entries {
                    let cloned = self.wc_clone_lane0_expr(val_i, b, &tree, &def_blk, &mut clone_map, &mut inserted);
                    new_vals.push((base_i, cloned));
                }

                if let Some(insert_idx) = self.blocks[b].body.iter().position(|&id| id == entries[0].0) {
                    let tail = self.blocks[b].body.split_off(insert_idx);
                    self.blocks[b].body.extend(inserted);
                    self.blocks[b].body.extend(tail);
                }

                let mut to_remove: HashSet<u32> = HashSet::default();
                for (store_id, _, _) in &entries {
                    to_remove.insert(*store_id);
                }
                for (base_i, cloned_v) in new_vals {
                    if let Some(loads) = load_map.get(&base_i) {
                        for &ld in loads {
                            self.replace_uses(V::Inst(ld), cloned_v);
                            to_remove.insert(ld);
                        }
                    }
                }
                self.remove_body_insts(b, |id| to_remove.contains(&id));
                changed = true;
                break;
            }
        }
        changed
    }

    #[allow(clippy::too_many_arguments)]
    fn wc_check_lane0_pure(
        &self,
        v: V,
        use_blk: usize,
        tree: &Tree,
        def_blk: &[usize],
        memo_u: &mut HashMap<V, bool>,
        seen: &mut HashSet<u32>,
        order: &mut Vec<u32>,
        depth: u8,
    ) -> bool {
        if depth > 64 {
            return false;
        }
        if self.wc_is_cw_uniform(v, 64, memo_u) {
            return true;
        }
        let V::Inst(id) = v else { return false };
        if seen.contains(&id) {
            return true;
        }
        let b = def_blk[id as usize];
        if b == usize::MAX {
            return false;
        }
        match &self.insts[id as usize].op {
            Op::Select(cond, t_v, f_v) => {
                if self.wc_is_console_lane0(*cond) {
                    return self.wc_check_lane0_pure(*t_v, use_blk, tree, def_blk, memo_u, seen, order, depth + 1);
                }
                let (c_base, neg) = self.wc_strip_not(*cond);
                if neg && self.wc_is_console_lane0(c_base) {
                    return self.wc_check_lane0_pure(*f_v, use_blk, tree, def_blk, memo_u, seen, order, depth + 1);
                }
                if !tree.dominates(b, use_blk) {
                    return false;
                }
                let ok = self.wc_check_lane0_pure(*cond, use_blk, tree, def_blk, memo_u, seen, order, depth + 1)
                    && self.wc_check_lane0_pure(*t_v, use_blk, tree, def_blk, memo_u, seen, order, depth + 1)
                    && self.wc_check_lane0_pure(*f_v, use_blk, tree, def_blk, memo_u, seen, order, depth + 1);
                if ok {
                    seen.insert(id);
                    order.push(id);
                }
                ok
            }
            Op::Phi(inc) => {
                if inc.len() != 2 || b != use_blk {
                    return false;
                }
                let (v0, p0) = inc[0];
                let (v1, p1) = inc[1];
                let check_diamond = |then_b: usize, entry_b: usize, then_v: V| -> Option<V> {
                    if tree.preds[then_b].len() != 1 || tree.preds[then_b][0] != entry_b {
                        return None;
                    }
                    let Some(Term::CondBr(cond, t_dst, f_dst)) = self.blocks[entry_b].term else {
                        return None;
                    };
                    let (c_base, neg) = self.wc_strip_not(cond);
                    let Some(("waveAnyTrue", [_, arg])) = self.wc_call_info(c_base) else {
                        return None;
                    };
                    if !self.wc_is_console_lane0(*arg) {
                        return None;
                    }
                    let taken_when_lane0 = if neg { f_dst } else { t_dst };
                    if taken_when_lane0 != then_b {
                        return None;
                    }
                    let effects = self.effects();
                    for &ti in &self.blocks[then_b].body {
                        let eff = self.wc_mem_effect(ti, &effects);
                        if eff.lds_write
                            || eff.lds_read
                            || eff.lds_atomic
                            || eff.uav_write
                            || eff.uav_atomic
                            || eff.rov
                            || self.barrier_mode(ti).is_some()
                        {
                            return None;
                        }
                    }
                    Some(then_v)
                };
                let then_v = check_diamond(p0, p1, v0).or_else(|| check_diamond(p1, p0, v1));
                let Some(tv) = then_v else { return false };
                self.wc_check_lane0_pure(tv, use_blk, tree, def_blk, memo_u, seen, order, depth + 1)
            }
            Op::Bin(_, x, y, _) | Op::Cmp(_, x, y) => {
                let ok = self.wc_check_lane0_pure(*x, use_blk, tree, def_blk, memo_u, seen, order, depth + 1)
                    && self.wc_check_lane0_pure(*y, use_blk, tree, def_blk, memo_u, seen, order, depth + 1);
                if ok {
                    seen.insert(id);
                    order.push(id);
                }
                ok
            }
            Op::Cast(_, x) | Op::Extract(x, _) => {
                let ok = self.wc_check_lane0_pure(*x, use_blk, tree, def_blk, memo_u, seen, order, depth + 1);
                if ok {
                    seen.insert(id);
                    order.push(id);
                }
                ok
            }
            Op::Call(f, args) => {
                let name = self.wc_dx_name(*f);
                let allowed = name == "createHandleFromHeap"
                    || name == "createHandleFromBinding"
                    || name == "annotateHandle"
                    || name.starts_with("binary.")
                    || name.starts_with("unary.")
                    || name.starts_with("unaryBits.")
                    || name.starts_with("tertiary.")
                    || name.starts_with("rawBufferLoad.")
                    || name.starts_with("bufferLoad.")
                    || name.starts_with("textureLoad.")
                    || name.starts_with("cbufferLoadLegacy.");
                if !allowed {
                    return false;
                }
                let ok = args
                    .iter()
                    .skip(1)
                    .all(|&a| self.wc_check_lane0_pure(a, use_blk, tree, def_blk, memo_u, seen, order, depth + 1));
                if ok {
                    seen.insert(id);
                    order.push(id);
                }
                ok
            }
            _ => false,
        }
    }

    fn wc_clone_lane0_expr(
        &mut self,
        v: V,
        use_blk: usize,
        tree: &Tree,
        def_blk: &[usize],
        clone_map: &mut HashMap<V, V>,
        inserted: &mut Vec<u32>,
    ) -> V {
        if let Some(&mapped) = clone_map.get(&v) {
            return mapped;
        }
        let V::Inst(id) = v else { return v };
        // If `v` is already CW-uniform and strictly dominates `use_blk`, reuse it directly without cloning!
        let mut memo_u: HashMap<V, bool> = HashMap::default();
        let b = def_blk.get(id as usize).copied().unwrap_or(usize::MAX);
        if b != usize::MAX && b != use_blk && tree.dominates(b, use_blk) && self.wc_is_cw_uniform(v, 64, &mut memo_u) {
            clone_map.insert(v, v);
            return v;
        }
        let inst = self.insts[id as usize].clone();
        let res = match inst.op {
            Op::Select(cond, t_v, f_v) => {
                if self.wc_is_console_lane0(cond) {
                    let r = self.wc_clone_lane0_expr(t_v, use_blk, tree, def_blk, clone_map, inserted);
                    clone_map.insert(v, r);
                    return r;
                }
                let (c_base, neg) = self.wc_strip_not(cond);
                if neg && self.wc_is_console_lane0(c_base) {
                    let r = self.wc_clone_lane0_expr(f_v, use_blk, tree, def_blk, clone_map, inserted);
                    clone_map.insert(v, r);
                    return r;
                }
                let nc = self.wc_clone_lane0_expr(cond, use_blk, tree, def_blk, clone_map, inserted);
                let nt = self.wc_clone_lane0_expr(t_v, use_blk, tree, def_blk, clone_map, inserted);
                let nf = self.wc_clone_lane0_expr(f_v, use_blk, tree, def_blk, clone_map, inserted);
                let nid = self.insts.len() as u32;
                self.insts.push(Inst { ty: inst.ty, op: Op::Select(nc, nt, nf) });
                inserted.push(nid);
                V::Inst(nid)
            }
            Op::Phi(inc) => {
                let (v0, p0) = inc[0];
                let (v1, p1) = inc[1];
                let then_v = if tree.preds[p0].len() == 1 && tree.preds[p0][0] == p1 {
                    v0
                } else {
                    v1
                };
                let r = self.wc_clone_lane0_expr(then_v, use_blk, tree, def_blk, clone_map, inserted);
                clone_map.insert(v, r);
                return r;
            }
            Op::Bin(op, a, b_op, fl) => {
                let na = self.wc_clone_lane0_expr(a, use_blk, tree, def_blk, clone_map, inserted);
                let nb = self.wc_clone_lane0_expr(b_op, use_blk, tree, def_blk, clone_map, inserted);
                let nid = self.insts.len() as u32;
                self.insts.push(Inst { ty: inst.ty, op: Op::Bin(op, na, nb, fl) });
                inserted.push(nid);
                V::Inst(nid)
            }
            Op::Cmp(p, a, b_op) => {
                let na = self.wc_clone_lane0_expr(a, use_blk, tree, def_blk, clone_map, inserted);
                let nb = self.wc_clone_lane0_expr(b_op, use_blk, tree, def_blk, clone_map, inserted);
                let nid = self.insts.len() as u32;
                self.insts.push(Inst { ty: inst.ty, op: Op::Cmp(p, na, nb) });
                inserted.push(nid);
                V::Inst(nid)
            }
            Op::Cast(c, a) => {
                let na = self.wc_clone_lane0_expr(a, use_blk, tree, def_blk, clone_map, inserted);
                let nid = self.insts.len() as u32;
                self.insts.push(Inst { ty: inst.ty, op: Op::Cast(c, na) });
                inserted.push(nid);
                V::Inst(nid)
            }
            Op::Extract(a, idx) => {
                let na = self.wc_clone_lane0_expr(a, use_blk, tree, def_blk, clone_map, inserted);
                let nid = self.insts.len() as u32;
                self.insts.push(Inst { ty: inst.ty, op: Op::Extract(na, idx) });
                inserted.push(nid);
                V::Inst(nid)
            }
            Op::Call(f, args) => {
                let mut nargs = Vec::with_capacity(args.len());
                for (k, a) in args.into_iter().enumerate() {
                    if k == 0 {
                        nargs.push(a);
                    } else {
                        nargs.push(self.wc_clone_lane0_expr(a, use_blk, tree, def_blk, clone_map, inserted));
                    }
                }
                let nid = self.insts.len() as u32;
                self.insts.push(Inst { ty: inst.ty, op: Op::Call(f, nargs) });
                inserted.push(nid);
                V::Inst(nid)
            }
            _ => v,
        };
        clone_map.insert(v, res);
        res
    }

    // ---------------------------------------------------------------------
    // Pass 2: Monotonic Lane-0 Dominator & Single-Thread `Wave64AnyTrue`
    // ---------------------------------------------------------------------

    fn simplify_monotonic_wave64_any_true(&mut self, ctx: &OptContext) -> bool {
        let LdsState::Valid { global: lds_global, .. } = self.resolve_lds_state() else {
            return false;
        };
        let group_size = ctx.threads.map_or(0, |t| t[0] * t[1] * t[2]);
        if group_size < 64 {
            return false;
        }
        let exchanges = self.wc_find_half_exchanges(lds_global, group_size);
        let mut changed = false;

        for ex in exchanges {
            let HalfExchangeKind::WaveAnyTrue(cond) = ex.kind else {
                continue;
            };
            if !ex.is_console_wave_pair {
                continue;
            }
            let Some(or_inst) = ex.or_inst else { continue };
            let uses = self.wc_use_counts();
            if uses[ex.lo_load as usize] != 1 {
                continue;
            }
            let Some(hi_load) = ex.hi_load else { continue };
            if uses[hi_load as usize] != 1 {
                continue;
            }

            // Case 2A: exact single-thread predicate `tid == C` -> `(tid >> 6) == (C >> 6)`.
            if let Some(t0) = self.wc_single_thread_pred(cond, true) {
                let Some(tid_v) = self.wc_find_dominating_tid(ex.block) else {
                    continue;
                };
                let Some(ins_pos) = self.blocks[ex.block].body.iter().position(|&id| id == ex.store_insts[0]) else {
                    continue;
                };
                let i32t = self.int(32);
                let i1t = self.int(1);
                let k6 = self.i32(6);
                let kw = self.i32(t0 >> 6);
                let wave_id = self.wc_insert_inst(ex.block, ins_pos, i32t, Op::Bin(Bin::LShr, tid_v, k6, 0));
                let eq = self.wc_insert_inst(ex.block, ins_pos + 1, i1t, Op::Cmp(pred::EQ, wave_id, kw));
                let z = self.wc_insert_inst(ex.block, ins_pos + 2, i32t, Op::Cast(Cast::ZExt, eq));
                self.replace_uses(V::Inst(or_inst), z);
                if let Some(ne) = ex.ne_inst {
                    self.replace_uses(V::Inst(ne), eq);
                }
                self.wc_remove_exchange(&ex);
                changed = true;
                continue;
            }

            // Case 2B: conjunction of monotonic non-wrapping upper bounds minimized at lane 0.
            let mut terms: Vec<(V, bool)> = Vec::new();
            self.wc_collect_conjuncts(cond, false, &mut terms, 0);
            if terms.is_empty() {
                continue;
            }
            let mut memo_u: HashMap<V, bool> = HashMap::default();
            let mut analyzed: Vec<MonotonicTerm> = Vec::new();
            let mut all_ok = true;
            for &(tv, tneg) in &terms {
                if let Some(mt) = self.wc_analyze_monotonic_term(tv, tneg, &mut memo_u) {
                    analyzed.push(mt);
                } else {
                    all_ok = false;
                    break;
                }
            }
            if !all_ok || analyzed.is_empty() {
                continue;
            }

            let needs_tid = analyzed
                .iter()
                .any(|mt| matches!(mt, MonotonicTerm::UpperBound { wave_shift: Some(_), .. }));
            let tid_v = if needs_tid {
                match self.wc_find_dominating_tid(ex.block) {
                    Some(t) => Some(t),
                    None => continue,
                }
            } else {
                None
            };

            let Some(mut ins_pos) = self.blocks[ex.block].body.iter().position(|&id| id == ex.store_insts[0]) else {
                continue;
            };
            let i32t = self.int(32);
            let i1t = self.int(1);
            let f32t = self.float();
            let mut acc: Option<V> = None;
            for mt in analyzed {
                let term_v = match mt {
                    MonotonicTerm::Uniform(u) => u,
                    MonotonicTerm::AlwaysTrueAtLane0 => continue,
                    MonotonicTerm::UpperBound { base, wave_shift, bound, is_float } => {
                        let min_x = if let Some((s, m)) = wave_shift {
                            let k6 = self.i32(6);
                            let w = self.wc_insert_inst(ex.block, ins_pos, i32t, Op::Bin(Bin::LShr, tid_v.unwrap(), k6, 0));
                            ins_pos += 1;
                            let shifted = if s < 6 {
                                let ks = self.i32(6 - s);
                                let sh = self.wc_insert_inst(ex.block, ins_pos, i32t, Op::Bin(Bin::Shl, w, ks, 0));
                                ins_pos += 1;
                                sh
                            } else {
                                w
                            };
                            let masked = if let Some(mask_val) = m {
                                let km = self.i32(mask_val);
                                let ma = self.wc_insert_inst(ex.block, ins_pos, i32t, Op::Bin(Bin::And, shifted, km, 0));
                                ins_pos += 1;
                                ma
                            } else {
                                shifted
                            };
                            let sum = self.wc_insert_inst(ex.block, ins_pos, i32t, Op::Bin(Bin::Add, base, masked, 0));
                            ins_pos += 1;
                            sum
                        } else {
                            base
                        };
                        if is_float {
                            let fx = self.wc_insert_inst(ex.block, ins_pos, f32t, Op::Cast(Cast::UiToFp, min_x));
                            ins_pos += 1;
                            let c = self.wc_insert_inst(ex.block, ins_pos, i1t, Op::Cmp(pred::OGT, bound, fx));
                            ins_pos += 1;
                            c
                        } else {
                            let c = self.wc_insert_inst(ex.block, ins_pos, i1t, Op::Cmp(pred::IULT, min_x, bound));
                            ins_pos += 1;
                            c
                        }
                    }
                };
                acc = Some(match acc {
                    None => term_v,
                    Some(prev) => {
                        let a = self.wc_insert_inst(ex.block, ins_pos, i1t, Op::Bin(Bin::And, prev, term_v, 0));
                        ins_pos += 1;
                        a
                    }
                });
            }
            let res_bool = acc.unwrap_or_else(|| self.bool(true));
            let z = self.wc_insert_inst(ex.block, ins_pos, i32t, Op::Cast(Cast::ZExt, res_bool));
            self.replace_uses(V::Inst(or_inst), z);
            if let Some(ne) = ex.ne_inst {
                self.replace_uses(V::Inst(ne), res_bool);
            }
            self.wc_remove_exchange(&ex);
            changed = true;
        }
        changed
    }

    fn wc_find_dominating_tid(&self, blk: usize) -> Option<V> {
        let tree = self.dominator_tree();
        let mut cur = blk;
        loop {
            for &id in &self.blocks[cur].body {
                if matches!(self.wc_call_info(V::Inst(id)), Some(("flattenedThreadIdInGroup.i32", _))) {
                    return Some(V::Inst(id));
                }
            }
            if cur == 0 {
                return None;
            }
            let next = tree.idom[cur];
            if next == cur || next == usize::MAX {
                return None;
            }
            cur = next;
        }
    }

    /// Collects conjuncts `(v, negated)` whose logical AND equals `(root ^ init_neg)`.
    fn wc_collect_conjuncts(&self, v: V, init_neg: bool, out: &mut Vec<(V, bool)>, depth: u8) {
        if depth > 16 {
            out.push((v, init_neg));
            return;
        }
        let (base, strip_neg) = self.wc_strip_not(v);
        let neg = init_neg ^ strip_neg;
        if let V::Inst(i) = base {
            match &self.insts[i as usize].op {
                Op::Bin(Bin::And, a, b, _) if !neg => {
                    self.wc_collect_conjuncts(*a, false, out, depth + 1);
                    self.wc_collect_conjuncts(*b, false, out, depth + 1);
                    return;
                }
                Op::Bin(Bin::Or, a, b, _) if neg => {
                    // De Morgan: `!(a || b)` == `(!a) && (!b)`
                    self.wc_collect_conjuncts(*a, true, out, depth + 1);
                    self.wc_collect_conjuncts(*b, true, out, depth + 1);
                    return;
                }
                Op::Select(c, t_v, f_v) if neg => {
                    // `!select(c, t, true)` == `c && !t`
                    if self.int_k(*f_v) == Some((1, 1)) {
                        self.wc_collect_conjuncts(*c, false, out, depth + 1);
                        self.wc_collect_conjuncts(*t_v, true, out, depth + 1);
                        return;
                    }
                    // `!select(c, true, f)` == `!c && !f`
                    if self.int_k(*t_v) == Some((1, 1)) {
                        self.wc_collect_conjuncts(*c, true, out, depth + 1);
                        self.wc_collect_conjuncts(*f_v, true, out, depth + 1);
                        return;
                    }
                }
                Op::Select(c, t_v, f_v) if !neg => {
                    // `select(c, t, false)` == `c && t`
                    if self.int_k(*f_v) == Some((1, 0)) {
                        self.wc_collect_conjuncts(*c, false, out, depth + 1);
                        self.wc_collect_conjuncts(*t_v, false, out, depth + 1);
                        return;
                    }
                    // `select(c, false, f)` == `!c && f`
                    if self.int_k(*t_v) == Some((1, 0)) {
                        self.wc_collect_conjuncts(*c, true, out, depth + 1);
                        self.wc_collect_conjuncts(*f_v, false, out, depth + 1);
                        return;
                    }
                }
                _ => {}
            }
        }
        out.push((base, neg));
    }

    fn wc_analyze_monotonic_term(&self, base: V, neg: bool, memo_u: &mut HashMap<V, bool>) -> Option<MonotonicTerm> {
        if !neg && self.wc_is_cw_uniform(base, 64, memo_u) {
            return Some(MonotonicTerm::Uniform(base));
        }
        let V::Inst(i) = base else { return None };
        let Op::Cmp(p, a, b) = self.insts[i as usize].op else {
            return None;
        };
        let eff_p = if neg { self.wc_invert_int_pred(p)? } else { p };
        self.wc_analyze_cmp_term(eff_p, a, b, memo_u)
    }

    fn wc_invert_int_pred(&self, p: u8) -> Option<u8> {
        match p {
            pred::IULT => Some(pred::IUGE),
            pred::IULE => Some(pred::IUGT),
            pred::IUGT => Some(pred::IULE),
            pred::IUGE => Some(pred::IULT),
            pred::EQ => Some(pred::NE),
            pred::NE => Some(pred::EQ),
            _ => None,
        }
    }

    fn wc_analyze_cmp_term(&self, p: u8, a: V, b: V, memo_u: &mut HashMap<V, bool>) -> Option<MonotonicTerm> {
        let (expr, bound, is_float) = match p {
            pred::IULT => (a, b, false),
            pred::IUGT => (b, a, false),
            pred::OLT => (a, b, true),
            pred::OGT => (b, a, true),
            _ => return None,
        };
        if !self.wc_is_cw_uniform(bound, 64, memo_u) {
            return None;
        }
        if !is_float
            && let Some((32, c)) = self.int_k(bound)
            && c >= 1
            && (self.wc_is_console_lane(expr) || self.wc_is_tid(expr))
        {
            return Some(MonotonicTerm::AlwaysTrueAtLane0);
        }
        let int_expr = if is_float {
            let V::Inst(ei) = expr else { return None };
            let Op::Cast(Cast::UiToFp, inner) = self.insts[ei as usize].op else {
                return None;
            };
            inner
        } else {
            expr
        };
        let (base, wave_shift) = self.wc_decompose_aligned_lane_sum(int_expr, memo_u)?;
        Some(MonotonicTerm::UpperBound { base, wave_shift, bound, is_float })
    }

    fn wc_decompose_aligned_lane_sum(
        &self,
        v: V,
        memo_u: &mut HashMap<V, bool>,
    ) -> Option<(V, Option<(u32, Option<u32>)>)> {
        let V::Inst(i) = v else { return None };
        let (a, b) = match &self.insts[i as usize].op {
            Op::Bin(Bin::Add | Bin::Or, a, b, _) => (*a, *b),
            _ => return None,
        };
        let (base, off) = if self.wc_is_cw_uniform(a, 64, memo_u) {
            (a, b)
        } else if self.wc_is_cw_uniform(b, 64, memo_u) {
            (b, a)
        } else {
            return None;
        };
        let zbits = self.wc_known_trailing_zeros(base);
        if zbits == 0 {
            return None;
        }
        let align_cap = 1u64 << zbits.min(31);
        let (max_total, wave_shift) = self.wc_lane_offset_info(off)?;
        if max_total >= align_cap {
            return None;
        }
        Some((base, wave_shift))
    }

    fn wc_known_trailing_zeros(&self, v: V) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return if k == 0 { 32 } else { (k as u32).trailing_zeros() };
        }
        let V::Inst(i) = v else { return 0 };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Shl, _, b, _) => self.int_k(*b).map_or(0, |(_, k)| (k as u32).min(31)),
            Op::Bin(Bin::And, a, b, _) => {
                self.wc_known_trailing_zeros(*a).max(self.wc_known_trailing_zeros(*b))
            }
            Op::Select(_, t, f) => self.wc_known_trailing_zeros(*t).min(self.wc_known_trailing_zeros(*f)),
            _ => 0,
        }
    }

    fn wc_lane_offset_info(&self, v: V) -> Option<(u64, Option<(u32, Option<u32>)>)> {
        let V::Inst(i) = v else { return None };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b, _) => {
                let (src, m) = match (self.int_k(*a), self.int_k(*b)) {
                    (_, Some((32, m))) => (*a, m as u32),
                    (Some((32, m)), _) => (*b, m as u32),
                    _ => return None,
                };
                if matches!(self.wc_call_info(src), Some(("waveGetLaneIndex", _))) && m <= 31 {
                    return Some((u64::from(m), None));
                }
                if self.wc_is_console_lane(src) && m <= 63 {
                    return Some((u64::from(m), None));
                }
                if self.wc_is_tid(src) && m <= 63 {
                    return Some((u64::from(m), None));
                }
                if let V::Inst(si) = src
                    && let Op::Bin(Bin::LShr, sa, sb, _) = &self.insts[si as usize].op
                    && let Some((32, s)) = self.int_k(*sb)
                    && (1..6).contains(&s)
                {
                    let s = s as u32;
                    if self.wc_is_console_lane(*sa) {
                        return Some((u64::from(m.min(63 >> s)), None));
                    }
                    if self.wc_is_tid(*sa) && (m & (m + 1)) == 0 {
                        return Some((u64::from(m), Some((s, Some(m)))));
                    }
                }
                None
            }
            Op::Bin(Bin::LShr, a, b, _) => {
                let (_, s) = self.int_k(*b)?;
                if (1..6).contains(&s) && self.wc_is_console_lane(*a) {
                    return Some((u64::from(63u32 >> (s as u32)), None));
                }
                None
            }
            _ => None,
        }
    }

    // ---------------------------------------------------------------------
    // Pass 3: Idempotent Epilogue Store/Atomic Wave-Elect (191ecaed L12685 & L12736)
    // ---------------------------------------------------------------------

    fn lower_idempotent_epilogue_elect(&mut self, ctx: &OptContext) -> bool {
        let LdsState::Valid { global: lds_global, .. } = self.resolve_lds_state() else {
            return false;
        };
        let group_size = ctx.threads.map_or(0, |t| t[0] * t[1] * t[2]);
        if group_size < 64 {
            return false;
        }
        let exchanges = self.wc_find_half_exchanges(lds_global, group_size);
        let def_blk = self.wc_def_blocks();
        let mut changed = false;

        let mut by_blk: HashMap<usize, Vec<HalfExchange>> = HashMap::default();
        for ex in exchanges {
            if matches!(ex.kind, HalfExchangeKind::WaveBallot(_)) && ex.is_console_wave_pair {
                by_blk.entry(ex.block).or_default().push(ex);
            }
        }

        let n_blocks = self.blocks.len();
        for b_check in 0..n_blocks {
            let Some(Term::CondBr(any_cond, b_elect, b_ret1)) = self.blocks[b_check].term else {
                continue;
            };
            if !self.wc_is_trivial_ret(b_ret1) {
                continue;
            }
            let Some((ex1, cond_any)) = self.wc_match_ballot_any(any_cond, &by_blk, &def_blk) else {
                continue;
            };
            let Some(elect_exs) = by_blk.get(&b_elect) else { continue };
            if elect_exs.len() != 1 {
                continue;
            }
            let ex2 = elect_exs[0].clone();
            let HalfExchangeKind::WaveBallot(cond_act) = ex2.kind else { continue };
            if !self.wc_implies(cond_any, cond_act) && !self.mask_implies(cond_any, cond_act) {
                continue;
            }
            let Some(Term::CondBr(_, b_ret2, b_body)) = self.blocks[b_elect].term else {
                continue;
            };
            if !self.wc_is_trivial_ret(b_ret2) {
                continue;
            }
            let Some(eq_lane_inst) = self.wc_find_firstbit_eq_lane(b_elect, ex2.lo_load, ex2.hi_load) else {
                continue;
            };
            if !self.wc_verify_idempotent_epilogue_body(b_body, b_ret1) {
                continue;
            }

            let i1t = self.int(1);
            let i32t = self.int(32);
            let Some(pos1) = self.blocks[ex1.block].body.iter().position(|&id| id == ex1.store_insts[0]) else {
                continue;
            };
            let f_any = self.wc_dx_func("waveAnyTrue", Attr::NoUnwind, i1t, &[i1t]);
            let op_any = self.i32(113);
            let host_any = self.wc_insert_inst(ex1.block, pos1, i1t, Op::Call(f_any, vec![op_any, cond_any]));
            self.replace_uses(any_cond, host_any);
            self.wc_remove_exchange(&ex1);

            let Some(pos2) = self.blocks[b_elect].body.iter().position(|&id| id == ex2.store_insts[0]) else {
                continue;
            };
            let Some(ballot_x) = self.wc_find_ballot_extract(&ex2) else { continue };
            let f_fbl = self.wc_dx_func("unaryBits.i32", Attr::ReadNone, i32t, &[i32t]);
            let op_fbl = self.i32(32);
            let f_lane = self.wc_dx_func("waveGetLaneIndex", Attr::ReadOnly, i32t, &[]);
            let op_lane = self.i32(111);
            let host_fbl = self.wc_insert_inst(b_elect, pos2, i32t, Op::Call(f_fbl, vec![op_fbl, ballot_x]));
            let host_lane = self.wc_insert_inst(b_elect, pos2 + 1, i32t, Op::Call(f_lane, vec![op_lane]));
            let host_eq = self.wc_insert_inst(b_elect, pos2 + 2, i1t, Op::Cmp(pred::EQ, host_fbl, host_lane));
            self.replace_uses(V::Inst(eq_lane_inst), host_eq);
            self.wc_remove_exchange(&ex2);
            changed = true;
        }
        changed
    }

    fn wc_is_trivial_ret(&self, blk: usize) -> bool {
        self.blocks[blk].phis.is_empty()
            && self.blocks[blk].body.is_empty()
            && matches!(self.blocks[blk].term, Some(Term::Ret))
    }

    pub(super) fn wc_implies(&self, a: V, b: V) -> bool {
        if a == b {
            return true;
        }
        if let V::Inst(i) = a
            && let Op::Bin(Bin::And, x, y, _) = self.insts[i as usize].op
        {
            return self.wc_implies(x, b) || self.wc_implies(y, b);
        }
        false
    }

    fn wc_match_ballot_any(
        &self,
        any_cond: V,
        by_blk: &HashMap<usize, Vec<HalfExchange>>,
        def_blk: &[usize],
    ) -> Option<(HalfExchange, V)> {
        let V::Inst(ci) = any_cond else { return None };
        let Op::Cmp(pred::NE, lhs, rhs) = &self.insts[ci as usize].op else {
            return None;
        };
        let sum_v = if self.int_k(*rhs) == Some((32, 0)) {
            *lhs
        } else if self.int_k(*lhs) == Some((32, 0)) {
            *rhs
        } else {
            return None;
        };
        let V::Inst(si) = sum_v else { return None };
        let (lo_cand, hi_cand) = match &self.insts[si as usize].op {
            Op::Bin(Bin::Add, a, b, _) => {
                let cb = |x: V| -> Option<u32> {
                    let ("unaryBits.i32", [op, V::Inst(arg)]) = self.wc_call_info(x)? else {
                        return None;
                    };
                    (self.int_k(*op) == Some((32, 31))).then_some(*arg)
                };
                (cb(*a)?, cb(*b)?)
            }
            Op::Bin(Bin::Or, V::Inst(a), V::Inst(b), _) => (*a, *b),
            _ => return None,
        };
        let b = def_blk[lo_cand as usize];
        let exs = by_blk.get(&b)?;
        let uses = self.wc_use_counts();
        for ex in exs {
            if (ex.lo_load == lo_cand && ex.hi_load == Some(hi_cand))
                || (ex.lo_load == hi_cand && ex.hi_load == Some(lo_cand))
            {
                if let HalfExchangeKind::WaveBallot(c) = ex.kind
                    && uses[ex.lo_load as usize] == 1
                    && uses[ex.hi_load? as usize] == 1
                {
                    return Some((ex.clone(), c));
                }
            }
        }
        None
    }

    fn wc_find_firstbit_eq_lane(&self, blk: usize, lo_load: u32, hi_load: Option<u32>) -> Option<u32> {
        let hi_load = hi_load?;
        let mut fbl_lo = None;
        let mut fbl_hi = None;
        for &id in &self.blocks[blk].body {
            if let Some(("unaryBits.i32", [op, arg])) = self.wc_call_info(V::Inst(id))
                && self.int_k(*op) == Some((32, 32))
            {
                if *arg == V::Inst(lo_load) {
                    fbl_lo = Some(id);
                } else if *arg == V::Inst(hi_load) {
                    fbl_hi = Some(id);
                }
            }
        }
        let (fbl_lo, _fbl_hi) = (fbl_lo?, fbl_hi?);
        let mut first64 = None;
        for &id in &self.blocks[blk].body {
            if let Op::Select(_, t_v, _) = self.insts[id as usize].op
                && t_v == V::Inst(fbl_lo)
            {
                first64 = Some(id);
            }
        }
        let first64 = first64?;
        for &id in &self.blocks[blk].body {
            if let Op::Cmp(pred::EQ, a, b) = self.insts[id as usize].op
                && (a == V::Inst(first64) || b == V::Inst(first64))
            {
                return Some(id);
            }
        }
        None
    }

    fn wc_find_ballot_extract(&self, ex: &HalfExchange) -> Option<V> {
        let st_id = *ex.store_insts.last()?;
        let Op::Store(_, val) = self.insts[st_id as usize].op else {
            return None;
        };
        Some(val)
    }

    fn wc_verify_idempotent_epilogue_body(&self, b_body: usize, b_ret: usize) -> bool {
        let mut region = Vec::new();
        let mut work = vec![b_body];
        let mut seen = HashSet::default();
        while let Some(b) = work.pop() {
            if b == b_ret || !seen.insert(b) {
                continue;
            }
            if region.len() >= 4 {
                return false;
            }
            region.push(b);
            match self.blocks[b].term {
                Some(Term::Br(t)) => work.push(t),
                Some(Term::CondBr(_, t, f)) => {
                    work.push(t);
                    work.push(f);
                }
                Some(Term::Ret) => {}
                None => return false,
            }
        }
        let effects = self.effects();
        let uses = self.wc_use_counts();
        let mut memo_u: HashMap<V, bool> = HashMap::default();
        let mut saw_write = false;
        for &b in &region {
            for &id in &self.blocks[b].body {
                if self.barrier_mode(id).is_some() {
                    return false;
                }
                let eff = self.wc_mem_effect(id, &effects);
                if eff.lds_write || eff.lds_atomic || eff.rov {
                    return false;
                }
                if eff.uav_atomic {
                    let Some((name, args)) = self.wc_call_info(V::Inst(id)) else {
                        return false;
                    };
                    if !name.starts_with("atomicBinOp.") {
                        return false;
                    }
                    if uses[id as usize] != 0 {
                        return false;
                    }
                    let Some((_, aop)) = args.get(2).and_then(|&v| self.int_k(v)) else {
                        return false;
                    };
                    if !matches!(aop, 1 | 2 | 4 | 5 | 6 | 7) {
                        return false;
                    }
                    if !args.iter().skip(1).all(|&a| {
                        matches!(a, V::Const(_)) || self.wc_is_cw_uniform(a, 64, &mut memo_u)
                    }) {
                        return false;
                    }
                    saw_write = true;
                } else if eff.uav_write {
                    let Some((name, args)) = self.wc_call_info(V::Inst(id)) else {
                        return false;
                    };
                    if name != "bufferStore.f32" && name != "bufferStore.i32" && name != "rawBufferStore.i32" {
                        return false;
                    }
                    if args.len() < 9 {
                        return false;
                    }
                    let store_handle = args[1];
                    let store_coord = args[2];
                    let store_coord1 = args[3];
                    let store_mask = args[8];
                    for (ob, oblk) in self.blocks.iter().enumerate() {
                        if seen.contains(&ob) {
                            continue;
                        }
                        for &oid in &oblk.body {
                            if let Some((oname, _)) = self.wc_call_info(V::Inst(oid))
                                && oname == name
                            {
                                return false;
                            }
                        }
                    }
                    if !self.wc_is_cw_uniform(store_handle, 64, &mut memo_u) {
                        return false;
                    }
                    let coord_unwrapped = self.wc_unwrap_elect_select(store_coord);
                    if !self.wc_is_cw_uniform(coord_unwrapped, 64, &mut memo_u) {
                        return false;
                    }
                    if !matches!(store_coord1, V::Const(_))
                        && !self.wc_is_cw_uniform(self.wc_unwrap_elect_select(store_coord1), 64, &mut memo_u)
                    {
                        return false;
                    }
                    let Some((_, mask_bits)) = self.int_k(store_mask) else {
                        return false;
                    };
                    let val0_rmw = self.wc_idempotent_rmw_core(args[4], store_handle, store_coord, store_coord1, 0);
                    for ch in 0..4usize {
                        let v_ch = args[4 + ch];
                        if (mask_bits & (1u64 << ch)) == 0 {
                            if !matches!(v_ch, V::Const(_)) && !self.wc_is_cw_uniform(v_ch, 64, &mut memo_u) {
                                return false;
                            }
                            continue;
                        }
                        let ok = self.wc_is_cw_uniform(v_ch, 64, &mut memo_u)
                            || self.wc_idempotent_rmw_core(v_ch, store_handle, store_coord, store_coord1, ch as u32).is_some()
                            || (ch > 0
                                && val0_rmw.is_some()
                                && self.wc_idempotent_rmw_core(v_ch, store_handle, store_coord, store_coord1, 0) == val0_rmw);
                        if !ok {
                            return false;
                        }
                    }
                    saw_write = true;
                }
            }
        }
        saw_write
    }

    fn wc_unwrap_elect_select(&self, mut v: V) -> V {
        for _ in 0..4 {
            let V::Inst(i) = v else { break };
            match &self.insts[i as usize].op {
                Op::Select(_, t_v, _) => v = *t_v,
                Op::Call(f, args)
                    if self.wc_dx_name(*f) == "binary.i32"
                        && args.first().and_then(|&a| self.int_k(a)) == Some((32, 40)) =>
                {
                    let inner = self.wc_unwrap_elect_select(args[1]);
                    if inner != args[1] {
                        return inner;
                    }
                    break;
                }
                _ => break,
            }
        }
        v
    }

    fn wc_idempotent_rmw_core(&self, mut v: V, handle: V, coord: V, coord1: V, chan: u32) -> Option<V> {
        for _ in 0..4 {
            let V::Inst(i) = v else { return None };
            match &self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, inner) | Op::Select(_, inner, _) => v = *inner,
                _ => break,
            }
        }
        let V::Inst(bi) = v else { return None };
        let Op::Bin(Bin::Or | Bin::And, a, b, _) = &self.insts[bi as usize].op else {
            return None;
        };
        let loaded = if self.int_k(*b).is_some() {
            *a
        } else if self.int_k(*a).is_some() {
            *b
        } else {
            return None;
        };
        let mut cur = loaded;
        let mut saw_extract = false;
        for _ in 0..3 {
            let V::Inst(ci) = cur else { return None };
            match &self.insts[ci as usize].op {
                Op::Cast(Cast::Bitcast, inner) => cur = *inner,
                Op::Extract(inner, idx) if *idx == chan && !saw_extract => {
                    saw_extract = true;
                    cur = *inner;
                }
                _ => break,
            }
        }
        if !saw_extract {
            return None;
        }
        matches!(
            self.wc_call_info(cur),
            Some(("bufferLoad.f32" | "bufferLoad.i32" | "rawBufferLoad.i32", args))
                if args.get(1) == Some(&handle)
                    && args.get(2) == Some(&coord)
                    && args.get(3) == Some(&coord1)
        )
        .then_some(V::Inst(bi))
    }

    // ---------------------------------------------------------------------
    // Pass 4: Single-Thread Guarded `v_readfirstlane_b32` Elision
    // ---------------------------------------------------------------------

    fn elide_single_thread_first_reads(&mut self, ctx: &OptContext) -> bool {
        let LdsState::Valid { global: lds_global, .. } = self.resolve_lds_state() else {
            return false;
        };
        let group_size = ctx.threads.map_or(0, |t| t[0] * t[1] * t[2]);
        if group_size < 64 {
            return false;
        }
        let mut changed = false;

        for b in 0..self.blocks.len() {
            let body = self.blocks[b].body.clone();
            let mut pos = 0;
            while pos < body.len() {
                let id = body[pos];
                let Some(("waveActiveBallot", [_, guard])) = self.wc_call_info(V::Inst(id)) else {
                    pos += 1;
                    continue;
                };
                let Some(t0) = self.wc_single_thread_pred(*guard, false) else {
                    pos += 1;
                    continue;
                };
                if let Some(matched) = self.wc_match_guarded_first_read(b, pos, lds_global)
                    && self.wc_only_observed_by_thread(V::Inst(matched.res_inst), t0)
                {
                    self.replace_uses(V::Inst(matched.res_inst), matched.src_val);
                    let mut rem_by_blk: HashMap<usize, HashSet<u32>> = HashMap::default();
                    for &(rb, rid) in &matched.remove_insts {
                        rem_by_blk.entry(rb).or_default().insert(rid);
                    }
                    for (rb, set) in rem_by_blk {
                        self.remove_body_insts(rb, |x| set.contains(&x));
                    }
                    self.wc_remove_dead_readers(matched.remove_insts.iter().map(|&(_, rid)| rid).collect());
                    changed = true;
                    break;
                }
                pos += 1;
            }
        }
        changed
    }

    fn wc_match_guarded_first_read(
        &self,
        blk: usize,
        ballot_pos: usize,
        lds_global: V,
    ) -> Option<GuardedFirstReadMatch> {
        let body = &self.blocks[blk].body;
        let mut src_val = None;
        let mut flag_store = None;
        let mut val_store = None;
        let mut bar1 = None;

        let end = (ballot_pos + 24).min(body.len());
        for &id in &body[ballot_pos + 1..end] {
            if self.barrier_mode(id) == Some(BARRIER_SYNC | BARRIER_TGSM)
                && flag_store.is_some()
                && val_store.is_some()
            {
                bar1 = Some(id);
                break;
            }
            if let Some(("waveReadLaneAt.i32", [_, v, _])) = self.wc_call_info(V::Inst(id)) {
                src_val = Some(*v);
            }
            if let Op::Store(ptr, v) = &self.insts[id as usize].op
                && self.wc_lds_gep(*ptr, lds_global).is_some()
            {
                if flag_store.is_none() {
                    if let V::Inst(vi) = *v
                        && matches!(self.insts[vi as usize].op, Op::Cast(Cast::ZExt, _))
                    {
                        flag_store = Some(id);
                    }
                } else if val_store.is_none() {
                    val_store = Some(id);
                }
            }
        }
        bar1?;
        let (src_val, flag_store, val_store) = (src_val?, flag_store?, val_store?);

        let mut cand_blocks = vec![blk];
        let mut search_queue = vec![blk];
        let mut visited = HashSet::default();
        visited.insert(blk);
        while let Some(cb) = search_queue.pop() {
            if cand_blocks.len() >= 5 {
                break;
            }
            for &s in successors(self.blocks[cb].term).iter() {
                if visited.insert(s) {
                    cand_blocks.push(s);
                    search_queue.push(s);
                }
            }
        }

        let uses = self.wc_use_counts();
        let def_blk = self.wc_def_blocks();
        for &sb in &cand_blocks {
            let sbody = &self.blocks[sb].body;
            for &sid in sbody {
                let Op::Select(V::Inst(c_lo), V::Inst(lo_v), V::Inst(inner_sel)) = self.insts[sid as usize].op else {
                    continue;
                };
                let Op::Select(V::Inst(c_hi), V::Inst(hi_v), V::Inst(lo_v2)) = self.insts[inner_sel as usize].op else {
                    continue;
                };
                if lo_v != lo_v2 {
                    continue;
                }
                let cmp_ne_zero = |cid: u32| -> Option<u32> {
                    let Op::Cmp(pred::NE, a, b) = self.insts[cid as usize].op else {
                        return None;
                    };
                    if self.int_k(b) == Some((32, 0))
                        && let V::Inst(x) = a
                    {
                        Some(x)
                    } else if self.int_k(a) == Some((32, 0))
                        && let V::Inst(x) = b
                    {
                        Some(x)
                    } else {
                        None
                    }
                };
                let (Some(lo_h), Some(hi_h)) = (cmp_ne_zero(c_lo), cmp_ne_zero(c_hi)) else {
                    continue;
                };
                let is_lds_ld = |lid: u32| -> bool {
                    matches!(self.insts[lid as usize].op, Op::Load(p) if self.wc_lds_gep(p, lds_global).is_some())
                };
                if !(is_lds_ld(lo_h) && is_lds_ld(hi_h) && is_lds_ld(lo_v) && is_lds_ld(hi_v)) {
                    continue;
                }
                if uses[lo_h as usize] != 1
                    || uses[hi_h as usize] != 1
                    || uses[lo_v as usize] != 2
                    || uses[hi_v as usize] != 1
                    || uses[c_lo as usize] != 1
                    || uses[c_hi as usize] != 1
                    || uses[inner_sel as usize] != 1
                {
                    continue;
                }
                let remove_insts = vec![
                    (blk, flag_store),
                    (blk, val_store),
                    (def_blk[lo_h as usize], lo_h),
                    (def_blk[hi_h as usize], hi_h),
                    (def_blk[lo_v as usize], lo_v),
                    (def_blk[hi_v as usize], hi_v),
                ];
                return Some(GuardedFirstReadMatch {
                    src_val,
                    res_inst: sid,
                    remove_insts,
                });
            }
        }
        None
    }

    fn wc_only_observed_by_thread(&self, root: V, t0: u32) -> bool {
        let tree = self.dominator_tree();
        let blk_guard = self.wc_compute_single_thread_blocks(&tree);

        let mut users: Vec<Vec<(usize, Option<u32>)>> = vec![Vec::new(); self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        users[u as usize].push((b, Some(id)));
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term {
                users[c as usize].push((b, None));
            }
        }

        let mut work = Vec::new();
        let mut seen = HashSet::default();
        if let V::Inst(r) = root {
            work.push(r);
            seen.insert(r);
        } else {
            return true;
        }
        while let Some(cur) = work.pop() {
            for &(ub, user_opt) in &users[cur as usize] {
                if blk_guard[ub] == Some(t0) {
                    continue;
                }
                let Some(uid) = user_opt else {
                    return false;
                };
                match &self.insts[uid as usize].op {
                    Op::Select(cond, t_v, f_v) => {
                        if *cond == V::Inst(cur) {
                            return false;
                        }
                        if *t_v == V::Inst(cur) && self.wc_single_thread_pred(*cond, false) == Some(t0) {
                            continue;
                        }
                        if *f_v == V::Inst(cur) {
                            let (cb, neg) = self.wc_strip_not(*cond);
                            if neg && self.wc_single_thread_pred(cb, false) == Some(t0) {
                                continue;
                            }
                        }
                        if seen.insert(uid) {
                            work.push(uid);
                        }
                    }
                    Op::Phi(_) | Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Extract(..) | Op::Gep(..) | Op::Load(..) => {
                        if seen.insert(uid) {
                            work.push(uid);
                        }
                    }
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                        return false;
                    }
                    Op::Call(f, _) => {
                        let name = self.wc_dx_name(*f);
                        if name.starts_with("binary.") || name.starts_with("unary.") || name.starts_with("tertiary.") {
                            if seen.insert(uid) {
                                work.push(uid);
                            }
                        } else {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    fn wc_compute_single_thread_blocks(&self, tree: &Tree) -> Vec<Option<u32>> {
        let n = self.blocks.len();
        let mut guard: Vec<Option<u32>> = vec![None; n];
        for &b in &tree.order {
            if b == 0 {
                continue;
            }
            let preds = &tree.preds[b];
            if preds.is_empty() {
                continue;
            }
            let mut common: Option<u32> = None;
            let mut ok = true;
            for &p in preds {
                let edge_t0 = guard[p].or_else(|| {
                    let Some(Term::CondBr(c, t_dst, f_dst)) = self.blocks[p].term else {
                        return None;
                    };
                    if t_dst == b && f_dst != b {
                        self.wc_single_thread_pred(c, false)
                    } else if f_dst == b && t_dst != b {
                        let (cb, neg) = self.wc_strip_not(c);
                        if neg {
                            self.wc_single_thread_pred(cb, false)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                });
                match (common, edge_t0) {
                    (_, None) => {
                        ok = false;
                        break;
                    }
                    (None, Some(t)) => common = Some(t),
                    (Some(c), Some(t)) if c == t => {}
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                guard[b] = common;
            }
        }
        guard
    }

    // ---------------------------------------------------------------------
    // Pass 5: Serial Thread-0 LDS Clear Parallelization (`eae3498e`, `b8f3f797`)
    // ---------------------------------------------------------------------

    fn parallelize_serial_lds_clears(&mut self, ctx: &OptContext) -> bool {
        let LdsState::Valid { global: lds_global, dwords: lds_dwords } = self.resolve_lds_state() else {
            return false;
        };
        let group_size = ctx.threads.map_or(0, |t| t[0] * t[1] * t[2]);
        if group_size < 32 {
            return false;
        }
        let tree = self.dominator_tree();
        let mut changed = false;

        for b_pred in 0..self.blocks.len() {
            let Some(Term::CondBr(cond, t_dst, f_dst)) = self.blocks[b_pred].term else {
                continue;
            };
            let Some(0) = self.wc_single_thread_pred(cond, true) else {
                continue;
            };
            let b_clear = t_dst;
            if tree.preds[b_clear].len() != 1 || tree.preds[b_clear][0] != b_pred {
                continue;
            }
            let Some(Term::Br(b_merge)) = self.blocks[b_clear].term else {
                continue;
            };
            if !self.blocks[b_clear].phis.is_empty() {
                continue;
            }
            let b_skip_opt = if f_dst == b_merge {
                None
            } else if tree.preds[f_dst].len() == 1
                && tree.preds[f_dst][0] == b_pred
                && self.blocks[f_dst].phis.is_empty()
                && self.blocks[f_dst].body.is_empty()
                && matches!(self.blocks[f_dst].term, Some(Term::Br(m)) if m == b_merge)
            {
                Some(f_dst)
            } else {
                continue;
            };
            let skip_pred_in_merge = b_skip_opt.unwrap_or(b_pred);
            if tree.preds[b_merge].len() != 2
                || !tree.preds[b_merge].contains(&b_clear)
                || !tree.preds[b_merge].contains(&skip_pred_in_merge)
            {
                continue;
            }

            let mut min_idx = u32::MAX;
            let mut max_idx = 0u32;
            let mut written: HashSet<u32> = HashSet::default();
            let mut const_val: Option<u32> = None;
            let mut gep_idx: HashMap<u32, u32> = HashMap::default();
            let mut clear_ok = true;
            for &id in &self.blocks[b_clear].body {
                match &self.insts[id as usize].op {
                    Op::Gep(_, ptr, idxs)
                        if *ptr == lds_global && idxs.len() == 2 && self.int_k(idxs[0]) == Some((32, 0)) =>
                    {
                        let Some((32, k)) = self.int_k(idxs[1]) else {
                            clear_ok = false;
                            break;
                        };
                        gep_idx.insert(id, k as u32);
                    }
                    Op::Store(V::Inst(gid), val) => {
                        let Some(&idx) = gep_idx.get(gid) else {
                            clear_ok = false;
                            break;
                        };
                        let eff_val = match *val {
                            V::Inst(vi) => match self.insts[vi as usize].op {
                                Op::Select(sc, tv, _) if sc == cond => tv,
                                _ => *val,
                            },
                            other => other,
                        };
                        let Some((32, cv)) = self.int_k(eff_val) else {
                            clear_ok = false;
                            break;
                        };
                        match const_val {
                            None => const_val = Some(cv as u32),
                            Some(prev) if prev == cv as u32 => {}
                            _ => {
                                clear_ok = false;
                                break;
                            }
                        }
                        min_idx = min_idx.min(idx);
                        max_idx = max_idx.max(idx);
                        written.insert(idx);
                    }
                    _ => {
                        clear_ok = false;
                        break;
                    }
                }
            }
            if !clear_ok || written.len() < 16 {
                continue;
            }
            let count = max_idx - min_idx + 1;
            if written.len() as u32 != count || max_idx >= lds_dwords {
                continue;
            }
            let const_val = const_val.unwrap();

            let effects = self.effects();
            let mut has_barrier_first = false;
            for &id in &self.blocks[b_merge].body {
                if let Some(m) = self.barrier_mode(id)
                    && (m & (BARRIER_SYNC | BARRIER_TGSM)) == (BARRIER_SYNC | BARRIER_TGSM)
                {
                    has_barrier_first = true;
                    break;
                }
                let eff = self.wc_mem_effect(id, &effects);
                if eff.lds_read || eff.lds_write || eff.lds_atomic {
                    break;
                }
            }
            if !has_barrier_first {
                continue;
            }
            let Some(tid_v) = self.wc_find_dominating_tid(b_pred) else {
                continue;
            };

            let merge_phis = std::mem::take(&mut self.blocks[b_merge].phis);
            let mut new_selects = Vec::new();
            for phi_id in merge_phis {
                let ty = self.insts[phi_id as usize].ty;
                let Op::Phi(inc) = self.insts[phi_id as usize].op.clone() else {
                    unreachable!()
                };
                let mut v_clear = None;
                let mut v_skip = None;
                for (val, pred_b) in inc {
                    if pred_b == b_clear {
                        v_clear = Some(val);
                    } else if pred_b == skip_pred_in_merge {
                        v_skip = Some(val);
                    }
                }
                let (vc, vs) = (v_clear.unwrap(), v_skip.unwrap());
                let sel_id = self.insts.len() as u32;
                self.insts.push(Inst { ty, op: Op::Select(cond, vc, vs) });
                self.replace_uses(V::Inst(phi_id), V::Inst(sel_id));
                new_selects.push(sel_id);
            }
            if !new_selects.is_empty() {
                let old_body = std::mem::take(&mut self.blocks[b_merge].body);
                self.blocks[b_merge].body = new_selects;
                self.blocks[b_merge].body.extend(old_body);
            }

            let i32t = self.int(32);
            let k_val = self.i32(const_val);
            if count <= group_size {
                let k_cnt = self.i32(count);
                let in_rng = self.cmp(b_pred, pred::IULT, tid_v, k_cnt);
                self.blocks[b_clear].body.clear();
                let store_idx = if min_idx == 0 {
                    tid_v
                } else {
                    let k_lo = self.i32(min_idx);
                    self.bin(b_clear, Bin::Add, tid_v, k_lo)
                };
                let ptr = self.element(b_clear, lds_global, store_idx);
                self.store(b_clear, ptr, k_val);
                self.terminate(b_clear, Term::Br(b_merge));
                self.terminate(b_pred, Term::CondBr(in_rng, b_clear, b_merge));
            } else {
                let k_cnt = self.i32(count);
                let k_step = self.i32(group_size);
                let init_cond = self.cmp(b_pred, pred::IULT, tid_v, k_cnt);
                self.blocks[b_clear].body.clear();
                let idx_phi = self.phi(b_clear, i32t);
                let store_idx = if min_idx == 0 {
                    idx_phi
                } else {
                    let k_lo = self.i32(min_idx);
                    self.bin(b_clear, Bin::Add, idx_phi, k_lo)
                };
                let ptr = self.element(b_clear, lds_global, store_idx);
                self.store(b_clear, ptr, k_val);
                let next_i = self.bin(b_clear, Bin::Add, idx_phi, k_step);
                let keep_going = self.cmp(b_clear, pred::IULT, next_i, k_cnt);
                self.set_phi(idx_phi, vec![(tid_v, b_pred), (next_i, b_clear)]);
                self.terminate(b_clear, Term::CondBr(keep_going, b_clear, b_merge));
                self.terminate(b_pred, Term::CondBr(init_cond, b_clear, b_merge));
            }
            changed = true;
            break;
        }
        changed
    }

    // ---------------------------------------------------------------------
    // Pass 6: Cross-Half Exchange LICM + CSE + Fusion + Zeroed-LDS Atomic Add
    // ---------------------------------------------------------------------

    fn optimize_cross_half_exchanges(&mut self, ctx: &OptContext) -> bool {
        let mut changed = false;
        let pre_6e = self.hoist_loop_invariant_ballot_exchanges(ctx)
            | self.lower_ballot_count_to_zeroed_lds_atomic(ctx);
        if pre_6e {
            changed = true;
            self.eliminate_redundant_tgsm_barriers(ctx);
        }
        changed |= self.double_buffer_loop_exchanges(ctx);
        if self.cse_same_block_exchanges(ctx) {
            changed = true;
            self.eliminate_redundant_tgsm_barriers(ctx);
        }
        changed |= self.fuse_same_block_independent_exchanges(ctx);
        changed
    }

    fn hoist_loop_invariant_ballot_exchanges(&mut self, ctx: &OptContext) -> bool {
        let LdsState::Valid { global: lds_global, dwords: lds_dwords } = self.resolve_lds_state() else {
            return false;
        };
        let group_size = ctx.threads.map_or(0, |t| t[0] * t[1] * t[2]);
        if group_size < 64 || !group_size.is_multiple_of(64) {
            return false;
        }
        let tree = self.dominator_tree();
        let def_blk = self.wc_def_blocks();
        let exchanges = self.wc_find_half_exchanges(lds_global, group_size);
        let mut changed = false;

        for ex in exchanges {
            let HalfExchangeKind::WaveBallot(cond) = ex.kind else {
                continue;
            };
            if !ex.is_console_wave_pair || ex.trailing_bar.is_some() {
                continue;
            }
            let Some(hi_load) = ex.hi_load else { continue };
            let h = ex.block;
            let mut preheaders = Vec::new();
            let mut latches = Vec::new();
            for &p in &tree.preds[h] {
                if tree.dominates(h, p) {
                    latches.push(p);
                } else {
                    preheaders.push(p);
                }
            }
            if preheaders.len() != 1 || latches.is_empty() {
                continue;
            }
            let pre = preheaders[0];
            if let V::Inst(ci) = cond {
                let cb = def_blk[ci as usize];
                if cb == usize::MAX || !tree.dominates(cb, pre) {
                    continue;
                }
            }
            let Some(tid_v) = self.wc_find_dominating_tid(pre) else {
                continue;
            };
            let pre_bar_pos = self.blocks[pre].body.iter().enumerate().rev().find_map(|(pos, &id)| {
                let m = self.barrier_mode(id)?;
                if (m & (BARRIER_SYNC | BARRIER_TGSM)) == (BARRIER_SYNC | BARRIER_TGSM) {
                    let before_pos = |v: V| -> bool {
                        let V::Inst(vi) = v else { return true };
                        if def_blk[vi as usize] != pre {
                            return true;
                        }
                        self.blocks[pre].body[..pos].contains(&vi) || self.blocks[pre].phis.contains(&vi)
                    };
                    if before_pos(cond) && before_pos(tid_v) {
                        return Some(pos);
                    }
                }
                None
            });
            let Some(bar_pos) = pre_bar_pos else {
                continue;
            };
            let waves = group_size / 64;
            let new_base = lds_dwords;
            let new_total = new_base + 2 * waves;
            let V::Global(gidx) = lds_global else { continue };
            if !self.wc_resize_lds_global(gidx, new_total) {
                continue;
            }

            let i32t = self.int(32);
            let i1t = self.int(1);
            let k6 = self.i32(6);
            let k5 = self.i32(5);
            let k1 = self.i32(1);
            let k_base = self.i32(new_base);
            let k_zero = self.i32(0);
            let fouri32 = self.named_struct("dx.types.fouri32", vec![i32t, i32t, i32t, i32t]);
            let f_bal = self.wc_dx_func("waveActiveBallot", Attr::NoUnwind, fouri32, &[i1t]);
            let op_bal = self.i32(116);
            let TypeDef::Ptr(arr_ty, _) = self.types[self.type_of(lds_global).0 as usize] else {
                continue;
            };
            let elem_ptr_ty = self.ptr_in(i32t, 3);
            let void_ty = self.void();

            let mut p = bar_pos;
            let w_id = self.wc_insert_inst(pre, p, i32t, Op::Bin(Bin::LShr, tid_v, k6, 0));
            p += 1;
            let w_off = self.wc_insert_inst(pre, p, i32t, Op::Bin(Bin::Shl, w_id, k1, 0));
            p += 1;
            let slot_base = self.wc_insert_inst(pre, p, i32t, Op::Bin(Bin::Add, k_base, w_off, 0));
            p += 1;
            let t_shr5 = self.wc_insert_inst(pre, p, i32t, Op::Bin(Bin::LShr, tid_v, k5, 0));
            p += 1;
            let half = self.wc_insert_inst(pre, p, i32t, Op::Bin(Bin::And, t_shr5, k1, 0));
            p += 1;
            let st_idx = self.wc_insert_inst(pre, p, i32t, Op::Bin(Bin::Add, slot_base, half, 0));
            p += 1;
            let st_ptr = self.wc_insert_inst(pre, p, elem_ptr_ty, Op::Gep(arr_ty, lds_global, vec![k_zero, st_idx]));
            p += 1;
            let bal = self.wc_insert_inst(pre, p, fouri32, Op::Call(f_bal, vec![op_bal, cond]));
            p += 1;
            let bal_x = self.wc_insert_inst(pre, p, i32t, Op::Extract(bal, 0));
            p += 1;
            self.wc_insert_inst(pre, p, void_ty, Op::Store(st_ptr, bal_x));
            p += 1;

            let after_p = p + 1;
            let lo_ptr = self.wc_insert_inst(pre, after_p, elem_ptr_ty, Op::Gep(arr_ty, lds_global, vec![k_zero, slot_base]));
            let lo_new = self.wc_insert_inst(pre, after_p + 1, i32t, Op::Load(lo_ptr));
            let hi_idx = self.wc_insert_inst(pre, after_p + 2, i32t, Op::Bin(Bin::Add, slot_base, k1, 0));
            let hi_ptr = self.wc_insert_inst(pre, after_p + 3, elem_ptr_ty, Op::Gep(arr_ty, lds_global, vec![k_zero, hi_idx]));
            let hi_new = self.wc_insert_inst(pre, after_p + 4, i32t, Op::Load(hi_ptr));

            self.replace_uses(V::Inst(ex.lo_load), lo_new);
            self.replace_uses(V::Inst(hi_load), hi_new);
            self.wc_remove_exchange(&ex);
            changed = true;
            break;
        }
        changed
    }

    fn lower_ballot_count_to_zeroed_lds_atomic(&mut self, ctx: &OptContext) -> bool {
        let LdsState::Valid { global: lds_global, .. } = self.resolve_lds_state() else {
            return false;
        };
        let group_size = ctx.threads.map_or(0, |t| t[0] * t[1] * t[2]);
        if group_size < 64 || !group_size.is_multiple_of(64) || ctx.title_lds_dwords == 0 {
            return false;
        }
        let tree = self.dominator_tree();
        let def_blk = self.wc_def_blocks();
        let uses = self.wc_use_counts();
        let exchanges = self.wc_find_half_exchanges(lds_global, group_size);
        let mut changed = false;

        for ex in exchanges {
            let HalfExchangeKind::WaveBallot(cond) = ex.kind else {
                continue;
            };
            if !ex.is_console_wave_pair || ex.trailing_bar.is_some() {
                continue;
            }
            let Some(hi_load) = ex.hi_load else { continue };
            if uses[ex.lo_load as usize] != 1 || uses[hi_load as usize] != 1 {
                continue;
            }
            let b = ex.block;
            let mut cb_lo = None;
            let mut cb_hi = None;
            for &id in &self.blocks[b].body {
                if let Some(("unaryBits.i32", [op, arg])) = self.wc_call_info(V::Inst(id))
                    && self.int_k(*op) == Some((32, 31))
                {
                    if *arg == V::Inst(ex.lo_load) {
                        cb_lo = Some(id);
                    } else if *arg == V::Inst(hi_load) {
                        cb_hi = Some(id);
                    }
                }
            }
            let (Some(cb_lo), Some(cb_hi)) = (cb_lo, cb_hi) else {
                continue;
            };
            if uses[cb_lo as usize] != 1 || uses[cb_hi as usize] != 1 {
                continue;
            }
            let mut sum_id = None;
            for &id in &self.blocks[b].body {
                if let Op::Bin(Bin::Add, x, y, _) = self.insts[id as usize].op
                    && ((x == V::Inst(cb_lo) && y == V::Inst(cb_hi))
                        || (x == V::Inst(cb_hi) && y == V::Inst(cb_lo)))
                {
                    sum_id = Some(id);
                    break;
                }
            }
            let Some(sum_id) = sum_id else { continue };
            if uses[sum_id as usize] != 1 {
                continue;
            }

            let mut sel_val = None;
            for &id in &self.blocks[b].body {
                if let Op::Select(g, t_v, f_v) = self.insts[id as usize].op
                    && t_v == V::Inst(sum_id)
                {
                    sel_val = Some((id, g, f_v));
                    break;
                }
            }
            let Some((sel_val_id, elect_guard, fallback_v)) = sel_val else {
                continue;
            };
            let Some(Term::CondBr(br_cond, b_store, b_after)) = self.blocks[b].term else {
                continue;
            };
            if !self.wc_pass6d_guard_covers_cond(elect_guard, cond, lds_global, group_size, &tree, &def_blk, b) {
                continue;
            }
            if tree.preds[b_store].len() != 1 || tree.preds[b_store][0] != b {
                continue;
            }
            if self.blocks[b_store].body.len() != 1
                || !matches!(self.blocks[b_store].term, Some(Term::Br(dst)) if dst == b_after)
            {
                continue;
            }
            let st_id = self.blocks[b_store].body[0];
            let Op::Store(st_ptr, st_v) = self.insts[st_id as usize].op else {
                continue;
            };
            if st_v != V::Inst(sel_val_id) {
                continue;
            }
            // Verify every use of `sel_val_id` other than `st_id` is a dead false-arm fallback
            // in `select(g, _, sel_val_id)` where `sel_val_id` is never observed on active lanes!
            if uses[sel_val_id as usize] > 1 && !self.wc_only_dead_fallback_uses(sel_val_id, st_id, &tree) {
                continue;
            }
            let Some(dst_idx) = self.wc_lds_gep(st_ptr, lds_global) else {
                continue;
            };

            let Some(zeroed_cap) = self.wc_find_pre_loop_zero_clear(b, lds_global, group_size, &tree) else {
                continue;
            };
            let Some((clean_idx, phi_id, sh, bnd_guard)) = self.wc_extract_cw_uniform_lds_idx(dst_idx, elect_guard, b) else {
                continue;
            };
            let br_ok = br_cond == elect_guard
                || matches!(
                    (bnd_guard, br_cond),
                    (Some((bc, _)), V::Inst(bi))
                        if matches!(
                            self.insts[bi as usize].op,
                            Op::Bin(Bin::And, x, y, _)
                                if (x == elect_guard && y == bc) || (x == bc && y == elect_guard)
                        )
                );
            if !br_ok {
                continue;
            }
            let Some((0, hi)) = self.wc_u32_interval(V::Inst(phi_id), group_size, 4) else {
                continue;
            };
            let waves = u64::from(group_size / 64);
            if waves > (1u64 << sh) {
                continue;
            }
            let Some(max_slot) = u64::from(hi).checked_shl(sh).and_then(|x| x.checked_add(waves - 1)) else {
                continue;
            };
            if max_slot >= u64::from(zeroed_cap) {
                continue;
            }
            if let Some((_, lim)) = bnd_guard
                && max_slot >= u64::from(lim)
            {
                continue;
            }
            if !self.wc_verify_loop_no_title_lds_reads(b, &tree, lds_global, ctx.title_lds_dwords, group_size, ex.lo_load, hi_load) {
                continue;
            }
            if !self.wc_verify_post_loop_barrier(b, &tree, lds_global, ctx.title_lds_dwords, group_size) {
                continue;
            }

            let i32t = self.int(32);
            let i1t = self.int(1);
            let fouri32 = self.named_struct("dx.types.fouri32", vec![i32t, i32t, i32t, i32t]);
            let f_bal = self.wc_dx_func("waveActiveBallot", Attr::NoUnwind, fouri32, &[i1t]);
            let f_cb = self.wc_dx_func("unaryBits.i32", Attr::ReadNone, i32t, &[i32t]);
            let f_lane = self.wc_dx_func("waveGetLaneIndex", Attr::ReadOnly, i32t, &[]);
            let op_bal = self.i32(116);
            let op_cb = self.i32(31);
            let op_lane = self.i32(111);
            let k0 = self.i32(0);

            let bal = self.call(b, V::Func(f_bal), vec![op_bal, cond]);
            let bal_x = self.extract(b, bal, 0);
            let host_cnt = self.call(b, V::Func(f_cb), vec![op_cb, bal_x]);
            let lane = self.call(b, V::Func(f_lane), vec![op_lane]);
            let is_lane0 = self.cmp(b, pred::EQ, lane, k0);
            let nz = self.cmp(b, pred::NE, host_cnt, k0);
            let do_add = self.bin(b, Bin::And, is_lane0, nz);
            self.terminate(b, Term::CondBr(do_add, b_store, b_after));

            self.blocks[b_store].body.clear();
            let ptr = self.element(b_store, lds_global, clean_idx);
            let _ = self.atomic(b_store, Rmw::Add, ptr, host_cnt);
            self.terminate(b_store, Term::Br(b_after));

            self.replace_uses(V::Inst(sel_val_id), fallback_v);
            self.wc_remove_exchange(&ex);
            self.remove_body_insts(b, |id| id == cb_lo || id == cb_hi || id == sum_id || id == sel_val_id);
            changed = true;
            break;
        }
        changed
    }

    /// True if every use of `val_id` other than `ignore_user` is the FALSE arm of a `select(g, _, val_id)`
    /// whose result is only observed when `g` is true (an EXEC-preservation dead fallback).
    fn wc_only_dead_fallback_uses(&self, val_id: u32, ignore_user: u32, tree: &Tree) -> bool {
        let blk_guard = self.wc_compute_single_thread_blocks(tree);
        for (ub, blk) in self.blocks.iter().enumerate() {
            for &id in blk.phis.iter().chain(&blk.body) {
                if id == ignore_user {
                    continue;
                }
                let mut mentions = false;
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if v == V::Inst(val_id) {
                        mentions = true;
                    }
                });
                if !mentions {
                    continue;
                }
                let Op::Select(g, t_v, f_v) = self.insts[id as usize].op else {
                    return false;
                };
                if t_v == V::Inst(val_id) || f_v != V::Inst(val_id) {
                    return false;
                }
                // If `g` is a single-thread predicate `t0`, verify `id` is ONLY observed by `t0` (where `g` is true!).
                let Some(t0) = self.wc_single_thread_pred(g, false) else {
                    return false;
                };
                if blk_guard[ub] != Some(t0) && !self.wc_only_observed_by_thread(V::Inst(id), t0) {
                    return false;
                }
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term
                && c == val_id
            {
                return false;
            }
        }
        true
    }

    /// Pass 6E: Double-buffer a single-exchange natural loop using `(iv_phi & 1)` alternating banks
    /// so that a WAR-only second barrier inside the loop is eliminated (`b8f3f797` `5 -> 4` barriers,
    /// halving dynamic loop barriers from `50 -> 25`!).
    fn double_buffer_loop_exchanges(&mut self, ctx: &OptContext) -> bool {
        let LdsState::Valid { global: lds_global, dwords: lds_dwords } = self.resolve_lds_state() else {
            return false;
        };
        let group_size = ctx.threads.map_or(0, |t| t[0] * t[1] * t[2]);
        if group_size < 64 || !group_size.is_multiple_of(64) {
            return false;
        }
        let tree = self.dominator_tree();
        let exchanges = self.wc_find_half_exchanges(lds_global, group_size);
        let effects = self.effects();
        let mut changed = false;

        for ex in exchanges {
            if !ex.is_console_wave_pair || ex.hi_load.is_none() || ex.trailing_bar.is_some() {
                continue;
            }
            let hdr = ex.block;
            // Require `hdr` to be a natural loop header with a `0..N` step-1 induction phi!
            let latches: Vec<usize> = tree.preds[hdr].iter().copied().filter(|&p| tree.dominates(hdr, p)).collect();
            if latches.len() != 1 {
                continue;
            }
            let iv_phi = self.blocks[hdr].phis.iter().copied().find(|&pid| {
                self.wc_u32_interval(V::Inst(pid), group_size, 4).is_some()
            });
            let Some(iv_phi) = iv_phi else { continue };

            // Collect all blocks in this natural loop and find all barriers in the loop.
            let loop_blocks = self.wc_natural_loop_blocks(hdr, &tree);
            let mut loop_bars: Vec<(usize, usize, u32)> = Vec::new();
            for &lb in &loop_blocks {
                for (pos, &id) in self.blocks[lb].body.iter().enumerate() {
                    if let Some(m) = self.barrier_mode(id) {
                        loop_bars.push((lb, pos, id));
                        if m != (BARRIER_SYNC | BARRIER_TGSM) {
                            loop_bars.clear();
                            break;
                        }
                    }
                }
            }
            // Target: loop has EXACTLY 2 `barrier(9)`s — `ex.bar_inst` and one WAR-only second barrier `war_bar`!
            if loop_bars.len() != 2 {
                continue;
            }
            let Some(&(war_blk, _war_pos, war_bar)) = loop_bars.iter().find(|&&(_, _, id)| id != ex.bar_inst) else {
                continue;
            };
            // Verify NO other LDS access inside the loop overlaps `[title_lds_dwords, lds_dwords)` except `ex` itself,
            // AND NO title-LDS read exists inside the loop (so `war_bar` ONLY existed to protect WAR on `ex`'s bank)!
            let ex_insts: HashSet<u32> = [Some(ex.lo_load), ex.hi_load]
                .into_iter()
                .flatten()
                .chain(ex.store_insts.iter().copied())
                .collect();
            let mut safe = true;
            for &lb in &loop_blocks {
                for &id in &self.blocks[lb].body {
                    if ex_insts.contains(&id) {
                        continue;
                    }
                    let eff = self.wc_mem_effect(id, &effects);
                    if eff.uav_write || eff.uav_atomic || eff.rov || eff.lds_read || eff.lds_atomic {
                        safe = false;
                        break;
                    }
                    if let Op::Store(p, _) = self.insts[id as usize].op
                        && let Some(idx) = self.wc_lds_gep(p, lds_global)
                    {
                        let cond_v = self.wc_block_entry_cond(lb, &tree);
                        let reg = self.wc_lds_store_region(idx, cond_v, None, group_size);
                        if ctx.title_lds_dwords == 0 || reg.overlaps(&LdsRegion::Interval(ctx.title_lds_dwords, lds_dwords)) {
                            safe = false;
                            break;
                        }
                    }
                }
                if !safe {
                    break;
                }
            }
            // Also verify `loop` has a single title-LDS store (no two colliding stores inside the loop)
            // and exits into a barrier before any title-LDS read!
            if !safe || !self.wc_verify_post_loop_barrier(hdr, &tree, lds_global, ctx.title_lds_dwords, group_size) {
                continue;
            }
            let Some(tid_v) = self.wc_find_dominating_tid(hdr) else {
                continue;
            };
            // Allocate `4 * waves` fresh `@lds` dwords (`2` alternating banks × `2` dwords per console wave)!
            let waves = group_size / 64;
            let new_base = lds_dwords;
            let new_total = new_base + 4 * waves;
            let V::Global(gidx) = lds_global else { continue };
            if !self.wc_resize_lds_global(gidx, new_total) {
                continue;
            }
            let TypeDef::Ptr(arr_ty, _) = self.types[self.type_of(lds_global).0 as usize] else {
                continue;
            };
            let i32t = self.int(32);
            let elem_ptr_ty = self.ptr_in(i32t, 3);
            let k6 = self.i32(6);
            let k5 = self.i32(5);
            let k2 = self.i32(2);
            let k1 = self.i32(1);
            let k0 = self.i32(0);
            let k_base = self.i32(new_base);

            let Some(st_pos) = self.blocks[hdr].body.iter().position(|&id| id == ex.store_insts[0]) else {
                continue;
            };
            // `slot_base = new_base + ((tid >> 6) << 2) + ((iv_phi & 1) << 1)`
            let mut p = st_pos;
            let w_id = self.wc_insert_inst(hdr, p, i32t, Op::Bin(Bin::LShr, tid_v, k6, 0)); p += 1;
            let w_off = self.wc_insert_inst(hdr, p, i32t, Op::Bin(Bin::Shl, w_id, k2, 0)); p += 1;
            let wave_base = self.wc_insert_inst(hdr, p, i32t, Op::Bin(Bin::Add, k_base, w_off, 0)); p += 1;
            let bank_bit = self.wc_insert_inst(hdr, p, i32t, Op::Bin(Bin::And, V::Inst(iv_phi), k1, 0)); p += 1;
            let bank_off = self.wc_insert_inst(hdr, p, i32t, Op::Bin(Bin::Shl, bank_bit, k1, 0)); p += 1;
            let slot_base = self.wc_insert_inst(hdr, p, i32t, Op::Bin(Bin::Add, wave_base, bank_off, 0)); p += 1;
            let t_shr5 = self.wc_insert_inst(hdr, p, i32t, Op::Bin(Bin::LShr, tid_v, k5, 0)); p += 1;
            let half = self.wc_insert_inst(hdr, p, i32t, Op::Bin(Bin::And, t_shr5, k1, 0)); p += 1;
            let st_idx = self.wc_insert_inst(hdr, p, i32t, Op::Bin(Bin::Add, slot_base, half, 0)); p += 1;
            let st_ptr = self.wc_insert_inst(hdr, p, elem_ptr_ty, Op::Gep(arr_ty, lds_global, vec![k0, st_idx])); p += 1;
            let lo_ptr = self.wc_insert_inst(hdr, p, elem_ptr_ty, Op::Gep(arr_ty, lds_global, vec![k0, slot_base])); p += 1;
            let hi_idx = self.wc_insert_inst(hdr, p, i32t, Op::Bin(Bin::Add, slot_base, k1, 0)); p += 1;
            let hi_ptr = self.wc_insert_inst(hdr, p, elem_ptr_ty, Op::Gep(arr_ty, lds_global, vec![k0, hi_idx]));

            if let Op::Store(ref mut ptr, _) = self.insts[ex.store_insts[0] as usize].op {
                *ptr = st_ptr;
            }
            if let Op::Load(ref mut ptr) = self.insts[ex.lo_load as usize].op {
                *ptr = lo_ptr;
            }
            if let Op::Load(ref mut ptr) = self.insts[ex.hi_load.unwrap() as usize].op {
                *ptr = hi_ptr;
            }
            // Delete the now-redundant WAR barrier!
            self.remove_body_insts(war_blk, |id| id == war_bar);
            changed = true;
            break;
        }
        changed
    }

    fn wc_find_pre_loop_zero_clear(
        &self,
        loop_hdr: usize,
        lds_global: V,
        group_size: u32,
        tree: &Tree,
    ) -> Option<u32> {
        let mut preheaders = Vec::new();
        for &p in &tree.preds[loop_hdr] {
            if !tree.dominates(loop_hdr, p) {
                preheaders.push(p);
            }
        }
        if preheaders.len() != 1 {
            return None;
        }
        let pre = preheaders[0];
        if pre == 0 {
            return None;
        }
        let mut cap = None;
        for &p in &tree.preds[pre] {
            if self.blocks[p].body.len() == 2 {
                let id0 = self.blocks[p].body[0];
                let id1 = self.blocks[p].body[1];
                if let (Op::Gep(_, g, idxs), Op::Store(V::Inst(gid), kv)) =
                    (&self.insts[id0 as usize].op, &self.insts[id1 as usize].op)
                    && *g == lds_global
                    && *gid == id0
                    && idxs.len() == 2
                    && self.int_k(idxs[0]) == Some((32, 0))
                    && self.wc_is_tid(idxs[1])
                    && self.int_k(*kv) == Some((32, 0))
                    && tree.preds[p].len() == 1
                {
                    let pp = tree.preds[p][0];
                    if let Some(Term::CondBr(V::Inst(ci), t_dst, f_dst)) = self.blocks[pp].term
                        && t_dst == p
                        && matches!(self.blocks[p].term, Some(Term::Br(x)) if x == pre)
                        && let Some(other_pred) = if f_dst == pre {
                            Some(pp)
                        } else if self.blocks[f_dst].body.is_empty()
                            && self.blocks[f_dst].phis.is_empty()
                            && matches!(self.blocks[f_dst].term, Some(Term::Br(x)) if x == pre)
                            && tree.preds[f_dst].len() == 1
                            && tree.preds[f_dst][0] == pp
                        {
                            Some(f_dst)
                        } else {
                            None
                        }
                        && tree.preds[pre].iter().all(|&pr| pr == p || pr == other_pred)
                        && let Op::Cmp(pred::IULT, a, b) = self.insts[ci as usize].op
                        && self.wc_is_tid(a)
                        && let Some((32, n)) = self.int_k(b)
                    {
                        cap = Some((n as u32).min(group_size));
                        break;
                    }
                }
            }
        }
        let cap = cap?;
        let effects = self.effects();
        let mut saw_bar = false;
        for &id in &self.blocks[pre].body {
            if self.wc_is_tgsm_sync_barrier(id) {
                saw_bar = true;
            } else {
                let eff = self.wc_mem_effect(id, &effects);
                if eff.lds_write || eff.lds_atomic {
                    if saw_bar || eff.lds_atomic {
                        return None;
                    }
                    let Op::Store(ptr, _) = self.insts[id as usize].op else {
                        return None;
                    };
                    let idx = self.wc_lds_gep(ptr, lds_global)?;
                    let (lo, _) = self.wc_u32_interval(idx, group_size, 10)?;
                    if lo < cap {
                        return None;
                    }
                }
            }
        }
        saw_bar.then_some(cap)
    }

    #[allow(clippy::too_many_arguments)]
    fn wc_pass6d_guard_covers_cond(
        &self,
        elect_guard: V,
        cond: V,
        lds_global: V,
        group_size: u32,
        tree: &Tree,
        def_blk: &[usize],
        use_blk: usize,
    ) -> bool {
        if self.wc_is_console_lane0(elect_guard) {
            return true;
        }
        let is_fbl = |x: V| -> Option<u32> {
            let ("unaryBits.i32", [op, V::Inst(arg)]) = self.wc_call_info(x)? else {
                return None;
            };
            (self.int_k(*op) == Some((32, 32))).then_some(*arg)
        };
        let is_fbl_plus_32 = |x: V| -> Option<u32> {
            let V::Inst(xi) = x else { return None };
            let Op::Bin(Bin::Add, p, q, _) = self.insts[xi as usize].op else {
                return None;
            };
            if self.int_k(q) == Some((32, 32)) {
                is_fbl(p)
            } else if self.int_k(p) == Some((32, 32)) {
                is_fbl(q)
            } else {
                None
            }
        };
        let cmp_zero = |c: V| -> Option<(u8, u32)> {
            let V::Inst(ci) = c else { return None };
            let Op::Cmp(p, a, b) = self.insts[ci as usize].op else {
                return None;
            };
            if p != pred::EQ && p != pred::NE {
                return None;
            }
            if self.int_k(b) == Some((32, 0))
                && let V::Inst(x) = a
            {
                Some((p, x))
            } else if self.int_k(a) == Some((32, 0))
                && let V::Inst(x) = b
            {
                Some((p, x))
            } else {
                None
            }
        };
        let match_is_first = |v: V| -> Option<(u32, u32)> {
            let V::Inst(i) = v else { return None };
            let Op::Cmp(pred::EQ, a, b) = self.insts[i as usize].op else {
                return None;
            };
            let first64 = if self.wc_is_console_lane(a) {
                b
            } else if self.wc_is_console_lane(b) {
                a
            } else {
                return None;
            };
            let V::Inst(fi) = first64 else { return None };
            let Op::Select(lo_c, tv, fv) = self.insts[fi as usize].op else {
                return None;
            };
            let (lo_pred, lo) = cmp_zero(lo_c)?;
            let (f_lo, hi_part) = if lo_pred == pred::NE { (tv, fv) } else { (fv, tv) };
            if is_fbl(f_lo) != Some(lo) {
                return None;
            }
            let hi = if let Some(h) = is_fbl_plus_32(hi_part) {
                h
            } else if let V::Inst(hi_si) = hi_part
                && let Op::Select(hi_c, ht, hf) = self.insts[hi_si as usize].op
                && let Some((hi_pred, h)) = cmp_zero(hi_c)
            {
                let (h_zero, h_nz) = if hi_pred == pred::EQ { (ht, hf) } else { (hf, ht) };
                if is_fbl(h_zero) != Some(h) || is_fbl_plus_32(h_nz) != Some(h) {
                    return None;
                }
                h
            } else {
                return None;
            };
            Some((lo, hi))
        };
        let (lo, hi, extra_active) = if let Some((lo, hi)) = match_is_first(elect_guard) {
            (lo, hi, None)
        } else if let V::Inst(ai) = elect_guard
            && let Op::Bin(Bin::And, x, y, _) = self.insts[ai as usize].op
        {
            if let Some((lo, hi)) = match_is_first(x) {
                (lo, hi, Some(y))
            } else if let Some((lo, hi)) = match_is_first(y) {
                (lo, hi, Some(x))
            } else {
                return false;
            }
        } else {
            return false;
        };
        let Some(active_pred) =
            self.wc_pass6d_ballot_exchange_pred(lo, hi, lds_global, group_size, tree, def_blk, use_blk)
        else {
            return false;
        };
        extra_active.is_none_or(|a| a == active_pred) && self.wc_implies(cond, active_pred)
    }

    #[allow(clippy::too_many_arguments)]
    fn wc_pass6d_ballot_exchange_pred(
        &self,
        lo: u32,
        hi: u32,
        lds_global: V,
        group_size: u32,
        tree: &Tree,
        def_blk: &[usize],
        use_blk: usize,
    ) -> Option<V> {
        let eb = def_blk[lo as usize];
        if eb == usize::MAX || eb != def_blk[hi as usize] || !tree.dominates(eb, use_blk) {
            return None;
        }
        let Op::Load(p_lo) = self.insts[lo as usize].op else {
            return None;
        };
        let Op::Load(p_hi) = self.insts[hi as usize].op else {
            return None;
        };
        let lo_idx = self.wc_lds_gep(p_lo, lds_global)?;
        let hi_idx = self.wc_lds_gep(p_hi, lds_global)?;
        let body = &self.blocks[eb].body;
        let lo_pos = body.iter().position(|&id| id == lo)?;
        let hi_pos = body.iter().position(|&id| id == hi)?;
        let first_ld = lo_pos.min(hi_pos);
        let last_ld = lo_pos.max(hi_pos);
        let effects = self.effects();
        let mut bar_pos = None;
        for pos in (0..last_ld).rev() {
            let id = body[pos];
            if self.wc_is_tgsm_sync_barrier(id) {
                if pos < first_ld {
                    bar_pos = Some(pos);
                }
                break;
            }
            let eff = self.wc_mem_effect(id, &effects);
            if eff.lds_write || eff.lds_atomic {
                return None;
            }
        }
        let bar_pos = bar_pos?;
        if bar_pos == 0 {
            return None;
        }
        let Op::Store(st_ptr, st_val) = self.insts[body[bar_pos - 1] as usize].op else {
            return None;
        };
        let st_idx = self.wc_lds_gep(st_ptr, lds_global)?;
        if !self
            .wc_match_half_slot(st_idx, lo_idx, Some(hi_idx), group_size)
            .is_some_and(|(base, p)| p && base == lo_idx)
        {
            return None;
        }
        let HalfExchangeKind::WaveBallot(active_pred) = self.wc_classify_exchange_val(st_val)? else {
            return None;
        };
        Some(active_pred)
    }

    fn wc_extract_cw_uniform_lds_idx(
        &self,
        mut v: V,
        elect_guard: V,
        loop_hdr: usize,
    ) -> Option<(V, u32, u32, Option<(V, u32)>)> {
        let mut bnd_guard = None;
        if let V::Inst(i) = v
            && let Op::Select(c, t_v, f_v) = self.insts[i as usize].op
            && self.int_k(f_v) == Some((32, 0))
        {
            let V::Inst(ci) = c else { return None };
            let lim = match self.insts[ci as usize].op {
                Op::Cmp(pred::IULT, lhs, rhs) if lhs == t_v => self.int_k(rhs).and_then(|(w, k)| (w == 32).then_some(k as u32))?,
                Op::Cmp(pred::IUGT, lhs, rhs) if rhs == t_v => self.int_k(lhs).and_then(|(w, k)| (w == 32).then_some(k as u32))?,
                _ => return None,
            };
            bnd_guard = Some((c, lim));
            v = t_v;
        }
        let V::Inst(li) = v else { return None };
        let Op::Bin(Bin::LShr, lsrc, lamt, _) = self.insts[li as usize].op else {
            return None;
        };
        if self.int_k(lamt) != Some((32, 2)) {
            return None;
        }
        let V::Inst(si) = lsrc else { return None };
        let Op::Select(g, t_v, _) = self.insts[si as usize].op else {
            return None;
        };
        if g != elect_guard {
            return None;
        }
        let V::Inst(shi) = t_v else { return None };
        let Op::Bin(Bin::Shl, dword_idx, shamt, _) = self.insts[shi as usize].op else {
            return None;
        };
        if self.int_k(shamt) != Some((32, 2)) {
            return None;
        }
        let V::Inst(ai) = dword_idx else { return None };
        let Op::Bin(Bin::Add, a, b, _) = self.insts[ai as usize].op else {
            return None;
        };
        let is_wave64 = |x: V| -> bool {
            let V::Inst(xi) = x else { return false };
            matches!(
                self.insts[xi as usize].op,
                Op::Bin(Bin::LShr, t, k, _) if self.wc_is_tid(t) && self.int_k(k) == Some((32, 6))
            )
        };
        let iter_part = if is_wave64(a) {
            b
        } else if is_wave64(b) {
            a
        } else {
            return None;
        };
        let V::Inst(ipi) = iter_part else { return None };
        let Op::Bin(Bin::Shl, phi_v, sh_k, _) = self.insts[ipi as usize].op else {
            return None;
        };
        let (_, sh) = self.int_k(sh_k)?;
        let V::Inst(phi_id) = phi_v else { return None };
        if !self.blocks[loop_hdr].phis.contains(&phi_id) || !(4..=10).contains(&sh) {
            return None;
        }
        Some((dword_idx, phi_id, sh as u32, bnd_guard))
    }

    fn wc_verify_loop_no_title_lds_reads(
        &self,
        loop_hdr: usize,
        tree: &Tree,
        lds_global: V,
        title_lds_dwords: u32,
        group_size: u32,
        ignore_lo: u32,
        ignore_hi: u32,
    ) -> bool {
        let loop_blocks = self.wc_natural_loop_blocks(loop_hdr, tree);
        for &lb in &loop_blocks {
            for &id in &self.blocks[lb].body {
                if id == ignore_lo || id == ignore_hi {
                    continue;
                }
                if let Op::Load(ptr) = self.insts[id as usize].op
                    && let Some(idx) = self.wc_lds_gep(ptr, lds_global)
                {
                    let reg = self.wc_lds_index_region(idx, group_size);
                    if reg.overlaps(&LdsRegion::Interval(0, title_lds_dwords - 1)) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn wc_verify_post_loop_barrier(
        &self,
        loop_hdr: usize,
        tree: &Tree,
        lds_global: V,
        title_lds_dwords: u32,
        group_size: u32,
    ) -> bool {
        let loop_blocks = self.wc_natural_loop_blocks(loop_hdr, tree);
        let in_loop: HashSet<usize> = loop_blocks.iter().copied().collect();
        let mut exits = Vec::new();
        for &lb in &loop_blocks {
            for &s in successors(self.blocks[lb].term).iter() {
                if !in_loop.contains(&s) && !exits.contains(&s) {
                    exits.push(s);
                }
            }
        }
        if exits.is_empty() {
            return false;
        }
        for eb in exits {
            let mut saw_bar = false;
            for &id in &self.blocks[eb].body {
                if let Some(m) = self.barrier_mode(id)
                    && (m & (BARRIER_SYNC | BARRIER_TGSM)) == (BARRIER_SYNC | BARRIER_TGSM)
                {
                    saw_bar = true;
                    break;
                }
                if let Op::Load(ptr) | Op::Store(ptr, _) | Op::AtomicRmw(_, ptr, _) = self.insts[id as usize].op
                    && let Some(idx) = self.wc_lds_gep(ptr, lds_global)
                {
                    let reg = self.wc_lds_index_region(idx, group_size);
                    if reg.overlaps(&LdsRegion::Interval(0, title_lds_dwords - 1)) {
                        return false;
                    }
                }
            }
            if !saw_bar {
                return false;
            }
        }
        true
    }

    fn wc_natural_loop_blocks(&self, header: usize, tree: &Tree) -> Vec<usize> {
        let mut set = HashSet::default();
        let mut work = Vec::new();
        set.insert(header);
        for &p in &tree.preds[header] {
            if tree.dominates(header, p) && set.insert(p) {
                work.push(p);
            }
        }
        while let Some(b) = work.pop() {
            for &p in &tree.preds[b] {
                if set.insert(p) {
                    work.push(p);
                }
            }
        }
        set.into_iter().collect()
    }

    fn cse_same_block_exchanges(&mut self, ctx: &OptContext) -> bool {
        let LdsState::Valid { global: lds_global, .. } = self.resolve_lds_state() else {
            return false;
        };
        let group_size = ctx.threads.map_or(0, |t| t[0] * t[1] * t[2]);
        if group_size < 64 {
            return false;
        }
        let exchanges = self.wc_find_half_exchanges(lds_global, group_size);
        let mut seen: HashMap<(usize, HalfExchangeKind), (u32, Option<u32>)> = HashMap::default();
        let mut changed = false;

        for ex in exchanges {
            if !ex.is_console_wave_pair {
                continue;
            }
            let key = (ex.block, ex.kind.clone());
            if let Some(&(prev_lo, prev_hi)) = seen.get(&key) {
                if ex.hi_load.is_some() != prev_hi.is_some() {
                    continue;
                }
                self.replace_uses(V::Inst(ex.lo_load), V::Inst(prev_lo));
                if let (Some(h), Some(ph)) = (ex.hi_load, prev_hi) {
                    self.replace_uses(V::Inst(h), V::Inst(ph));
                }
                self.wc_remove_exchange(&ex);
                changed = true;
            } else {
                seen.insert(key, (ex.lo_load, ex.hi_load));
            }
        }
        changed
    }

    fn fuse_same_block_independent_exchanges(&mut self, ctx: &OptContext) -> bool {
        let LdsState::Valid { global: lds_global, dwords: mut lds_dwords } = self.resolve_lds_state() else {
            return false;
        };
        let group_size = ctx.threads.map_or(0, |t| t[0] * t[1] * t[2]);
        if group_size < 64 || !group_size.is_multiple_of(64) {
            return false;
        }
        let exchanges = self.wc_find_half_exchanges(lds_global, group_size);
        let mut by_blk: HashMap<usize, Vec<HalfExchange>> = HashMap::default();
        for ex in exchanges {
            if ex.is_console_wave_pair && ex.hi_load.is_some() && ex.trailing_bar.is_none() {
                by_blk.entry(ex.block).or_default().push(ex);
            }
        }
        let effects = self.effects();
        let mut changed = false;

        for (b, mut exs) in by_blk {
            if exs.len() < 2 {
                continue;
            }
            let pos_map: HashMap<u32, usize> = self.blocks[b]
                .body
                .iter()
                .enumerate()
                .map(|(i, &id)| (id, i))
                .collect();
            exs.sort_by_key(|e| pos_map[&e.bar_inst]);

            let mut idx = 0;
            while idx + 1 < exs.len() {
                let mut group = vec![exs[idx].clone()];
                let mut group_outputs: HashSet<u32> = HashSet::default();
                group_outputs.insert(exs[idx].lo_load);
                if let Some(h) = exs[idx].hi_load {
                    group_outputs.insert(h);
                }
                let mut j = idx + 1;
                while j < exs.len() {
                    let prev_bar_pos = pos_map[&exs[j - 1].bar_inst];
                    let next_bar_pos = pos_map[&exs[j].bar_inst];
                    let mut clean_between = true;
                    let allowed_lds: HashSet<u32> = [Some(exs[j - 1].lo_load), exs[j - 1].hi_load]
                        .into_iter()
                        .flatten()
                        .chain(exs[j].store_insts.iter().copied())
                        .collect();
                    for &mid in &self.blocks[b].body[prev_bar_pos + 1..next_bar_pos] {
                        if self.barrier_mode(mid).is_some() {
                            clean_between = false;
                            break;
                        }
                        if allowed_lds.contains(&mid) {
                            continue;
                        }
                        let eff = self.wc_mem_effect(mid, &effects);
                        if eff.lds_read || eff.lds_write || eff.lds_atomic || eff.uav_write || eff.uav_atomic || eff.rov {
                            clean_between = false;
                            break;
                        }
                    }
                    if !clean_between {
                        break;
                    }
                    let st_val = match self.insts[*exs[j].store_insts.last().unwrap() as usize].op {
                        Op::Store(_, v) => v,
                        _ => break,
                    };
                    if self.wc_depends_on_in_block(st_val, &group_outputs, &pos_map, prev_bar_pos) {
                        break;
                    }
                    group_outputs.insert(exs[j].lo_load);
                    if let Some(h) = exs[j].hi_load {
                        group_outputs.insert(h);
                    }
                    group.push(exs[j].clone());
                    j += 1;
                }

                if group.len() >= 2 {
                    let Some(tid_v) = self.wc_find_dominating_tid(b) else {
                        idx = j;
                        continue;
                    };
                    let waves = group_size / 64;
                    let extra_dwords = 2 * waves * (group.len() as u32);
                    let alloc_base = lds_dwords;
                    let new_total = alloc_base + extra_dwords;
                    let V::Global(gidx) = lds_global else { break };
                    if !self.wc_resize_lds_global(gidx, new_total) {
                        idx = j;
                        continue;
                    }
                    lds_dwords = new_total;

                    let first_bar_pos = self.blocks[b].body.iter().position(|&id| id == group[0].bar_inst).unwrap();
                    let last_bar_pos = self.blocks[b].body.iter().position(|&id| id == group.last().unwrap().bar_inst).unwrap();

                    let mut to_hoist_set: HashSet<u32> = HashSet::default();
                    let mut st_vals: Vec<V> = Vec::with_capacity(group.len());
                    for (k, ex) in group.iter().enumerate() {
                        let st_id = *ex.store_insts.last().unwrap();
                        let Op::Store(_, sv) = self.insts[st_id as usize].op else {
                            unreachable!()
                        };
                        st_vals.push(sv);
                        if k >= 1 {
                            self.wc_collect_block_deps(sv, b, first_bar_pos, &mut to_hoist_set);
                        }
                    }
                    // Verify none of `to_hoist_set` has memory/barrier side effects!
                    let hoist_safe = to_hoist_set.iter().all(|&hid| {
                        let eff = self.wc_mem_effect(hid, &effects);
                        !(eff.lds_read || eff.lds_write || eff.lds_atomic || eff.uav_write || eff.uav_atomic || eff.rov || self.barrier_mode(hid).is_some())
                    });
                    if !hoist_safe {
                        idx = j;
                        continue;
                    }
                    let mut to_hoist: Vec<u32> = self.blocks[b].body[first_bar_pos + 1..last_bar_pos]
                        .iter()
                        .copied()
                        .filter(|id| to_hoist_set.contains(id))
                        .collect();

                    let mut old_stores_bars_loads: HashSet<u32> = HashSet::default();
                    for ex in &group {
                        for &sid in &ex.store_insts {
                            old_stores_bars_loads.insert(sid);
                        }
                        old_stores_bars_loads.insert(ex.lo_load);
                        if let Some(h) = ex.hi_load {
                            old_stores_bars_loads.insert(h);
                        }
                    }
                    let mut remove_old = to_hoist_set.clone();
                    remove_old.extend(old_stores_bars_loads.iter().copied());
                    self.remove_body_insts(b, |id| remove_old.contains(&id));

                    let bar0_pos = self.blocks[b].body.iter().position(|&id| id == group[0].bar_inst).unwrap();

                    let i32t = self.int(32);
                    let void_ty = self.void();
                    let k6 = self.i32(6);
                    let k5 = self.i32(5);
                    let k1 = self.i32(1);
                    let k0 = self.i32(0);
                    let k_stride = self.i32(2 * (group.len() as u32));
                    let k_alloc = self.i32(alloc_base);
                    let TypeDef::Ptr(arr_ty, _) = self.types[self.type_of(lds_global).0 as usize] else {
                        unreachable!()
                    };
                    let elem_ptr_ty = self.ptr_in(i32t, 3);

                    let mut pre_insts: Vec<u32> = Vec::new();
                    pre_insts.append(&mut to_hoist);
                    let mk = |m: &mut Self, ty: Ty, op: Op, out: &mut Vec<u32>| -> V {
                        let id = m.insts.len() as u32;
                        m.insts.push(Inst { ty, op });
                        out.push(id);
                        V::Inst(id)
                    };
                    let w_id = mk(self, i32t, Op::Bin(Bin::LShr, tid_v, k6, 0), &mut pre_insts);
                    let w_off = mk(self, i32t, Op::Bin(Bin::Mul, w_id, k_stride, 0), &mut pre_insts);
                    let wave_base = mk(self, i32t, Op::Bin(Bin::Add, k_alloc, w_off, 0), &mut pre_insts);
                    let t_shr5 = mk(self, i32t, Op::Bin(Bin::LShr, tid_v, k5, 0), &mut pre_insts);
                    let half = mk(self, i32t, Op::Bin(Bin::And, t_shr5, k1, 0), &mut pre_insts);

                    let mut slot_bases = Vec::with_capacity(group.len());
                    for (k, &sv) in st_vals.iter().enumerate() {
                        let sb = if k == 0 {
                            wave_base
                        } else {
                            let kk = self.i32((2 * k) as u32);
                            mk(self, i32t, Op::Bin(Bin::Add, wave_base, kk, 0), &mut pre_insts)
                        };
                        slot_bases.push(sb);
                        let st_idx = mk(self, i32t, Op::Bin(Bin::Add, sb, half, 0), &mut pre_insts);
                        let st_ptr = mk(self, elem_ptr_ty, Op::Gep(arr_ty, lds_global, vec![k0, st_idx]), &mut pre_insts);
                        mk(self, void_ty, Op::Store(st_ptr, sv), &mut pre_insts);
                    }

                    let mut post_insts: Vec<u32> = Vec::new();
                    for (k, ex) in group.iter().enumerate() {
                        let sb = slot_bases[k];
                        let lo_ptr = mk(self, elem_ptr_ty, Op::Gep(arr_ty, lds_global, vec![k0, sb]), &mut post_insts);
                        let lo_new = mk(self, i32t, Op::Load(lo_ptr), &mut post_insts);
                        let hi_idx = mk(self, i32t, Op::Bin(Bin::Add, sb, k1, 0), &mut post_insts);
                        let hi_ptr = mk(self, elem_ptr_ty, Op::Gep(arr_ty, lds_global, vec![k0, hi_idx]), &mut post_insts);
                        let hi_new = mk(self, i32t, Op::Load(hi_ptr), &mut post_insts);
                        self.replace_uses(V::Inst(ex.lo_load), lo_new);
                        self.replace_uses(V::Inst(ex.hi_load.unwrap()), hi_new);
                    }

                    let after_bar0 = self.blocks[b].body.split_off(bar0_pos + 1);
                    let bar0 = self.blocks[b].body.pop().unwrap();
                    self.blocks[b].body.extend(pre_insts);
                    self.blocks[b].body.push(bar0);
                    self.blocks[b].body.extend(post_insts);
                    self.blocks[b].body.extend(after_bar0);

                    changed = true;
                    break;
                }
                idx = j;
            }
        }
        changed
    }

    fn wc_depends_on_in_block(
        &self,
        v: V,
        targets: &HashSet<u32>,
        pos_map: &HashMap<u32, usize>,
        min_pos: usize,
    ) -> bool {
        let mut work = Vec::new();
        let mut seen = HashSet::default();
        if let V::Inst(i) = v {
            work.push(i);
            seen.insert(i);
        }
        while let Some(cur) = work.pop() {
            if targets.contains(&cur) {
                return true;
            }
            if pos_map.get(&cur).copied().unwrap_or(0) <= min_pos {
                continue;
            }
            for_each_operand(&self.insts[cur as usize].op, |op_v| {
                if let V::Inst(u) = op_v
                    && seen.insert(u)
                {
                    work.push(u);
                }
            });
        }
        false
    }

    fn wc_collect_block_deps(&self, v: V, blk: usize, min_pos: usize, out: &mut HashSet<u32>) {
        let pos_map: HashMap<u32, usize> = self.blocks[blk]
            .body
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, i))
            .collect();
        let mut work = Vec::new();
        if let V::Inst(i) = v {
            work.push(i);
        }
        while let Some(cur) = work.pop() {
            let Some(&p) = pos_map.get(&cur) else { continue };
            if p <= min_pos {
                continue;
            }
            if !out.insert(cur) {
                continue;
            }
            for_each_operand(&self.insts[cur as usize].op, |op_v| {
                if let V::Inst(u) = op_v {
                    work.push(u);
                }
            });
        }
    }

    fn wc_find_half_exchanges(&self, lds_global: V, group_size: u32) -> Vec<HalfExchange> {
        let mut res = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            let body = &blk.body;
            for (pos, &bar_id) in body.iter().enumerate() {
                if self.barrier_mode(bar_id) != Some(BARRIER_SYNC | BARRIER_TGSM) {
                    continue;
                }
                if pos == 0 || pos + 1 >= body.len() {
                    continue;
                }
                let st_id = body[pos - 1];
                let Op::Store(st_ptr, st_val) = self.insts[st_id as usize].op else {
                    continue;
                };
                let Some(st_idx) = self.wc_lds_gep(st_ptr, lds_global) else {
                    continue;
                };
                let Some(kind) = self.wc_classify_exchange_val(st_val) else {
                    continue;
                };
                let mut loads: Vec<(u32, V)> = Vec::new();
                let mut scan = pos + 1;
                while scan < body.len() && loads.len() < 2 {
                    let id = body[scan];
                    if self.barrier_mode(id).is_some() {
                        break;
                    }
                    match &self.insts[id as usize].op {
                        Op::Load(p) => {
                            if let Some(li) = self.wc_lds_gep(*p, lds_global) {
                                loads.push((id, li));
                            } else {
                                break;
                            }
                        }
                        Op::Gep(..) | Op::Bin(..) => {}
                        _ => break,
                    }
                    scan += 1;
                }
                if loads.len() != 2 {
                    continue;
                }
                let (lo_load, lo_idx) = loads[0];
                let (hi_load, hi_idx) = loads[1];
                let is_pair = self
                    .wc_match_half_slot(st_idx, lo_idx, Some(hi_idx), group_size)
                    .is_some_and(|(_, p)| p);
                if !is_pair {
                    continue;
                }
                let mut or_inst = None;
                let mut ne_inst = None;
                let mut trailing_bar = None;
                if matches!(kind, HalfExchangeKind::WaveAnyTrue(_)) {
                    let mut s2 = scan;
                    while s2 < (scan + 6).min(body.len()) {
                        let id = body[s2];
                        match &self.insts[id as usize].op {
                            Op::Bin(Bin::Or, a, b_op, _)
                                if (*a == V::Inst(lo_load) && *b_op == V::Inst(hi_load))
                                    || (*a == V::Inst(hi_load) && *b_op == V::Inst(lo_load)) =>
                            {
                                or_inst = Some(id);
                            }
                            Op::Cmp(pred::NE, a, b_op)
                                if or_inst.is_some()
                                    && ((*a == V::Inst(or_inst.unwrap()) && self.int_k(*b_op) == Some((32, 0)))
                                        || (*b_op == V::Inst(or_inst.unwrap()) && self.int_k(*a) == Some((32, 0)))) =>
                            {
                                ne_inst = Some(id);
                                break;
                            }
                            _ if self.barrier_mode(id) == Some(BARRIER_SYNC | BARRIER_TGSM) && trailing_bar.is_none() => {
                                trailing_bar = Some(id);
                            }
                            _ => {}
                        }
                        s2 += 1;
                    }
                }
                res.push(HalfExchange {
                    block: b,
                    kind,
                    store_insts: vec![st_id],
                    bar_inst: bar_id,
                    lo_load,
                    hi_load: Some(hi_load),
                    trailing_bar,
                    or_inst,
                    ne_inst,
                    is_console_wave_pair: true,
                });
            }
        }
        res
    }

    fn wc_classify_exchange_val(&self, v: V) -> Option<HalfExchangeKind> {
        let V::Inst(i) = v else { return None };
        match &self.insts[i as usize].op {
            Op::Cast(Cast::ZExt, inner) => {
                let ("waveAnyTrue", [_, cond]) = self.wc_call_info(*inner)? else {
                    return None;
                };
                Some(HalfExchangeKind::WaveAnyTrue(*cond))
            }
            Op::Extract(agg, 0) => {
                let ("waveActiveBallot", [_, cond]) = self.wc_call_info(*agg)? else {
                    return None;
                };
                Some(HalfExchangeKind::WaveBallot(*cond))
            }
            Op::Cast(Cast::Bitcast, inner) => {
                let (name, [_, val, op, sop]) = self.wc_call_info(*inner)? else {
                    return None;
                };
                if !name.starts_with("waveActiveOp.") {
                    return None;
                }
                let (_, op_code) = self.int_k(*op)?;
                let (_, sop_v) = self.int_k(*sop)?;
                Some(HalfExchangeKind::WaveActiveOp {
                    name: name.to_owned(),
                    op_code,
                    sop: sop_v,
                    val: *val,
                })
            }
            Op::Call(f, args) => {
                let name = self.wc_dx_name(*f);
                if name.starts_with("waveActiveOp.") && args.len() == 4 {
                    let (_, op_code) = self.int_k(args[2])?;
                    let (_, sop_v) = self.int_k(args[3])?;
                    return Some(HalfExchangeKind::WaveActiveOp {
                        name: name.to_owned(),
                        op_code,
                        sop: sop_v,
                        val: args[1],
                    });
                }
                None
            }
            _ => None,
        }
    }

    fn wc_remove_exchange(&mut self, ex: &HalfExchange) {
        let mut to_rem: HashSet<u32> = HashSet::default();
        for &sid in &ex.store_insts {
            to_rem.insert(sid);
        }
        to_rem.insert(ex.lo_load);
        if let Some(h) = ex.hi_load {
            to_rem.insert(h);
        }
        self.remove_body_insts(ex.block, |id| to_rem.contains(&id));
        self.wc_remove_dead_readers(to_rem);
    }

    fn wc_reads_any(&self, id: u32, values: &HashSet<u32>) -> bool {
        let mut reads = false;
        for_each_operand(&self.insts[id as usize].op, |v| {
            reads |= matches!(v, V::Inst(u) if values.contains(&u));
        });
        reads
    }

    fn wc_remove_dead_readers(&mut self, gone: HashSet<u32>) {
        let effects = self.effects();
        let mut stale = gone;
        let mut grew = true;
        while grew {
            grew = false;
            for blk in &self.blocks {
                for &id in &blk.body {
                    if !stale.contains(&id) && self.wc_reads_any(id, &stale) {
                        stale.insert(id);
                        grew = true;
                    }
                }
            }
        }
        loop {
            let uses = self.wc_use_counts();
            let mut dead: HashSet<u32> = HashSet::default();
            for blk in &self.blocks {
                for &id in &blk.body {
                    if uses[id as usize] == 0
                        && stale.contains(&id)
                        && self.class(&effects, id) == Effect::Pure
                    {
                        dead.insert(id);
                    }
                }
            }
            if dead.is_empty() {
                return;
            }
            for b in 0..self.blocks.len() {
                self.remove_body_insts(b, |id| dead.contains(&id));
            }
        }
    }

    fn wc_read_only_by(&self, values: &HashSet<u32>, readers: &HashSet<u32>) -> bool {
        self.blocks.iter().all(|blk| {
            blk.phis
                .iter()
                .chain(&blk.body)
                .all(|&id| readers.contains(&id) || !self.wc_reads_any(id, values))
        })
    }

    // ---------------------------------------------------------------------
    // Pass 7: Exact LDS Dataflow & Concrete-Evaluated Disjoint-Write Barrier Elim
    // ---------------------------------------------------------------------

    fn eliminate_redundant_tgsm_barriers(&mut self, ctx: &OptContext) -> bool {
        let group_size = ctx.threads.map_or(0, |t| t[0] * t[1] * t[2]);
        let lds_state = self.resolve_lds_state();
        let lds_global = match lds_state {
            LdsState::Valid { global, .. } => Some(global),
            LdsState::Absent => None,
            LdsState::Unsupported => return false,
        };
        let tree = self.dominator_tree();
        let blk_guard = self.wc_compute_single_thread_blocks(&tree);
        let effects = self.effects();
        let uses = self.wc_use_counts();

        let mut acc_by_inst: HashMap<u32, LdsAccess> = HashMap::default();
        if let Some(lg) = lds_global {
            for &b in &tree.order {
                for &id in &self.blocks[b].body {
                    match &self.insts[id as usize].op {
                        Op::Load(ptr) => {
                            if let Some(idx) = self.wc_lds_gep(*ptr, lg) {
                                let region = self.wc_lds_index_region(idx, group_size);
                                let st = blk_guard[b].or_else(|| self.wc_load_single_thread_observer(id));
                                acc_by_inst.insert(
                                    id,
                                    LdsAccess { kind: AccessKind::Read, region, single_thread: st },
                                );
                            }
                        }
                        Op::Store(ptr, val) => {
                            if let Some(idx) = self.wc_lds_gep(*ptr, lg) {
                                let cond_v = self.wc_block_entry_cond(b, &tree);
                                let region = self.wc_lds_store_region(idx, cond_v, blk_guard[b], group_size);
                                let const_val = self.int_k(*val).map(|(_, k)| k as u32).or_else(|| {
                                    let Some((ec, true)) = cond_v else { return None };
                                    let V::Inst(vi) = *val else { return None };
                                    if let Op::Select(sc, tv, _) = self.insts[vi as usize].op
                                        && self.wc_implies(ec, sc)
                                    {
                                        self.int_k(tv).map(|(_, k)| k as u32)
                                    } else {
                                        None
                                    }
                                });
                                acc_by_inst.insert(
                                    id,
                                    LdsAccess {
                                        kind: AccessKind::Write { const_val },
                                        region,
                                        single_thread: blk_guard[b],
                                    },
                                );
                            }
                        }
                        Op::AtomicRmw(rmw, ptr, _) => {
                            if let Some(idx) = self.wc_lds_gep(*ptr, lg) {
                                let cond_v = self.wc_block_entry_cond(b, &tree);
                                let region = self.wc_lds_store_region(idx, cond_v, blk_guard[b], group_size);
                                acc_by_inst.insert(
                                    id,
                                    LdsAccess {
                                        kind: AccessKind::Atomic {
                                            rmw: *rmw,
                                            result_used: uses[id as usize] != 0,
                                        },
                                        region,
                                        single_thread: blk_guard[b],
                                    },
                                );
                            }
                        }
                        Op::CmpXchg(ptr, _, _) => {
                            if self.wc_lds_gep(*ptr, lg).is_some() {
                                acc_by_inst.insert(
                                    id,
                                    LdsAccess {
                                        kind: AccessKind::Write { const_val: None },
                                        region: LdsRegion::Top,
                                        single_thread: None,
                                    },
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut changed = false;
        loop {
            let mut deleted_one = None;
            let mut candidates: Vec<(usize, usize, u32)> = Vec::new();
            for &b in &tree.order {
                for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                    if let Some(m) = self.barrier_mode(id)
                        && (m & !(BARRIER_SYNC | BARRIER_TGSM)) == 0
                    {
                        candidates.push((b, pos, id));
                    }
                }
            }
            for (b, pos, bar_id) in candidates {
                if self.wc_is_tgsm_barrier_redundant(b, pos, &tree, &effects, &acc_by_inst) {
                    deleted_one = Some((b, bar_id));
                    break;
                }
            }
            if let Some((b, bar_id)) = deleted_one {
                self.remove_body_insts(b, |id| id == bar_id);
                changed = true;
            } else {
                break;
            }
        }
        changed
    }

    fn wc_is_tgsm_sync_barrier(&self, id: u32) -> bool {
        self.barrier_mode(id)
            .is_some_and(|m| (m & (BARRIER_SYNC | BARRIER_TGSM)) == (BARRIER_SYNC | BARRIER_TGSM))
    }

    fn wc_is_tgsm_barrier_redundant(
        &self,
        bar_blk: usize,
        bar_pos: usize,
        tree: &Tree,
        effects: &[Effect],
        acc_by_inst: &HashMap<u32, LdsAccess>,
    ) -> bool {
        let bar_id = self.blocks[bar_blk].body[bar_pos];
        let mut before_lds: Vec<&LdsAccess> = Vec::new();
        let mut before_any_uav_wr = false;
        {
            let mut hit_bar = false;
            for &id in self.blocks[bar_blk].body[..bar_pos].iter().rev() {
                if self.wc_is_tgsm_sync_barrier(id) {
                    hit_bar = true;
                    break;
                }
                if let Some(a) = acc_by_inst.get(&id) {
                    before_lds.push(a);
                }
                let eff = self.wc_mem_effect(id, effects);
                before_any_uav_wr |= eff.uav_write || eff.uav_atomic || eff.rov;
            }
            if !hit_bar {
                let mut seen_blk: HashSet<usize> = HashSet::default();
                let mut work: Vec<usize> = tree.preds[bar_blk].clone();
                while let Some(pb) = work.pop() {
                    if !seen_blk.insert(pb) {
                        continue;
                    }
                    let mut p_hit_bar = false;
                    for &id in self.blocks[pb].body.iter().rev() {
                        if id == bar_id || self.wc_is_tgsm_sync_barrier(id) {
                            p_hit_bar = true;
                            break;
                        }
                        if let Some(a) = acc_by_inst.get(&id) {
                            before_lds.push(a);
                        }
                        let eff = self.wc_mem_effect(id, effects);
                        before_any_uav_wr |= eff.uav_write || eff.uav_atomic || eff.rov;
                    }
                    if !p_hit_bar {
                        for &pp in &tree.preds[pb] {
                            work.push(pp);
                        }
                    }
                }
            }
        }

        if before_lds.is_empty() && !before_any_uav_wr {
            return true;
        }

        let mut after_lds: Vec<&LdsAccess> = Vec::new();
        let mut after_any_uav_wr = false;
        {
            let mut hit_bar = false;
            for &id in &self.blocks[bar_blk].body[bar_pos + 1..] {
                if self.wc_is_tgsm_sync_barrier(id) {
                    hit_bar = true;
                    break;
                }
                if let Some(a) = acc_by_inst.get(&id) {
                    after_lds.push(a);
                }
                let eff = self.wc_mem_effect(id, effects);
                after_any_uav_wr |= eff.uav_write || eff.uav_atomic || eff.rov;
            }
            if !hit_bar {
                let mut seen_blk: HashSet<usize> = HashSet::default();
                let mut work: Vec<usize> = successors(self.blocks[bar_blk].term).to_vec();
                while let Some(sb) = work.pop() {
                    if !seen_blk.insert(sb) {
                        continue;
                    }
                    let mut s_hit_bar = false;
                    for &id in &self.blocks[sb].body {
                        if id == bar_id || self.wc_is_tgsm_sync_barrier(id) {
                            s_hit_bar = true;
                            break;
                        }
                        if let Some(a) = acc_by_inst.get(&id) {
                            after_lds.push(a);
                        }
                        let eff = self.wc_mem_effect(id, effects);
                        after_any_uav_wr |= eff.uav_write || eff.uav_atomic || eff.rov;
                    }
                    if !s_hit_bar {
                        for &ss in successors(self.blocks[sb].term).iter() {
                            work.push(ss);
                        }
                    }
                }
            }
        }

        if after_lds.is_empty() && !after_any_uav_wr {
            return true;
        }

        for a in &before_lds {
            for b in &after_lds {
                if Self::wc_accesses_hazard(a, b) {
                    return false;
                }
            }
        }
        true
    }

    fn wc_accesses_hazard(a: &LdsAccess, b: &LdsAccess) -> bool {
        if a.kind == AccessKind::Read && b.kind == AccessKind::Read {
            return false;
        }
        if !a.region.overlaps(&b.region) {
            return false;
        }
        if a.single_thread.is_some() && a.single_thread == b.single_thread {
            return false;
        }
        if let (
            AccessKind::Write { const_val: Some(va) },
            AccessKind::Write { const_val: Some(vb) },
        ) = (a.kind, b.kind)
            && va == vb
        {
            return false;
        }
        if let (
            AccessKind::Atomic { rmw: ra, result_used: false },
            AccessKind::Atomic { rmw: rb, result_used: false },
        ) = (a.kind, b.kind)
            && ra == rb
            && matches!(
                ra,
                Rmw::Add | Rmw::And | Rmw::Or | Rmw::Xor | Rmw::Min | Rmw::Max | Rmw::UMin | Rmw::UMax
            )
        {
            return false;
        }
        true
    }

    fn wc_load_single_thread_observer(&self, load_id: u32) -> Option<u32> {
        let Op::Load(ptr) = self.insts[load_id as usize].op else {
            return None;
        };
        let V::Inst(gi) = ptr else { return None };
        let Op::Gep(_, _, idxs) = &self.insts[gi as usize].op else {
            return None;
        };
        let idx = *idxs.get(1)?;
        let cand_t0 = self.wc_find_single_thread_in_expr(idx, 6)?;
        if self.wc_only_observed_by_thread(V::Inst(load_id), cand_t0) {
            Some(cand_t0)
        } else {
            None
        }
    }

    fn wc_find_single_thread_in_expr(&self, v: V, depth: u8) -> Option<u32> {
        if depth == 0 {
            return None;
        }
        let V::Inst(i) = v else { return None };
        match &self.insts[i as usize].op {
            Op::Select(c, t, f) => self
                .wc_single_thread_pred(*c, false)
                .or_else(|| self.wc_find_single_thread_in_expr(*t, depth - 1))
                .or_else(|| self.wc_find_single_thread_in_expr(*f, depth - 1)),
            Op::Bin(_, a, b, _) | Op::Cmp(_, a, b) => self
                .wc_find_single_thread_in_expr(*a, depth - 1)
                .or_else(|| self.wc_find_single_thread_in_expr(*b, depth - 1)),
            Op::Cast(_, a) => self.wc_find_single_thread_in_expr(*a, depth - 1),
            _ => None,
        }
    }

    fn wc_block_entry_cond(&self, b: usize, tree: &Tree) -> Option<(V, bool)> {
        if tree.preds[b].len() != 1 {
            return None;
        }
        let p = tree.preds[b][0];
        let Some(Term::CondBr(c, t, f)) = self.blocks[p].term else {
            return None;
        };
        if t == b && f != b {
            Some((c, true))
        } else if f == b && t != b {
            Some((c, false))
        } else {
            None
        }
    }

    pub(super) fn wc_lds_store_region(
        &self,
        idx: V,
        entry_cond: Option<(V, bool)>,
        single_t0: Option<u32>,
        group_size: u32,
    ) -> LdsRegion {
        if let Some((32, k)) = self.int_k(idx) {
            return LdsRegion::exact_single(k as u32);
        }
        // Unwrap `lshr(select(entry_cond, shl(dword_v, 2), _), 2)` or `select(in_bounds, lshr(...), 0)`
        // or constant-under-entry_cond `lshr(add(select(c, K, _), C), 2)`!
        let mut eff_idx = idx;
        if let Some((ec, true)) = entry_cond {
            if let V::Inst(si) = eff_idx
                && let Op::Select(_, t_v, f_v) = self.insts[si as usize].op
                && self.int_k(f_v) == Some((32, 0))
                && let V::Inst(li) = t_v
                && matches!(self.insts[li as usize].op, Op::Bin(Bin::LShr, _, _, _))
            {
                eff_idx = t_v;
            }
            if let V::Inst(li) = eff_idx
                && let Op::Bin(Bin::LShr, V::Inst(arg_i), sh, _) = self.insts[li as usize].op
                && self.int_k(sh) == Some((32, 2))
            {
                match self.insts[arg_i as usize].op {
                    Op::Select(sc, V::Inst(bi), _)
                        if self.wc_implies(ec, sc) =>
                    {
                        if let Op::Bin(Bin::Shl, dword_v, sh2, _) = self.insts[bi as usize].op
                            && self.int_k(sh2) == Some((32, 2))
                        {
                            eff_idx = dword_v;
                        }
                    }
                    Op::Bin(Bin::Add, a, b_op, _) => {
                        let eval_const = |v: V| -> Option<u32> {
                            if let Some((32, k)) = self.int_k(v) {
                                return Some(k as u32);
                            }
                            if let V::Inst(vi) = v
                                && let Op::Select(sc, tv, _) = self.insts[vi as usize].op
                                && self.wc_implies(ec, sc)
                                && let Some((32, k)) = self.int_k(tv)
                            {
                                return Some(k as u32);
                            }
                            None
                        };
                        if let (Some(ka), Some(kb)) = (eval_const(a), eval_const(b_op)) {
                            let slot = ka.wrapping_add(kb) >> 2;
                            return LdsRegion::exact_single(slot);
                        }
                    }
                    _ => {}
                }
            }
        }
        if let Some((32, k)) = self.int_k(eff_idx) {
            return LdsRegion::exact_single(k as u32);
        }
        if group_size > 0 && group_size <= 1024 {
            let mut bits: Vec<u64> = Vec::new();
            let mut all_eval = true;
            let mut any_active = false;
            let range = if let Some(t0) = single_t0 {
                t0..=t0
            } else {
                0..=(group_size - 1)
            };
            for t in range {
                if let Some((cv, sense)) = entry_cond
                    && let Some(TidVal::I1(b)) = self.wc_eval_tid_expr(cv, t, 24)
                    && b != sense
                {
                    continue;
                }
                match self.wc_eval_tid_expr(eff_idx, t, 24) {
                    Some(TidVal::I32(slot)) if slot < 8192 => {
                        any_active = true;
                        let w = (slot / 64) as usize;
                        if bits.len() <= w {
                            bits.resize(w + 1, 0);
                        }
                        bits[w] |= 1u64 << (slot % 64);
                    }
                    _ => {
                        all_eval = false;
                        break;
                    }
                }
            }
            if all_eval {
                if !any_active {
                    return LdsRegion::Exact(Vec::new());
                }
                return LdsRegion::Exact(bits);
            }
        }
        self.wc_lds_index_region(eff_idx, group_size)
    }

    fn wc_lds_index_region(&self, idx: V, group_size: u32) -> LdsRegion {
        if let Some((32, k)) = self.int_k(idx) {
            return LdsRegion::exact_single(k as u32);
        }
        if let Some((lo, hi)) = self.wc_u32_interval(idx, group_size, 10) {
            return LdsRegion::Interval(lo, hi);
        }
        LdsRegion::Top
    }

    pub(super) fn wc_u32_interval(&self, v: V, group_size: u32, depth: u8) -> Option<(u32, u32)> {
        if depth == 0 {
            return None;
        }
        if let Some((32, k)) = self.int_k(v) {
            return Some((k as u32, k as u32));
        }
        if self.wc_is_tid(v) {
            return (group_size > 0).then(|| (0, group_size - 1));
        }
        if self.wc_is_console_lane(v) {
            return Some((0, 63));
        }
        let V::Inst(i) = v else { return None };
        match &self.insts[i as usize].op {
            Op::Select(cond, t_v, f_v) => {
                if let V::Inst(ci) = *cond
                    && let Op::Cmp(pred::IULT, a, b) = self.insts[ci as usize].op
                    && a == *t_v
                    && let Some((32, n)) = self.int_k(b)
                    && n > 0
                    && self.int_k(*f_v).is_some_and(|(_, fk)| fk < n)
                {
                    return Some((0, (n as u32) - 1));
                }
                let (t0, t1) = self.wc_u32_interval(*t_v, group_size, depth - 1)?;
                let (f0, f1) = self.wc_u32_interval(*f_v, group_size, depth - 1)?;
                Some((t0.min(f0), t1.max(f1)))
            }
            Op::Bin(Bin::Add, a, b, _) => {
                let (a0, a1) = self.wc_u32_interval(*a, group_size, depth - 1)?;
                let (b0, b1) = self.wc_u32_interval(*b, group_size, depth - 1)?;
                Some((a0.checked_add(b0)?, a1.checked_add(b1)?))
            }
            Op::Bin(Bin::Mul, a, b, _) => {
                let (a0, a1) = self.wc_u32_interval(*a, group_size, depth - 1)?;
                let (b0, b1) = self.wc_u32_interval(*b, group_size, depth - 1)?;
                Some((a0.checked_mul(b0)?, a1.checked_mul(b1)?))
            }
            Op::Bin(Bin::Shl, a, b, _) => {
                let (a0, a1) = self.wc_u32_interval(*a, group_size, depth - 1)?;
                let (_, sh) = self.int_k(*b)?;
                if sh >= 32 {
                    return None;
                }
                let sh = sh as u32;
                Some(((u64::from(a0) << sh).try_into().ok()?, (u64::from(a1) << sh).try_into().ok()?))
            }
            Op::Bin(Bin::LShr, a, b, _) => {
                let (a0, a1) = self.wc_u32_interval(*a, group_size, depth - 1)?;
                let (_, sh) = self.int_k(*b)?;
                if sh >= 32 {
                    return None;
                }
                Some((a0 >> (sh as u32), a1 >> (sh as u32)))
            }
            Op::Bin(Bin::And, a, b, _) => {
                if let Some((32, m)) = self.int_k(*b) {
                    let m = m as u32;
                    let hi = self.wc_u32_interval(*a, group_size, depth - 1).map_or(m, |(_, a1)| a1.min(m));
                    return Some((0, hi));
                }
                if let Some((32, m)) = self.int_k(*a) {
                    let m = m as u32;
                    let hi = self.wc_u32_interval(*b, group_size, depth - 1).map_or(m, |(_, b1)| b1.min(m));
                    return Some((0, hi));
                }
                None
            }
            Op::Bin(Bin::Xor, a, b, _) => {
                if self.int_k(*b) == Some((32, 1)) {
                    let (a0, a1) = self.wc_u32_interval(*a, group_size, depth - 1)?;
                    return Some((a0 & !1, a1 | 1));
                }
                if self.int_k(*a) == Some((32, 1)) {
                    let (b0, b1) = self.wc_u32_interval(*b, group_size, depth - 1)?;
                    return Some((b0 & !1, b1 | 1));
                }
                None
            }
            Op::Call(f, _) if self.wc_dx_name(*f) == "waveGetLaneIndex" => Some((0, 31)),
            Op::Phi(inc) if inc.len() == 2 => {
                // Bounded induction variable: `phi [0, pre], [next, latch]` where `next = add(phi, 1)`
                // and `latch` exits when `next == N` (or `next > N-1`) -> `[0, N - 1]`!
                let (v0, p0) = inc[0];
                let (v1, p1) = inc[1];
                let (init_v, next_v, latch) = if self.int_k(v0) == Some((32, 0)) {
                    (v0, v1, p1)
                } else if self.int_k(v1) == Some((32, 0)) {
                    (v1, v0, p0)
                } else {
                    return None;
                };
                let _ = init_v;
                let V::Inst(ni) = next_v else { return None };
                let Op::Bin(Bin::Add, na, nb, _) = self.insts[ni as usize].op else {
                    return None;
                };
                let is_step1 = (na == v && self.int_k(nb) == Some((32, 1)))
                    || (nb == v && self.int_k(na) == Some((32, 1)));
                if !is_step1 {
                    return None;
                }
                let def_blk = self.wc_def_blocks();
                let hdr = def_blk[i as usize];
                let Some(Term::CondBr(cond, t_dst, f_dst)) = self.blocks[latch].term else {
                    return None;
                };
                if t_dst != hdr && f_dst != hdr {
                    return None;
                }
                let exit_when_true = f_dst == hdr;
                // Extract `icmp eq(next_v, N)` or `icmp ugt(next_v, N-1)` from `cond` (including `or(cmp, _)`).
                let bound = self.wc_extract_iv_bound(cond, next_v, exit_when_true)?;
                (bound > 0).then(|| (0, bound - 1))
            }
            _ => None,
        }
    }

    fn wc_extract_iv_bound(&self, cond: V, next_v: V, exit_when_true: bool) -> Option<u32> {
        let V::Inst(ci) = cond else { return None };
        match self.insts[ci as usize].op {
            Op::Bin(Bin::Or, a, b, _) if exit_when_true => {
                self.wc_extract_iv_bound(a, next_v, true)
                    .or_else(|| self.wc_extract_iv_bound(b, next_v, true))
            }
            Op::Cmp(pred::EQ, a, b) if exit_when_true => {
                if a == next_v && let Some((32, n)) = self.int_k(b) {
                    Some(n as u32)
                } else if b == next_v && let Some((32, n)) = self.int_k(a) {
                    Some(n as u32)
                } else {
                    None
                }
            }
            Op::Cmp(pred::IUGT, a, b) if exit_when_true => {
                if a == next_v && let Some((32, n)) = self.int_k(b) {
                    (n as u32).checked_add(1)
                } else {
                    None
                }
            }
            Op::Cmp(pred::IULT, a, b) if !exit_when_true => {
                if a == next_v && let Some((32, n)) = self.int_k(b) {
                    Some(n as u32)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Pass 2C: Workgroup-wide `gone_slot` `WaveAnyTrue(tid == C)` (reducing all `G/32` waves)
    /// evaluates identically to `true` when `C < G` (e.g., `b8f3f797` L483)!
    fn simplify_workgroup_single_thread_any_true(&mut self, ctx: &OptContext) -> bool {
        let LdsState::Valid { global: lds_global, .. } = self.resolve_lds_state() else {
            return false;
        };
        let group_size = ctx.threads.map_or(0, |t| t[0] * t[1] * t[2]);
        let n_waves = group_size.div_ceil(32);
        if n_waves < 3 {
            return false;
        }
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let body = self.blocks[b].body.clone();
            for (pos, &bar_id) in body.iter().enumerate() {
                if self.barrier_mode(bar_id) != Some(BARRIER_SYNC | BARRIER_TGSM) || pos == 0 {
                    continue;
                }
                let st_id = body[pos - 1];
                let Op::Store(st_ptr, st_val) = self.insts[st_id as usize].op else {
                    continue;
                };
                let Some(st_idx) = self.wc_lds_gep(st_ptr, lds_global) else {
                    continue;
                };
                // Expect `st_idx = K + (tid >> 5)`
                let V::Inst(si) = st_idx else { continue };
                let Op::Bin(Bin::Add, sa, sb, _) = self.insts[si as usize].op else {
                    continue;
                };
                let is_w32 = |v: V| -> bool {
                    let V::Inst(vi) = v else { return false };
                    matches!(self.insts[vi as usize].op, Op::Bin(Bin::LShr, t, k, _) if self.wc_is_tid(t) && self.int_k(k) == Some((32, 5)))
                };
                let base_k = if is_w32(sb) && let Some((32, k)) = self.int_k(sa) {
                    k as u32
                } else if is_w32(sa) && let Some((32, k)) = self.int_k(sb) {
                    k as u32
                } else {
                    continue;
                };
                // Expect `st_val = zext(waveAnyTrue(cond))` where `cond` is exact `tid == C` with `C < group_size`!
                let Some(HalfExchangeKind::WaveAnyTrue(cond)) = self.wc_classify_exchange_val(st_val) else {
                    continue;
                };
                let Some(t0) = self.wc_single_thread_pred(cond, true) else {
                    continue;
                };
                if t0 >= group_size {
                    continue;
                }
                // Scan after `bar_id` for loads of `base_k + 0 .. base_k + n_waves - 1` OR'd together!
                let mut loaded_slots: HashSet<u32> = HashSet::default();
                let mut load_ids: Vec<u32> = Vec::new();
                let mut last_or: Option<u32> = None;
                let mut ors: HashSet<u32> = HashSet::default();
                let mut saw_trailing_bar = false;
                let mut ne_inst: Option<u32> = None;
                let mut scan = pos + 1;
                while scan < body.len() {
                    let id = body[scan];
                    if self.barrier_mode(id) == Some(BARRIER_SYNC | BARRIER_TGSM) {
                        if loaded_slots.len() as u32 == n_waves && !saw_trailing_bar {
                            saw_trailing_bar = true;
                            scan += 1;
                            continue;
                        }
                        break;
                    }
                    match &self.insts[id as usize].op {
                        Op::Load(p) => {
                            if let Some(li) = self.wc_lds_gep(*p, lds_global)
                                && let Some((32, k)) = self.int_k(li)
                                && (k as u32) >= base_k
                                && (k as u32) < base_k + n_waves
                            {
                                loaded_slots.insert(k as u32);
                                load_ids.push(id);
                            } else {
                                break;
                            }
                        }
                        Op::Gep(..) => {}
                        Op::Bin(Bin::Or, _, _, _) => {
                            last_or = Some(id);
                            ors.insert(id);
                        }
                        Op::Cmp(pred::NE, a, b_op)
                            if last_or.is_some()
                                && ((*a == V::Inst(last_or.unwrap()) && self.int_k(*b_op) == Some((32, 0)))
                                    || (*b_op == V::Inst(last_or.unwrap()) && self.int_k(*a) == Some((32, 0)))) =>
                        {
                            ne_inst = Some(id);
                            break;
                        }
                        _ => break,
                    }
                    scan += 1;
                }
                if loaded_slots.len() as u32 != n_waves {
                    continue;
                }
                let Some(or_id) = last_or else { continue };
                let mut folded: HashSet<u32> = load_ids.iter().copied().collect();
                folded.extend(ors.iter().copied().filter(|&id| id != or_id));
                if !self.wc_read_only_by(&folded, &ors) {
                    continue;
                }
                let k1 = self.i32(1);
                self.replace_uses(V::Inst(or_id), k1);
                if let Some(ne) = ne_inst {
                    let ktrue = self.bool(true);
                    self.replace_uses(V::Inst(ne), ktrue);
                }
                let mut to_rem: HashSet<u32> = HashSet::default();
                to_rem.insert(st_id);
                for lid in load_ids {
                    to_rem.insert(lid);
                }
                self.remove_body_insts(b, |id| to_rem.contains(&id));
                self.wc_remove_dead_readers(to_rem);
                changed = true;
                break;
            }
        }
        changed
    }

    /// Pass 8: Compact `@lds` on exchange-only compute shaders (`ctx.title_lds_dwords == 0`,
    /// e.g. `191ecaed` `544 B -> 64 B`) when all remaining `@lds` accesses are 2-slot cross-half
    /// exchanges, assigning them to alternating 2-dword banks (`4 * waves` dwords total)!
    fn compact_exchange_only_lds(&mut self, ctx: &OptContext) -> bool {
        let LdsState::Valid { global: lds_global, dwords: lds_dwords } = self.resolve_lds_state() else {
            return false;
        };
        let group_size = ctx.threads.map_or(0, |t| t[0] * t[1] * t[2]);
        if group_size < 64 || !group_size.is_multiple_of(64) {
            return false;
        }
        let waves = group_size / 64;
        let exchanges = self.wc_find_half_exchanges(lds_global, group_size);
        if exchanges.is_empty() || exchanges.len() > 8 {
            return false;
        }
        let compact_dwords = 2 * (exchanges.len() as u32) * waves;
        if lds_dwords <= compact_dwords {
            return false;
        }
        // Each exchange gets its own disjoint `2 * waves` bank (strictly injective remapping of
        // live exchange slots, sound even when exchanges sit inside loops).
        // Verify EVERY LDS Load/Store/Atomic in the entire shader belongs to one of `exchanges`!
        let mut covered: HashSet<u32> = HashSet::default();
        for ex in &exchanges {
            if !ex.is_console_wave_pair || ex.hi_load.is_none() || ex.trailing_bar.is_some() {
                return false;
            }
            for &s in &ex.store_insts {
                covered.insert(s);
            }
            covered.insert(ex.lo_load);
            covered.insert(ex.hi_load.unwrap());
        }
        for blk in &self.blocks {
            for &id in &blk.body {
                match self.insts[id as usize].op {
                    Op::Load(p) | Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, _, _)
                        if self.wc_lds_gep(p, lds_global).is_some() =>
                    {
                        if !covered.contains(&id) {
                            return false;
                        }
                    }
                    _ => {}
                }
            }
        }
        let Some(tid_v) = self.wc_find_dominating_tid(0) else {
            return false;
        };
        let V::Global(gidx) = lds_global else { return false };
        if !self.wc_resize_lds_global(gidx, compact_dwords) {
            return false;
        }
        let TypeDef::Ptr(arr_ty, _) = self.types[self.type_of(lds_global).0 as usize] else {
            return false;
        };
        let i32t = self.int(32);
        let elem_ptr_ty = self.ptr_in(i32t, 3);
        let k6 = self.i32(6);
        let k5 = self.i32(5);
        let k1 = self.i32(1);
        let k0 = self.i32(0);

        let stride = 2 * (exchanges.len() as u32);
        let k_stride = self.i32(stride);
        for (idx, ex) in exchanges.iter().enumerate() {
            let bank_off = (idx as u32) * 2;
            let b = ex.block;
            let Some(st_pos) = self.blocks[b].body.iter().position(|&id| id == ex.store_insts[0]) else {
                continue;
            };
            let w_id = self.wc_insert_inst(b, st_pos, i32t, Op::Bin(Bin::LShr, tid_v, k6, 0));
            let w_base = self.wc_insert_inst(b, st_pos + 1, i32t, Op::Bin(Bin::Mul, w_id, k_stride, 0));
            let bank_base = if bank_off == 0 {
                w_base
            } else {
                let kb = self.i32(bank_off);
                self.wc_insert_inst(b, st_pos + 2, i32t, Op::Bin(Bin::Add, w_base, kb, 0))
            };
            let ins_off = if bank_off == 0 { 2 } else { 3 };
            let t_shr5 = self.wc_insert_inst(b, st_pos + ins_off, i32t, Op::Bin(Bin::LShr, tid_v, k5, 0));
            let half = self.wc_insert_inst(b, st_pos + ins_off + 1, i32t, Op::Bin(Bin::And, t_shr5, k1, 0));
            let st_idx = self.wc_insert_inst(b, st_pos + ins_off + 2, i32t, Op::Bin(Bin::Add, bank_base, half, 0));
            let st_ptr = self.wc_insert_inst(b, st_pos + ins_off + 3, elem_ptr_ty, Op::Gep(arr_ty, lds_global, vec![k0, st_idx]));
            let lo_ptr = self.wc_insert_inst(b, st_pos + ins_off + 4, elem_ptr_ty, Op::Gep(arr_ty, lds_global, vec![k0, bank_base]));
            let hi_idx = self.wc_insert_inst(b, st_pos + ins_off + 5, i32t, Op::Bin(Bin::Add, bank_base, k1, 0));
            let hi_ptr = self.wc_insert_inst(b, st_pos + ins_off + 6, elem_ptr_ty, Op::Gep(arr_ty, lds_global, vec![k0, hi_idx]));

            if let Op::Store(ref mut p, _) = self.insts[ex.store_insts[0] as usize].op {
                *p = st_ptr;
            }
            if let Op::Load(ref mut p) = self.insts[ex.lo_load as usize].op {
                *p = lo_ptr;
            }
            if let Op::Load(ref mut p) = self.insts[ex.hi_load.unwrap() as usize].op {
                *p = hi_ptr;
            }
        }
        true
    }

    /// Bound an exchange address without assuming a one-to-one mapping between host
    /// lanes and flat thread IDs. With G a multiple of 32, even the relabelled ID
    /// (first(flat) & !31) + lane is at most (G - 32) + 31. Reject overflow,
    /// unknown loop counts and nonconstant shifts. A mask alone gives a valid cap.
    fn wc_scratch_max(&self, v: V, group: u32, depth: u8) -> Option<u32> {
        if depth == 0 {
            return None;
        }
        if let Some((32, n)) = self.int_k(v) {
            return Some(n as u32);
        }
        if self.wc_is_tid(v) {
            return Some(group - 1);
        }
        let V::Inst(i) = v else { return None };
        let bound = |x| self.wc_scratch_max(x, group, depth - 1);
        match self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b, _) => bound(a).into_iter().chain(bound(b)).min(),
            Op::Bin(Bin::Add, a, b, _) => bound(a)?.checked_add(bound(b)?),
            Op::Bin(Bin::Mul, a, b, _) => bound(a)?.checked_mul(bound(b)?),
            Op::Bin(Bin::Shl | Bin::LShr, a, b, _) => {
                let (32, shift @ 0..=31) = self.int_k(b)? else { return None };
                if matches!(self.insts[i as usize].op, Op::Bin(Bin::Shl, ..)) {
                    bound(a)?.checked_mul(1 << shift)
                } else {
                    Some(bound(a)? >> shift)
                }
            }
            Op::Select(_, a, b) => Some(bound(a)?.max(bound(b)?)),
            _ => None,
        }
    }

    /// Trim an unused suffix after final DCE. Unlike exchange repacking, this changes
    /// no address, alias, instruction order or synchronisation. Every shared pointer
    /// must be a direct dword GEP with a proven bound, used only as a memory address.
    pub(super) fn trim_wave32_lds(&mut self, ctx: &OptContext) -> bool {
        if !ctx.is_compute || ctx.host_wave != 32 || ctx.wave_size != Some(32) || self.lane_pairs {
            return false;
        }
        let Some(dims) = ctx.threads else { return false };
        let group = dims.into_iter().product::<u32>();
        if !(64..=1024).contains(&group) || !group.is_multiple_of(64)
            || crate::emit::by_hash::keep_lds_size()
        {
            return false;
        }
        let LdsState::Valid { global, dwords } = self.resolve_lds_state() else { return false };
        let V::Global(g) = global else { return false };
        if self.mds.iter().any(|md| matches!(md, MdDef::Value(_, v) if *v == global)) {
            return false;
        }
        let mut used = 0;
        for b in &self.blocks {
            for &id in b.phis.iter().chain(&b.body) {
                let op = &self.insts[id as usize].op;
                if let Op::Gep(_, base, _) = op && *base == global {
                    let Some(idx) = self.wc_lds_gep(V::Inst(id), global) else { return false };
                    let Some(hi) = self.wc_scratch_max(idx, group, 12) else { return false };
                    if hi >= dwords - 1 {
                        return false;
                    }
                    used = used.max(hi + 1);
                    continue;
                }
                let mut escaped = false;
                for_each_operand(op, |v| {
                    if v == global || (matches!(v, V::Inst(_)) && self.wc_is_lds_ptr(v)
                        && !matches!(op, Op::Load(p) | Op::Store(p, _) | Op::AtomicRmw(_, p, _)
                            | Op::CmpXchg(p, _, _) if *p == v && self.wc_lds_gep(v, global).is_some()))
                    {
                        escaped = true;
                    }
                });
                if escaped {
                    return false;
                }
            }
        }
        used > 0 && self.wc_resize_lds_global(g, used)
    }

    pub(super) fn wc_eval_tid_expr(&self, v: V, t: u32, depth: u8) -> Option<TidVal> {
        if depth == 0 {
            return None;
        }
        if let Some((bits, k)) = self.int_k(v) {
            return match bits {
                1 => Some(TidVal::I1(k != 0)),
                32 => Some(TidVal::I32(k as u32)),
                _ => None,
            };
        }
        if self.wc_is_tid(v) {
            return Some(TidVal::I32(t));
        }
        if self.wc_is_console_lane(v) {
            return Some(TidVal::I32(t & 63));
        }
        let V::Inst(i) = v else { return None };
        match &self.insts[i as usize].op {
            Op::Call(f, args) => match self.wc_dx_name(*f) {
                "waveGetLaneIndex" => Some(TidVal::I32(t & 31)),
                "binary.i32" => {
                    let (_, op) = self.int_k(*args.first()?)?;
                    let TidVal::I32(a) = self.wc_eval_tid_expr(*args.get(1)?, t, depth - 1)? else {
                        return None;
                    };
                    let TidVal::I32(b) = self.wc_eval_tid_expr(*args.get(2)?, t, depth - 1)? else {
                        return None;
                    };
                    match op {
                        39 => Some(TidVal::I32(a.max(b))),
                        40 => Some(TidVal::I32(a.min(b))),
                        _ => None,
                    }
                }
                _ => None,
            },
            Op::Bin(op, a, b, _) => {
                let va = self.wc_eval_tid_expr(*a, t, depth - 1)?;
                let vb = self.wc_eval_tid_expr(*b, t, depth - 1)?;
                match (va, vb) {
                    (TidVal::I32(x), TidVal::I32(y)) => Some(TidVal::I32(match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::Shl => x.wrapping_shl(y & 31),
                        Bin::LShr => x.wrapping_shr(y & 31),
                        Bin::AShr => ((x as i32).wrapping_shr(y & 31)) as u32,
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        _ => return None,
                    })),
                    (TidVal::I1(x), TidVal::I1(y)) => Some(TidVal::I1(match op {
                        Bin::And => x && y,
                        Bin::Or => x || y,
                        Bin::Xor => x ^ y,
                        _ => return None,
                    })),
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) => {
                let TidVal::I32(x) = self.wc_eval_tid_expr(*a, t, depth - 1)? else {
                    return None;
                };
                let TidVal::I32(y) = self.wc_eval_tid_expr(*b, t, depth - 1)? else {
                    return None;
                };
                let r = match *p {
                    pred::EQ => x == y,
                    pred::NE => x != y,
                    pred::IULT => x < y,
                    pred::IULE => x <= y,
                    pred::IUGT => x > y,
                    pred::IUGE => x >= y,
                    pred::SLT => (x as i32) < (y as i32),
                    pred::SLE => (x as i32) <= (y as i32),
                    pred::SGT => (x as i32) > (y as i32),
                    pred::SGE => (x as i32) >= (y as i32),
                    _ => return None,
                };
                Some(TidVal::I1(r))
            }
            Op::Select(c, tv, fv) => {
                let TidVal::I1(cond) = self.wc_eval_tid_expr(*c, t, depth - 1)? else {
                    return None;
                };
                if cond {
                    self.wc_eval_tid_expr(*tv, t, depth - 1)
                } else {
                    self.wc_eval_tid_expr(*fv, t, depth - 1)
                }
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_compute_ctx(threads: u32, title_lds_dwords: u32) -> OptContext {
        let mut ctx = OptContext::default();
        ctx.is_compute = true;
        ctx.host_wave = 32;
        ctx.threads = Some([threads, 1, 1]);
        ctx.title_lds_dwords = title_lds_dwords;
        ctx
    }

    fn count_barriers(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| b.body.iter())
            .filter(|&&id| m.barrier_mode(id).is_some())
            .count()
    }

    fn count_lds_stores(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| b.body.iter())
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Store(p, _) if m.wc_is_lds_ptr(p)))
            .count()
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

    fn add_lds(m: &mut Module, dwords: u32) -> V {
        let i32t = m.int(32);
        let arr = m.array(dwords, i32t);
        m.global("lds", arr, 3)
    }

    fn mk_tid(m: &mut Module, b: usize) -> V {
        let i32t = m.int(32);
        let f_tid = m.wc_dx_func("flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, &[]);
        let op = m.i32(96);
        m.call(b, V::Func(f_tid), vec![op])
    }

    fn mk_bar(m: &mut Module, b: usize, mode: u32) -> V {
        let void = m.void();
        let i32t = m.int(32);
        let f_bar = m.wc_dx_func("barrier", Attr::NoDuplicate, void, &[i32t]);
        let op = m.i32(80);
        let mv = m.i32(mode);
        m.call(b, V::Func(f_bar), vec![op, mv])
    }

    #[test]
    fn pass1_uniform_lane0_broadcast_elided_and_divergent_preserved() {
        // Case A: group-uniform value (`groupId + 7`) broadcast via only_lo exchange -> 0 barriers!
        let (mut m, b) = base_module();
        let lds = add_lds(&mut m, 16);
        let i32t = m.int(32);
        let tid = mk_tid(&mut m, b);
        let f_gid = m.wc_dx_func("groupId.i32", Attr::ReadNone, i32t, &[i32t]);
        let op_gid = m.i32(94);
        let k0 = m.i32(0);
        let k5 = m.i32(5);
        let k6 = m.i32(6);
        let k1 = m.i32(1);
        let k7 = m.i32(7);
        let gid = m.call(b, V::Func(f_gid), vec![op_gid, k0]);
        let unif_val = m.bin(b, Bin::Add, gid, k7);
        let f_first = m.wc_dx_func("waveReadLaneFirst.i32", Attr::NoUnwind, i32t, &[i32t]);
        let op_first = m.i32(118);
        let first_v = m.call(b, V::Func(f_first), vec![op_first, unif_val]);

        let k63 = m.i32(63);
        let wave = m.bin(b, Bin::LShr, tid, k6);
        let base = m.bin(b, Bin::Shl, wave, k1);
        let clane = m.bin(b, Bin::And, tid, k63);
        let half = m.bin(b, Bin::LShr, clane, k5);
        let st_idx = m.bin(b, Bin::Add, base, half);
        let st_ptr = m.element(b, lds, st_idx);
        m.store(b, st_ptr, first_v);
        mk_bar(&mut m, b, BARRIER_SYNC | BARRIER_TGSM);
        let lo_ptr = m.element(b, lds, base);
        let loaded = m.load(b, lo_ptr);
        let _use_it = m.bin(b, Bin::Add, loaded, k1);
        m.terminate(b, Term::Ret);

        let ctx = mk_compute_ctx(256, 0);
        assert_eq!(count_barriers(&m), 1);
        assert!(m.hoist_uniform_lane0_broadcasts(&ctx));
        assert_eq!(count_lds_stores(&m), 0);
        assert!(m.eliminate_redundant_tgsm_barriers(&ctx));
        assert_eq!(count_barriers(&m), 0);

        // Case B: divergent value (`tid + 7`) must NOT be elided!
        let (mut m2, b2) = base_module();
        let lds2 = add_lds(&mut m2, 16);
        let i32t = m2.int(32);
        let tid2 = mk_tid(&mut m2, b2);
        let (k1_2, k5_2, k6_2, k7_2, k63_2, op118_2) =
            (m2.i32(1), m2.i32(5), m2.i32(6), m2.i32(7), m2.i32(63), m2.i32(118));
        let div_val = m2.bin(b2, Bin::Add, tid2, k7_2);
        let f_first2 = m2.wc_dx_func("waveReadLaneFirst.i32", Attr::NoUnwind, i32t, &[i32t]);
        let first2 = m2.call(b2, V::Func(f_first2), vec![op118_2, div_val]);
        let wave2 = m2.bin(b2, Bin::LShr, tid2, k6_2);
        let base2 = m2.bin(b2, Bin::Shl, wave2, k1_2);
        let clane2 = m2.bin(b2, Bin::And, tid2, k63_2);
        let half2 = m2.bin(b2, Bin::LShr, clane2, k5_2);
        let st_idx2 = m2.bin(b2, Bin::Add, base2, half2);
        let st_ptr2 = m2.element(b2, lds2, st_idx2);
        m2.store(b2, st_ptr2, first2);
        mk_bar(&mut m2, b2, BARRIER_SYNC | BARRIER_TGSM);
        let lo_ptr2 = m2.element(b2, lds2, base2);
        let loaded2 = m2.load(b2, lo_ptr2);
        let _u2 = m2.bin(b2, Bin::Add, loaded2, k1_2);
        m2.terminate(b2, Term::Ret);

        assert!(!m2.hoist_uniform_lane0_broadcasts(&ctx));
        assert_eq!(count_barriers(&m2), 1);
    }

    #[test]
    fn pass2_single_thread_wave64_any_true_folds_to_zero_barriers() {
        let (mut m, b) = base_module();
        let lds = add_lds(&mut m, 16);
        let i32t = m.int(32);
        let i1t = m.int(1);
        let tid = mk_tid(&mut m, b);
        let (k0, k1, k5, k6, k63, op113) =
            (m.i32(0), m.i32(1), m.i32(5), m.i32(6), m.i32(63), m.i32(113));
        let is_t0 = m.cmp(b, pred::EQ, tid, k0);
        let f_any = m.wc_dx_func("waveAnyTrue", Attr::NoUnwind, i1t, &[i1t]);
        let any_v = m.call(b, V::Func(f_any), vec![op113, is_t0]);
        let zext = m.cast(b, Cast::ZExt, any_v, i32t);

        let wave = m.bin(b, Bin::LShr, tid, k6);
        let base = m.bin(b, Bin::Shl, wave, k1);
        let clane = m.bin(b, Bin::And, tid, k63);
        let half = m.bin(b, Bin::LShr, clane, k5);
        let st_idx = m.bin(b, Bin::Add, base, half);
        let st_ptr = m.element(b, lds, st_idx);
        m.store(b, st_ptr, zext);
        mk_bar(&mut m, b, BARRIER_SYNC | BARRIER_TGSM);
        let lo_ptr = m.element(b, lds, base);
        let hi_idx = m.bin(b, Bin::Add, base, k1);
        let hi_ptr = m.element(b, lds, hi_idx);
        let lo = m.load(b, lo_ptr);
        let hi = m.load(b, hi_ptr);
        let or_v = m.bin(b, Bin::Or, lo, hi);
        let ne_v = m.cmp(b, pred::NE, or_v, k0);
        let b_t = m.new_block();
        let b_f = m.new_block();
        m.terminate(b, Term::CondBr(ne_v, b_t, b_f));
        m.terminate(b_t, Term::Ret);
        m.terminate(b_f, Term::Ret);

        let ctx = mk_compute_ctx(256, 0);
        assert_eq!(count_barriers(&m), 1);
        assert!(m.simplify_monotonic_wave64_any_true(&ctx));
        assert_eq!(count_lds_stores(&m), 0);
        assert!(m.eliminate_redundant_tgsm_barriers(&ctx));
        assert_eq!(count_barriers(&m), 0);
    }

    #[test]
    fn pass5_parallelizes_serial_thread0_lds_clear() {
        let (mut m, b_pred) = base_module();
        let b_clear = m.new_block();
        let b_merge = m.new_block();
        let lds = add_lds(&mut m, 64);
        let tid = mk_tid(&mut m, b_pred);
        let k0 = m.i32(0);
        let is_t0 = m.cmp(b_pred, pred::EQ, tid, k0);
        m.terminate(b_pred, Term::CondBr(is_t0, b_clear, b_merge));

        for idx in 0..32u32 {
            let ki = m.i32(idx);
            let p = m.element(b_clear, lds, ki);
            m.store(b_clear, p, k0);
        }
        m.terminate(b_clear, Term::Br(b_merge));

        mk_bar(&mut m, b_merge, BARRIER_SYNC | BARRIER_TGSM);
        m.terminate(b_merge, Term::Ret);

        let ctx = mk_compute_ctx(64, 64);
        assert_eq!(count_lds_stores(&m), 32);
        assert!(m.parallelize_serial_lds_clears(&ctx));
        assert_eq!(count_lds_stores(&m), 1);
    }

    #[test]
    fn pass7_drops_disjoint_write_barrier_but_keeps_raw_and_uav_barriers() {
        let (mut m, b) = base_module();
        let lds = add_lds(&mut m, 128);
        let tid = mk_tid(&mut m, b);
        let (k1, k2, k63, k64) = (m.i32(1), m.i32(2), m.i32(63), m.i32(64));

        // Phase 1: write @lds[0..63]
        let p1 = m.element(b, lds, tid);
        m.store(b, p1, k1);
        // Redundant barrier(9): next phase writes disjoint @lds[64..127]!
        mk_bar(&mut m, b, BARRIER_SYNC | BARRIER_TGSM);

        // Phase 2: write @lds[64..127]
        let idx2 = m.bin(b, Bin::Add, tid, k64);
        let p2 = m.element(b, lds, idx2);
        m.store(b, p2, k2);
        // Required barrier(9): next phase reads neighbor @lds[(tid + 1) & 63]!
        mk_bar(&mut m, b, BARRIER_SYNC | BARRIER_TGSM);

        let t1 = m.bin(b, Bin::Add, tid, k1);
        let ridx = m.bin(b, Bin::And, t1, k63);
        let rp = m.element(b, lds, ridx);
        let _rv = m.load(b, rp);

        // UAV-fence barrier(11) must NEVER be removed by Pass 7!
        mk_bar(&mut m, b, BARRIER_SYNC | BARRIER_TGSM | 2);
        m.terminate(b, Term::Ret);

        let ctx = mk_compute_ctx(64, 128);
        assert_eq!(count_barriers(&m), 3);
        assert!(m.eliminate_redundant_tgsm_barriers(&ctx));
        // Only the disjoint write-only barrier(9) is removed; RAW barrier(9) and UAV barrier(11) stay!
        assert_eq!(count_barriers(&m), 2);
    }

    #[test]
    fn scratch_trim_preserves_both_halves_in_every_console_wave() {
        let (mut m, b) = base_module();
        let lds = add_lds(&mut m, 128);
        let tid = mk_tid(&mut m, b);
        let (one, five, six, mask) = (m.i32(1), m.i32(5), m.i32(6), m.i32(63));
        let wave = m.bin(b, Bin::LShr, tid, six);
        let base = m.bin(b, Bin::Shl, wave, five);
        let lane = m.bin(b, Bin::And, tid, mask);
        let half = m.bin(b, Bin::LShr, lane, five);
        let index = m.bin(b, Bin::Add, base, half);
        let ptr = m.element(b, lds, index);
        m.store(b, ptr, half);
        mk_bar(&mut m, b, 9);
        let other = m.bin(b, Bin::Xor, half, one);
        let other = m.bin(b, Bin::And, other, one);
        let index = m.bin(b, Bin::Add, base, other);
        let ptr = m.element(b, lds, index);
        m.load(b, ptr);
        m.terminate(b, Term::Ret);

        let mut ctx = mk_compute_ctx(128, 0);
        assert!(!m.trim_wave32_lds(&ctx));
        ctx.wave_size = Some(32);
        assert!(m.trim_wave32_lds(&ctx));
        assert_eq!(m.group_shared_bytes(), 34 * 4);
        assert_eq!(count_barriers(&m), 1);
        assert_eq!(count_lds_stores(&m), 1);
    }

    #[test]
    fn scratch_trim_rejects_unknown_wrapping_or_high_addresses() {
        for case in 0..3 {
            let (mut m, b) = base_module();
            let lds = add_lds(&mut m, 128);
            let tid = mk_tid(&mut m, b);
            let ptr = m.element(b, lds, tid);
            m.store(b, ptr, tid);
            mk_bar(&mut m, b, 9);
            let high = m.i32(127);
            let top = m.i32(u32::MAX);
            let index = match case {
                0 => m.load(b, ptr),
                1 => m.bin(b, Bin::Add, tid, top),
                _ => high,
            };
            let ptr = m.element(b, lds, index);
            m.load(b, ptr);
            m.terminate(b, Term::Ret);
            let mut ctx = mk_compute_ctx(64, 0);
            ctx.wave_size = Some(32);
            assert!(!m.trim_wave32_lds(&ctx));
            assert_eq!(m.group_shared_bytes(), 128 * 4);
        }
    }

    #[test]
    fn pass8_compacts_exchange_only_lds_size() {
        let (mut m, b) = base_module();
        let lds = add_lds(&mut m, 136);
        let i32t = m.int(32);
        let i1t = m.int(1);
        let tid = mk_tid(&mut m, b);
        let (k1, k5, k6, k63, k128, op116) =
            (m.i32(1), m.i32(5), m.i32(6), m.i32(63), m.i32(128), m.i32(116));
        let cond = m.cmp(b, pred::IULT, tid, k128);
        let fouri32 = m.named_struct("dx.types.fouri32", vec![i32t, i32t, i32t, i32t]);
        let f_bal = m.wc_dx_func("waveActiveBallot", Attr::NoUnwind, fouri32, &[i1t]);
        let bal = m.call(b, V::Func(f_bal), vec![op116, cond]);
        let bx = m.extract(b, bal, 0);

        let wave = m.bin(b, Bin::LShr, tid, k6);
        let base = m.bin(b, Bin::Shl, wave, k5);
        let clane = m.bin(b, Bin::And, tid, k63);
        let half = m.bin(b, Bin::LShr, clane, k5);
        let st_idx = m.bin(b, Bin::Add, base, half);
        let st_ptr = m.element(b, lds, st_idx);
        m.store(b, st_ptr, bx);
        mk_bar(&mut m, b, BARRIER_SYNC | BARRIER_TGSM);
        let lo_ptr = m.element(b, lds, base);
        let hi_idx = m.bin(b, Bin::Add, base, k1);
        let hi_ptr = m.element(b, lds, hi_idx);
        let lo = m.load(b, lo_ptr);
        let hi = m.load(b, hi_ptr);
        let _s = m.bin(b, Bin::Add, lo, hi);
        m.terminate(b, Term::Ret);

        let ctx = mk_compute_ctx(256, 0);
        assert!(m.compact_exchange_only_lds(&ctx));
        assert!(matches!(m.resolve_lds_state(), LdsState::Valid { dwords: 8, .. }));
    }

    #[test]
    fn p1_1_eliding_middle_banked_exchange_preserves_war_barrier() {
        // Build `E0 (bank 0) -> E1 (elidable, bank 1) -> E2 (e2_bank)`.
        // Under banked exchanges, E1's barrier is the sole WAR fence between E0's bank-0 loads
        // and E2's bank-0 stores; when E2 aliases bank 0, E1's LDS ops are elided while its
        // barrier(9) stays. When E2 uses disjoint bank 2, Pass 7 safely removes E1's barrier.
        let build = |e2_bank_off: u32| -> Module {
            let (mut m, b) = base_module();
            let lds = add_lds(&mut m, 16);
            let i32t = m.int(32);
            let i1t = m.int(1);
            let tid = mk_tid(&mut m, b);
            let (k0, k1, k4, k5, k6, k50, k63, k100, op113) = (
                m.i32(0),
                m.i32(1),
                m.i32(4),
                m.i32(5),
                m.i32(6),
                m.i32(50),
                m.i32(63),
                m.i32(100),
                m.i32(113),
            );
            let f_any = m.wc_dx_func("waveAnyTrue", Attr::NoUnwind, i1t, &[i1t]);
            let wave = m.bin(b, Bin::LShr, tid, k6);
            let bank0_base = m.bin(b, Bin::Shl, wave, k1);
            let clane = m.bin(b, Bin::And, tid, k63);
            let half = m.bin(b, Bin::LShr, clane, k5);

            // E0 (bank 0, non-elidable: tid > 100 is not minimized at lane 0)
            let c0 = m.cmp(b, pred::IUGT, tid, k100);
            let a0 = m.call(b, V::Func(f_any), vec![op113, c0]);
            let z0 = m.cast(b, Cast::ZExt, a0, i32t);
            let st0_idx = m.bin(b, Bin::Add, bank0_base, half);
            let st0_ptr = m.element(b, lds, st0_idx);
            m.store(b, st0_ptr, z0);
            mk_bar(&mut m, b, BARRIER_SYNC | BARRIER_TGSM);
            let lo0_ptr = m.element(b, lds, bank0_base);
            let hi0_idx = m.bin(b, Bin::Add, bank0_base, k1);
            let hi0_ptr = m.element(b, lds, hi0_idx);
            let lo0 = m.load(b, lo0_ptr);
            let hi0 = m.load(b, hi0_ptr);
            let or0 = m.bin(b, Bin::Or, lo0, hi0);

            // E1 (bank 1, elidable by Pass 2A: tid == 0)
            let bank1_base = m.bin(b, Bin::Add, bank0_base, k4);
            let c1 = m.cmp(b, pred::EQ, tid, k0);
            let a1 = m.call(b, V::Func(f_any), vec![op113, c1]);
            let z1 = m.cast(b, Cast::ZExt, a1, i32t);
            let st1_idx = m.bin(b, Bin::Add, bank1_base, half);
            let st1_ptr = m.element(b, lds, st1_idx);
            m.store(b, st1_ptr, z1);
            mk_bar(&mut m, b, BARRIER_SYNC | BARRIER_TGSM);
            let lo1_ptr = m.element(b, lds, bank1_base);
            let hi1_idx = m.bin(b, Bin::Add, bank1_base, k1);
            let hi1_ptr = m.element(b, lds, hi1_idx);
            let lo1 = m.load(b, lo1_ptr);
            let hi1 = m.load(b, hi1_ptr);
            let or1 = m.bin(b, Bin::Or, lo1, hi1);
            let _ne1 = m.cmp(b, pred::NE, or1, k0);

            // E2 (e2_bank_off == 0 aliases bank 0; e2_bank_off == 8 is disjoint bank 2)
            let bank2_base = if e2_bank_off == 0 {
                bank0_base
            } else {
                let ko = m.i32(e2_bank_off);
                m.bin(b, Bin::Add, bank0_base, ko)
            };
            let c2 = m.cmp(b, pred::IUGT, tid, k50);
            let a2 = m.call(b, V::Func(f_any), vec![op113, c2]);
            let z2 = m.cast(b, Cast::ZExt, a2, i32t);
            let st2_idx = m.bin(b, Bin::Add, bank2_base, half);
            let st2_ptr = m.element(b, lds, st2_idx);
            m.store(b, st2_ptr, z2);
            mk_bar(&mut m, b, BARRIER_SYNC | BARRIER_TGSM);
            let lo2_ptr = m.element(b, lds, bank2_base);
            let hi2_idx = m.bin(b, Bin::Add, bank2_base, k1);
            let hi2_ptr = m.element(b, lds, hi2_idx);
            let lo2 = m.load(b, lo2_ptr);
            let hi2 = m.load(b, hi2_ptr);
            let or2 = m.bin(b, Bin::Or, lo2, hi2);
            let _sum = m.bin(b, Bin::Add, or0, or2);
            m.terminate(b, Term::Ret);
            m
        };

        let ctx = mk_compute_ctx(128, 0);

        // Case A: E2 aliases bank 0 -> E1 LDS ops removed, WAR barrier(9) preserved!
        let mut m_alias = build(0);
        assert_eq!(count_lds_stores(&m_alias), 3);
        assert_eq!(count_barriers(&m_alias), 3);
        assert!(m_alias.pass_wavec_barriers(&ctx));
        assert_eq!(count_lds_stores(&m_alias), 2, "E1 LDS store must be elided");
        assert_eq!(count_barriers(&m_alias), 3, "middle WAR barrier must be preserved when E2 reuses bank 0");

        // Case B: E2 uses disjoint bank 2 -> E1 LDS ops removed AND Pass 7 deletes E1's barrier!
        let mut m_disjoint = build(8);
        assert_eq!(count_lds_stores(&m_disjoint), 3);
        assert_eq!(count_barriers(&m_disjoint), 3);
        assert!(m_disjoint.pass_wavec_barriers(&ctx));
        assert_eq!(count_lds_stores(&m_disjoint), 2, "E1 LDS store must be elided");
        assert_eq!(count_barriers(&m_disjoint), 2, "Pass 7 must delete E1 barrier when E2 uses disjoint bank");
    }

    #[test]
    fn p1_2_pass3_rejects_xor_exchange_and_used_atomic_result() {
        let build = |aop: u32, use_result: bool| -> Module {
            let (mut m, b_check) = base_module();
            let b_elect = m.new_block();
            let b_body = m.new_block();
            let b_ret1 = m.new_block();
            let b_ret2 = m.new_block();
            let lds = add_lds(&mut m, 16);
            let i32t = m.int(32);
            let i1t = m.int(1);
            let i8t = m.int(8);
            let i8p = m.ptr(i8t);
            let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
            let fouri32 = m.named_struct("dx.types.fouri32", vec![i32t, i32t, i32t, i32t]);

            let tid = mk_tid(&mut m, b_check);
            let (k0, k1, k4, k5, k6, k32, k63, op116, op32, op78, op57) = (
                m.i32(0),
                m.i32(1),
                m.i32(4),
                m.i32(5),
                m.i32(6),
                m.i32(32),
                m.i32(63),
                m.i32(116),
                m.i32(32),
                m.i32(78),
                m.i32(57),
            );
            let f_bal = m.wc_dx_func("waveActiveBallot", Attr::NoUnwind, fouri32, &[i1t]);
            let f_fbl = m.wc_dx_func("unaryBits.i32", Attr::ReadNone, i32t, &[i32t]);
            let f_h = m.wc_dx_func(
                "createHandleFromBinding",
                Attr::ReadNone,
                handle_ty,
                &[i32t, i32t, i1t],
            );
            let f_atm = m.wc_dx_func(
                "atomicBinOp.i32",
                Attr::NoUnwind,
                i32t,
                &[handle_ty, i32t, i32t, i32t, i32t, i32t],
            );

            let wave = m.bin(b_check, Bin::LShr, tid, k6);
            let base0 = m.bin(b_check, Bin::Shl, wave, k1);
            let clane = m.bin(b_check, Bin::And, tid, k63);
            let half = m.bin(b_check, Bin::LShr, clane, k5);
            let cond = m.cmp(b_check, pred::IUGT, tid, k5);

            // ex1 in b_check (bank 0)
            let bal1 = m.call(b_check, V::Func(f_bal), vec![op116, cond]);
            let bx1 = m.extract(b_check, bal1, 0);
            let st1_idx = m.bin(b_check, Bin::Add, base0, half);
            let st1_ptr = m.element(b_check, lds, st1_idx);
            m.store(b_check, st1_ptr, bx1);
            mk_bar(&mut m, b_check, BARRIER_SYNC | BARRIER_TGSM);
            let lo1_ptr = m.element(b_check, lds, base0);
            let hi1_idx = m.bin(b_check, Bin::Add, base0, k1);
            let hi1_ptr = m.element(b_check, lds, hi1_idx);
            let lo1 = m.load(b_check, lo1_ptr);
            let hi1 = m.load(b_check, hi1_ptr);
            let or1 = m.bin(b_check, Bin::Or, lo1, hi1);
            let any_cond = m.cmp(b_check, pred::NE, or1, k0);
            m.terminate(b_check, Term::CondBr(any_cond, b_elect, b_ret1));

            // ex2 in b_elect (bank 1) + FirstbitLo election
            let base1 = m.bin(b_elect, Bin::Add, base0, k4);
            let bal2 = m.call(b_elect, V::Func(f_bal), vec![op116, cond]);
            let bx2 = m.extract(b_elect, bal2, 0);
            let st2_idx = m.bin(b_elect, Bin::Add, base1, half);
            let st2_ptr = m.element(b_elect, lds, st2_idx);
            m.store(b_elect, st2_ptr, bx2);
            mk_bar(&mut m, b_elect, BARRIER_SYNC | BARRIER_TGSM);
            let lo2_ptr = m.element(b_elect, lds, base1);
            let hi2_idx = m.bin(b_elect, Bin::Add, base1, k1);
            let hi2_ptr = m.element(b_elect, lds, hi2_idx);
            let lo2 = m.load(b_elect, lo2_ptr);
            let hi2 = m.load(b_elect, hi2_ptr);
            let fbl_lo = m.call(b_elect, V::Func(f_fbl), vec![op32, lo2]);
            let fbl_hi = m.call(b_elect, V::Func(f_fbl), vec![op32, hi2]);
            let fbl_hi_off = m.bin(b_elect, Bin::Add, fbl_hi, k32);
            let lo_nz = m.cmp(b_elect, pred::NE, lo2, k0);
            let first64 = m.select(b_elect, lo_nz, fbl_lo, fbl_hi_off);
            let eq_lane = m.cmp(b_elect, pred::EQ, first64, clane);
            let ktrue = m.bool(true);
            let not_eq = m.bin(b_elect, Bin::Xor, eq_lane, ktrue);
            m.terminate(b_elect, Term::CondBr(not_eq, b_ret2, b_body));

            // b_body: single UAV atomicBinOp
            let kfalse = m.bool(false);
            let uav = m.call(b_body, V::Func(f_h), vec![op57, k0, k0, kfalse]);
            let kaop = m.i32(aop);
            let iu = m.undef(i32t);
            let atm_res = m.call(b_body, V::Func(f_atm), vec![op78, uav, kaop, k0, iu, iu, k1]);
            if use_result {
                let _consumed = m.bin(b_body, Bin::Add, atm_res, k1);
            }
            m.terminate(b_body, Term::Br(b_ret1));

            m.terminate(b_ret1, Term::Ret);
            m.terminate(b_ret2, Term::Ret);
            m
        };

        let ctx = mk_compute_ctx(128, 0);

        // InterlockedXor (3): must be REJECTED (running twice cancels it!).
        let mut m_xor = build(3, false);
        assert!(!m_xor.lower_idempotent_epilogue_elect(&ctx));
        assert_eq!(count_lds_stores(&m_xor), 2);

        // InterlockedExchange (8): must be REJECTED.
        let mut m_xchg = build(8, false);
        assert!(!m_xchg.lower_idempotent_epilogue_elect(&ctx));
        assert_eq!(count_lds_stores(&m_xchg), 2);

        // InterlockedOr (2) with USED return value: must be REJECTED.
        let mut m_or_used = build(2, true);
        assert!(!m_or_used.lower_idempotent_epilogue_elect(&ctx));
        assert_eq!(count_lds_stores(&m_or_used), 2);

        // InterlockedOr (2) with UNUSED return value: ACCEPTED, and Pass 7 clears both barriers!
        let mut m_or_ok = build(2, false);
        assert!(m_or_ok.lower_idempotent_epilogue_elect(&ctx));
        assert_eq!(count_lds_stores(&m_or_ok), 0);
        assert!(m_or_ok.eliminate_redundant_tgsm_barriers(&ctx));
        assert_eq!(count_barriers(&m_or_ok), 0);
    }

    #[test]
    fn p1_3_pass7_keeps_barrier_for_same_op_lds_atomics_with_used_result() {
        let build = |use_first: bool, use_second: bool| -> Module {
            let (mut m, b) = base_module();
            let lds = add_lds(&mut m, 16);
            let (k0, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
            let p0 = m.element(b, lds, k0);
            let prev1 = m.atomic(b, Rmw::Or, p0, k1);
            if use_first {
                let _u1 = m.cmp(b, pred::EQ, prev1, k0);
            }
            mk_bar(&mut m, b, BARRIER_SYNC | BARRIER_TGSM);
            let prev2 = m.atomic(b, Rmw::Or, p0, k2);
            if use_second {
                let _u2 = m.cmp(b, pred::EQ, prev2, k1);
            }
            m.terminate(b, Term::Ret);
            m
        };

        let ctx = mk_compute_ctx(64, 16);

        // Phase-2 return value used -> MUST keep barrier!
        let mut m_use2 = build(false, true);
        assert!(!m_use2.eliminate_redundant_tgsm_barriers(&ctx));
        assert_eq!(count_barriers(&m_use2), 1);

        // Phase-1 return value used -> MUST keep barrier!
        let mut m_use1 = build(true, false);
        assert!(!m_use1.eliminate_redundant_tgsm_barriers(&ctx));
        assert_eq!(count_barriers(&m_use1), 1);

        // Neither return value used -> same-op commutative Or safely collapses!
        let mut m_unused = build(false, false);
        assert!(m_unused.eliminate_redundant_tgsm_barriers(&ctx));
        assert_eq!(count_barriers(&m_unused), 0);
    }

    #[test]
    fn p1_4_pass6d_rejects_non_step1_iv_and_oob_cap() {
        let build = |step: u32, trip_count: u32, sh: u32, zeroed_cap: u32| -> Module {
            let (mut m, b_entry) = base_module();
            let b_zero = m.new_block();
            let b_pre = m.new_block();
            let b_hdr = m.new_block();
            let b_store = m.new_block();
            let b_after = m.new_block();
            let b_exit = m.new_block();

            let lds = add_lds(&mut m, 512);
            let i32t = m.int(32);
            let i1t = m.int(1);
            let fouri32 = m.named_struct("dx.types.fouri32", vec![i32t, i32t, i32t, i32t]);

            let tid = mk_tid(&mut m, b_entry);
            let (k0, k1, k2, k5, k6, k63, k_cap, k_sh, k_step, k_trip, k_exbase, op116, op31) = (
                m.i32(0),
                m.i32(1),
                m.i32(2),
                m.i32(5),
                m.i32(6),
                m.i32(63),
                m.i32(zeroed_cap),
                m.i32(sh),
                m.i32(step),
                m.i32(trip_count),
                m.i32(400),
                m.i32(116),
                m.i32(31),
            );
            let f_bal = m.wc_dx_func("waveActiveBallot", Attr::NoUnwind, fouri32, &[i1t]);
            let f_cb = m.wc_dx_func("unaryBits.i32", Attr::ReadNone, i32t, &[i32t]);

            // Entry: if tid < zeroed_cap { lds[tid] = 0; } -> b_pre
            let z_cond = m.cmp(b_entry, pred::IULT, tid, k_cap);
            m.terminate(b_entry, Term::CondBr(z_cond, b_zero, b_pre));

            let zp = m.element(b_zero, lds, tid);
            m.store(b_zero, zp, k0);
            m.terminate(b_zero, Term::Br(b_pre));

            // Preheader with barrier(9)
            mk_bar(&mut m, b_pre, BARRIER_SYNC | BARRIER_TGSM);
            m.terminate(b_pre, Term::Br(b_hdr));

            // Loop header: phi = [0, b_pre], [next, b_after]
            let phi = m.phi(b_hdr, i32t);
            let wave = m.bin(b_hdr, Bin::LShr, tid, k6);
            let ex_off = m.bin(b_hdr, Bin::Shl, wave, k1);
            let ex_base = m.bin(b_hdr, Bin::Add, k_exbase, ex_off);
            let clane = m.bin(b_hdr, Bin::And, tid, k63);
            let half = m.bin(b_hdr, Bin::LShr, clane, k5);
            let cond = m.cmp(b_hdr, pred::IUGT, tid, k5);

            let bal = m.call(b_hdr, V::Func(f_bal), vec![op116, cond]);
            let bx = m.extract(b_hdr, bal, 0);
            let st_idx = m.bin(b_hdr, Bin::Add, ex_base, half);
            let st_ptr = m.element(b_hdr, lds, st_idx);
            m.store(b_hdr, st_ptr, bx);
            mk_bar(&mut m, b_hdr, BARRIER_SYNC | BARRIER_TGSM);
            let lo_ptr = m.element(b_hdr, lds, ex_base);
            let hi_idx = m.bin(b_hdr, Bin::Add, ex_base, k1);
            let hi_ptr = m.element(b_hdr, lds, hi_idx);
            let lo = m.load(b_hdr, lo_ptr);
            let hi = m.load(b_hdr, hi_ptr);
            let cb_lo = m.call(b_hdr, V::Func(f_cb), vec![op31, lo]);
            let cb_hi = m.call(b_hdr, V::Func(f_cb), vec![op31, hi]);
            let sum = m.bin(b_hdr, Bin::Add, cb_lo, cb_hi);
            let elect_guard = m.cmp(b_hdr, pred::EQ, clane, k0);
            let sel_val = m.select(b_hdr, elect_guard, sum, k0);

            // Build `dword_idx = (tid >> 6) + (phi << sh)` -> `select(elect_guard, dword_idx << 2, 0) >> 2`
            let iter_part = m.bin(b_hdr, Bin::Shl, phi, k_sh);
            let dword_idx = m.bin(b_hdr, Bin::Add, wave, iter_part);
            let byte_off = m.bin(b_hdr, Bin::Shl, dword_idx, k2);
            let sel_off = m.select(b_hdr, elect_guard, byte_off, k0);
            let dst_idx = m.bin(b_hdr, Bin::LShr, sel_off, k2);
            let dst_ptr = m.element(b_hdr, lds, dst_idx);
            m.terminate(b_hdr, Term::CondBr(elect_guard, b_store, b_after));

            // b_store: single LDS store of `sel_val`
            m.store(b_store, dst_ptr, sel_val);
            m.terminate(b_store, Term::Br(b_after));

            // b_after: latch `next = phi + step`, exit when `next == trip_count`
            let next = m.bin(b_after, Bin::Add, phi, k_step);
            let done = m.cmp(b_after, pred::EQ, next, k_trip);
            m.terminate(b_after, Term::CondBr(done, b_exit, b_hdr));
            m.set_phi(phi, vec![(k0, b_pre), (next, b_after)]);

            // b_exit: post-loop barrier
            mk_bar(&mut m, b_exit, BARRIER_SYNC | BARRIER_TGSM);
            m.terminate(b_exit, Term::Ret);
            m
        };

        let has_lds_atomic_add = |m: &Module| -> bool {
            m.blocks.iter().flat_map(|b| b.body.iter()).any(|&id| {
                matches!(m.insts[id as usize].op, Op::AtomicRmw(Rmw::Add, _, _))
            })
        };

        let ctx = mk_compute_ctx(256, 300);

        let mut m_step2 = build(2, 8, 4, 256);
        assert!(!m_step2.lower_ballot_count_to_zeroed_lds_atomic(&ctx));
        assert!(!has_lds_atomic_add(&m_step2));

        let mut m_oob = build(1, 17, 4, 256);
        assert!(!m_oob.lower_ballot_count_to_zeroed_lds_atomic(&ctx));
        assert!(!has_lds_atomic_add(&m_oob));

        let mut m_ok = build(1, 16, 4, 256);
        assert!(m_ok.lower_ballot_count_to_zeroed_lds_atomic(&ctx));
        assert!(has_lds_atomic_add(&m_ok));
        let hdr_has_cap_cmp = m_ok.blocks[3].body.iter().any(|&id| {
            matches!(m_ok.insts[id as usize].op, Op::Cmp(pred::IULT, _, b) if m_ok.int_k(b) == Some((32, 256)))
        });
        assert!(!hdr_has_cap_cmp, "in-bounds proven Pass 6D must drop in_bnd guard");
    }

    fn build_pass6d_fixture(
        trip_count: u32,
        sh: u32,
        zeroed_cap: u32,
        extra_br_cond: bool,
        extra_elect_guard: bool,
        outer_backedge_to_pre: bool,
    ) -> Module {
        let (mut m, b_entry) = base_module();
        let b_zero = m.new_block();
        let b_pre = m.new_block();
        let b_hdr = m.new_block();
        let b_store = m.new_block();
        let b_after = m.new_block();
        let b_exit = m.new_block();
        let b_ret = if outer_backedge_to_pre { Some(m.new_block()) } else { None };

        let lds = add_lds(&mut m, 512);
        let i32t = m.int(32);
        let i1t = m.int(1);
        let fouri32 = m.named_struct("dx.types.fouri32", vec![i32t, i32t, i32t, i32t]);

        let tid = mk_tid(&mut m, b_entry);
        let (k0, k1, k2, k5, k6, k63, k_cap, k_sh, k_trip, k_exbase, op116, op31) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(5),
            m.i32(6),
            m.i32(63),
            m.i32(zeroed_cap),
            m.i32(sh),
            m.i32(trip_count),
            m.i32(400),
            m.i32(116),
            m.i32(31),
        );
        let f_bal = m.wc_dx_func("waveActiveBallot", Attr::NoUnwind, fouri32, &[i1t]);
        let f_cb = m.wc_dx_func("unaryBits.i32", Attr::ReadNone, i32t, &[i32t]);

        let z_cond = m.cmp(b_entry, pred::IULT, tid, k_cap);
        m.terminate(b_entry, Term::CondBr(z_cond, b_zero, b_pre));

        let zp = m.element(b_zero, lds, tid);
        m.store(b_zero, zp, k0);
        m.terminate(b_zero, Term::Br(b_pre));

        mk_bar(&mut m, b_pre, BARRIER_SYNC | BARRIER_TGSM);
        m.terminate(b_pre, Term::Br(b_hdr));

        let phi = m.phi(b_hdr, i32t);
        let wave = m.bin(b_hdr, Bin::LShr, tid, k6);
        let ex_off = m.bin(b_hdr, Bin::Shl, wave, k1);
        let ex_base = m.bin(b_hdr, Bin::Add, k_exbase, ex_off);
        let clane = m.bin(b_hdr, Bin::And, tid, k63);
        let half = m.bin(b_hdr, Bin::LShr, clane, k5);
        let cond = m.cmp(b_hdr, pred::IUGT, tid, k5);

        let bal = m.call(b_hdr, V::Func(f_bal), vec![op116, cond]);
        let bx = m.extract(b_hdr, bal, 0);
        let st_idx = m.bin(b_hdr, Bin::Add, ex_base, half);
        let st_ptr = m.element(b_hdr, lds, st_idx);
        m.store(b_hdr, st_ptr, bx);
        mk_bar(&mut m, b_hdr, BARRIER_SYNC | BARRIER_TGSM);
        let lo_ptr = m.element(b_hdr, lds, ex_base);
        let hi_idx = m.bin(b_hdr, Bin::Add, ex_base, k1);
        let hi_ptr = m.element(b_hdr, lds, hi_idx);
        let lo = m.load(b_hdr, lo_ptr);
        let hi = m.load(b_hdr, hi_ptr);
        let cb_lo = m.call(b_hdr, V::Func(f_cb), vec![op31, lo]);
        let cb_hi = m.call(b_hdr, V::Func(f_cb), vec![op31, hi]);
        let sum = m.bin(b_hdr, Bin::Add, cb_lo, cb_hi);

        let lane0 = m.cmp(b_hdr, pred::EQ, clane, k0);
        let extra_x = m.cmp(b_hdr, pred::NE, phi, k1);
        let elect_guard = if extra_elect_guard {
            m.bin(b_hdr, Bin::And, lane0, extra_x)
        } else {
            lane0
        };
        let br_cond = if extra_br_cond {
            m.bin(b_hdr, Bin::And, elect_guard, extra_x)
        } else {
            elect_guard
        };
        let sel_val = m.select(b_hdr, elect_guard, sum, k0);

        let iter_part = m.bin(b_hdr, Bin::Shl, phi, k_sh);
        let dword_idx = m.bin(b_hdr, Bin::Add, wave, iter_part);
        let byte_off = m.bin(b_hdr, Bin::Shl, dword_idx, k2);
        let sel_off = m.select(b_hdr, elect_guard, byte_off, k0);
        let dst_idx = m.bin(b_hdr, Bin::LShr, sel_off, k2);
        let dst_ptr = m.element(b_hdr, lds, dst_idx);
        m.terminate(b_hdr, Term::CondBr(br_cond, b_store, b_after));

        m.store(b_store, dst_ptr, sel_val);
        m.terminate(b_store, Term::Br(b_after));

        let next = m.bin(b_after, Bin::Add, phi, k1);
        let done = m.cmp(b_after, pred::EQ, next, k_trip);
        m.terminate(b_after, Term::CondBr(done, b_exit, b_hdr));
        m.set_phi(phi, vec![(k0, b_pre), (next, b_after)]);

        mk_bar(&mut m, b_exit, BARRIER_SYNC | BARRIER_TGSM);
        if let Some(b_ret) = b_ret {
            let outer_done = m.cmp(b_exit, pred::IUGT, tid, k_cap);
            m.terminate(b_exit, Term::CondBr(outer_done, b_ret, b_pre));
            m.terminate(b_ret, Term::Ret);
        } else {
            m.terminate(b_exit, Term::Ret);
        }
        m
    }

    fn has_lds_atomic_add(m: &Module) -> bool {
        m.blocks.iter().flat_map(|b| b.body.iter()).any(|&id| {
            matches!(m.insts[id as usize].op, Op::AtomicRmw(Rmw::Add, _, _))
        })
    }

    #[test]
    fn r2_p1a_rejects_extra_br_cond_guard() {
        let ctx = mk_compute_ctx(256, 300);
        let mut m_ok = build_pass6d_fixture(16, 4, 256, false, false, false);
        assert!(m_ok.lower_ballot_count_to_zeroed_lds_atomic(&ctx));
        assert!(has_lds_atomic_add(&m_ok));

        let mut m_bad = build_pass6d_fixture(16, 4, 256, true, false, false);
        assert!(!m_bad.lower_ballot_count_to_zeroed_lds_atomic(&ctx));
        assert!(!has_lds_atomic_add(&m_bad));
    }

    #[test]
    fn r2_p1a_rejects_extra_elect_guard() {
        let ctx = mk_compute_ctx(256, 300);
        let mut m_bad = build_pass6d_fixture(16, 4, 256, false, true, false);
        assert!(!m_bad.lower_ballot_count_to_zeroed_lds_atomic(&ctx));
        assert!(!has_lds_atomic_add(&m_bad));
    }

    #[test]
    fn r2_p1a_rejects_outer_loop_backedge_into_pre() {
        let ctx = mk_compute_ctx(256, 300);
        let mut m_bad = build_pass6d_fixture(16, 4, 256, false, false, true);
        assert!(!m_bad.lower_ballot_count_to_zeroed_lds_atomic(&ctx));
        assert!(!has_lds_atomic_add(&m_bad));
    }

    #[test]
    fn r2_p1a_clamps_zeroed_cap_to_group_size() {
        let ctx = mk_compute_ctx(128, 300);
        let mut m_oob = build_pass6d_fixture(16, 4, 256, false, false, false);
        assert!(!m_oob.lower_ballot_count_to_zeroed_lds_atomic(&ctx));
        assert!(!has_lds_atomic_add(&m_oob));

        let mut m_in_bounds = build_pass6d_fixture(8, 4, 256, false, false, false);
        assert!(m_in_bounds.lower_ballot_count_to_zeroed_lds_atomic(&ctx));
        assert!(has_lds_atomic_add(&m_in_bounds));
    }

    #[test]
    fn wc_dx_name_handles_erased_call_u32_max() {
        let mut m = Module::default();
        let entry = m.new_block();
        let i32t = m.int(32);
        let dead_id = m.insts.len() as u32;
        m.insts.push(Inst { ty: i32t, op: Op::Call(u32::MAX, Vec::new()) });
        m.blocks[entry].body.push(dead_id);
        assert_eq!(m.wc_dx_name(u32::MAX), "");
        assert_eq!(m.wc_call_info(V::Inst(dead_id)), Some(("", &[][..])));
    }

    fn lds_loads(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| b.body.iter())
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Load(p) if m.wc_is_lds_ptr(p)))
            .count()
    }

    fn branch_on(m: &mut Module, b: usize, cond: V) {
        let taken = m.new_block();
        let skipped = m.new_block();
        m.terminate(b, Term::CondBr(cond, taken, skipped));
        m.terminate(taken, Term::Ret);
        m.terminate(skipped, Term::Ret);
    }

    fn keep_alive(m: &mut Module, b: usize, lds: V, value: V) {
        let slot = m.i32(20);
        let ptr = m.element(b, lds, slot);
        m.store(b, ptr, value);
    }

    #[test]
    fn pair_any_true_fold_removes_the_reader_of_its_loads() {
        let (mut m, b) = base_module();
        let lds = add_lds(&mut m, 16);
        let i32t = m.int(32);
        let i1t = m.int(1);
        let tid = mk_tid(&mut m, b);
        let (k0, k1, k5, k6, k63, op113) =
            (m.i32(0), m.i32(1), m.i32(5), m.i32(6), m.i32(63), m.i32(113));
        let is_t0 = m.cmp(b, pred::EQ, tid, k0);
        let f_any = m.wc_dx_func("waveAnyTrue", Attr::NoUnwind, i1t, &[i1t]);
        let any_v = m.call(b, V::Func(f_any), vec![op113, is_t0]);
        let zext = m.cast(b, Cast::ZExt, any_v, i32t);
        let wave = m.bin(b, Bin::LShr, tid, k6);
        let base = m.bin(b, Bin::Shl, wave, k1);
        let clane = m.bin(b, Bin::And, tid, k63);
        let half = m.bin(b, Bin::LShr, clane, k5);
        let st_idx = m.bin(b, Bin::Add, base, half);
        let st_ptr = m.element(b, lds, st_idx);
        m.store(b, st_ptr, zext);
        mk_bar(&mut m, b, BARRIER_SYNC | BARRIER_TGSM);
        let lo_ptr = m.element(b, lds, base);
        let hi_idx = m.bin(b, Bin::Add, base, k1);
        let hi_ptr = m.element(b, lds, hi_idx);
        let lo = m.load(b, lo_ptr);
        let hi = m.load(b, hi_ptr);
        let or_v = m.bin(b, Bin::Or, lo, hi);
        let ne_v = m.cmp(b, pred::NE, or_v, k0);
        branch_on(&mut m, b, ne_v);
        assert_eq!(m.verify(), Ok(()));

        assert!(m.simplify_monotonic_wave64_any_true(&mk_compute_ctx(256, 0)));
        assert_eq!(lds_loads(&m), 0);
        assert_eq!(m.verify(), Ok(()));
    }

    #[derive(Clone, Copy)]
    enum AnyTrueReader {
        Fold,
        BalancedFold,
        Word,
        PartialOr,
    }

    fn workgroup_any_true_fixture(extra: AnyTrueReader) -> Module {
        let (mut m, b) = base_module();
        let lds = add_lds(&mut m, 32);
        let i32t = m.int(32);
        let i1t = m.int(1);
        let tid = mk_tid(&mut m, b);
        let (k0, k5, k8, op113) = (m.i32(0), m.i32(5), m.i32(8), m.i32(113));
        let is_t5 = m.cmp(b, pred::EQ, tid, k5);
        let f_any = m.wc_dx_func("waveAnyTrue", Attr::NoUnwind, i1t, &[i1t]);
        let any_v = m.call(b, V::Func(f_any), vec![op113, is_t5]);
        let zext = m.cast(b, Cast::ZExt, any_v, i32t);
        let wave = m.bin(b, Bin::LShr, tid, k5);
        let st_idx = m.bin(b, Bin::Add, k8, wave);
        let st_ptr = m.element(b, lds, st_idx);
        m.store(b, st_ptr, zext);
        mk_bar(&mut m, b, BARRIER_SYNC | BARRIER_TGSM);
        let mut words = Vec::new();
        for slot in 8..12 {
            let idx = m.i32(slot);
            let ptr = m.element(b, lds, idx);
            words.push(m.load(b, ptr));
        }
        let first = m.bin(b, Bin::Or, words[0], words[1]);
        let ors = if matches!(extra, AnyTrueReader::BalancedFold) {
            let second = m.bin(b, Bin::Or, words[2], words[3]);
            [first, second, m.bin(b, Bin::Or, first, second)]
        } else {
            let second = m.bin(b, Bin::Or, first, words[2]);
            [first, second, m.bin(b, Bin::Or, second, words[3])]
        };
        let ne_v = m.cmp(b, pred::NE, ors[2], k0);
        match extra {
            AnyTrueReader::Fold | AnyTrueReader::BalancedFold => {}
            AnyTrueReader::Word => keep_alive(&mut m, b, lds, words[2]),
            AnyTrueReader::PartialOr => keep_alive(&mut m, b, lds, ors[0]),
        }
        branch_on(&mut m, b, ne_v);
        m
    }

    #[test]
    fn workgroup_any_true_fold_removes_the_or_chain_of_its_loads() {
        let mut m = workgroup_any_true_fixture(AnyTrueReader::Fold);
        assert_eq!(m.verify(), Ok(()));
        assert!(m.simplify_workgroup_single_thread_any_true(&mk_compute_ctx(128, 0)));
        assert_eq!(lds_loads(&m), 0);
        assert_eq!(m.verify(), Ok(()));
    }

    #[test]
    fn workgroup_any_true_fold_removes_a_balanced_or_tree_of_its_loads() {
        let mut m = workgroup_any_true_fixture(AnyTrueReader::BalancedFold);
        assert_eq!(m.verify(), Ok(()));
        assert!(m.simplify_workgroup_single_thread_any_true(&mk_compute_ctx(128, 0)));
        assert_eq!(lds_loads(&m), 0);
        assert_eq!(m.verify(), Ok(()));
    }

    #[test]
    fn workgroup_any_true_fold_keeps_loads_with_another_reader() {
        for extra in [AnyTrueReader::Word, AnyTrueReader::PartialOr] {
            let mut m = workgroup_any_true_fixture(extra);
            assert!(!m.simplify_workgroup_single_thread_any_true(&mk_compute_ctx(128, 0)));
            assert_eq!(lds_loads(&m), 4);
            assert_eq!(m.verify(), Ok(()));
        }
    }

    #[derive(Clone, Copy)]
    enum FirstReadShare {
        Nothing,
        LowFlagTest,
        HighFlagTest,
        InnerSelect,
    }

    fn guarded_first_read_fixture(shared: FirstReadShare) -> Module {
        let (mut m, b) = base_module();
        let lds = add_lds(&mut m, 32);
        let i32t = m.int(32);
        let i1t = m.int(1);
        let tid = mk_tid(&mut m, b);
        let (k0, k1, k2, k3, k7, op116, op117) =
            (m.i32(0), m.i32(1), m.i32(2), m.i32(3), m.i32(7), m.i32(116), m.i32(117));
        let is_t0 = m.cmp(b, pred::EQ, tid, k0);
        let fouri32 = m.named_struct("dx.types.fouri32", vec![i32t, i32t, i32t, i32t]);
        let f_ballot = m.wc_dx_func("waveActiveBallot", Attr::NoUnwind, fouri32, &[i1t]);
        m.call(b, V::Func(f_ballot), vec![op116, is_t0]);
        let source = m.bin(b, Bin::Add, tid, k7);
        let f_read = m.wc_dx_func("waveReadLaneAt.i32", Attr::NoUnwind, i32t, &[i32t, i32t]);
        let first = m.call(b, V::Func(f_read), vec![op117, source, k0]);
        let flag = m.cast(b, Cast::ZExt, is_t0, i32t);
        let flag_ptr = m.element(b, lds, k0);
        m.store(b, flag_ptr, flag);
        let val_ptr = m.element(b, lds, k2);
        m.store(b, val_ptr, first);
        mk_bar(&mut m, b, BARRIER_SYNC | BARRIER_TGSM);
        let [lo_flag, hi_flag, lo_val, hi_val] = [k0, k1, k2, k3].map(|slot| {
            let ptr = m.element(b, lds, slot);
            m.load(b, ptr)
        });
        let has_lo = m.cmp(b, pred::NE, lo_flag, k0);
        let has_hi = m.cmp(b, pred::NE, hi_flag, k0);
        let inner = m.select(b, has_hi, hi_val, lo_val);
        let read = m.select(b, has_lo, lo_val, inner);
        let seen = m.select(b, is_t0, read, k0);
        let widened = |m: &mut Module, test: V| m.cast(b, Cast::ZExt, test, i32t);
        match shared {
            FirstReadShare::Nothing => {}
            FirstReadShare::LowFlagTest => {
                let wide = widened(&mut m, has_lo);
                keep_alive(&mut m, b, lds, wide);
            }
            FirstReadShare::HighFlagTest => {
                let wide = widened(&mut m, has_hi);
                keep_alive(&mut m, b, lds, wide);
            }
            FirstReadShare::InnerSelect => keep_alive(&mut m, b, lds, inner),
        }
        let ne_v = m.cmp(b, pred::NE, seen, k0);
        branch_on(&mut m, b, ne_v);
        m
    }

    #[test]
    fn single_thread_first_read_removes_the_selects_of_its_loads() {
        let mut m = guarded_first_read_fixture(FirstReadShare::Nothing);
        assert_eq!(m.verify(), Ok(()));
        assert!(m.elide_single_thread_first_reads(&mk_compute_ctx(64, 0)));
        assert_eq!(lds_loads(&m), 0);
        assert_eq!(m.verify(), Ok(()));
    }

    #[test]
    fn single_thread_first_read_keeps_loads_whose_selection_is_shared() {
        for shared in [
            FirstReadShare::LowFlagTest,
            FirstReadShare::HighFlagTest,
            FirstReadShare::InnerSelect,
        ] {
            let mut m = guarded_first_read_fixture(shared);
            assert!(!m.elide_single_thread_first_reads(&mk_compute_ctx(64, 0)));
            assert_eq!(lds_loads(&m), 4);
            assert_eq!(m.verify(), Ok(()));
        }
    }

    #[test]
    fn dead_reader_sweep_leaves_effects_and_live_values() {
        let (mut m, b) = base_module();
        let lds = add_lds(&mut m, 32);
        let (k0, k1) = (m.i32(0), m.i32(1));
        let ptr = m.element(b, lds, k0);
        let word = m.load(b, ptr);
        let live = m.bin(b, Bin::Add, word, k1);
        let dead = m.bin(b, Bin::Shl, word, k1);
        let other_ptr = m.element(b, lds, k1);
        let other = m.load(b, other_ptr);
        let unrelated = m.bin(b, Bin::Shl, other, k1);
        keep_alive(&mut m, b, lds, live);
        let out_ptr = m.element(b, lds, k1);
        m.store(b, out_ptr, word);
        let effect = *m.blocks[b].body.last().unwrap();
        m.terminate(b, Term::Ret);
        let [word, live, dead, unrelated] = [word, live, dead, unrelated].map(|v| {
            let V::Inst(id) = v else { unreachable!() };
            id
        });

        m.wc_remove_dead_readers([word].into_iter().collect());
        let body = &m.blocks[b].body;
        assert!(body.contains(&live) && body.contains(&effect) && body.contains(&unrelated));
        assert!(!body.contains(&dead));
    }

    #[test]
    fn dead_reader_sweep_follows_readers_into_blocks_numbered_before_their_operand() {
        let (mut m, entry) = base_module();
        let lds = add_lds(&mut m, 32);
        let (k0, k1) = (m.i32(0), m.i32(1));
        let last = m.new_block();
        let middle = m.new_block();
        let ptr = m.element(entry, lds, k0);
        let word = m.load(entry, ptr);
        m.terminate(entry, Term::Br(middle));
        let near = m.bin(middle, Bin::Shl, word, k1);
        m.terminate(middle, Term::Br(last));
        let far = m.bin(last, Bin::Shl, near, k1);
        m.terminate(last, Term::Ret);
        assert_eq!(m.verify(), Ok(()));
        let [word, near, far] = [word, near, far].map(|v| {
            let V::Inst(id) = v else { unreachable!() };
            id
        });

        m.remove_body_insts(entry, |id| id == word);
        m.wc_remove_dead_readers([word].into_iter().collect());
        assert!(!m.blocks[middle].body.contains(&near));
        assert!(!m.blocks[last].body.contains(&far));
        assert_eq!(m.verify(), Ok(()));
    }
}
