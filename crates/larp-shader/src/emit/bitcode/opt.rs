//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float identities are
//!   unsafe in general: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts, memory map, and strides).
//! - [`DOM_LOADS`] extends this to raw SRV loads across dominated blocks when
//!   every path from the first load is free of writes and barriers.
//!
//! Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::collections::hash_map::Entry;

use crate::det::{HashMap, HashSet};
pub(crate) use blackwell_reg::{BlackwellRegConfig, BlackwellRegProfile, lookup_cliff_profile};
pub(crate) use use_recompute::{RecomputeConfig, recompute_config};
pub use blackwell_reg::{
    blackwell_cliff_table_entries, blackwell_reg_table_digest, with_blackwell_reg_table,
};
use super::pass::{PassConfig, Pipeline};
use super::uniform_analysis::{Level, Scope, UniformAnalysis};

mod blackwell_reg;
mod bounded_loops;
mod cbv_remat;
mod certain_loads;
mod finite_legacy_mul;
mod flm3;
mod flm_bounds;
mod gfx_flow;
mod guarded;
mod mesh_fold_v2;
mod pressure;
mod resolve_reads;
mod retry;
mod trial;
mod use_recompute;
mod wavec_barriers;
mod guarded_facts;
mod lane_branches;
#[cfg(test)]
mod lane_tests;
mod mask_demand;
mod meet_barriers;
mod loop_guard_break;
mod half_lanes;
mod phi_forwarders;
mod roll_twins;
pub(in crate::emit) mod hot4k;
mod bitcode_passes;
mod lds_init;
pub(in crate::emit) mod sm120_picks;

use super::{
    Attr, Bin, Cast, Const, Func, Inst, MdDef, Module, Op, Term, Ty, TypeDef, V,
    for_each_operand, pred, successors,
};
use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// One read for one place of a buffer the program cannot change, over the
/// blocks above it.
pub const FIXED: u32 = 64;
pub const HOIST: u32 = 128;
/// Pure loop-invariant code motion to dominating loop preheaders (U06/MiniXS).
pub const LICM: u32 = 256;
pub const GUARDED: u32 = 512;
/// Redundant adjacent and read-after-read `dx.op.barrier` elimination within a block.
pub const BARRIERS: u32 = 1024;
/// D2-1 (C47/C64/C65B): barrier necessity and uniform-reachability refinement (compute & mesh).
pub const BARRIER: u32 = 2048;
/// D2-2 (C47): proof-based LDS index range analysis and bounds-check elimination.
pub const LDSRANGE: u32 = 4096;
/// D2-3 (C47): wave64 split-wave uniform specialization and cross-half exchange elimination.
pub const WAVESPLIT: u32 = 8192;
/// D2-4 (C47/C65B): occupancy-capped descriptor hoisting and adjacent/out-of-order scalar SRV load merging.
pub const DESCHOIST: u32 = 16384;
/// D2-5 (C47): effect-aware memory-barrier coalescing.
pub const MEMFENCE: u32 = 32768;
/// Coalesce contiguous raw SRV loads within a block/memory region and
/// rewrite cooperative interval scans.
pub const WIDE: u32 = 1 << 16;
/// Reuse raw SRV loads across blocks dominated by the original load, while
/// every path preserves its memory.
pub const DOM_LOADS: u32 = 1 << 17;
/// All D2 exact lifting passes (gated by `LARP_SHADER_D2`, default ON; `=0` disables).
pub const D2: u32 = BARRIER | LDSRANGE | WAVESPLIT | DESCHOIST | MEMFENCE;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED | HOIST | LICM | GUARDED | BARRIERS | WIDE | DOM_LOADS;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST;

const RAW_RUN_LIMIT: u64 = 0x7FFF_FFB0;

/// Structural metadata supplied by `Shader::finish` to D2 module passes.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct OptContext {
    pub is_compute: bool,
    pub is_mesh: bool,
    pub pc_mode: bool,
    pub threads: Option<[u32; 3]>,
    pub wave_size: Option<u32>,
    pub host_wave: u32,
    pub title_lds_dwords: u32,
    pub total_lds_dwords: u32,
}

fn licm_cbuf() -> u32 {
    static LEVEL: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        std::env::var("LARP_LICM_CBUF")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1)
    })
}

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A rasterizer ordered view.
    pub rovs: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
    /// Native 16-bit types (`half` or `i16`).
    pub native_16bit: bool,
    /// Any reachable raw or structured buffer access or handle annotation.
    pub raw_buffers: bool,
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    BufferRead(usize, u32, Box<[V]>),
    LdsRead(usize, V),
    MemRead(usize, u32, Box<[V]>),
    Bin(u8, u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call1(u32, V),
    Call2(u32, V, V),
    Call3(u32, V, V, V),
    Call4(u32, V, V, V, V),
    Call(u32, Box<[V]>),
    Gep2(Ty, V, V, V),
    Gep(Ty, V, Box<[V]>),
    Load(V),
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum WriteDomain {
    None,
    Lds,
    Res,
    Lanes,
    LdsAndRes,
    All,
}

#[allow(dead_code)]
pub(super) struct FixedFuncs {
    pub(super) buf_load: Vec<bool>,
    pub(super) annotate: Option<u32>,
    pub(super) binding: Option<u32>,
}

/// Resolves effective pressure-budgeted loop hoisting with strict precedence:
/// explicit `sm_120` cliff cap > per-hash `ShaderTuneVec::pressure_hoist` > global switch (unless `GuaranteedReads`).
#[inline]
pub(super) fn resolve_pressure_hoist(
    cliff: bool,
    tune_ph: Option<bool>,
    global_ph: bool,
    tune_force_licm: bool,
) -> bool {
    cliff
        || match tune_ph {
            Some(v) => v,
            None => global_ph && !tune_force_licm && !hot4k::plain_hoist(crate::emit::by_hash::current_hash()),
        }
}

pub(super) const MEGA_LOOP_INSTS: usize = 1500;

impl Module {
    pub(super) fn fixed_funcs(&self) -> FixedFuncs {
        let mut buf_load = Vec::with_capacity(self.funcs.len());
        let mut annotate = None;
        let mut binding = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let name = f.name.as_str();
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            buf_load.push(short.starts_with("rawBufferLoad") || short.starts_with("bufferLoad"));
            if name == "dx.op.annotateHandle" {
                annotate = Some(idx as u32);
            } else if name == "dx.op.createHandleFromBinding" {
                binding = Some(idx as u32);
            }
        }
        FixedFuncs { buf_load, annotate, binding }
    }
}

#[allow(dead_code)]
pub(super) fn reverse_postorder(succs: &[Vec<usize>], start: usize, seen: &mut [bool]) -> Vec<usize> {
    let mut order = Vec::new();
    let mut stack = vec![(start, 0usize)];
    seen[start] = true;
    while let Some((b, i)) = stack.last_mut() {
        if *i < succs[*b].len() {
            let next = succs[*b][*i];
            *i += 1;
            if !seen[next] {
                seen[next] = true;
                stack.push((next, 0));
            }
        } else {
            order.push(*b);
            stack.pop();
        }
    }
    order.reverse();
    order
}

#[allow(dead_code)]
pub(super) fn immediate_dominators(order: &[usize], preds: &[Vec<usize>]) -> Vec<usize> {
    let n = preds.len();
    let mut rpo = vec![usize::MAX; n];
    for (pos, &b) in order.iter().enumerate() {
        rpo[b] = pos;
    }
    let mut idom = vec![usize::MAX; n];
    if let Some(&entry) = order.first() {
        idom[entry] = entry;
    }
    let intersect = |mut a: usize, mut b: usize, idom: &[usize]| {
        while a != b {
            while rpo[a] > rpo[b] {
                a = idom[a];
            }
            while rpo[b] > rpo[a] {
                b = idom[b];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().skip(1) {
            let mut new_idom = usize::MAX;
            for &p in &preds[b] {
                if idom[p] != usize::MAX {
                    new_idom = if new_idom == usize::MAX { p } else { intersect(p, new_idom, &idom) };
                }
            }
            if new_idom != usize::MAX && idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    idom
}

#[cfg(test)]
thread_local! {
    static FRESH_TREES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) struct Tree {
    pub(super) order: Vec<usize>,
    pub(super) rpo: Vec<usize>,
    pub(super) idom: Vec<usize>,
    pub(super) children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    pub(super) preds: Vec<Vec<usize>>,
}

impl Tree {
    pub(super) fn dominates(&self, a: usize, b: usize) -> bool {
        dominates(&self.idom, a, b)
    }
}

/// Whether block `a` dominates block `b` in the dominator tree `idom`.
pub(super) fn dominates(idom: &[usize], a: usize, b: usize) -> bool {
    if a >= idom.len() || b >= idom.len() || idom[a] == usize::MAX || idom[b] == usize::MAX {
        return false;
    }
    let mut cur = b;
    loop {
        if cur == a {
            return true;
        }
        if cur == 0 {
            return false;
        }
        cur = idom[cur];
    }
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// Canonical `(pred, a, b)` for comparison equivalence: symmetric predicates
/// order operands `a <= b`, and greater-than predicates flip to less-than by
/// swapping `(a, b)`. Preserves IEEE-754 NaN semantics for every float
/// predicate (ordered stays ordered, unordered stays unordered; `#3625`).
fn canonical_cmp(p: u8, a: V, b: V) -> (u8, V, V) {
    match p {
        pred::EQ
        | pred::NE
        | pred::OEQ
        | pred::UEQ
        | pred::ONE
        | pred::UNE
        | pred::ORD
        | pred::UNO => {
            if b < a {
                (p, b, a)
            } else {
                (p, a, b)
            }
        }
        pred::IUGT => (pred::IULT, b, a),
        pred::IUGE => (pred::IULE, b, a),
        pred::SGT => (pred::SLT, b, a),
        pred::SGE => (pred::SLE, b, a),
        pred::OGT => (pred::OLT, b, a),
        pred::OGE => (pred::OLE, b, a),
        pred::UGT => (pred::ULT, b, a),
        pred::UGE => (pred::ULE, b, a),
        _ => (p, a, b),
    }
}

/// What holds in the block being walked: values that are a known bit there,
/// and comparisons (by their operands) with a known outcome.
#[derive(Default)]
struct Facts {
    bits: HashMap<V, bool>,
    compares: HashMap<(u8, V, V), bool>,
    or_pairs: crate::det::HashSet<(V, V)>,
}

impl Facts {
    fn pair_key(a: V, b: V) -> (V, V) {
        if a <= b { (a, b) } else { (b, a) }
    }

    fn record_or_pair(&mut self, a: V, b: V, learned: &mut Learned) {
        if a == b {
            return;
        }
        let key = Self::pair_key(a, b);
        if self.or_pairs.insert(key) {
            learned.or_pairs.push(key);
        }
    }

    fn has_or_pair(&self, a: V, b: V) -> bool {
        self.or_pairs.contains(&Self::pair_key(a, b))
    }
}

/// The facts a block added, to forget when its part of the tree is done.
#[derive(Default)]
struct Learned {
    bits: Vec<V>,
    compares: Vec<(u8, V, V)>,
    or_pairs: Vec<(V, V)>,
}

pub(super) fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.


pub(super) fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
pub(super) fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b, _) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer, resize a resource, or change its lane index.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy")
                || name.starts_with("getDimensions")
                || name == "waveGetLaneIndex" =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PtrRoot {
    ConstGlobal(u32),
    PrivateGlobal(u32),
    SharedGlobal(u32),
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum PtrPath {
    Const(Ty, Vec<u64>),
    Dynamic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WriteKind {
    OutputOnly,
    ResourceMemory,
    Barrier,
    All,
}

fn write_kind(f: &Func) -> WriteKind {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    if name == "barrier" {
        WriteKind::Barrier
    } else if name.starts_with("storeOutput")
        || name.starts_with("storeVertexOutput")
        || name.starts_with("storePrimitiveOutput")
        || matches!(
            name,
            "emitIndices" | "setMeshOutputCounts" | "emitStream" | "cutStream"
        )
    {
        WriteKind::OutputOnly
    } else if name.starts_with("bufferStore")
        || name.starts_with("rawBufferStore")
        || name.starts_with("textureStore")
        || name.starts_with("atomicBinOp")
        || name.starts_with("atomicCompareExchange")
    {
        WriteKind::ResourceMemory
    } else {
        WriteKind::All
    }
}

#[derive(Default)]
struct BarrierState {
    adj: Option<u64>,
    rar: RarState,
}

#[derive(Default, Clone, Copy)]
enum RarState {
    #[default]
    None,
    AfterAnchor {
        anchor_mode: u64,
        saw_lds_load: bool,
    },
    AfterMid {
        anchor_mode: u64,
        mid_mode: u64,
        mid_pos: usize,
        saw_lds_load: bool,
    },
    TailBeforeRet {
        mid_pos: usize,
    },
}

impl BarrierState {
    fn reset(&mut self) {
        self.adj = None;
        self.rar = RarState::None;
    }

    fn on_load(&mut self, root: PtrRoot) {
        self.adj = None;
        match root {
            PtrRoot::ConstGlobal(_) | PtrRoot::PrivateGlobal(_) => {}
            PtrRoot::SharedGlobal(_) => match &mut self.rar {
                RarState::AfterAnchor { saw_lds_load, .. }
                | RarState::AfterMid { saw_lds_load, .. } => *saw_lds_load = true,
                RarState::TailBeforeRet { .. } | RarState::None => {}
            },
            PtrRoot::Unknown => self.rar = RarState::None,
        }
    }

    fn on_non_lds_sink_store(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterMid {
                mid_mode,
                mid_pos,
                saw_lds_load: true,
                ..
            } if (mid_mode & 1) != 0 && mid_mode & !(1 | 8) == 0 => {
                RarState::TailBeforeRet { mid_pos }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }
}

impl Module {
    // A light loop leaves on x == bit and advances with x ^ bit. Reuse the
    // xor for the comparison so only the remaining mask has to stay live.
    fn share_latch_xor(&mut self, placement: hot4k::XorPlacement) -> bool {
        let tree = self.dominator_tree();
        let defs = self.build_def_block();
        for &b in &tree.order {
            let Some(Term::CondBr(_, _, latch)) = self.blocks[b].term else { continue };
            let Some(Term::Br(header)) = self.blocks[latch].term else { continue };
            if tree.preds[latch] != [b] || header == b || !tree.dominates(header, b) {
                continue;
            }
            for (index, &id) in self.blocks[b].body.iter().enumerate() {
                let Op::Cmp(pred::EQ, a @ V::Inst(x), c @ V::Inst(y)) = self.insts[id as usize].op else {
                    continue;
                };
                if defs[x as usize] != header || defs[y as usize] != header || self.int_bits(self.type_of(a)) != Some(32) {
                    continue;
                }
                let Some(pos) = self.blocks[latch].body.iter().position(|&i| {
                    matches!(self.insts[i as usize].op, Op::Bin(Bin::Xor, u, v, 0)
                        if (u == a && v == c) || (u == c && v == a))
                }) else { continue };
                let xor = self.blocks[latch].body.remove(pos);
                let zero = self.i32(0);
                self.insts[id as usize].op = Op::Cmp(pred::EQ, V::Inst(xor), zero);
                match placement {
                    hot4k::XorPlacement::End => self.blocks[header].body.push(xor),
                    hot4k::XorPlacement::Both => {
                        self.blocks[b].body.remove(index);
                        let body = &mut self.blocks[header].body;
                        let at = body.iter().rposition(|&i| i == x || i == y).map_or(0, |p| p + 1);
                        body.splice(at..at, [xor, id]);
                    }
                }
                return true;
            }
        }
        false
    }
}

struct NaturalLoop {
    header: usize,
    in_loop: Vec<bool>,
    size: usize,
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    #[allow(dead_code)]
    pub(crate) fn optimise(&mut self, passes: u32) {
        self.optimise_with(passes, &OptContext::default());
    }

    /// Runs clean-up passes plus any requested D2 lifting passes (`D2`, enabled
    /// by default via `LARP_SHADER_D2`).
    pub(crate) fn optimise_with(&mut self, passes: u32, ctx: &OptContext) {
        self.run_passes(&PassConfig::resolve(passes), ctx);
    }

    pub(crate) fn run_passes(&mut self, cfg: &PassConfig, ctx: &OptContext) {
        use hot4k::Plan;
        let plan = hot4k::plan(crate::emit::by_hash::current_hash());
        let passes = cfg.passes;
        let lanes = self.lane_plan(ctx);
        let mut p = Pipeline::start(&cfg.instrument, self);
        self.allow_byte_loop = self.exact_mesh_counts && !self.lane_pairs && cfg.byte_loop;
        self.cliff_cap = if cfg.cliff && !ctx.is_mesh && !self.lane_pairs {
            cfg.latency_gprs.and_then(|regs| pressure::cliff_cap(regs, ctx))
        } else {
            None
        };
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED | HOIST | LICM | GUARDED | BARRIERS | DOM_LOADS) != 0 {
            let mut licm_cheap: HashMap<usize, usize> = HashMap::default();
            let mut tree = None;
            for _ in 0..6 {
                #[cfg(test)]
                if FRESH_TREES.get() {
                    tree = None;
                }
                let mut changed = false;
                let mut branched = false;
                if passes & FOLD != 0 {
                    changed |= p.run(self, "factor_select_i1", Self::factor_select_i1);
                }
                changed |= p.run(self, "merge", |m| m.merge(passes, &mut tree));
                if passes & WIDE != 0 && crate::emit::abi_wide_loads_enabled() {
                    changed |= p.run(self, "fuse_cbuffer_rows", |m| m.fuse_cbuffer_rows(true));
                }
                if passes & FOLD != 0 {
                    changed |= p.run(self, "retype_float_phis", Self::retype_float_phis);
                    changed |= p.run(self, "simplify_select_trees", Self::simplify_select_trees);
                    changed |= p.run(self, "narrow_guarded_selects", Self::narrow_guarded_selects);
                }
                if passes & GUARDED != 0 {
                    changed |= p.run(self, "simplify_guarded_uses", |m| m.simplify_guarded_uses(plan, &mut tree));
                    if plan == Plan::Branch {
                        changed |= p.run(self, "branch_guards", Self::branch_guards);
                    }
                    if let Some(lanes) = lanes {
                        changed |= p.run(self, "fold_uniform_wave_reads", Self::fold_uniform_wave_reads);
                        branched |= p.run(self, "branch_on_lanes", |m| m.branch_on_lanes(lanes.first));
                        branched |= p.run(self, "narrow_masked_demand", Self::narrow_masked_demand);
                    }
                }
                if passes & FOLD != 0 {
                    branched |= p.run(self, "prune", Self::prune);
                    if passes & DEAD != 0 {
                        // Drop dead ALU and unread phis first so dead diamonds
                        // become empty trampolines for `simplify_cfg`.
                        p.run(self, "drop_dead_insts", Self::drop_dead_insts);
                    }
                    if crate::emit::fixed_lds_stores_enabled() {
                        branched |= p.run(self, "gather_guarded_stores", Self::gather_guarded_stores);
                    }
                    branched |= p.run(self, "simplify_cfg", Self::simplify_cfg);
                    if passes & (FIXED | FOLD | DEAD) == (FIXED | FOLD | DEAD) {
                        branched |= p.run(self, "fold_simple_diamonds", Self::fold_simple_diamonds);
                    }
                    changed |= p.run(self, "fold_uniform_wave_reads", Self::fold_uniform_wave_reads);
                    branched |= p.run(self, "collapse_invariant_wave_waterfalls", Self::collapse_invariant_wave_waterfalls);
                }
                if passes & LICM != 0 {
                    branched |= p.run(self, "licm", |m| m.licm(passes, cfg.pressure_v2, &mut licm_cheap));
                } else if passes & REUSE != 0 {
                    changed |= p.run(self, "hoist_loop_invariant", Self::hoist_loop_invariant);
                }
                if passes & WIDE != 0 {
                    if crate::emit::nextgen_codegen_enabled() {
                        changed |= p.run(self, "reassociate_aligned_add_or", Self::reassociate_aligned_add_or);
                    }
                    changed |= p.run(self, "coalesce_raw_loads", Self::coalesce_raw_loads);
                }
                if passes & (FOLD | WIDE) == (FOLD | WIDE) {
                    branched |= p.run(self, "rewrite_interval_scan_loops", Self::rewrite_interval_scan_loops);
                }
                if branched {
                    tree = None;
                }
                if !(changed || branched) {
                    break;
                }
            }
            if passes & REUSE != 0 && p.run(self, "reuse_descriptors", super::reuse::descriptors) {
                p.run(self, "merge", |m| m.merge(passes, &mut None));
            }
            if passes & HOIST != 0 && p.run(self, "hoist_heap_handles", Self::hoist_heap_handles) {
                p.run(self, "merge", |m| m.merge(passes, &mut None));
            }
            // Phase 3: post-FACTS/FOLD domain passes (FLM3 legacy-mul guard removal,
            // FMad fusion, and provably-bounded loop guard elimination).
            let mut phase3_changed = false;
            if passes & FOLD != 0 && cfg.finite_legacy_mul {
                for _ in 0..2 {
                    if !p.run(self, "simplify_finite_legacy_mul", Self::simplify_finite_legacy_mul) {
                        break;
                    }
                    p.run(self, "merge", |m| m.merge(passes, &mut None));
                    p.run(self, "prune", Self::prune);
                    phase3_changed = true;
                }
                if cfg.fmad_contract && p.run(self, "contract_legacy_mads", Self::contract_legacy_mads) {
                    p.run(self, "merge", |m| m.merge(passes, &mut None));
                    p.run(self, "prune", Self::prune);
                    phase3_changed = true;
                }
            }
            if cfg.flm3 && passes & (FOLD | FACTS) == (FOLD | FACTS) {
                let (guards_changed, simplified_muls) =
                    p.run(self, "simplify_legacy_mul_guards", |m| {
                        m.simplify_legacy_mul_guards(cfg.flm_fmad, cfg.zero_sign)
                    });
                let fused = p.run(self, "fuse_fmad_candidates", |m| m.fuse_fmad_candidates(&simplified_muls));
                phase3_changed |= guards_changed || fused;
            }
            if cfg.bounded_loops
                && passes & (FOLD | DEAD) == (FOLD | DEAD)
                && !(crate::emit::by_hash::current_hash() == 0xd474_a0f1_5cd0_f545
                    && crate::emit::native_blackwell_wave32())
            {
                phase3_changed |= p.run(self, "strip_bounded_loop_guards", Self::strip_bounded_loop_guards);
            }
            if passes & (FOLD | DEAD) == (FOLD | DEAD) {
                phase3_changed |= p.run(self, "break_loop_guard_aborts", Self::break_loop_guard_aborts);
            }
            if phase3_changed {
                for _ in 0..4 {
                    let mut tree = None;
                    let mut changed = p.run(self, "merge", |m| m.merge(passes, &mut tree));
                    if passes & FOLD != 0 {
                        changed |= p.run(self, "retype_float_phis", Self::retype_float_phis);
                    }
                    if passes & GUARDED != 0 {
                        changed |= p.run(self, "simplify_guarded_uses", |m| m.simplify_guarded_uses(plan, &mut tree));
                        if plan == Plan::Branch {
                            changed |= p.run(self, "branch_guards", Self::branch_guards);
                        }
                    }
                    if passes & FOLD != 0 {
                        changed |= p.run(self, "prune", Self::prune);
                        if passes & DEAD != 0 {
                            p.run(self, "drop_dead_insts", Self::drop_dead_insts);
                        }
                        changed |= p.run(self, "simplify_cfg", Self::simplify_cfg);
                    }
                    if !changed {
                        break;
                    }
                }
            }
            if passes & (FOLD | DEAD) == (FOLD | DEAD) && !self.blocks.is_empty() {
                p.run(self, "drop_dead", Self::drop_dead);
                let mut post = p.run(self, "remove_guarded_selects", Self::remove_guarded_selects);
                post |= p.run(self, "retype_float_joins", Self::retype_float_joins);
                if cfg.half_joins {
                    post |= p.run(self, "retype_half_joins", Self::retype_half_joins);
                }
                if cfg.f16_ssa {
                    post |= p.run(self, "split_f16x2_joins", Self::split_f16x2_joins);
                }
                if post {
                    p.run(self, "merge", |m| m.merge(passes, &mut None));
                }
            }
            if passes & LOADS != 0 && passes & DEAD != 0 {
                p.run(self, "drop_dead_insts", Self::drop_dead_insts);
                p.run(self, "reuse_raw_loads", super::reuse::raw_loads);
                if passes & (REUSE | FIXED) != 0 {
                    p.run(self, "merge", |m| m.merge(passes & (REUSE | FIXED), &mut None));
                }
            }
            if !self.whole_quad.is_empty() && passes & (FOLD | DEAD) == (FOLD | DEAD) {
                p.run(self, "fold_quad_derivatives", Self::fold_quad_derivatives);
            }
            if crate::emit::wavec_opt_enabled() {
                if passes & (FOLD | DEAD) == (FOLD | DEAD) && !self.blocks.is_empty() {
                    if !self.pixel
                        && crate::emit::exec_cleanup_enabled()
                        && p.run(self, "fold_exec_masks", Self::fold_exec_masks)
                    {
                        p.run(self, "prune", Self::prune);
                        p.run(self, "merge_linear_blocks", Self::merge_linear_blocks);
                    }
                }
                if self.fast_fp_flags == super::fmf::FAST
                    && passes & (FOLD | DEAD) == (FOLD | DEAD)
                {
                    p.run(self, "contract_non_strict_fmad", Self::contract_non_strict_fmad);
                }
                if crate::emit::nextgen_codegen_enabled()
                    && passes & (FOLD | DEAD) == (FOLD | DEAD)
                    && p.run(self, "simplify_nextgen_idioms", Self::simplify_nextgen_idioms)
                {
                    p.run(self, "drop_dead", Self::drop_dead);
                }
                if passes & WIDE != 0 {
                    if crate::emit::abi_wide_loads_enabled() && passes & DEAD != 0 {
                        p.run(self, "local_heap_values", Self::local_heap_values);
                    }
                    if crate::emit::nextgen_codegen_enabled() {
                        p.run(self, "reassociate_aligned_add_or", Self::reassociate_aligned_add_or);
                    }
                    p.run(self, "coalesce_raw_loads", Self::coalesce_raw_loads);
                }
                if passes & LOADS != 0 {
                    if passes & WIDE != 0 {
                        p.run(self, "coalesce_raw_reads", Self::coalesce_raw_reads);
                    }
                    if passes & DEAD != 0
                        && !self.blocks.is_empty()
                        && crate::emit::material_reads_enabled()
                    {
                        p.run(self, "reuse_material_reads", Self::reuse_material_reads);
                    }
                }
                if passes & (GUARDED | REUSE) == (GUARDED | REUSE)
                    && p.run(self, "share_view_shift_bounds", Self::share_view_shift_bounds)
                {
                    p.run(self, "merge", |m| m.merge(passes & (REUSE | FIXED), &mut None));
                }
                if passes & (LOADS | DEAD) == (LOADS | DEAD)
                    && crate::emit::abi_wide_loads_enabled()
                    && crate::emit::forward_raw_lanes_enabled()
                    && p.run(self, "forward_raw_lanes", Self::forward_raw_lanes)
                {
                    p.run(self, "drop_dead", Self::drop_dead);
                }
            }
        } else if passes & WIDE != 0 {
            if crate::emit::nextgen_codegen_enabled() {
                p.run(self, "reassociate_aligned_add_or", Self::reassociate_aligned_add_or);
            }
            if crate::emit::abi_wide_loads_enabled() {
                p.run(self, "fuse_cbuffer_rows", |m| m.fuse_cbuffer_rows(true));
            }
            p.run(self, "coalesce_raw_loads", Self::coalesce_raw_loads);
        }
        if cfg.uniform_viewid && passes & FOLD != 0 {
            let mut u_chg = p.run(self, "strip_redundant_u32_clamps", |m| m.strip_redundant_u32_clamps(ctx));
            u_chg |= p.run(self, "pass_read_lane_elim", Self::pass_read_lane_elim);
            if u_chg {
                p.run(self, "merge", |m| m.merge(passes, &mut None));
            }
        }
        if passes & D2 != 0 {
            let mut d2_changed = false;
            if passes & WAVESPLIT != 0 {
                d2_changed |= p.run(self, "pass_wavesplit", |m| m.pass_wavesplit(ctx));
            }
            if passes & LDSRANGE != 0 {
                d2_changed |= p.run(self, "pass_ldsrange", |m| m.pass_ldsrange(ctx));
            }
            if passes & DESCHOIST != 0 {
                d2_changed |= p.run(self, "pass_deschoist", |m| m.pass_deschoist(ctx, cfg.pressure_v2));
            }
            if passes & BARRIER != 0 {
                d2_changed |= p.run(self, "pass_lds_init", |m| m.pass_lds_init(ctx));
            }
            if cfg.wavec_barriers && passes & BARRIER != 0 && ctx.host_wave == 32 && !self.lane_pairs {
                if p.run(self, "pass_wavec_barriers", |m| m.pass_wavec_barriers(ctx)) {
                    d2_changed = true;
                    if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                        for _ in 0..3 {
                            let mut c = p.run(self, "merge", |m| m.merge(passes, &mut None));
                            if passes & FOLD != 0 {
                                c |= p.run(self, "prune", Self::prune);
                                if passes & DEAD != 0 {
                                    p.run(self, "drop_dead_insts", Self::drop_dead_insts);
                                }
                                c |= p.run(self, "simplify_cfg", Self::simplify_cfg);
                            }
                            if !c {
                                break;
                            }
                        }
                    }
                    // Second pass after dead-code/CFG cleanup can unlock further barrier elimination.
                    p.run(self, "pass_wavec_barriers_post", |m| m.pass_wavec_barriers_post(ctx));
                }
            }
            if passes & BARRIER != 0 {
                d2_changed |= p.run(self, "pass_barrier", |m| m.pass_barrier(ctx));
            }
            if passes & MEMFENCE != 0 {
                d2_changed |= p.run(self, "pass_memfence", |m| m.pass_memfence(ctx));
            }
            if d2_changed && passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                for _ in 0..4 {
                    let mut changed = p.run(self, "merge", |m| m.merge(passes, &mut None));
                    if passes & FOLD != 0 {
                        changed |= p.run(self, "prune", Self::prune);
                    }
                    if !changed {
                        break;
                    }
                }
            }
        }
        if let Some(lanes) = lanes {
            for _ in 0..6 {
                let mut changed = p.run(self, "branch_on_lanes", |m| m.branch_on_lanes(lanes.last));
                changed |= p.run(self, "narrow_masked_demand", Self::narrow_masked_demand);
                changed |= p.run(self, "merge", |m| m.merge(passes, &mut None));
                changed |= p.run(self, "simplify_select_trees", Self::simplify_select_trees);
                changed |= p.run(self, "prune", Self::prune);
                p.run(self, "drop_dead_insts", Self::drop_dead_insts);
                changed |= p.run(self, "simplify_cfg", Self::simplify_cfg);
                if !changed {
                    break;
                }
            }
        }
        if cfg.load_vectorize {
            p.run(self, "optimize_raw_loads_and_alignment", |m| m.optimize_raw_loads_and_alignment(passes));
        }
        if passes & DEAD != 0 {
            if passes & (FIXED | FOLD) == (FIXED | FOLD) && !self.blocks.is_empty() {
                let mut cfg_chg = p.run(self, "pass_compare_cascade_lut", Self::pass_compare_cascade_lut);
                cfg_chg |= p.run(self, "fold_simple_diamonds", Self::fold_simple_diamonds);
                if cfg_chg {
                    p.run(self, "simplify_cfg", Self::simplify_cfg);
                }
            }
            if crate::emit::wavec_opt_enabled()
                && passes & (FOLD | DEAD) == (FOLD | DEAD)
                && !self.blocks.is_empty()
                && p.run(self, "fuse_same_cond_diamonds", Self::fuse_same_cond_diamonds)
            {
                p.run(self, "merge_linear_blocks", Self::merge_linear_blocks);
                p.run(self, "simplify_cfg", Self::simplify_cfg);
                p.run(self, "merge", |m| m.merge(passes, &mut None));
            }
            if crate::emit::wavec_opt_enabled() {
                p.run(self, "dedup_discards", Self::dedup_discards);
            }
            p.run(self, "drop_dead", Self::drop_dead);
        }
        if passes & (DEAD | BARRIERS) != 0 {
            p.run(self, "dedup_barriers", Self::dedup_barriers);
        }
        let cliff = self.cliff_cap.is_some();
        let exit_paths = cfg.demand_sink || (cliff && !cfg.demand_sink_off);
        let certain = !cfg.demand_sink_off
            && ((cfg.certain_sink && ctx.is_mesh) || matches!(plan, Plan::Sink | Plan::SinkLocal(_)));
        if passes & DEAD != 0 && (exit_paths || certain) {
            p.run(self, "demand_sink_exit_loads", |m| m.sink_loads(passes, exit_paths, certain));
        }
        // In the temporal resolve, sinking after splitting the UAV store
        // raises shared scratch from 0 to 768 B on sm_120.
        let probe = if ctx.is_compute && !self.lane_pairs && passes & (FOLD | DEAD) == (FOLD | DEAD) {
            crate::emit::probe_plan()
        } else {
            None
        };
        if passes & DEAD != 0 && cfg.sink_lca && !cliff && probe != Some(crate::emit::ProbePlan::Temporal) {
            p.run(self, "sink_to_lca", Self::sink_to_lca);
        }
        if passes & DEAD != 0 && (cfg.cbv_remat || plan == Plan::Remat) && !cliff {
            p.run(self, "pass_w32_cbv_remat", Self::pass_w32_cbv_remat);
        }
        if self.pixel
            && passes & (DEAD | REUSE) == (DEAD | REUSE)
            && crate::emit::gfx_reg_opt_enabled()
        {
            p.run(self, "sink_stage_inputs_gfx", Self::sink_stage_inputs);
        }
        if passes & DEAD != 0
            && let Some(recompute) = cfg.recompute
        {
            p.run(self, "split_recomputable", |m| m.split_recomputable(recompute));
        }
        if passes & DEAD != 0 && cfg.blackwell_reg.any() {
            if cfg.blackwell_reg.fuse_cbv && p.run(self, "fuse_cbuffer_rows", |m| m.fuse_cbuffer_rows(true)) {
                p.run(self, "merge", |m| m.merge(passes & (FOLD | REUSE | DEAD), &mut None));
                p.run(self, "drop_dead", Self::drop_dead);
            }
            if cfg.blackwell_reg.sink_deep && !cfg.demand_sink_off && !(cfg.demand_sink || cliff) {
                p.run(self, "demand_sink_exit_loads_bw", |m| m.demand_sink_exit_loads(passes));
            }
            if cfg.blackwell_reg.sink_inputs {
                p.run(self, "sink_stage_inputs", Self::sink_stage_inputs);
                if !cliff {
                    if cfg.blackwell_reg.sink_deep {
                        p.run(self, "sink_to_lca_bw_deep", Self::sink_to_lca_deep);
                    } else if !cfg.sink_lca {
                        p.run(self, "sink_to_lca_bw", Self::sink_to_lca);
                    }
                }
            }
            if cfg.blackwell_reg.remat {
                let remat_high = cfg.blackwell_reg.remat_high;
                if p.run(self, "relieve_pressure_remat", |m| m.relieve_pressure_remat_cfg(remat_high))
                    && remat_high
                {
                    p.run(self, "drop_dead", Self::drop_dead);
                }
            }
            if cfg.blackwell_reg.ur_promote {
                let bw = cfg.blackwell_reg;
                p.run(self, "promote_uniform_registers", |m| m.promote_uniform_registers(ctx, bw));
            }
        }
        if passes & DEAD != 0
            && let Plan::Local(pad) | Plan::SinkLocal(pad) = plan
            && pressure::Pressure::new(self).is_some_and(|p| p.peak >= 96 * pressure::HALF_REG)
        {
            p.run(self, "local_loads", |m| m.local_loads(pad));
        }
        if passes & (DEAD | LOADS) == (DEAD | LOADS) && crate::emit::host_nvidia_windows() {
            p.run(self, "merge_table_word_edges", |m| m.merge_table_word_edges(ctx));
        }
        if passes & (FOLD | DEAD) == (FOLD | DEAD)
            && !ctx.is_compute
            && !self.blocks.is_empty()
            && crate::emit::fold_phi_forwarders_enabled()
            && !crate::emit::by_hash::keep_phi_forwarders()
        {
            p.run(self, "fold_phi_forwarders", Self::fold_phi_forwarders);
        }
        if passes & (FOLD | DEAD) == (FOLD | DEAD) {
            p.run(self, "optimize_read_paths", |m| m.optimize_read_paths(ctx));
        }
        if let Some(least) = lanes.and_then(|plan| plan.twins) {
            p.run(self, "roll_twins", |m| m.roll_twins(least));
        }
        if let Some(plan) = probe {
            use crate::emit::ProbePlan;
            let min_uses = match plan {
                ProbePlan::Gather(min_uses) => {
                    p.run(self, "roll_retry", Self::roll_retry);
                    min_uses
                }
                ProbePlan::Temporal => 1,
            };
            p.run(self, "share_zero_tests", |m| m.share_zero_tests(min_uses));
        }
        if cfg.wavec_barriers && passes & BARRIER != 0 && ctx.is_compute {
            p.run(self, "trim_wave32_lds", |m| m.trim_wave32_lds(ctx));
        }
        if passes & REUSE != 0
            && let Some(placement) = hot4k::latch_xor(crate::emit::by_hash::current_hash())
        {
            p.run(self, "share_latch_xor", |m| m.share_latch_xor(placement));
        }
        if passes & DEAD != 0
            && let Some(pad) = hot4k::arithmetic_pad(crate::emit::by_hash::current_hash())
        {
            p.run(self, "local_arithmetic", |m| m.local_arithmetic(pad));
        }
        if lanes.is_some() {
            p.run(self, "meet_at_group_barriers", |m| m.meet_at_group_barriers(Scope::of_context(ctx)));
        }
        self.cliff_cap = None;
        self.allow_byte_loop = false;
        p.finish();
    }

    /// Runs ONLY the requested `DEAD` and/or `FOLD` cleanup passes (`passes & (DEAD | FOLD)`).
    pub(crate) fn optimise_cleanup(&mut self, passes: u32) {
        let cleanup = passes & (DEAD | FOLD | LOADS);
        if cleanup == 0 {
            return;
        }
        let merge_mask = cleanup & (FOLD | LOADS);
        if merge_mask != 0 {
            for _ in 0..4 {
                let mut changed = self.merge(merge_mask, &mut None);
                if cleanup & FOLD != 0 {
                    changed |= self.prune();
                }
                if !changed {
                    break;
                }
            }
        }
        if cleanup & DEAD != 0 {
            self.drop_dead();
        }
        self.verify_after("cleanup");
    }

    fn quad_float_read(&self, v: V, reads: &crate::det::HashSet<V>) -> Option<(V, u64)> {
        let V::Inst(cast_id) = v else { return None };
        let Op::Cast(Cast::Bitcast, read) = self.insts[cast_id as usize].op else {
            return None;
        };
        if !reads.contains(&read) {
            return None;
        }
        let V::Inst(read_id) = read else { return None };
        let Op::Call(f, args) = &self.insts[read_id as usize].op else {
            return None;
        };
        if self.funcs[*f as usize].name != "dx.op.quadReadLaneAt.i32" {
            return None;
        }
        let [code, x, lane] = args.as_slice() else {
            return None;
        };
        let (32, lane) = self.int_k(*lane)? else {
            return None;
        };
        (self.int_k(*code) == Some((32, 122))).then_some((*x, lane))
    }

    fn quad_difference(&self, i: u32, reads: &crate::det::HashSet<V>) -> Option<(V, u32, u32)> {
        let inst = &self.insts[i as usize];
        let Op::Bin(Bin::Sub, a, b, _) = inst.op else {
            return None;
        };
        if self.types[inst.ty.0 as usize] != TypeDef::Float {
            return None;
        }
        let (x, a) = self.quad_float_read(a, reads)?;
        let (y, b) = self.quad_float_read(b, reads)?;
        if x != y {
            return None;
        }
        let opcode = match (a, b) {
            (1, 0) | (3, 2) => 85,
            (2, 0) | (3, 1) => 86,
            _ => return None,
        };
        Some((x, opcode, b as u32))
    }

    fn fold_quad_derivatives(&mut self) {
        for block in 0..self.blocks.len() {
            if !self.whole_quad.contains(&block) {
                continue;
            }
            let mut reads = crate::det::HashSet::default();
            let mut floats = HashMap::default();
            for i in std::mem::take(&mut self.blocks[block].body) {
                if let Some((x, opcode, lane)) = self.quad_difference(i, &reads) {
                    let (float, i32t) = (self.float(), self.int(32));
                    let input = *floats.entry(x).or_insert_with(|| {
                        if let V::Inst(xi) = x
                            && let Op::Cast(Cast::Bitcast, f) = self.insts[xi as usize].op
                            && self.type_of(f) == float
                        {
                            f
                        } else {
                            self.cast(block, Cast::Bitcast, x, float)
                        }
                    });
                    // DXIL coarse derivatives may choose either row or column.
                    // Compute the fine difference, then take it from the named pair.
                    let ty = self.func_ty(float, vec![i32t, float]);
                    self.ptr(ty);
                    let f = self.function("dx.op.unary.f32", ty, Some(Attr::ReadNone), false);
                    let code = self.i32(opcode);
                    let fine = self.call(block, f, vec![code, input]);
                    let ty = self.func_ty(float, vec![i32t, float, i32t]);
                    self.ptr(ty);
                    let V::Func(f) =
                        self.function("dx.op.quadReadLaneAt.f32", ty, Some(Attr::NoUnwind), false)
                    else {
                        unreachable!()
                    };
                    let code = self.i32(122);
                    let lane = self.i32(lane);
                    self.insts[i as usize].op = Op::Call(f, vec![code, fine, lane]);
                } else if let Op::Call(f, _) = self.insts[i as usize].op {
                    match self.funcs[f as usize].name.as_str() {
                        "dx.op.quadReadLaneAt.i32" => {
                            reads.insert(V::Inst(i));
                        }
                        "dx.op.discard" => reads.clear(),
                        _ => {}
                    }
                }
                self.blocks[block].body.push(i);
            }
        }
    }

    pub(super) fn barrier_mode(&self, inst_idx: u32) -> Option<u32> {
        let Op::Call(f, args) = &self.insts[inst_idx as usize].op else {
            return None;
        };
        if self.funcs[*f as usize].name == "dx.op.barrier"
            && let Some(&mode) = args.get(1)
            && let Some((_, bits)) = self.int_k(mode)
        {
            return Some(bits as u32);
        }
        None
    }

    /// Drops redundant back-to-back `dx.op.barrier` calls within a block when no
    /// memory read or write stands between them and one barrier's fence flags cover the other.
    fn dedup_barriers(&mut self) {
        let effects = self.effects();
        for b in 0..self.blocks.len() {
            if self.blocks[b].body.len() < 2 {
                continue;
            }
            let mut body = std::mem::take(&mut self.blocks[b].body);
            let mut keep = vec![true; body.len()];
            let mut last: Option<(usize, u32)> = None;
            let mut changed = false;
            for (pos, &inst_idx) in body.iter().enumerate() {
                if let Some(mode) = self.barrier_mode(inst_idx) {
                    if let Some((prev_pos, prev_mode)) = last {
                        if (prev_mode & mode) == mode {
                            keep[pos] = false;
                            changed = true;
                        } else if (prev_mode & mode) == prev_mode {
                            keep[prev_pos] = false;
                            last = Some((pos, mode));
                            changed = true;
                        } else {
                            last = Some((pos, mode));
                        }
                    } else {
                        last = Some((pos, mode));
                    }
                } else {
                    let sync_break = match &self.insts[inst_idx as usize].op {
                        Op::Load(..) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                        Op::Call(..) => {
                            let name = match &self.insts[inst_idx as usize].op {
                                Op::Call(f, _) => &self.funcs[*f as usize].name,
                                _ => "",
                            };
                            name == "dx.op.barrier"
                                || matches!(
                                    self.class(&effects, inst_idx),
                                    Effect::Reads | Effect::Lanes | Effect::Writes
                                )
                        }
                        _ => false,
                    };
                    if sync_break {
                        last = None;
                    }
                }
            }
            if changed {
                let mut k = 0;
                body.retain(|_| {
                    let r = keep[k];
                    k += 1;
                    r
                });
            }
            self.blocks[b].body = body;
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    pub(super) fn placed(&self) -> Vec<bool> {
        let mut placed = vec![false; self.insts.len()];
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                placed[i as usize] = true;
            }
        }
        placed
    }

    /// The blocks reached from the entry.
    pub(in crate::emit) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    pub(super) fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            rpo: number,
            idom,
            children,
            preds,
        }
    }

    fn bool_not(&self, v: V) -> Option<V> {
        let V::Inst(xi) = v else { return None };
        let Op::Bin(Bin::Xor, x, y, _) = self.insts[xi as usize].op else {
            return None;
        };
        if self.int_k(y) == Some((1, 1)) {
            Some(x)
        } else if self.int_k(x) == Some((1, 1)) {
            Some(y)
        } else {
            None
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, learned: &mut Learned, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits.contains_key(&v) {
            return;
        }
        facts.bits.insert(v, holds);
        learned.bits.push(v);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b, _) if holds => {
                self.learn(a, true, facts, learned, depth - 1);
                self.learn(b, true, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Or, a, b, _) => {
                if holds {
                    facts.record_or_pair(a, b, learned);
                } else {
                    self.learn(a, false, facts, learned, depth - 1);
                    self.learn(b, false, facts, learned, depth - 1);
                }
            }
            Op::Bin(Bin::Xor, a, b, _) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, learned, depth - 1);
            }
            Op::Select(c, t, f) if self.int_bits(self.insts[i as usize].ty) == Some(1) => {
                let kt = self.int_k(t).map(|k| k.1);
                let kf = self.int_k(f).map(|k| k.1);
                if holds {
                    if kt == Some(0) {
                        self.learn(c, false, facts, learned, depth - 1);
                        self.learn(f, true, facts, learned, depth - 1);
                    } else if kf == Some(0) {
                        self.learn(c, true, facts, learned, depth - 1);
                        self.learn(t, true, facts, learned, depth - 1);
                    } else if kt == Some(1) {
                        facts.record_or_pair(c, f, learned);
                    } else if t == f {
                        self.learn(t, true, facts, learned, depth - 1);
                    } else if f == c {
                        self.learn(c, true, facts, learned, depth - 1);
                        self.learn(t, true, facts, learned, depth - 1);
                    } else {
                        let implied = |v: V| -> [Option<V>; 3] {
                            if let V::Inst(j) = v
                                && let Op::Bin(Bin::And, x, y, _) = self.insts[j as usize].op
                            {
                                [Some(v), Some(x), Some(y)]
                            } else {
                                [Some(v), None, None]
                            }
                        };
                        let ts = implied(t);
                        let fs = implied(f);
                        for tv in ts.into_iter().flatten() {
                            if fs.contains(&Some(tv)) {
                                self.learn(tv, true, facts, learned, depth - 1);
                            }
                        }
                    }
                } else if kt == Some(1) {
                    self.learn(c, false, facts, learned, depth - 1);
                    self.learn(f, false, facts, learned, depth - 1);
                } else if kf == Some(1) {
                    self.learn(c, true, facts, learned, depth - 1);
                    self.learn(t, false, facts, learned, depth - 1);
                } else if kt == Some(0)
                    && let Some(nf) = self.bool_not(f)
                {
                    facts.record_or_pair(c, nf, learned);
                } else if t == f {
                    self.learn(t, false, facts, learned, depth - 1);
                } else if t == c {
                    self.learn(c, false, facts, learned, depth - 1);
                    self.learn(f, false, facts, learned, depth - 1);
                } else {
                    let implied = |v: V| -> [Option<V>; 3] {
                        if let V::Inst(j) = v
                            && let Op::Bin(Bin::Or, x, y, _) = self.insts[j as usize].op
                        {
                            [Some(v), Some(x), Some(y)]
                        } else {
                            [Some(v), None, None]
                        }
                    };
                    let ts = implied(t);
                    let fs = implied(f);
                    for tv in ts.into_iter().flatten() {
                        if fs.contains(&Some(tv)) {
                            self.learn(tv, false, facts, learned, depth - 1);
                        }
                    }
                }
            }
            // The comparison itself and its opposite, both canonicalised so
            // flipped operands (`b > a` vs `a < b`) hit the same entry (#3625).
            Op::Cmp(p, a, b) => {
                for (key, val) in [
                    (canonical_cmp(p, a, b), holds),
                    (canonical_cmp(opposite(p), a, b), !holds),
                ] {
                    if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                        e.insert(val);
                        learned.compares.push(key);
                    }
                }
            }
            _ => {}
        }
    }

    /// Simplifies boolean/select expressions implied by dominated [`Facts`].
    fn fold_with_facts(&self, facts: &Facts, i: u32, yes: V) -> Option<V> {
        match self.insts[i as usize].op {
            Op::Bin(Bin::Or, a, b, _) if facts.has_or_pair(a, b) => Some(yes),
            Op::Select(c, t, f) => {
                let V::Inst(fi) = f else { return None };
                match self.insts[fi as usize].op {
                    Op::Bin(Bin::And, p, q, _)
                        if (p == t && facts.has_or_pair(c, q))
                            || (q == t && facts.has_or_pair(c, p)) =>
                    {
                        Some(t)
                    }
                    Op::Select(c2, t2, _) if t2 == t && facts.has_or_pair(c, c2) => Some(t),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    pub(super) fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(super) fn op_of(&self, v: V) -> Option<&Op> {
        let V::Inst(id) = v else { return None };
        self.insts.get(id as usize).map(|inst| &inst.op)
    }

    pub(super) fn call_args(&self, v: V, name: &str) -> Option<&[V]> {
        let Op::Call(f, args) = self.op_of(v)? else {
            return None;
        };
        (self.func_name(*f) == name).then_some(args.as_slice())
    }

    // Exact SRV reads only. Explicit LOD/texel addressing does not depend
    // on derivatives or wave membership.
    pub(super) fn material_read(&self, id: u32) -> Option<(u32, &[V])> {
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return None;
        };
        let op = self.func_name(*f)
            .strip_prefix("dx.op.")?
            .split('.')
            .next()?;
        if !matches!(
            op,
            "textureLoad" | "sampleLevel" | "sampleCmpLevelZero" | "bufferLoad"
        ) {
            return None;
        }
        let [_, _, V::Const(props)] = self.call_args(*args.get(1)?, "dx.op.annotateHandle")? else {
            return None;
        };
        let Const::Aggregate(words) = &self.consts[*props as usize].1 else {
            return None;
        };
        // Exclude UAV/ROV/coherent properties, raw and structured buffers.
        matches!(self.int_k(V::Const(*words.first()?)), Some((32, 1..=7 | 9 | 10)))
            .then_some((*f, args))
    }

    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The bits of a 32-bit float that is a constant, given as one or as a
    /// cast of an integer constant.
    pub(crate) fn float_k(&self, v: V) -> Option<f32> {
        let (v, cast) = match v {
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, x) => (x, true),
                _ => return None,
            },
            _ => (v, false),
        };
        let V::Const(i) = v else { return None };
        match &self.consts[i as usize].1 {
            Const::Float(bits) if !cast => Some(f32::from_bits(*bits)),
            Const::Int(_) if cast => {
                let (bits, x) = self.int_k(v)?;
                (bits == 32).then_some(f32::from_bits(x as u32))
            }
            _ => None,
        }
    }

    /// For a float that is a number and not an infinity whatever the program
    /// reads: a power of two its magnitude does not pass.
    pub(crate) fn bounded(&self, v: V, depth: u32) -> Option<f32> {
        if let Some(k) = self.float_k(v) {
            return k.is_finite().then(|| k.abs().max(1e-30).log2().ceil());
        }
        let V::Inst(i) = v else { return None };
        let depth = depth.checked_sub(1)?;
        let of = |v: V| self.bounded(v, depth);
        if !matches!(self.types[self.type_of(v).0 as usize], TypeDef::Float) {
            return None;
        }
        // (A power that overflows, or might with rounding, is no bound.)
        let held = |b: f32| (b < 126.0).then_some(b);
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp, x) => {
                let bits = self.int_bits(self.type_of(*x))?;
                if bits <= 32 {
                    let ub = self.u32_upper_bound(*x, 4);
                    let exp = if ub == 0 {
                        0.0
                    } else {
                        (32 - ub.leading_zeros()) as f32
                    };
                    held(exp.min(bits as f32))
                } else {
                    held(bits as f32)
                }
            }
            Op::Cast(Cast::SiToFp, x) => {
                let bits = self.int_bits(self.type_of(*x))?;
                held(bits.saturating_sub(1) as f32)
            }
            Op::Cast(Cast::Bitcast, x) => match *x {
                V::Inst(j) => match self.insts[j as usize].op {
                    Op::Cast(Cast::Bitcast, y) if self.type_of(y) == self.type_of(v) => of(y),
                    _ => None,
                },
                _ => None,
            },
            Op::Bin(Bin::Mul, a, b, _) => held(of(*a)? + of(*b)?),
            Op::Bin(Bin::Add | Bin::Sub, a, b, _) => held(of(*a)?.max(of(*b)?) + 1.0),
            Op::Select(_, a, b) => Some(of(*a)?.max(of(*b)?)),
            Op::Call(_, args) => {
                let (_, code) = self.int_k(*args.first()?)?;
                match (code, &args[1..]) {
                    // Saturated, a fraction, a cosine or sine (of a number).
                    (7, [_]) => Some(0.0),
                    (6, [x]) => of(*x),
                    (22 | 12 | 13, [x]) => of(*x).map(|_| 0.0),
                    (26..=29, [x]) => held(of(*x)? + 1.0),
                    // Of two numbers; or one of them the other way round: the
                    // minimum (36) of a constant and a maximum of another.
                    (35 | 36, [a, b]) => match (of(*a), of(*b)) {
                        (Some(x), Some(y)) => Some(x.max(y)),
                        _ => {
                            let other = if code == 35 { 36 } else { 35 };
                            let (inner, k) = if self.float_k(*b).is_some() { (*a, *b) } else { (*b, *a) };
                            let k = self.float_k(k).and_then(|_| of(k))?;
                            let V::Inst(j) = inner else { return None };
                            let Op::Call(_, inner) = &self.insts[j as usize].op else { return None };
                            let (_, code) = self.int_k(*inner.first()?)?;
                            let low = inner[1..].iter().find(|x| self.float_k(**x).is_some())?;
                            (code == other).then_some(())?;
                            Some(k.max(of(*low)?))
                        }
                    },
                    (46, [a, b, c]) => held((of(*a)? + of(*b)?).max(of(*c)?) + 1.0),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn match_mbcnt_clamped_32(&self, v: V) -> Option<V> {
        let V::Inst(idx) = v else {
            return None;
        };
        match &self.insts[idx as usize].op {
            Op::Select(cond, t, f) => {
                let V::Inst(ci) = *cond else { return None };
                let Op::Cmp(p, x, k) = self.insts[ci as usize].op else {
                    return None;
                };
                if self.int_k(k) != Some((32, 32)) {
                    return None;
                }
                match p {
                    pred::IUGE if self.int_k(*t) == Some((32, 32)) && *f == x => Some(x),
                    pred::IULT if self.int_k(*f) == Some((32, 32)) && *t == x => Some(x),
                    _ => None,
                }
            }
            Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.binary.i32" => {
                let [op_v, a, b] = args.as_slice() else {
                    return None;
                };
                if self.int_k(*op_v) != Some((32, 40)) {
                    return None;
                }
                if self.int_k(*b) == Some((32, 32)) {
                    Some(*a)
                } else if self.int_k(*a) == Some((32, 32)) {
                    Some(*b)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn match_mbcnt_excess_32(&self, v: V) -> Option<V> {
        let V::Inst(idx) = v else {
            return None;
        };
        let Op::Select(cond, t, f) = self.insts[idx as usize].op else {
            return None;
        };
        let V::Inst(ci) = cond else { return None };
        let Op::Cmp(p, x, k) = self.insts[ci as usize].op else {
            return None;
        };
        if self.int_k(k) != Some((32, 32)) {
            return None;
        }
        let is_sub_32 = |sub_v: V| -> bool {
            let V::Inst(si) = sub_v else { return false };
            matches!(
                self.insts[si as usize].op,
                Op::Bin(Bin::Sub, a, b, _) if a == x && self.int_k(b) == Some((32, 32))
            )
        };
        match p {
            pred::IULT if self.int_k(t) == Some((32, 0)) && is_sub_32(f) => Some(x),
            pred::IUGE if self.int_k(f) == Some((32, 0)) && is_sub_32(t) => Some(x),
            _ => None,
        }
    }

    fn u32_upper_bound(&self, v: V, depth: u32) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return k as u32;
        }
        if depth == 0 {
            return u32::MAX;
        }
        let V::Inst(idx) = v else {
            return u32::MAX;
        };
        match &self.insts[idx as usize].op {
            Op::Bin(Bin::And, a, b, _) => {
                self.u32_upper_bound(*a, depth - 1)
                    .min(self.u32_upper_bound(*b, depth - 1))
            }
            Op::Bin(Bin::LShr, a, b, _) => {
                if let Some((32, sh)) = self.int_k(*b)
                    && sh < 32
                {
                    self.u32_upper_bound(*a, depth - 1) >> sh
                } else {
                    u32::MAX
                }
            }
            Op::Bin(Bin::Add, a, b, _) => self
                .u32_upper_bound(*a, depth - 1)
                .saturating_add(self.u32_upper_bound(*b, depth - 1)),
            Op::Cast(Cast::ZExt, x) => {
                if let Some(from_bits) = self.int_bits(self.type_of(*x))
                    && from_bits < 32
                {
                    let src_max = ((1u64 << from_bits) - 1) as u32;
                    self.u32_upper_bound(*x, depth - 1).min(src_max)
                } else {
                    u32::MAX
                }
            }
            Op::Select(cond, t, f) => {
                if let Some(x) = self.match_mbcnt_excess_32(v) {
                    let ub = self.u32_upper_bound(x, depth - 1);
                    if ub < u32::MAX {
                        return ub.saturating_sub(32);
                    }
                }
                let _ = cond;
                self.u32_upper_bound(*t, depth - 1)
                    .max(self.u32_upper_bound(*f, depth - 1))
            }
            Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.binary.i32" => {
                if let [op_v, a, b] = args.as_slice()
                    && self.int_k(*op_v) == Some((32, 40))
                {
                    self.u32_upper_bound(*a, depth - 1)
                        .min(self.u32_upper_bound(*b, depth - 1))
                } else {
                    u32::MAX
                }
            }
            Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.waveGetLaneIndex" => {
                let mw = crate::emit::lower::host_max_wave();
                if mw > 0 && mw <= 64 {
                    mw - 1
                } else {
                    u32::MAX
                }
            }
            _ => u32::MAX,
        }
    }

    pub(crate) fn raw_run_in_range(&self, base: Option<V>, run_start: u32, span: u32, shift_max: u64) -> bool {
        let base_max = match base {
            None => Some(0),
            Some(bv) => self.u32_max_bound(bv, 8).map(u64::from),
        };
        base_max.is_some_and(|max| max + u64::from(run_start) + u64::from(span) + shift_max <= RAW_RUN_LIMIT)
    }

    /// A sound unsigned `u32` upper bound on integer `v` (up to `depth` ops deep),
    /// returning `None` if unbounded.
    pub(crate) fn u32_max_bound(&self, v: V, depth: u8) -> Option<u32> {
        if let Some((bits, k)) = self.int_k(v) {
            return (bits > 0 && bits <= 32).then_some(k as u32);
        }
        let V::Inst(i) = v else { return None };
        let next = depth.checked_sub(1)?;
        let bits = self.int_bits(self.insts[i as usize].ty)?;
        if bits == 0 || bits > 32 {
            return None;
        }
        let ty_max = if bits == 32 { u32::MAX } else { (1u32 << bits) - 1 };
        match &self.insts[i as usize].op {
            Op::Cast(Cast::ZExt, x) => {
                let xb = self.int_bits(self.type_of(*x))?;
                if xb == 0 || xb > 32 {
                    return None;
                }
                let x_max = if xb == 32 { u32::MAX } else { (1u32 << xb) - 1 };
                Some(self.u32_max_bound(*x, next).unwrap_or(x_max).min(ty_max))
            }
            Op::Cast(Cast::Trunc, x) => {
                Some(self.u32_max_bound(*x, next).map_or(ty_max, |b| b.min(ty_max)))
            }
            Op::Bin(Bin::And, a, b, _) => {
                match (self.u32_max_bound(*a, next), self.u32_max_bound(*b, next)) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x.min(ty_max)),
                    (None, None) => None,
                }
            }
            Op::Bin(Bin::Or | Bin::Xor, a, b, _) => {
                let ba = self.u32_max_bound(*a, next)?;
                let bb = self.u32_max_bound(*b, next)?;
                let union = ba | bb;
                let bound = if union == 0 {
                    0
                } else {
                    u32::MAX >> union.leading_zeros()
                };
                Some(bound.min(ty_max))
            }
            Op::Bin(Bin::LShr, a, b, _) => {
                if let Some((_, sh)) = self.int_k(*b) {
                    if sh >= u64::from(bits) {
                        return None;
                    }
                    let ba = self.u32_max_bound(*a, next).unwrap_or(ty_max);
                    Some(ba >> sh)
                } else {
                    self.u32_max_bound(*a, next)
                }
            }
            Op::Bin(Bin::URem, a, b, _) => {
                let rem_max = if let Some((_, k)) = self.int_k(*b) {
                    (k > 0).then(|| (k as u32) - 1)
                } else {
                    self.u32_max_bound(*b, next).and_then(|bb| bb.checked_sub(1))
                };
                match (self.u32_max_bound(*a, next), rem_max) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x.min(ty_max)),
                    (None, None) => None,
                }
            }
            Op::Bin(Bin::UDiv, a, b, _) => {
                if let Some((_, d)) = self.int_k(*b) {
                    if d == 0 {
                        return None;
                    }
                    let ba = self.u32_max_bound(*a, next).unwrap_or(ty_max);
                    Some(ba / (d as u32))
                } else {
                    self.u32_max_bound(*a, next)
                }
            }
            Op::Bin(Bin::Add, a, b, _) => {
                let ba = self.u32_max_bound(*a, next)?;
                let bb = self.u32_max_bound(*b, next)?;
                ba.checked_add(bb).filter(|&s| s <= ty_max)
            }
            Op::Bin(Bin::Mul, a, b, _) => {
                let ba = self.u32_max_bound(*a, next)?;
                let bb = self.u32_max_bound(*b, next)?;
                ba.checked_mul(bb).filter(|&s| s <= ty_max)
            }
            Op::Bin(Bin::Shl, a, b, _) => {
                let (_, sh) = self.int_k(*b)?;
                if sh >= u64::from(bits) {
                    return None;
                }
                let ba = self.u32_max_bound(*a, next)?;
                let shifted = u64::from(ba) << sh;
                (shifted <= u64::from(ty_max)).then_some(shifted as u32)
            }
            Op::Select(_, t, f) => {
                Some(self.u32_max_bound(*t, next)?.max(self.u32_max_bound(*f, next)?))
            }
            Op::Phi(inc) => {
                if inc.is_empty() {
                    return None;
                }
                let mut m = 0u32;
                for &(val, _) in inc {
                    m = m.max(self.u32_max_bound(val, next)?);
                }
                Some(m)
            }
            Op::Call(f, args) => {
                let fname = self.funcs[*f as usize].name.as_str();
                let fname = fname.strip_prefix("dx.op.").unwrap_or(fname);
                if fname.starts_with("threadIdInGroup") {
                    return Some(
                        if args
                            .get(1)
                            .and_then(|&c| self.int_k(c))
                            .is_some_and(|(_, k)| k == 2)
                        {
                            63
                        } else {
                            1023
                        },
                    );
                }
                if fname.starts_with("flattenedThreadIdInGroup") {
                    return Some(1023);
                }
                if fname == "waveGetLaneIndex" {
                    return Some(127);
                }
                if fname.starts_with("binary.") && args.len() == 3 {
                    match self.int_k(args[0]) {
                        Some((_, 40)) => {
                            return match (
                                self.u32_max_bound(args[1], next),
                                self.u32_max_bound(args[2], next),
                            ) {
                                (Some(x), Some(y)) => Some(x.min(y)),
                                (Some(x), None) | (None, Some(x)) => Some(x.min(ty_max)),
                                (None, None) => None,
                            };
                        }
                        Some((_, 39)) => {
                            return Some(
                                self.u32_max_bound(args[1], next)?
                                    .max(self.u32_max_bound(args[2], next)?),
                            );
                        }
                        _ => {}
                    }
                }
                if fname.starts_with("tertiary.")
                    && args.len() == 4
                    && self.int_k(args[0]).is_some_and(|(_, op)| op == 52)
                {
                    let width_bound = self.u32_max_bound(args[1], next).map(|wb| {
                        if wb >= 32 {
                            u32::MAX
                        } else {
                            (1u32 << wb) - 1
                        }
                    });
                    let val_bound = self.u32_max_bound(args[3], next).map(|vb| {
                        if let Some((_, ok)) = self.int_k(args[2])
                            && ok < 32
                        {
                            vb >> ok
                        } else {
                            vb
                        }
                    });
                    return match (width_bound, val_bound) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (Some(a), None) | (None, Some(a)) => Some(a),
                        (None, None) => None,
                    };
                }
                None
            }
            _ => None,
        }
    }

    /// Number of guaranteed trailing zero bits on integer `v` (up to `depth` ops deep).
    pub(crate) fn even_low_bits(&self, v: V, depth: u8) -> u32 {
        if let Some((bits, k)) = self.int_k(v) {
            return if k == 0 {
                bits.min(32)
            } else {
                k.trailing_zeros().min(bits).min(32)
            };
        }
        let V::Inst(i) = v else { return 0 };
        let Some(next) = depth.checked_sub(1) else {
            return 0;
        };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, a, b, _) => {
                self.even_low_bits(*a, next).min(self.even_low_bits(*b, next))
            }
            Op::Bin(Bin::And, a, b, _) => {
                self.even_low_bits(*a, next).max(self.even_low_bits(*b, next))
            }
            Op::Bin(Bin::Mul, a, b, _) => {
                (self.even_low_bits(*a, next) + self.even_low_bits(*b, next)).min(32)
            }
            Op::Bin(Bin::Shl, a, b, _) => {
                if let Some((_, sh)) = self.int_k(*b)
                    && sh < 32
                {
                    (self.even_low_bits(*a, next) + sh as u32).min(32)
                } else {
                    self.even_low_bits(*a, next)
                }
            }
            Op::Bin(Bin::LShr, a, b, _) => {
                if let Some((_, sh)) = self.int_k(*b)
                    && sh < 32
                {
                    self.even_low_bits(*a, next).saturating_sub(sh as u32)
                } else {
                    0
                }
            }
            Op::Select(_, t, f) => {
                self.even_low_bits(*t, next).min(self.even_low_bits(*f, next))
            }
            Op::Phi(inc) => inc
                .iter()
                .map(|&(val, _)| self.even_low_bits(val, next))
                .min()
                .unwrap_or(0),
            Op::Cast(Cast::ZExt | Cast::SExt, x) => self.even_low_bits(*x, next),
            Op::Call(f, args) => {
                let fname = self.funcs[*f as usize].name.as_str();
                let fname = fname.strip_prefix("dx.op.").unwrap_or(fname);
                if fname.starts_with("binary.")
                    && args.len() == 3
                    && self.int_k(args[0]).is_some_and(|(_, op)| (37..=40).contains(&op))
                {
                    self.even_low_bits(args[1], next)
                        .min(self.even_low_bits(args[2], next))
                } else {
                    0
                }
            }
            _ => 0,
        }
    }

    fn split_add_sub_k(&self, bits: u32, v: V) -> Option<(V, u64)> {
        let V::Inst(id) = v else { return None };
        match self.insts[id as usize].op {
            Op::Bin(Bin::Add, a, b, _) => {
                if let Some((b_bits, kb)) = self.int_k(b)
                    && b_bits == bits
                {
                    Some((a, kb))
                } else if let Some((a_bits, ka)) = self.int_k(a)
                    && a_bits == bits
                {
                    Some((b, ka))
                } else {
                    None
                }
            }
            Op::Bin(Bin::Sub, a, b, _) => {
                if let Some((b_bits, kb)) = self.int_k(b)
                    && b_bits == bits
                {
                    Some((a, kb.wrapping_neg()))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Whether 32-bit integer value `v` is provably zero in bits `16..31`.
    fn fits_in_u16(&self, v: V) -> bool {
        if self.int_bits(self.type_of(v)) != Some(32) {
            return false;
        }
        if let Some((_, k)) = self.int_k(v) {
            return k <= 0xFFFF;
        }
        let V::Inst(i) = v else { return false };
        match self.insts[i as usize].op {
            Op::Cast(Cast::ZExt, u) => self.int_bits(self.type_of(u)).is_some_and(|b| b <= 16),
            Op::Bin(Bin::And, a, b, _) => {
                self.int_k(a).is_some_and(|(_, k)| k <= 0xFFFF)
                    || self.int_k(b).is_some_and(|(_, k)| k <= 0xFFFF)
            }
            Op::Bin(Bin::LShr, _, sh, _) => self.int_k(sh).is_some_and(|(_, k)| k >= 16),
            _ => false,
        }
    }

    /// Whether 32-bit integer value `v` is provably zero in bits `0..15`.
    fn has_zero_low_16(&self, v: V) -> bool {
        if self.int_bits(self.type_of(v)) != Some(32) {
            return false;
        }
        if let Some((_, k)) = self.int_k(v) {
            return (k & 0xFFFF) == 0;
        }
        let V::Inst(i) = v else { return false };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Shl, _, sh, _) => self.int_k(sh).is_some_and(|(_, k)| k >= 16),
            Op::Bin(Bin::And, a, b, _) => {
                self.int_k(a).is_some_and(|(_, k)| (k & 0xFFFF) == 0)
                    || self.int_k(b).is_some_and(|(_, k)| (k & 0xFFFF) == 0)
            }
            _ => false,
        }
    }

    /// If 32-bit `v` combines a low-16 payload with a high-16-only operand via `or`/`xor`/`add`,
    /// returns the low-16 operand.
    fn strip_high_16_half(&self, v: V) -> Option<V> {
        if self.int_bits(self.type_of(v)) != Some(32) {
            return None;
        }
        let V::Inst(oi) = v else { return None };
        let Op::Bin(Bin::Or | Bin::Xor | Bin::Add, a, b, _) = self.insts[oi as usize].op else {
            return None;
        };
        if self.has_zero_low_16(b) {
            Some(a)
        } else if self.has_zero_low_16(a) {
            Some(b)
        } else {
            None
        }
    }

    /// Extracts `(lo, hi)` when 32-bit `v` packs a u16-bounded low half and a `<< 16` high half.
    fn split_packed_halves(&self, v: V) -> Option<(V, V)> {
        if self.int_bits(self.type_of(v)) != Some(32) {
            return None;
        }
        let V::Inst(oi) = v else { return None };
        let Op::Bin(Bin::Or | Bin::Xor | Bin::Add, a, b, _) = self.insts[oi as usize].op else {
            return None;
        };
        if let V::Inst(si) = b
            && let Op::Bin(Bin::Shl, hi, sh, _) = self.insts[si as usize].op
            && self.int_k(sh).is_some_and(|(_, k)| k == 16)
            && self.fits_in_u16(a)
        {
            return Some((a, hi));
        }
        if let V::Inst(si) = a
            && let Op::Bin(Bin::Shl, hi, sh, _) = self.insts[si as usize].op
            && self.int_k(sh).is_some_and(|(_, k)| k == 16)
            && self.fits_in_u16(b)
        {
            return Some((b, hi));
        }
        None
    }

    /// If `v`'s low 16 bits are directly the bit representation of a `half` value `h`
    /// (`zext(bitcast(h to i16) to i32)` possibly masked with `0xFFFF` or ORed with `<< 16`),
    /// returns `Some(h)`.
    fn unwrap_low_half(&self, mut v: V) -> Option<V> {
        for _ in 0..4 {
            let V::Inst(i) = v else { return None };
            match self.insts[i as usize].op {
                Op::Cast(Cast::ZExt, u) => {
                    if self.int_bits(self.type_of(u)) != Some(16) {
                        return None;
                    }
                    let V::Inst(bi) = u else { return None };
                    if let Op::Cast(Cast::Bitcast, h) = self.insts[bi as usize].op
                        && matches!(self.types[self.type_of(h).0 as usize], TypeDef::Half)
                    {
                        return Some(h);
                    }
                    return None;
                }
                Op::Bin(Bin::And, a, b, _) => {
                    if self.int_k(b).is_some_and(|(_, k)| k & 0xFFFF == 0xFFFF) {
                        v = a;
                    } else if self.int_k(a).is_some_and(|(_, k)| k & 0xFFFF == 0xFFFF) {
                        v = b;
                    } else {
                        return None;
                    }
                }
                Op::Bin(Bin::Or | Bin::Xor | Bin::Add, ..) => {
                    v = self.strip_high_16_half(v)?;
                }
                _ => return None,
            }
        }
        None
    }

    /// Whether a `half` value is provably not a signalling NaN (so `fptrunc(fpext(h))` is
    /// bit-identical without needing a NaN-quieting instruction).
    fn is_quiet_half(&self, h: V) -> bool {
        match h {
            V::Const(c) => match self.consts[c as usize].1 {
                Const::Half(bits) => (bits & 0x7FFF) <= 0x7C00 || (bits & 0x0200) != 0,
                _ => false,
            },
            V::Inst(i) => matches!(self.insts[i as usize].op, Op::Cast(Cast::FpTrunc, _)),
            _ => false,
        }
    }

    fn simplify(&mut self, i: u32, changed: &mut bool, f16_intrinsic: bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op @ (Bin::Add | Bin::Mul), a, b, _)
                if self.folded_quad_zero && Some(ty) == self.ty_f32 =>
            {
                // Propagate literal quad zeros without assuming x * 0 is zero for arbitrary x.
                match (op, self.float_bits(a)?, self.float_bits(b)?) {
                    (Bin::Add | Bin::Mul, 0, 0) => Some(a),
                    (Bin::Mul, 0, 0x0080_0000..=0x7f7f_ffff) => Some(a),
                    (Bin::Mul, 0x0080_0000..=0x7f7f_ffff, 0) => Some(b),
                    _ => None,
                }
            }
            Op::Bin(op, a, b, _) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                let before = *changed;
                let direct = match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::And, _, Some(m)) | (Bin::And, Some(m), _) if bits == 32 => {
                        let (inner, kv) = if kb.is_some() { (a, b) } else { (b, a) };
                        let m32 = m as u32;
                        if f16_intrinsic
                            && m & 0xFFFF == 0xFFFF
                            && matches!(inner, V::Inst(zi) if matches!(self.insts[zi as usize].op, Op::Cast(Cast::ZExt, u) if self.int_bits(self.type_of(u)) == Some(16)))
                        {
                            Some(inner)
                        } else if f16_intrinsic
                            && m32 == 0xFFFF
                            && let Some(lo) = self.strip_high_16_half(inner)
                        {
                            if self.fits_in_u16(lo) {
                                Some(lo)
                            } else {
                                self.insts[i as usize].op = Op::Bin(Bin::And, lo, kv, 0);
                                *changed = true;
                                None
                            }
                        } else if let V::Inst(li) = inner
                            && let Op::Bin(Bin::LShr, sv, lshr_kv, _) = self.insts[li as usize].op
                            && let Some((32, k_sh)) = self.int_k(lshr_kv)
                            && k_sh > 0
                            && k_sh < 32
                            && let V::Inst(si) = sv
                            && let Op::Bin(Bin::Shl, x, shl_kv, _) = self.insts[si as usize].op
                            && self.int_k(shl_kv) == Some((32, k_sh))
                            && (m32 >> (32 - k_sh)) == 0
                        {
                            self.insts[i as usize].op = Op::Bin(Bin::And, x, kv, 0);
                            *changed = true;
                            None
                        } else if m32 < u32::MAX && (m32 + 1).is_power_of_two() {
                            if self.u32_upper_bound(inner, 4) <= m32 {
                                Some(inner)
                            } else if let V::Inst(ai) = inner
                                && let Op::Bin(Bin::Add, x, y, _) = self.insts[ai as usize].op
                            {
                                let p_bits = (m32 + 1).trailing_zeros();
                                let rem = if self.low_zero_bits(x) >= p_bits {
                                    Some(y)
                                } else if self.low_zero_bits(y) >= p_bits {
                                    Some(x)
                                } else {
                                    None
                                };
                                if let Some(other) = rem {
                                    if self.u32_upper_bound(other, 4) <= m32 {
                                        Some(other)
                                    } else {
                                        self.insts[i as usize].op = Op::Bin(Bin::And, other, kv, 0);
                                        *changed = true;
                                        None
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    (Bin::UDiv, _, Some(kb))
                        if bits == 32 && kb > 1 && (kb as u32).is_power_of_two() =>
                    {
                        let shift = self.k(ty, 32, u64::from((kb as u32).trailing_zeros()));
                        self.insts[i as usize].op = Op::Bin(Bin::LShr, a, shift, 0);
                        *changed = true;
                        None
                    }
                    (Bin::URem, _, Some(kb))
                        if bits == 32 && kb != 0 && (kb as u32).is_power_of_two() =>
                    {
                        let m = self.k(ty, 32, kb - 1);
                        self.insts[i as usize].op = Op::Bin(Bin::And, a, m, 0);
                        *changed = true;
                        None
                    }
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    (Bin::And | Bin::Or, _, _) if bits == 1 => {
                        if self.bool_not(a) == Some(b) || self.bool_not(b) == Some(a) {
                            Some(self.bool(op == Bin::Or))
                        } else {
                            None
                        }
                    }
                    (Bin::Sub | Bin::Xor, _, _) if a == b => Some(self.k(ty, bits, 0)),
                    (Bin::LShr, _, Some(kb)) if bits == 32 && kb < 32 => {
                        if f16_intrinsic
                            && kb == 16
                            && let Some((_, hi)) = self.split_packed_halves(a)
                            && self.fits_in_u16(hi)
                        {
                            Some(hi)
                        } else if let V::Inst(si) = a
                            && let Op::Bin(Bin::Shl, x, shl_kv, _) = self.insts[si as usize].op
                            && let Some((32, ka)) = self.int_k(shl_kv)
                            && ka > 0
                            && ka <= kb
                            && (self.u32_upper_bound(x, 4) <= (u32::MAX >> (ka as u32))
                                || (f16_intrinsic && ka == 16 && self.fits_in_u16(x)))
                        {
                            if ka == kb {
                                Some(x)
                            } else {
                                let diff = self.k(ty, 32, kb - ka);
                                self.insts[i as usize].op = Op::Bin(Bin::LShr, x, diff, 0);
                                *changed = true;
                                None
                            }
                        } else {
                            None
                        }
                    }
                    (Bin::Add, _, Some(kb)) => {
                        if let Some((x, k_inner)) = self.split_add_sub_k(bits, a) {
                            let net = k_inner.wrapping_add(kb) & all;
                            if net == 0 {
                                Some(x)
                            } else {
                                let kv = self.k(ty, bits, net);
                                self.insts[i as usize].op = Op::Bin(Bin::Add, x, kv, 0);
                                *changed = true;
                                None
                            }
                        } else {
                            None
                        }
                    }
                    (Bin::Add, Some(ka), _) => {
                        if let Some((x, k_inner)) = self.split_add_sub_k(bits, b) {
                            let net = k_inner.wrapping_add(ka) & all;
                            if net == 0 {
                                Some(x)
                            } else {
                                let kv = self.k(ty, bits, net);
                                self.insts[i as usize].op = Op::Bin(Bin::Add, x, kv, 0);
                                *changed = true;
                                None
                            }
                        } else {
                            None
                        }
                    }
                    (Bin::Sub, _, Some(kb)) => {
                        if let Some((x, k_inner)) = self.split_add_sub_k(bits, a) {
                            let net = k_inner.wrapping_sub(kb) & all;
                            if net == 0 {
                                Some(x)
                            } else {
                                let kv = self.k(ty, bits, net);
                                self.insts[i as usize].op = Op::Bin(Bin::Add, x, kv, 0);
                                *changed = true;
                                None
                            }
                        } else {
                            None
                        }
                    }
                    (Bin::Add, _, _) => {
                        if let (Some(x1), Some(x2)) =
                            (self.match_mbcnt_clamped_32(a), self.match_mbcnt_excess_32(b))
                            && x1 == x2
                        {
                            Some(x1)
                        } else if let (Some(x1), Some(x2)) =
                            (self.match_mbcnt_clamped_32(b), self.match_mbcnt_excess_32(a))
                            && x1 == x2
                        {
                            Some(x1)
                        } else {
                            let countbits_zero_select = |v: V| -> Option<(u32, V, V, bool, V)> {
                                let V::Inst(ci) = v else { return None };
                                let Op::Call(f, args) = &self.insts[ci as usize].op else {
                                    return None;
                                };
                                if self.funcs[*f as usize].name != "dx.op.unaryBits.i32" {
                                    return None;
                                }
                                let [op_v, sel_v] = args.as_slice() else {
                                    return None;
                                };
                                if self.int_k(*op_v) != Some((32, 31)) {
                                    return None;
                                }
                                let V::Inst(si) = *sel_v else { return None };
                                let Op::Select(c, t, f_arm) = self.insts[si as usize].op else {
                                    return None;
                                };
                                if self.int_k(t) == Some((32, 0)) {
                                    Some((*f, *op_v, c, false, f_arm))
                                } else if self.int_k(f_arm) == Some((32, 0)) {
                                    Some((*f, *op_v, c, true, t))
                                } else {
                                    None
                                }
                            };
                            if let (
                                Some((f, op_v, ca, xa_on_true, xa)),
                                Some((_, _, cb, xb_on_true, xb)),
                            ) = (countbits_zero_select(a), countbits_zero_select(b))
                                && ca == cb
                                && xa == xb
                                && xa_on_true != xb_on_true
                            {
                                self.insts[i as usize].op = Op::Call(f, vec![op_v, xa]);
                                *changed = true;
                                None
                            } else {
                                None
                            }
                        }
                    }
                    _ => None,
                };
                if direct.is_some() || (!before && *changed) {
                    return direct;
                }
                // Collapse nested constant bitmasks: `(x & m1) & m2 -> x & (m1 & m2)` and
                // `(x | m1) | m2 -> x | (m1 | m2)` (eliminates redundant masks after lowering).
                if matches!(op, Bin::And | Bin::Or)
                    && let Some((inner_v, m2)) = match (ka, kb) {
                        (None, Some(m)) => Some((a, m)),
                        (Some(m), None) => Some((b, m)),
                        _ => None,
                    }
                    && let V::Inst(inner_id) = inner_v
                    && let Op::Bin(inner_op, x, y, 0) = self.insts[inner_id as usize].op
                    && inner_op == op
                {
                    let inner_const = match (self.int_k(x), self.int_k(y)) {
                        (None, Some((_, m1))) => Some((x, m1)),
                        (Some((_, m1)), None) => Some((y, m1)),
                        _ => None,
                    };
                    if let Some((base, m1)) = inner_const {
                        if op == Bin::And {
                            let combined = m1 & m2;
                            if combined == 0 {
                                return Some(self.k(ty, bits, 0));
                            }
                            if combined == m1 {
                                return Some(inner_v);
                            }
                            let ck = self.k(ty, bits, combined);
                            self.insts[i as usize].op = Op::Bin(Bin::And, base, ck, 0);
                            *changed = true;
                        } else {
                            let combined = m1 | m2;
                            if combined == m1 {
                                return Some(inner_v);
                            }
                            if combined == all {
                                return Some(self.k(ty, bits, all));
                            }
                            let ck = self.k(ty, bits, combined);
                            self.insts[i as usize].op = Op::Bin(Bin::Or, base, ck, 0);
                            *changed = true;
                        }
                    }
                }
                None
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                if let Some((32, kb)) = self.int_k(b) {
                    let ub = self.u32_upper_bound(a, 4);
                    if ub < kb as u32 {
                        return match p {
                            pred::IULT | pred::IULE | pred::NE => Some(self.bool(true)),
                            pred::IUGE | pred::IUGT | pred::EQ => Some(self.bool(false)),
                            _ => None,
                        };
                    }
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                if matches!(p, pred::EQ | pred::NE) {
                    for (cand, other) in [(a, b), (b, a)] {
                        if self.int_k(other) == Some((32, 0))
                            && let V::Inst(ci) = cand
                            && let Op::Call(f, args) = &self.insts[ci as usize].op
                            && self.funcs[*f as usize].name == "dx.op.unaryBits.i32"
                            && let [op_v, x] = args.as_slice()
                            && self.int_k(*op_v) == Some((32, 31))
                        {
                            self.insts[i as usize].op = Op::Cmp(p, *x, other);
                            *changed = true;
                            return None;
                        }
                        if self.int_k(other) == Some((32, 0))
                            && let V::Inst(ci) = cand
                            && let Op::Call(f, args) = &self.insts[ci as usize].op
                            && self.funcs[*f as usize].name == "dx.op.binary.i32"
                            && let [op_v, x, k_v] = args.as_slice()
                            && self.int_k(*op_v) == Some((32, 40))
                            && (self.int_k(*k_v).is_some_and(|(kb, kv)| kb == 32 && kv != 0)
                                || self.int_k(*x).is_some_and(|(kb, kv)| kb == 32 && kv != 0))
                        {
                            let val = if self.int_k(*k_v).is_some_and(|(kb, kv)| kb == 32 && kv != 0) {
                                *x
                            } else {
                                *k_v
                            };
                            self.insts[i as usize].op = Op::Cmp(p, val, other);
                            *changed = true;
                            return None;
                        }
                        if let Some((bits_k, k)) = self.int_k(other)
                            && let V::Inst(si) = cand
                            && let Op::Select(c, t, f) = self.insts[si as usize].op
                            && let (Some((bits_t, kt)), Some((bits_f, kf))) = (self.int_k(t), self.int_k(f))
                            && bits_t == bits_k
                            && bits_f == bits_k
                            && self.int_bits(self.type_of(c)) == Some(1)
                        {
                            if k == kt && k != kf {
                                if p == pred::EQ {
                                    return Some(c);
                                }
                                let bt = self.bool(true);
                                self.insts[i as usize].op = Op::Bin(Bin::Xor, c, bt, 0);
                                *changed = true;
                                return None;
                            }
                            if k == kf && k != kt {
                                if p == pred::NE {
                                    return Some(c);
                                }
                                let bt = self.bool(true);
                                self.insts[i as usize].op = Op::Bin(Bin::Xor, c, bt, 0);
                                *changed = true;
                                return None;
                            }
                            if k != kt && k != kf {
                                return Some(self.bool(p == pred::NE));
                            }
                        }
                    }
                }
                // Exact float magnitude bound: if `x` is finite with
                // `|x| <= 2^e < |k|` (`k != 0`), fold float comparisons against `k`
                // (e.g. `v_cvt_i32_f32`/`v_cvt_u32_f32` overflow checks).
                if matches!(p, 1..=14) {
                    let (x, k, eff_p) = if let Some(k) = self.float_k(b) {
                        (a, k, p)
                    } else if let Some(k) = self.float_k(a) {
                        let sw = (p & 9) | ((p & 2) << 1) | ((p & 4) >> 1);
                        (b, k, sw)
                    } else {
                        return None;
                    };
                    if k.is_finite()
                        && k != 0.0
                        && let Some(e) = self.bounded(x, 12)
                        && 2.0f32.powf(e) < k.abs()
                    {
                        let holds = if k > 0.0 {
                            (eff_p & 4) != 0
                        } else {
                            (eff_p & 2) != 0
                        };
                        return Some(self.bool(holds));
                    }
                }
                None
            }
            Op::Select(mut c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                let mut inner = false;
                while let V::Inst(ci) = c
                    && let Op::Bin(Bin::Xor, x, y, _) = self.insts[ci as usize].op
                {
                    let next = if self.int_k(y) == Some((1, 1)) {
                        Some(x)
                    } else if self.int_k(x) == Some((1, 1)) {
                        Some(y)
                    } else {
                        None
                    };
                    let Some(next) = next else { break };
                    c = next;
                    std::mem::swap(&mut t, &mut f);
                    inner = true;
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1) && self.int_bits(self.type_of(c)) == Some(1) {
                    let kt = self.int_k(t).map(|k| k.1);
                    let kf = self.int_k(f).map(|k| k.1);
                    match (kt, kf) {
                        (Some(1), Some(0)) => return Some(c),
                        (Some(0), Some(1)) => {
                            let bt = self.bool(true);
                            self.insts[i as usize].op = Op::Bin(Bin::Xor, c, bt, 0);
                            *changed = true;
                            return None;
                        }
                        (Some(1), _) => {
                            self.insts[i as usize].op = Op::Bin(Bin::Or, c, f, 0);
                            *changed = true;
                            return None;
                        }
                        (_, Some(0)) => {
                            self.insts[i as usize].op = Op::Bin(Bin::And, c, t, 0);
                            *changed = true;
                            return None;
                        }
                        _ => {}
                    }
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        if let V::Inst(sel_i) = x
                            && let Op::Select(c, t, f) = self.insts[sel_i as usize].op
                        {
                            enum Arm {
                                Value(V),
                                ToFloat(u32),
                                ToInt(u32),
                            }
                            let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                            let from_float = matches!(self.types[from.0 as usize], TypeDef::Float);
                            let unwrap = |v: V| -> Option<Arm> {
                                match v {
                                    V::Inst(vi) => match self.insts[vi as usize].op {
                                        Op::Cast(Cast::Bitcast, orig)
                                            if self.type_of(orig) == ty =>
                                        {
                                            Some(Arm::Value(orig))
                                        }
                                        _ => None,
                                    },
                                    V::Const(ci) => match self.consts[ci as usize].1 {
                                        Const::Int(bits)
                                            if to_float && self.int_bits(from) == Some(32) =>
                                        {
                                            let b32 = bits as u32;
                                            if (b32 & 0x7fc0_0000) == 0x7f80_0000
                                                && (b32 & 0x003f_ffff) != 0
                                            {
                                                None
                                            } else {
                                                Some(Arm::ToFloat(b32))
                                            }
                                        }
                                        Const::Float(bits)
                                            if self.int_bits(ty) == Some(32) && from_float =>
                                        {
                                            Some(Arm::ToInt(bits))
                                        }
                                        _ => None,
                                    },
                                    _ => None,
                                }
                            };
                            if let (Some(at), Some(af)) = (unwrap(t), unwrap(f)) {
                                let nt = match at {
                                    Arm::Value(v) => v,
                                    Arm::ToFloat(bits) => self.f32(bits),
                                    Arm::ToInt(bits) => self.int_const(ty, i64::from(bits as i32)),
                                };
                                let nf = match af {
                                    Arm::Value(v) => v,
                                    Arm::ToFloat(bits) => self.f32(bits),
                                    Arm::ToInt(bits) => self.int_const(ty, i64::from(bits as i32)),
                                };
                                self.insts[i as usize].op = Op::Select(c, nt, nf);
                                *changed = true;
                                return None;
                            }
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        let to_half = matches!(self.types[ty.0 as usize], TypeDef::Half);
                        match self.consts[c as usize].1 {
                            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                                let b32 = bits as u32;
                                // Reject signaling NaN bit patterns into f32 (#3883).
                                if (b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0 {
                                    return None;
                                }
                                Some(self.f32(b32))
                            }
                            Const::Int(bits) if to_half && self.int_bits(from) == Some(16) => {
                                Some(self.f16(bits as u16))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            Const::Half(bits) if self.int_bits(ty) == Some(16) => {
                                Some(self.int_const(ty, i64::from(bits as i16)))
                            }
                            Const::Undef => Some(self.undef(ty)),
                            _ => None,
                        }
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        if op == Cast::Trunc
                            && to == 16
                            && crate::emit::native_f16_ext_on()
                            && let V::Inst(ai) = x
                            && let Op::Bin(Bin::And, lhs, rhs, _) = self.insts[ai as usize].op
                        {
                            let inner = if self.int_k(rhs) == Some((32, 0xFFFF)) {
                                Some(lhs)
                            } else if self.int_k(lhs) == Some((32, 0xFFFF)) {
                                Some(rhs)
                            } else {
                                None
                            };
                            if let Some(inner) = inner {
                                self.insts[i as usize].op = Op::Cast(Cast::Trunc, inner);
                                *changed = true;
                                return None;
                            }
                        }
                        if f16_intrinsic
                            && op == Cast::Trunc
                            && to == 16
                            && let V::Inst(oi) = x
                            && let Op::Bin(Bin::Or | Bin::Xor | Bin::Add, lo, hi, _) = self.insts[oi as usize].op
                        {
                            if let V::Inst(si) = hi
                                && let Op::Bin(Bin::Shl, _, sh, _) = self.insts[si as usize].op
                                && self.int_k(sh).is_some_and(|(_, k)| k >= 16)
                            {
                                self.insts[i as usize].op = Op::Cast(Cast::Trunc, lo);
                                *changed = true;
                                return None;
                            }
                            if let V::Inst(si) = lo
                                && let Op::Bin(Bin::Shl, _, sh, _) = self.insts[si as usize].op
                                && self.int_k(sh).is_some_and(|(_, k)| k >= 16)
                            {
                                self.insts[i as usize].op = Op::Cast(Cast::Trunc, hi);
                                *changed = true;
                                return None;
                            }
                        }
                        if f16_intrinsic
                            && op == Cast::Trunc
                            && to == 16
                            && let Some(lo) = self.strip_high_16_half(x)
                        {
                            self.insts[i as usize].op = Op::Cast(Cast::Trunc, lo);
                            *changed = true;
                            return None;
                        }
                        if f16_intrinsic
                            && op == Cast::Trunc
                            && to == 16
                            && let V::Inst(ri) = x
                            && let Op::Bin(Bin::LShr, src, sh, _) = self.insts[ri as usize].op
                            && self.int_k(sh).is_some_and(|(_, k)| k == 16)
                        {
                            if let Some((_, hi)) = self.split_packed_halves(src) {
                                self.insts[i as usize].op = Op::Cast(Cast::Trunc, hi);
                                *changed = true;
                                return None;
                            }
                            if let V::Inst(si) = src
                                && let Op::Bin(Bin::Shl, hi, sh2, _) = self.insts[si as usize].op
                                && self.int_k(sh2).is_some_and(|(_, k)| k == 16)
                            {
                                self.insts[i as usize].op = Op::Cast(Cast::Trunc, hi);
                                *changed = true;
                                return None;
                            }
                        }
                        None
                    }
                    Cast::FpTrunc if f16_intrinsic && matches!(self.types[ty.0 as usize], TypeDef::Half) => {
                        if let Some((Cast::FpExt, h)) = through
                            && self.type_of(h) == ty
                            && self.is_quiet_half(h)
                        {
                            return Some(h);
                        }
                        if let V::Const(c) = x
                            && let Const::Float(bits) = self.consts[c as usize].1
                        {
                            return Some(self.f16(crate::emit::lower::half_bits(bits, false) as u16));
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Extract(V::Inst(agg), idx) => {
                if let Op::Call(f, _) = &self.insts[agg as usize].op
                    && self.funcs[*f as usize].name == "dx.op.waveActiveBallot"
                {
                    let mw = crate::emit::lower::host_max_wave();
                    if (mw > 0 && mw <= 32 && idx >= 1) || (mw > 0 && mw <= 64 && idx >= 2) {
                        return Some(self.k(ty, 32, 0));
                    }
                }
                None
            }
            Op::Call(f, ref args) => {
                let name = self.funcs[f as usize].name.as_str();
                // Every defined quad read sees the same literal, including on helper lanes.
                if self.pixel
                    && let &[opcode, value @ V::Const(id), selector] = args.as_slice()
                    && self.type_of(value) == ty
                {
                    let kind = &self.consts[id as usize].1;
                    let valid = match (name, kind) {
                        ("dx.op.quadOp.i32", Const::Int(_))
                        | ("dx.op.quadOp.f32", Const::Float(_)) => {
                            self.int_k(opcode) == Some((32, 123))
                                && matches!(self.int_k(selector), Some((8, 0..=2)))
                        }
                        ("dx.op.quadReadLaneAt.i32", Const::Int(_))
                        | ("dx.op.quadReadLaneAt.f32", Const::Float(_)) => {
                            self.int_k(opcode) == Some((32, 122))
                                && matches!(self.int_k(selector), Some((32, 0..=3)))
                        }
                        _ => false,
                    };
                    if valid && !crate::emit::by_hash::keep_literal_quad_reads() {
                        self.folded_quad_zero |= matches!(kind, Const::Int(0) | Const::Float(0));
                        return Some(value);
                    }
                }
                if f16_intrinsic && name == "dx.op.legacyF16ToF32" && args.len() == 2 {
                    if let Some(h) = self.unwrap_low_half(args[1]) {
                        self.insts[i as usize].op = Op::Cast(Cast::FpExt, h);
                        *changed = true;
                    }
                    return None;
                }
                if name == "dx.op.unaryBits.i32"
                    && let [op_v, x] = args.as_slice()
                    && let Some((32, op_code @ (31 | 32))) = self.int_k(*op_v)
                    && let Some((32, kx)) = self.int_k(*x)
                {
                    let res = match op_code {
                        31 => u64::from((kx as u32).count_ones()),
                        32 => {
                            let k32 = kx as u32;
                            if k32 == 0 {
                                u64::from(u32::MAX)
                            } else {
                                u64::from(k32.trailing_zeros())
                            }
                        }
                        _ => unreachable!(),
                    };
                    return Some(self.k(ty, 32, res));
                }
                if name == "dx.op.unary.i32"
                    && let [op_v, x] = args.as_slice()
                    && self.int_k(*op_v) == Some((32, 30))
                    && let Some((32, kx)) = self.int_k(*x)
                {
                    return Some(self.k(ty, 32, u64::from((kx as u32).reverse_bits())));
                }
                if name == "dx.op.binary.f32"
                    && let [op_v, a, b] = args.as_slice()
                    && let Some((32, op_code @ (35 | 36))) = self.int_k(*op_v)
                {
                    let (a, b) = (*a, *b);
                    if let (Some(ka), Some(kb)) = (self.float_k(a), self.float_k(b))
                        && ka.is_finite()
                        && kb.is_finite()
                        && !(ka == 0.0 && kb == 0.0 && ka.to_bits() != kb.to_bits())
                    {
                        let res = if op_code == 35 { ka.max(kb) } else { ka.min(kb) };
                        return Some(self.f32(res.to_bits()));
                    }
                    if a == b && self.bounded(a, 12).is_some() {
                        return Some(a);
                    }
                    // Exact range-redundant FMax/FMin elimination:
                    // - `FMax(x, k)` with finite `k < 0` and `|x| <= 2^e < |k|` -> `x`
                    // - `FMin(x, k)` with finite `k > 0` and `|x| <= 2^e < k` -> `x`
                    for (var, kv) in [(a, b), (b, a)] {
                        if let Some(k) = self.float_k(kv)
                            && k.is_finite()
                            && k != 0.0
                            && ((op_code == 35 && k < 0.0) || (op_code == 36 && k > 0.0))
                            && let Some(e) = self.bounded(var, 12)
                            && 2.0f32.powf(e) < k.abs()
                        {
                            return Some(var);
                        }
                    }
                    let same_op = |v: V| -> Option<(V, V)> {
                        let V::Inst(vi) = v else { return None };
                        let Op::Call(vf, vargs) = &self.insts[vi as usize].op else {
                            return None;
                        };
                        if self.funcs[*vf as usize].name == "dx.op.binary.f32"
                            && let [vop, va, vb] = vargs.as_slice()
                            && self.int_k(*vop) == Some((32, op_code))
                        {
                            Some((*va, *vb))
                        } else {
                            None
                        }
                    };
                    if let Some((ia, ib)) = same_op(a)
                        && (ia == b || ib == b)
                    {
                        return Some(a);
                    }
                    if let Some((ia, ib)) = same_op(b)
                        && (ia == a || ib == a)
                    {
                        return Some(b);
                    }
                    for (nested, outer_k_v) in [(a, b), (b, a)] {
                        if let Some(k2) = self.float_k(outer_k_v)
                            && k2.is_finite()
                            && let Some((ia, ib)) = same_op(nested)
                        {
                            for (inner_x, inner_k_v) in [(ia, ib), (ib, ia)] {
                                if let Some(k1) = self.float_k(inner_k_v)
                                    && k1.is_finite()
                                    && !(k1 == 0.0 && k2 == 0.0 && k1.to_bits() != k2.to_bits())
                                {
                                    let merged_k =
                                        if op_code == 35 { k1.max(k2) } else { k1.min(k2) };
                                    let kv = self.f32(merged_k.to_bits());
                                    if let Op::Call(_, ref mut mut_args) =
                                        self.insts[i as usize].op
                                    {
                                        mut_args[1] = inner_x;
                                        mut_args[2] = kv;
                                        *changed = true;
                                    }
                                    return None;
                                }
                            }
                        }
                    }
                }
                if name == "dx.op.tertiary.f32"
                    && let [op_v, a, b, c] = args.as_slice()
                    && self.int_k(*op_v) == Some((32, 46))
                    && let (Some(ka), Some(kb), Some(kc)) =
                        (self.float_k(*a), self.float_k(*b), self.float_k(*c))
                    && ka.is_finite()
                    && kb.is_finite()
                    && kc.is_finite()
                {
                    let res = ka.mul_add(kb, kc);
                    if res != 0.0
                        || ((ka.is_sign_negative() ^ kb.is_sign_negative())
                            == kc.is_sign_negative())
                    {
                        return Some(self.f32(res.to_bits()));
                    }
                }
                if name == "dx.op.binary.i32"
                    && let [op_v, a, b] = args.as_slice()
                    && let Some((32, op_code @ 37..=40)) = self.int_k(*op_v)
                {
                    let (opcode, a, b) = (*op_v, *a, *b);
                    if a == b {
                        return Some(a);
                    }
                    let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                    if let (Some(x), Some(y)) = (ka, kb) {
                        let res = match op_code {
                            37 => signed(32, x).max(signed(32, y)) as u32 as u64,
                            38 => signed(32, x).min(signed(32, y)) as u32 as u64,
                            39 => (x as u32).max(y as u32) as u64,
                            _ => (x as u32).min(y as u32) as u64,
                        };
                        return Some(self.k(ty, 32, res));
                    }
                    match op_code {
                        40 => {
                            let (var, k) = match (ka, kb) {
                                (None, Some(k)) => (a, k as u32),
                                (Some(k), None) => (b, k as u32),
                                _ => return None,
                            };
                            if k == 0 {
                                return Some(self.i32(0));
                            }
                            if k == u32::MAX {
                                return Some(var);
                            }
                            if let V::Inst(vid) = var {
                                match &self.insts[vid as usize].op {
                                    Op::Call(f2, args2)
                                        if *f2 == f
                                            && args2.len() == 3
                                            && self.int_k(args2[0]) == Some((32, 40)) =>
                                    {
                                        let (a2, b2) = (args2[1], args2[2]);
                                        let inner = match (self.int_k(a2), self.int_k(b2)) {
                                            (None, Some((_, k1))) => Some((a2, k1 as u32)),
                                            (Some((_, k1)), None) => Some((b2, k1 as u32)),
                                            _ => None,
                                        };
                                        if let Some((base, k1)) = inner {
                                            if k1 <= k {
                                                return Some(var);
                                            }
                                            let kc = self.i32(k);
                                            self.insts[i as usize].op =
                                                Op::Call(f, vec![opcode, base, kc]);
                                            *changed = true;
                                        }
                                    }
                                    Op::Bin(Bin::And, x, y, 0) => {
                                        let m = match (self.int_k(*x), self.int_k(*y)) {
                                            (None, Some((_, m))) | (Some((_, m)), None) => {
                                                Some(m as u32)
                                            }
                                            _ => None,
                                        };
                                        if m.is_some_and(|m| m <= k) {
                                            return Some(var);
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            return None;
                        }
                        39 => {
                            return match (ka, kb) {
                                (None, Some(0)) => Some(a),
                                (Some(0), None) => Some(b),
                                (None, Some(k)) if k as u32 == u32::MAX => Some(b),
                                (Some(k), None) if k as u32 == u32::MAX => Some(a),
                                _ => None,
                            };
                        }
                        _ => {}
                    }
                }
                if name == "dx.op.unaryBits.i32"
                    && let [op_v, x] = args.as_slice()
                    && self.int_k(*op_v) == Some((32, 31))
                {
                    let extract_low_mask_shift = |val: V| -> Option<V> {
                        let V::Inst(sub_i) = val else { return None };
                        let Op::Bin(Bin::Sub, shl_v, one_v, _) = self.insts[sub_i as usize].op else {
                            return None;
                        };
                        if self.int_k(one_v) != Some((32, 1)) {
                            return None;
                        }
                        let V::Inst(shl_i) = shl_v else { return None };
                        let Op::Bin(Bin::Shl, one2_v, sh_v, _) = self.insts[shl_i as usize].op else {
                            return None;
                        };
                        (self.int_k(one2_v) == Some((32, 1))).then_some(sh_v)
                    };
                    if let Some(sh_v) = extract_low_mask_shift(*x) {
                        if let V::Inst(sh_i) = sh_v
                            && let Op::Bin(Bin::And, _, m31, _) = self.insts[sh_i as usize].op
                            && self.int_k(m31) == Some((32, 31))
                        {
                            return Some(sh_v);
                        }
                        if self.u32_upper_bound(sh_v, 4) < 32 {
                            return Some(sh_v);
                        }
                    }
                }
                let mut rewrite_select = None;
                if name == "dx.op.unaryBits.i32"
                    && let [op_v, x] = args.as_slice()
                    && self.int_k(*op_v) == Some((32, 31))
                    && let V::Inst(sel_i) = *x
                    && let Op::Select(cond, t, f) = self.insts[sel_i as usize].op
                    && let V::Inst(cmp_i) = cond
                    && let Op::Cmp(p, below, k32) = self.insts[cmp_i as usize].op
                    && self.int_k(k32) == Some((32, 32))
                {
                    let matches_low_mask = |val: V| -> bool {
                        let V::Inst(sub_i) = val else { return false };
                        let Op::Bin(Bin::Sub, shl_v, one_v, _) = self.insts[sub_i as usize].op else {
                            return false;
                        };
                        if self.int_k(one_v) != Some((32, 1)) {
                            return false;
                        }
                        let V::Inst(shl_i) = shl_v else { return false };
                        let Op::Bin(Bin::Shl, one2_v, sh_v, _) = self.insts[shl_i as usize].op else {
                            return false;
                        };
                        if self.int_k(one2_v) != Some((32, 1)) {
                            return false;
                        }
                        if sh_v == below {
                            return true;
                        }
                        let V::Inst(and_i) = sh_v else { return false };
                        let Op::Bin(Bin::And, b2, m31, _) = self.insts[and_i as usize].op else {
                            return false;
                        };
                        if self.int_k(m31) != Some((32, 31)) {
                            return false;
                        }
                        if b2 == below {
                            return true;
                        }
                        // Nested bitmask folding turns `(x & m) & 31` into `x & 31` when `(m & 31) == 31`.
                        if let V::Inst(bi) = below
                            && let Op::Bin(Bin::And, base, m, _) = self.insts[bi as usize].op
                        {
                            (base == b2 && self.int_k(m).is_some_and(|(_, mk)| (mk & 31) == 31))
                                || (m == b2
                                    && self.int_k(base).is_some_and(|(_, mk)| (mk & 31) == 31))
                        } else {
                            false
                        }
                    };
                    if p == pred::IUGE
                        && self.int_k(t) == Some((32, 0xffff_ffff))
                        && matches_low_mask(f)
                    {
                        rewrite_select = Some(Op::Select(cond, k32, below));
                    } else if p == pred::IULT
                        && self.int_k(f) == Some((32, 0xffff_ffff))
                        && matches_low_mask(t)
                    {
                        rewrite_select = Some(Op::Select(cond, below, k32));
                    }
                }
                if let Some(op) = rewrite_select {
                    self.insts[i as usize].op = op;
                    *changed = true;
                    return None;
                }
                if name == "dx.op.createHandleFromHeap"
                    && let Some(&idx) = args.get(1)
                    && let Some(&nu) = args.get(3)
                    && self.int_k(nu) == Some((1, 1))
                    && self.is_wave_uniform_handle_index(idx)
                {
                    let f_false = self.bool(false);
                    if let Op::Call(_, ref mut mut_args) = self.insts[i as usize].op {
                        mut_args[3] = f_false;
                        *changed = true;
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn is_wave_uniform_handle_index(&self, v: V) -> bool {
        if self.int_k(v).is_some() {
            return true;
        }
        let V::Inst(i) = v else {
            return false;
        };
        let Op::Call(f, _) = &self.insts[i as usize].op else {
            return false;
        };
        self.funcs[*f as usize].name == "dx.op.waveReadLaneFirst.i32"
    }

    #[cfg(test)]
    fn oracle_heap_indices(&self) {
        use super::uniform_analysis::{Level, Scope, oracle};
        if !oracle::armed() {
            return;
        }
        let reached = self.reached();
        let mut sites = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                    && args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 1)))
                    && let Some(&index) = args.get(1)
                {
                    sites.push((index, b, self.is_wave_uniform_handle_index(index)));
                }
            }
        }
        oracle::sites(self, Scope::plain(), "is_wave_uniform_handle_index", Level::Wave, &sites);
    }

    /// Whether `v` is a `Const::Undef`.
    fn is_undef(&self, v: V) -> bool {
        matches!(v, V::Const(i) if self.consts[i as usize].1 == Const::Undef)
    }

    /// Rewrites single-use `select i1 (c, a, and(a, b))` into `and(a, or(c, b))`
    /// and `select i1 (c, or(a, b), a)` into `or(a, and(c, b))` in place (2 -> 2
    /// ops, zero new allocations) when the inner `and`/`or` is in the same block
    /// and `c` dominates it, unlocking `FACTS` `learn(And/Or)` and CSE.
    fn factor_select_i1(&mut self) -> bool {
        let n_insts = self.insts.len();
        if self.blocks.is_empty() || n_insts == 0 {
            return false;
        }
        let reached = self.reached();
        let mut use_count = vec![0u32; n_insts];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        use_count[src as usize] = use_count[src as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                use_count[c as usize] = use_count[c as usize].saturating_add(1);
            }
        }
        let mut def_block = vec![usize::MAX; n_insts];
        let mut def_pos = vec![0usize; n_insts];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                def_block[p as usize] = b;
                def_pos[p as usize] = 0;
            }
            for (k, &id) in blk.body.iter().enumerate() {
                def_block[id as usize] = b;
                def_pos[id as usize] = k + 1;
            }
        }

        let mut mutated = vec![false; n_insts];
        let mut changed = false;

        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            let body_len = self.blocks[b].body.len();
            for idx in 0..body_len {
                let id = self.blocks[b].body[idx];
                let ty = self.insts[id as usize].ty;
                if mutated[id as usize] || self.int_bits(ty) != Some(1) {
                    continue;
                }
                let Op::Select(c, t, f) = self.insts[id as usize].op else {
                    continue;
                };
                if self.is_undef(c)
                    || self.int_k(c).is_some()
                    || self.is_undef(t)
                    || self.is_undef(f)
                {
                    continue;
                }
                let c_doms_u = |u: u32| -> bool {
                    match c {
                        V::Inst(cid) => {
                            let cb = def_block[cid as usize];
                            if cb == usize::MAX {
                                false
                            } else if cb == b {
                                def_pos[cid as usize] < def_pos[u as usize]
                            } else {
                                true
                            }
                        }
                        _ => true,
                    }
                };

                // Pattern 1: `select(c, a, u)` where single-use `u = and(a, b)` ->
                // `u = or(c, b)`, `id = and(a, u)`.
                if let V::Inst(u) = f
                    && u != id
                    && use_count[u as usize] == 1
                    && !mutated[u as usize]
                    && def_block[u as usize] == b
                    && self.insts[u as usize].ty == ty
                    && c_doms_u(u)
                    && let Op::Bin(Bin::And, x, y, _) = self.insts[u as usize].op
                {
                    let other = if x == t {
                        Some(y)
                    } else if y == t {
                        Some(x)
                    } else {
                        None
                    };
                    if let Some(other) = other
                        && !self.is_undef(other)
                    {
                        self.insts[u as usize].op = Op::Bin(Bin::Or, c, other, 0);
                        self.insts[id as usize].op = Op::Bin(Bin::And, t, V::Inst(u), 0);
                        mutated[u as usize] = true;
                        mutated[id as usize] = true;
                        changed = true;
                        continue;
                    }
                }

                // Pattern 2: `select(c, u, a)` where single-use `u = or(a, b)` ->
                // `u = and(c, b)`, `id = or(a, u)`.
                if let V::Inst(u) = t
                    && u != id
                    && use_count[u as usize] == 1
                    && !mutated[u as usize]
                    && def_block[u as usize] == b
                    && self.insts[u as usize].ty == ty
                    && c_doms_u(u)
                    && let Op::Bin(Bin::Or, x, y, _) = self.insts[u as usize].op
                {
                    let other = if x == f {
                        Some(y)
                    } else if y == f {
                        Some(x)
                    } else {
                        None
                    };
                    if let Some(other) = other
                        && !self.is_undef(other)
                    {
                        self.insts[u as usize].op = Op::Bin(Bin::And, c, other, 0);
                        self.insts[id as usize].op = Op::Bin(Bin::Or, f, V::Inst(u), 0);
                        mutated[u as usize] = true;
                        mutated[id as usize] = true;
                        changed = true;
                    }
                }
            }
        }
        changed
    }

    /// Whether `v` is a raw load from the host `SLOT_SHIFTS` table or decoded
    /// from `t252` bits `29..30` via `(entry >> 27) & 12` (values are always `0|4|8|12`).
    pub(super) fn is_slot_shifts_val(&self, mut v: V) -> bool {
        if let V::Inst(id) = v
            && let Op::Bin(Bin::And, a, b, _) = self.insts[id as usize].op
        {
            let other = if self.int_k(b) == Some((32, 12)) {
                Some(a)
            } else if self.int_k(a) == Some((32, 12)) {
                Some(b)
            } else {
                None
            };
            if let Some(V::Inst(sh)) = other
                && let Op::Bin(Bin::LShr, _, sh_amt, _) = self.insts[sh as usize].op
                && self.int_k(sh_amt) == Some((32, 27))
            {
                return true;
            }
        }
        if let V::Inst(id) = v
            && let Op::Cast(Cast::Bitcast, inner) = self.insts[id as usize].op
        {
            v = inner;
        }
        let V::Inst(ex_id) = v else { return false };
        let Op::Extract(V::Inst(load_id), 0) = self.insts[ex_id as usize].op else {
            return false;
        };
        let Op::Call(f, args) = &self.insts[load_id as usize].op else {
            return false;
        };
        let fname = self.funcs[*f as usize].name.as_str();
        if fname != "dx.op.rawBufferLoad.f32" && fname != "dx.op.rawBufferLoad.i32" {
            return false;
        }
        let Some(&V::Inst(h_id)) = args.get(1) else {
            return false;
        };
        let Op::Call(af, aargs) = &self.insts[h_id as usize].op else {
            return false;
        };
        if self.funcs[*af as usize].name != "dx.op.annotateHandle" {
            return false;
        }
        let Some(&V::Inst(c_id)) = aargs.get(1) else {
            return false;
        };
        let Op::Call(cf, cargs) = &self.insts[c_id as usize].op else {
            return false;
        };
        if self.funcs[*cf as usize].name != "dx.op.createHandleFromBinding" {
            return false;
        }
        let Some(&V::Const(bind_c)) = cargs.get(1) else {
            return false;
        };
        let Const::Aggregate(parts) = &self.consts[bind_c as usize].1 else {
            return false;
        };
        let [lower, upper, space, kind] = parts.as_slice() else {
            return false;
        };
        self.int_k(V::Const(*lower)) == Some((32, u64::from(SLOT_SHIFTS)))
            && self.int_k(V::Const(*upper)) == Some((32, u64::from(SLOT_SHIFTS)))
            && self.int_k(V::Const(*space)) == Some((32, u64::from(ROOT_CBV_SPACE)))
            && self.int_k(V::Const(*kind)) == Some((8, 0))
    }

    /// Merges contiguous non-overlapping raw-buffer SRV `rawBufferLoad` calls in
    /// the same block and memory region (up to 4 dwords, `mask = 1/3/7`) into a
    /// single wide load placed at the earliest load in the run.
    fn coalesce_raw_loads(&mut self) -> bool {
        self.coalesce_checked(false)
    }

    // After scheduling, keep the complete shifted SSA base. Peeling a slot
    // shift here can hide out-of-order 3+1 and 1+1+2 runs. Never fill a gap
    // or cross a clamp in the late pass.
    fn coalesce_checked(&mut self, late: bool) -> bool {
        let mut repl_extract: HashMap<(u32, u32), (V, u32)> = HashMap::default();
        let mut only_extract_uses = vec![true; self.insts.len()];
        for blk in &self.blocks {
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(id) = v {
                        only_extract_uses[id as usize] = false;
                    }
                });
            }
            for &id in &blk.body {
                if let Op::Extract(v @ V::Inst(_), lane @ 0..=3) = self.insts[id as usize].op
                    && (!late || self.raw_read_args(v).is_some_and(|(_, _, width)| lane < width))
                {
                    continue;
                }
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        only_extract_uses[src as usize] = false;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(id), _, _)) = blk.term {
                only_extract_uses[id as usize] = false;
            }
        }
        let effects = self.effects();
        let i32_ty = self.int(32);
        let mut def_block = vec![usize::MAX; self.insts.len()];
        let mut def_pos = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for (pos, &id) in blk.body.iter().enumerate() {
                def_block[id as usize] = b;
                def_pos[id as usize] = pos;
            }
        }
        let is_before = |v: V, b: usize, pos: usize| -> bool {
            let V::Inst(id) = v else {
                return true;
            };
            (id as usize) < def_block.len()
                && (def_block[id as usize] != b || def_pos[id as usize] < pos)
        };

        #[derive(Clone, Copy)]
        struct Candidate {
            pos: usize,
            inst: u32,
            handle: V,
            shift: Option<V>,
            base: Option<V>,
            off: u32,
            width: u32,
            addr: V,
            clamped: bool,
        }

        let mut any_changed = false;
        let num_blocks = self.blocks.len();
        for b in 0..num_blocks {
            let body_len = self.blocks[b].body.len();
            let mut region_id = 0usize;
            let mut by_key_order: Vec<(usize, V, Option<V>, Option<V>, u32)> = Vec::new();
            let mut by_key: HashMap<(usize, V, Option<V>, Option<V>, u32), Vec<Candidate>> =
                HashMap::default();
            for pos in 0..body_len {
                let id = self.blocks[b].body[pos];
                if self.class(&effects, id) == Effect::Writes {
                    region_id += 1;
                    continue;
                }
                let Some((f, args, _)) = self.raw_srv_load(id) else {
                    continue;
                };
                if late && !matches!(self.func_name(f), "dx.op.rawBufferLoad.f32" | "dx.op.rawBufferLoad.i32") {
                    continue;
                }
                if !only_extract_uses[id as usize] {
                    continue;
                }
                let [_, handle, index, elem_off, mask_v, align_v] = args else {
                    continue;
                };
                if !matches!(
                    elem_off,
                    V::Const(c) if matches!(self.consts[*c as usize].1, Const::Undef)
                ) {
                    continue;
                }
                if self.int_k(*align_v) != Some((32, 4)) {
                    continue;
                }
                let Some((8, mask_bits)) = self.int_k(*mask_v) else {
                    continue;
                };
                let width = match mask_bits {
                    1 => 1,
                    3 => 2,
                    7 => 3,
                    _ => continue,
                };
                // Peel outer `Shader::bound` `UMin(x, >= 0x7FFF_FFC0)` without discarding
                // tighter bounds like `CONSTANTS_REACH` (`0x7FFF_0000`).
                let peel_outer_umin = |mut v: V| -> (V, bool) {
                    let mut peeled = false;
                    for _ in 0..4 {
                        if let V::Inst(k) = v
                            && let Op::Call(cf, cargs) = &self.insts[k as usize].op
                            && self.funcs[*cf as usize].name == "dx.op.binary.i32"
                            && cargs.len() == 3
                            && self.int_k(cargs[0]) == Some((32, 40))
                        {
                            if self.int_k(cargs[2]).is_some_and(|(_, lim)| lim >= 0x7FFF_FFC0) {
                                v = cargs[1];
                                peeled = true;
                                continue;
                            }
                            if self.int_k(cargs[1]).is_some_and(|(_, lim)| lim >= 0x7FFF_FFC0) {
                                v = cargs[2];
                                peeled = true;
                                continue;
                            }
                        }
                        break;
                    }
                    (v, peeled)
                };
                let (peeled, mut clamped) = if late { (*index, false) } else { peel_outer_umin(*index) };
                let Some((inner, c1)) = self.raw_addr_base_offset(peeled) else {
                    continue;
                };
                let (shift, base, off) = match inner {
                    _ if late => (None, inner, c1),
                    None => (None, None, c1),
                    Some(u) if self.is_slot_shifts_val(u) => (Some(u), None, c1),
                    Some(u) => {
                        let sh_split = if let V::Inst(k) = u
                            && let Op::Bin(Bin::Add, x, y, _) = self.insts[k as usize].op
                        {
                            if self.is_slot_shifts_val(y) {
                                Some((y, peel_outer_umin(x)))
                            } else if self.is_slot_shifts_val(x) {
                                Some((x, peel_outer_umin(y)))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some((sh, (rest, rest_clamped))) = sh_split {
                            clamped |= rest_clamped;
                            if let Some((base, c2)) = self.raw_addr_base_offset(rest)
                                && let Some(total_c) = c1.checked_add(c2)
                            {
                                (Some(sh), base, total_c)
                            } else {
                                (Some(sh), Some(rest), c1)
                            }
                        } else {
                            (None, Some(u), c1)
                        }
                    }
                };
                if base.is_some() && off >= 0x1000_0000 {
                    continue;
                }
                let key = (region_id, *handle, shift, base, f);
                by_key
                    .entry(key)
                    .or_insert_with(|| {
                        by_key_order.push(key);
                        Vec::new()
                    })
                    .push(Candidate {
                        pos,
                        inst: id,
                        handle: *handle,
                        shift,
                        base,
                        off,
                        width,
                        addr: *index,
                        clamped,
                    });
            }
            if by_key.is_empty() {
                continue;
            }
            let mut removed = vec![false; body_len];
            let mut insertions: Vec<(usize, u32)> = Vec::new();
            for key in by_key_order {
                let Some(mut cands) = by_key.remove(&key) else {
                    continue;
                };
                let (_, _, shift, base, _) = key;
                if cands.len() < 2 {
                    continue;
                }
                let shift_slack = if shift.is_some() { 12u64 } else { 0 };
                cands.sort_by_key(|c| (c.off, std::cmp::Reverse(c.width), c.pos));
                let mut i = 0;
                while i < cands.len() {
                    let run_start = cands[i].off;
                    if !run_start.is_multiple_of(4) {
                        i += 1;
                        continue;
                    }
                    let mut run = vec![cands[i]];
                    let start = u64::from(run_start);
                    let mut cur_end = start + 4 * u64::from(cands[i].width);
                    let mut j = i + 1;
                    while j < cands.len() && cur_end - start < 16 {
                        let off = u64::from(cands[j].off);
                        let new_end = off + 4 * u64::from(cands[j].width);
                        let gap = if late { 0 } else { 4 };
                        if off >= cur_end && off <= cur_end + gap && (off - start).is_multiple_of(4) && new_end - start <= 16 {
                            cur_end = new_end;
                            run.push(cands[j]);
                            j += 1;
                        } else if off < cur_end {
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    let total_dwords = ((cur_end - start) / 4) as u32;
                    let span = 4 * (total_dwords - 1);
                    let no_wrap = match base {
                        Some(v) if late => {
                            let hi = self.unsigned_max(v, 32, 8)
                                .min(u64::from(self.u32_max_bound(v, 8).unwrap_or(u32::MAX)));
                            hi + start + u64::from(span) <= RAW_RUN_LIMIT
                        }
                        None => self.raw_run_in_range(None, run_start, span, shift_slack),
                        Some(bv) => {
                            self.raw_run_in_range(Some(bv), run_start, span, shift_slack)
                                || (shift.is_none() && !run.iter().any(|c| c.clamped) && {
                                let tz = self.even_low_bits(bv, 8).min(4);
                                tz >= 2 && {
                                    let align = 1u32 << tz;
                                    (run_start & (align - 1)) + span < align
                                }
                            })
                        }
                    };
                    if run.len() < 2 || !no_wrap {
                        i += 1;
                        continue;
                    }
                    i = j;
                    let first_pos = run.iter().map(|c| c.pos).min().unwrap();
                    let min_cand = run[0];
                    if !is_before(min_cand.handle, b, first_pos) {
                        continue;
                    }
                    if let Some(base) = min_cand.base
                        && !is_before(base, b, first_pos)
                    {
                        continue;
                    }
                    if let Some(sh) = min_cand.shift
                        && !is_before(sh, b, first_pos)
                    {
                        continue;
                    }
                    let wide_mask = self.i8(((1u32 << total_dwords) - 1) as u8);
                    let wide_addr = if is_before(min_cand.addr, b, first_pos) {
                        min_cand.addr
                    } else if min_cand.shift.is_none()
                        && let Some(base) = min_cand.base
                    {
                        if min_cand.off == 0 {
                            base
                        } else {
                            let off_c = self.i32(min_cand.off);
                            let add_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i32_ty,
                                op: Op::Bin(Bin::Add, base, off_c, 0),
                            });
                            insertions.push((first_pos, add_id));
                            V::Inst(add_id)
                        }
                    } else {
                        continue;
                    };

                    if let Op::Call(_, ref mut args) = self.insts[min_cand.inst as usize].op {
                        args[2] = wide_addr;
                        args[4] = wide_mask;
                    }
                    if min_cand.pos != first_pos {
                        removed[min_cand.pos] = true;
                        insertions.push((first_pos, min_cand.inst));
                    }
                    let wide_v = V::Inst(min_cand.inst);
                    for c in &run {
                        let lane_base = (c.off - run_start) / 4;
                        if c.inst != min_cand.inst {
                            removed[c.pos] = true;
                        }
                        for k in 0..c.width {
                            let dst_lane = lane_base + k;
                            if !(c.inst == min_cand.inst && dst_lane == k) {
                                repl_extract.insert((c.inst, k), (wide_v, dst_lane));
                            }
                        }
                    }
                    any_changed = true;
                }
            }
            if !removed.iter().any(|&r| r) && insertions.is_empty() {
                continue;
            }
            insertions.sort_by_key(|&(pos, _)| pos);
            let old_body = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(old_body.len() + insertions.len());
            let mut ins_it = insertions.into_iter().peekable();
            for (pos, id) in old_body.into_iter().enumerate() {
                while let Some(&(ins_pos, ins_id)) = ins_it.peek()
                    && ins_pos == pos
                {
                    new_body.push(ins_id);
                    ins_it.next();
                }
                if !removed[pos] {
                    new_body.push(id);
                }
            }
            for (_, ins_id) in ins_it {
                new_body.push(ins_id);
            }
            self.blocks[b].body = new_body;
        }
        if !repl_extract.is_empty() {
            for inst in &mut self.insts {
                if let Op::Extract(V::Inst(src), k) = inst.op
                    && let Some(&(new_v, new_k)) = repl_extract.get(&(src, k))
                {
                    inst.op = Op::Extract(new_v, new_k);
                }
            }
        }
        any_changed
    }

    fn raw_addr_base_offset(&self, v: V) -> Option<(Option<V>, u32)> {
        if let Some((32, k)) = self.int_k(v) {
            return Some((None, k as u32));
        }
        if let V::Inst(id) = v {
            match &self.insts[id as usize].op {
                Op::Bin(Bin::Add, a, b, _) => {
                    if let Some((32, k)) = self.int_k(*b) {
                        return Some((Some(*a), k as u32));
                    }
                    if let Some((32, k)) = self.int_k(*a) {
                        return Some((Some(*b), k as u32));
                    }
                }
                Op::Bin(Bin::Or, a, b, _) => {
                    let (base, k) = if let Some((32, k)) = self.int_k(*b) {
                        (*a, k as u32)
                    } else if let Some((32, k)) = self.int_k(*a) {
                        (*b, k as u32)
                    } else {
                        return Some((Some(v), 0));
                    };
                    if k == 0 || self.low_zero_bits(base) >= (32 - k.leading_zeros()) {
                        return Some((Some(base), k));
                    }
                }
                _ => {}
            }
        }
        Some((Some(v), 0))
    }

    fn low_zero_bits(&self, v: V) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return (k as u32).trailing_zeros();
        }
        let V::Inst(id) = v else {
            return 0;
        };
        match &self.insts[id as usize].op {
            Op::Bin(Bin::Shl, _, s, _) => self.int_k(*s).map_or(0, |(_, k)| k.min(32) as u32),
            Op::Bin(Bin::Mul | Bin::And, a, b, _) => {
                let za = self.int_k(*a).map_or(0, |(_, k)| (k as u32).trailing_zeros());
                let zb = self.int_k(*b).map_or(0, |(_, k)| (k as u32).trailing_zeros());
                za.max(zb)
            }
            _ => 0,
        }
    }

    /// What kind of instruction `i` is for merging.
    pub(super) fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => {
                if self.is_host_table_read(i) {
                    Effect::Pure
                } else {
                    effects[*f as usize]
                }
            }
        }
    }

    fn key(&self, i: u32) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b, fmf) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones as written (which NaN an operation of
                // two NaNs gives is the hardware's choice by operand).
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, *fmf, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => {
                let (p, a, b) = canonical_cmp(*p, *a, *b);
                Key::Cmp(p, a, b)
            }
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            Op::Call(f, args) => match args.as_slice() {
                &[a] => Key::Call1(*f, a),
                &[a, b] => Key::Call2(*f, a, b),
                &[a, b, c] => Key::Call3(*f, a, b, c),
                &[a, b, c, d] => Key::Call4(*f, a, b, c, d),
                args => Key::Call(*f, args.into()),
            },
            Op::Gep(ty, p, idx) => match idx.as_slice() {
                &[a, b] => Key::Gep2(*ty, *p, a, b),
                idx => Key::Gep(*ty, *p, idx.into()),
            },
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    // A block inherits its predecessors' last memory definition only when
    // they all agree. An unvisited back edge starts a new region at the
    // header. A write anywhere on a branch (including a barrier or atomic)
    // therefore cuts reuse through the join. Block and instruction IDs use
    // disjoint ranges.
    fn memory_regions(&self, tree: &Tree, writes: impl Fn(u32) -> bool) -> Vec<usize> {
        let n = self.blocks.len();
        let mut entry: Vec<_> = (0..n).collect();
        let mut exit = vec![None; n];
        for &b in &tree.order {
            if let Some((&p, rest)) = tree.preds[b].split_first()
                && let Some(region) = exit[p]
                && rest.iter().all(|&p| exit[p] == Some(region))
            {
                entry[b] = region;
            }
            exit[b] = Some(
                self.blocks[b]
                    .body
                    .iter()
                    .rev()
                    .find(|&&i| writes(i))
                    .map_or(entry[b], |&i| n + i as usize),
            );
        }
        entry
    }

    /// For a raw-buffer SRV `dx.op.rawBufferLoad.*` (`ResourceProperties` kind
    /// `11`), returns `(func, args, source_handle)` from `annotateHandle`.
    fn raw_srv_load(&self, i: u32) -> Option<(u32, &[V], V)> {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        if !self.funcs[*f as usize]
            .name
            .starts_with("dx.op.rawBufferLoad.")
        {
            return None;
        }
        let V::Inst(handle) = *args.get(1)? else {
            return None;
        };
        let Op::Call(annotate, a) = &self.insts[handle as usize].op else {
            return None;
        };
        if self.funcs[*annotate as usize].name != "dx.op.annotateHandle" {
            return None;
        }
        let V::Const(props) = *a.get(2)? else {
            return None;
        };
        let Const::Aggregate(words) = &self.consts[props as usize].1 else {
            return None;
        };
        // RawBuffer SRV, no UAV/coherent/ROV flags.
        let src = *a.get(1)?;
        (self.int_k(V::Const(*words.first()?)) == Some((32, 11)))
            .then_some((*f, args.as_slice(), src))
    }

    /// Whether any block holds a store to a buffer or an atomic.
    pub(super) fn has_any_buffer_stores(&self) -> bool {
        self.body_stores_to_buffers(self.blocks.iter().flat_map(|b| &b.body))
    }

    pub(super) fn stores_to_buffers(&self, order: &[usize]) -> bool {
        self.body_stores_to_buffers(order.iter().flat_map(|&b| &self.blocks[b].body))
    }

    fn body_stores_to_buffers<'a>(&self, mut body: impl Iterator<Item = &'a u32>) -> bool {
        body.any(|&i| {
            let Op::Call(f, _) = &self.insts[i as usize].op else {
                return false;
            };
            let name = self.funcs[*f as usize].name.as_str();
            let name = name.strip_prefix("dx.op.").unwrap_or(name);
            name.starts_with("bufferStore") || name.starts_with("rawBufferStore") || name.starts_with("atomic")
        })
    }

    /// Whether the program holds a store to a texture or an atomic in any reached block.
    fn stores_to_textures(&self, order: &[usize]) -> bool {
        order.iter().flat_map(|&b| &self.blocks[b].body).any(|&i| {
            let Op::Call(f, _) = &self.insts[i as usize].op else {
                return false;
            };
            let name = self.funcs[*f as usize].name.as_str();
            let name = name.strip_prefix("dx.op.").unwrap_or(name);
            name.starts_with("textureStore") || name.starts_with("atomic")
        })
    }

    /// True if `handle` is an annotated SRV (neither UAV `0x1000` nor ROV `0x2000` bit set).
    fn is_annotated_srv(&self, handle: V) -> bool {
        let V::Inst(a) = handle else { return false };
        let Op::Call(f, args) = &self.insts[a as usize].op else {
            return false;
        };
        if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
            return false;
        }
        let Some(&V::Const(props)) = args.get(2) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
            return false;
        };
        fields
            .first()
            .and_then(|&w| self.int_k(V::Const(w)))
            .is_some_and(|(_, kind)| kind & 0x3000 == 0)
    }

    /// Whether `i` is an explicit-coordinate SRV buffer or texture read safe for
    /// region-scoped dominating CSE (excludes implicit-derivative `sample*` calls
    /// and UAV/ROV handles that another wave may mutate).
    fn is_explicit_resource_read(&self, i: u32) -> bool {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        let name = self.funcs[*f as usize].name.as_str();
        let short = name.strip_prefix("dx.op.").unwrap_or(name);
        (short.starts_with("rawBufferLoad.")
            || short.starts_with("bufferLoad.")
            || short.starts_with("textureLoad.")
            || short.starts_with("sampleLevel.")
            || short.starts_with("sampleGrad.")
            || short.starts_with("sampleCmpLevelZero.")
            || short.starts_with("textureGather."))
            && args.get(1).is_some_and(|&h| self.is_annotated_srv(h))
    }

    /// [`FIXED`] for textures: when the shader has no texture stores or atomics,
    /// explicit-coordinate reads from annotated SRV textures give identical values
    /// across dominating blocks.
    fn fixed_texture_read(&self, i: u32, no_tex_stores: bool) -> bool {
        if !no_tex_stores {
            return false;
        }
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        let name = self.funcs[*f as usize].name.as_str();
        let short = name.strip_prefix("dx.op.").unwrap_or(name);
        (short.starts_with("textureLoad.")
            || short.starts_with("sampleLevel.")
            || short.starts_with("sampleGrad.")
            || short.starts_with("sampleCmpLevelZero.")
            || short.starts_with("textureGather."))
            && args.get(1).is_some_and(|&h| self.is_annotated_srv(h))
    }

    /// Whether `i` reads the fixed `SLOT_SHIFTS` or `SLOT_STRIDES` root SRV table
    /// (always clamped in bounds by lowering; safe to speculate out of loops).
    fn is_slot_table_shift_or_stride_read(&self, i: u32) -> bool {
        let Some((_, _, V::Inst(create))) = self.raw_srv_load(i) else {
            return false;
        };
        let Op::Call(f, args) = &self.insts[create as usize].op else {
            return false;
        };
        if self.funcs[*f as usize].name != "dx.op.createHandleFromBinding" {
            return false;
        }
        let Some(V::Const(bind)) = args.get(1) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[*bind as usize].1 else {
            return false;
        };
        let [lower, upper, space, kind] = fields.as_slice() else {
            return false;
        };
        let Some((32, slot)) = self.int_k(V::Const(*lower)) else {
            return false;
        };
        let Ok(slot_u8) = u8::try_from(slot) else {
            return false;
        };
        self.int_k(V::Const(*upper)) == Some((32, slot))
            && self.int_k(V::Const(*space)) == Some((32, u64::from(ROOT_CBV_SPACE)))
            && self.int_k(V::Const(*kind)) == Some((8, 0))
            && matches!(slot_u8, SLOT_SHIFTS | SLOT_STRIDES)
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    pub(super) fn write_domain(&self, i: u32) -> WriteDomain {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => WriteDomain::Lds,
            Op::Call(f, _) => {
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("storeOutput")
                    || name.starts_with("storeVertexOutput")
                    || name.starts_with("storePrimitiveOutput")
                    || name.starts_with("emitIndices")
                    || name.starts_with("setMeshOutputCounts")
                    || name.starts_with("emitStream")
                    || name.starts_with("cutStream")
                    || name.starts_with("emitThenCutStream")
                    || name.starts_with("storePatchConstant")
                {
                    WriteDomain::None
                } else if name == "discard" {
                    WriteDomain::Lanes
                } else if name.starts_with("rawBufferStore")
                    || name.starts_with("bufferStore")
                    || name.starts_with("textureStore")
                    || name.starts_with("atomicBinOp")
                    || name.starts_with("atomicCompareExchange")
                {
                    WriteDomain::Res
                } else if name == "barrier" {
                    WriteDomain::LdsAndRes
                } else {
                    WriteDomain::All
                }
            }
            _ => WriteDomain::None,
        }
    }

    fn invalidates_lds_reads(&self, i: u32) -> bool {
        !matches!(self.write_domain(i), WriteDomain::Res | WriteDomain::None)
    }

    pub(super) fn fixed_read(&self, i: u32, every: bool) -> bool {
        let Op::Call(f, _) = &self.insts[i as usize].op else {
            return false;
        };
        let name = self.funcs[*f as usize].name.as_str();
        let name = name.strip_prefix("dx.op.").unwrap_or(name);
        if !(name.starts_with("rawBufferLoad") || name.starts_with("bufferLoad")) {
            return false;
        }
        if every {
            return true;
        }
        self.is_host_table_read(i)
    }

    /// Host-populated read-only root SRV tables (`SLOT_TABLES`, `SLOT_SHIFTS`,
    /// `SLOT_MEMORY`, `SLOT_STRIDES`) in [`ROOT_CBV_SPACE`] are never
    /// written or aliased by shaders, so reads from them are pure.
    fn is_host_table_read(&self, i: u32) -> bool {
        let Some((_, _, V::Inst(create))) = self.raw_srv_load(i) else {
            return false;
        };
        let Op::Call(f, args) = &self.insts[create as usize].op else {
            return false;
        };
        if self.funcs[*f as usize].name != "dx.op.createHandleFromBinding" {
            return false;
        }
        let Some(V::Const(bind)) = args.get(1) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[*bind as usize].1 else {
            return false;
        };
        let [lower, upper, space, kind] = fields.as_slice() else {
            return false;
        };
        let Some((32, slot)) = self.int_k(V::Const(*lower)) else {
            return false;
        };
        let Ok(slot_u8) = u8::try_from(slot) else {
            return false;
        };
        self.int_k(V::Const(*upper)) == Some((32, slot))
            && self.int_k(V::Const(*space)) == Some((32, u64::from(ROOT_CBV_SPACE)))
            && self.int_k(V::Const(*kind)) == Some((8, 0))
            && matches!(slot_u8, SLOT_TABLES | SLOT_SHIFTS | SLOT_MEMORY | SLOT_STRIDES)
    }

    /// A predecessor ends by fetching one table word solely for the join.
    /// Requiring a direct edge prevents delaying a read into a nested loop
    /// or crossing a discard, barrier, or intervening access.
    fn table_word_edge(&self, value: V, from: usize, join: usize) -> Option<u32> {
        let V::Inst(word) = value else { return None };
        let block = &self.blocks[from];
        if from == join || !matches!(block.term, Some(Term::Br(to)) if to == join) {
            return None;
        }
        let [.., raw, last] = block.body.as_slice() else { return None };
        if *last != word || !matches!(self.insts[word as usize].op, Op::Extract(V::Inst(v), 0) if v == *raw) {
            return None;
        }
        let (f, args, _) = self.raw_srv_load(*raw)?;
        (self.funcs[f as usize].name == "dx.op.rawBufferLoad.i32"
            && args.len() == 6 && self.int_k(args[4]) == Some((8, 1))
            && self.is_host_table_read(*raw)).then_some(*raw)
    }

    /// Merge two private scalar metadata reads by selecting their byte address
    /// on the incoming edges. The bound handle and all other call operands
    /// must agree. Every lane reaching the join reads precisely its old word.
    fn merge_table_word_edges(&mut self, ctx: &OptContext) -> bool {
        // sm_120 can trade the address PHI for a larger shared allocation
        // in kernels with group-shared storage. Keep those kernels out.
        if !ctx.is_compute || ctx.host_wave != 32 || ctx.total_lds_dwords != 0 {
            return false;
        }
        let mut uses = None;
        let mut changed = false;
        for join in 1..self.blocks.len() {
            for pos in 0..self.blocks[join].phis.len() {
                let phi = self.blocks[join].phis[pos];
                let Op::Phi(edges) = &self.insts[phi as usize].op else { continue };
                let &[(left, a), (right, b)] = edges.as_slice() else { continue };
                if a == b || self.whole_quad.contains(&join) || self.whole_quad.contains(&a)
                    || self.whole_quad.contains(&b) {
                    continue;
                }
                let Some(x) = self.table_word_edge(left, a, join) else { continue };
                let Some(y) = self.table_word_edge(right, b, join) else { continue };
                let (fx, ax, _) = self.raw_srv_load(x).unwrap();
                let (fy, ay, _) = self.raw_srv_load(y).unwrap();
                if fx != fy || ax[..2] != ay[..2] || ax[3..] != ay[3..] || ax[2] == ay[2] {
                    continue;
                }
                let counts = uses.get_or_insert_with(|| self.operand_use_counts());
                if ![left, right, V::Inst(x), V::Inst(y)].iter().all(|v| {
                    matches!(v, V::Inst(id) if counts.get(*id as usize) == Some(&1))
                }) {
                    continue;
                }
                let incoming = vec![(ax[2], a), (ay[2], b)];
                let address = self.phi(join, self.insts[phi as usize].ty);
                self.set_phi(address, incoming);
                let Op::Call(_, args) = &mut self.insts[x as usize].op else { unreachable!() };
                args[2] = address;
                self.insts[phi as usize].op = Op::Extract(V::Inst(x), 0);
                for pred in [a, b] {
                    let n = self.blocks[pred].body.len();
                    self.blocks[pred].body.truncate(n - 2);
                }
                self.blocks[join].phis.remove(pos);
                self.blocks[join].body.splice(..0, [x, phi]);
                changed = true;
                break;
            }
        }
        changed
    }

    fn raw_srv_key(&self, i: u32, region: usize) -> Option<Key> {
        let (f, args, _) = self.raw_srv_load(i)?;
        // Handle, offset, mask and alignment must all match the dominating load.
        Some(Key::BufferRead(region, f, args.into()))
    }

    /// Per instruction: how the handles `createHandleFromHeap` makes with it as their index
    /// take it (`1` = uniform, `2` = non-uniform, `0` = none).
    ///
    /// Keeps a `getDimensions` non-uniform handle's index separate from a uniform load handle's
    /// index in [`Self::merge`] so AMD's `amdxc64` does not crash (`+0x861b9f`, read `0x8`,
    /// upstream `#1723`).
    fn heap_index_kinds(&self) -> Vec<u8> {
        const UNIFORM_INDEX: u8 = 1;
        const NON_UNIFORM_INDEX: u8 = 2;
        let mut kinds = vec![0u8; self.insts.len()];
        for blk in &self.blocks {
            for &id in &blk.body {
                let Some(inst) = self.insts.get(id as usize) else { continue };
                let Op::Call(f, args) = &inst.op else { continue };
                let Some(func) = self.funcs.get(*f as usize) else { continue };
                if !func.name.starts_with("dx.op.createHandleFromHeap") {
                    continue;
                }
                let (Some(&V::Inst(index)), Some(&flag)) = (args.get(1), args.get(3)) else {
                    continue;
                };
                if let Some(slot) = kinds.get_mut(index as usize) {
                    *slot |= match self.int_k(flag) {
                        Some((_, 0)) => UNIFORM_INDEX,
                        _ => NON_UNIFORM_INDEX,
                    };
                }
            }
        }
        kinds
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`] and [`LOADS`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    pub(super) fn merge(&mut self, passes: u32, tree: &mut Option<Tree>) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        #[cfg(test)]
        self.oracle_heap_indices();
        let mut index_kinds = self.heap_index_kinds();
        let kinds_apart = |kinds: &[u8], i: u32, first: V| {
            let V::Inst(f) = first else { return false };
            let (a, b) = (kinds[i as usize], kinds[f as usize]);
            a != 0 && b != 0 && a != b
        };
        let effects = self.effects();
        let tree = &*tree.get_or_insert_with(|| self.dominator_tree());
        let escaped = if passes & BARRIERS != 0 {
            self.escaped_globals(&tree.order)
        } else {
            Vec::new()
        };
        let fixed = (passes & FIXED != 0).then(|| !self.stores_to_buffers(&tree.order));
        let fixed_tex = (passes & FIXED != 0).then(|| !self.stores_to_textures(&tree.order));
        let regions = (passes & DOM_LOADS != 0)
            .then(|| self.memory_regions(tree, |i| self.class(&effects, i) == Effect::Writes));
        let lds_regions = (regions.is_some() && self.guarded_lds_zero).then(|| {
            self.memory_regions(tree, |i| {
                self.class(&effects, i) == Effect::Writes && self.invalidates_lds_reads(i)
            })
        });
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one)
                            && !kinds_apart(&index_kinds, p, v)
                        {
                            if let V::Inst(f) = v {
                                index_kinds[f as usize] |= index_kinds[p as usize];
                            }
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known: HashMap<Key, V> = HashMap::default();
        // The reads of the block being walked since its last store.
        let mut read: HashMap<Key, V> = HashMap::default();
        let mut facts = Facts::default();
        let mut joins: HashMap<Vec<(usize, V)>, V> = HashMap::default();
        let mut key: Vec<(usize, V)> = Vec::new();
        let mut spare_keys: Vec<Vec<(usize, V)>> = Vec::new();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize, bool),
            Leave(usize, Learned),
        }
        let mut added = Vec::new();
        let mut steps = vec![Step::Enter(0, false)];
        let f16_intrinsic = passes & FOLD != 0 && crate::emit::mesh_f16_intrinsic_sram_enabled();
        while let Some(step) = steps.pop() {
            let (b, rollback) = match step {
                Step::Enter(b, rollback) => (b, rollback),
                Step::Leave(checkpoint, learned) => {
                    for k in added.drain(checkpoint..) {
                        known.remove(&k);
                    }
                    for v in learned.bits {
                        facts.bits.remove(&v);
                    }
                    for k in learned.compares {
                        facts.compares.remove(&k);
                    }
                    for pair in learned.or_pairs {
                        facts.or_pairs.remove(&pair);
                    }
                    continue;
                }
            };
            let checkpoint = added.len();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            let mut learned = Learned::default();
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, &mut learned, 8);
            }
            let known_bit = |facts: &Facts, v: V| match facts.bits.get(&v) {
                Some(true) => yes,
                Some(false) => no,
                None => v,
            };
            let mut region = regions.as_ref().map_or(0, |r| r[b]);
            let mut lds_region = lds_regions.as_ref().map_or(0, |r| r[b]);
            read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                spare_keys.extend(joins.drain().map(|(k, _)| k));
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    key.clear();
                    key.extend(incoming.iter().map(|&(v, from)| (from, resolve(&repl, v))));
                    key.sort();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) if !kinds_apart(&index_kinds, p, first) => {
                            if let V::Inst(f) = first {
                                index_kinds[f as usize] |= index_kinds[p as usize];
                            }
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        Some(_) => {}
                        None => {
                            let next = spare_keys.pop().unwrap_or_default();
                            joins.insert(std::mem::replace(&mut key, next), V::Inst(p));
                        }
                    }
                }
            }
            let mut body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = 0;
            let mut barriers = BarrierState::default();
            let mut dropped_kept = false;
            for pos in 0..body.len() {
                let i = body[pos];
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    let bit = known_bit(&facts, v);
                    changed |= bit != v;
                    bit
                });
                if let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&canonical_cmp(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0 {
                    if let Some(v) = self.simplify(i, &mut changed, f16_intrinsic) {
                        repl[i as usize] = Some(v);
                        changed = true;
                        continue;
                    }
                    if let Some(v) = self.simplify_integer(i, &mut changed) {
                        repl[i as usize] = Some(v);
                        changed = true;
                        continue;
                    }
                }
                if passes & FACTS != 0
                    && let Some(v) = self.fold_with_facts(&facts, i, yes)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i);
                let across = if passes & REUSE != 0 && class == Effect::Pure {
                    self.key(i)
                } else if fixed.is_some_and(|every| self.fixed_read(i, every))
                    || fixed_tex.is_some_and(|no_tex| self.fixed_texture_read(i, no_tex))
                {
                    self.key(i)
                } else if regions.is_some() && class == Effect::Reads {
                    if lds_regions.is_some()
                        && let Op::Load(ptr) = self.insts[i as usize].op
                        && self.lds_gep_index(ptr).is_some_and(|v| self.int_k(v) == Some((32, 0)))
                    {
                        Some(Key::LdsRead(lds_region, ptr))
                    } else if let Some(key) = self.raw_srv_key(i, region) {
                        Some(key)
                    } else if self.is_explicit_resource_read(i)
                        && let Op::Call(f, args) = &self.insts[i as usize].op
                    {
                        Some(Key::MemRead(region, *f, args.as_slice().into()))
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(key) = across {
                    match known.entry(key) {
                        Entry::Occupied(entry) => {
                            let first = *entry.get();
                            if !kinds_apart(&index_kinds, i, first) {
                                if let V::Inst(f) = first {
                                    index_kinds[f as usize] |= index_kinds[i as usize];
                                }
                                repl[i as usize] = Some(first);
                                changed = true;
                                continue;
                            }
                        }
                        Entry::Vacant(entry) => {
                            if rollback {
                                added.push(entry.key().clone());
                            }
                            entry.insert(V::Inst(i));
                        }
                    }
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Some(key) = self.key(i)
                {
                    match read.entry(key) {
                        Entry::Occupied(entry) => {
                            let first = *entry.get();
                            if !kinds_apart(&index_kinds, i, first) {
                                if let V::Inst(f) = first {
                                    index_kinds[f as usize] |= index_kinds[i as usize];
                                }
                                repl[i as usize] = Some(first);
                                changed = true;
                                continue;
                            }
                        }
                        Entry::Vacant(entry) => {
                            entry.insert(V::Inst(i));
                        }
                    }
                }
                if class == Effect::Writes {
                    region = self.blocks.len() + i as usize;
                    if lds_regions.is_some() && self.invalidates_lds_reads(i) {
                        lds_region = region;
                    }
                    read.clear();
                }
                if passes & BARRIERS != 0 {
                    match &self.insts[i as usize].op {
                        Op::Load(p) => {
                            let (root, _) = self.trace_ptr(*p, &escaped);
                            barriers.on_load(root);
                        }
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Phi(_) => {
                            barriers.reset();
                        }
                        Op::Call(f, args) => match class {
                            Effect::Reads | Effect::Lanes => barriers.reset(),
                            Effect::Pure => {
                                if self.funcs[*f as usize].attr != Some(Attr::ReadNone) {
                                    barriers.reset();
                                }
                            }
                            Effect::Writes => match write_kind(&self.funcs[*f as usize]) {
                                WriteKind::Barrier => {
                                    let mode = if args.len() == 2
                                        && self.int_k(args[0]).is_some_and(|(_, op)| op == 80)
                                    {
                                        self.int_k(args[1]).map(|(_, m)| m)
                                    } else {
                                        None
                                    };
                                    if matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Void) {
                                        if let (Some(prev), Some(m)) = (barriers.adj, mode)
                                            && (prev & m) == m
                                        {
                                            changed = true;
                                            continue;
                                        }
                                        if let Some(m) = mode {
                                            let next_pos = kept;
                                            barriers.rar = match barriers.rar {
                                                RarState::AfterAnchor {
                                                    anchor_mode,
                                                    saw_lds_load: true,
                                                } if (m & 9) != 0 && (anchor_mode & m) == m => {
                                                    RarState::AfterMid {
                                                        anchor_mode,
                                                        mid_mode: m,
                                                        mid_pos: next_pos,
                                                        saw_lds_load: false,
                                                    }
                                                }
                                                RarState::AfterMid {
                                                    anchor_mode,
                                                    mid_mode,
                                                    mid_pos,
                                                    saw_lds_load: true,
                                                } => {
                                                    if (m & 9) == 9 && (m & mid_mode) == mid_mode {
                                                        body[mid_pos] = u32::MAX;
                                                        dropped_kept = true;
                                                        changed = true;
                                                        if (anchor_mode & m) == m {
                                                            RarState::AfterMid {
                                                                anchor_mode,
                                                                mid_mode: m,
                                                                mid_pos: next_pos,
                                                                saw_lds_load: false,
                                                            }
                                                        } else {
                                                            RarState::AfterAnchor {
                                                                anchor_mode: m,
                                                                saw_lds_load: false,
                                                            }
                                                        }
                                                    } else if (mid_mode & 9) == 9
                                                        && (m & 9) != 0
                                                        && (mid_mode & m) == m
                                                    {
                                                        RarState::AfterMid {
                                                            anchor_mode: mid_mode,
                                                            mid_mode: m,
                                                            mid_pos: next_pos,
                                                            saw_lds_load: false,
                                                        }
                                                    } else if (m & 9) == 9 {
                                                        RarState::AfterAnchor {
                                                            anchor_mode: m,
                                                            saw_lds_load: false,
                                                        }
                                                    } else {
                                                        RarState::None
                                                    }
                                                }
                                                _ if (m & 9) == 9 => RarState::AfterAnchor {
                                                    anchor_mode: m,
                                                    saw_lds_load: false,
                                                },
                                                _ => RarState::None,
                                            };
                                            barriers.adj = Some(m);
                                        } else {
                                            barriers.reset();
                                        }
                                    } else {
                                        barriers.reset();
                                    }
                                }
                                WriteKind::OutputOnly => barriers.on_non_lds_sink_store(),
                                WriteKind::ResourceMemory => {
                                    let name = self.funcs[*f as usize].name.as_str();
                                    let name = name.strip_prefix("dx.op.").unwrap_or(name);
                                    if name.starts_with("atomic") {
                                        barriers.reset();
                                    } else {
                                        barriers.on_non_lds_sink_store();
                                    }
                                }
                                WriteKind::All => barriers.reset(),
                            },
                        },
                        _ => {}
                    }
                }
                body[kept] = i;
                kept += 1;
            }
            if passes & BARRIERS != 0 && matches!(self.blocks[b].term, Some(Term::Ret)) {
                match barriers.rar {
                    RarState::AfterMid {
                        mid_mode,
                        mid_pos,
                        saw_lds_load: true,
                        ..
                    } if (mid_mode & 1) != 0 && mid_mode & !(1 | 8) == 0 => {
                        body[mid_pos] = u32::MAX;
                        dropped_kept = true;
                        changed = true;
                    }
                    RarState::TailBeforeRet { mid_pos } => {
                        body[mid_pos] = u32::MAX;
                        dropped_kept = true;
                        changed = true;
                    }
                    _ => {}
                }
            }
            body.truncate(kept);
            if dropped_kept {
                body.retain(|&id| id != u32::MAX);
            }
            self.blocks[b].body = body;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = known_bit(&facts, resolve(&repl, c));
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            // The last subtree can keep its entries through the end of the walk.
            if rollback {
                steps.push(Step::Leave(checkpoint, learned));
            }
            for (i, &c) in tree.children[b].iter().rev().enumerate() {
                steps.push(Step::Enter(c, rollback || i != 0));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    pub(super) fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Whether instruction `i` must stay whatever reads it.
    pub(super) fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    fn reads_query_state(&self, i: u32) -> bool {
        matches!(&self.insts[i as usize].op, Op::Call(f, _) if self.funcs[*f as usize].name.starts_with("dx.op.rayQuery_State"))
    }

    /// Removes dead instructions and phis from reachable blocks and empties unreachable blocks.
    fn drop_dead_insts(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let unread_state = crate::emit::unread_query_state_drop_enabled();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) && !(unread_state && self.reads_query_state(i)) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    pub(super) fn drop_dead(&mut self) {
        self.drop_dead_insts();
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    pub(super) fn is_speculatable_pure_call(&self, name: &str, args: &[V]) -> bool {
        let base = name.split('.').next().unwrap_or(name);
        if base == "unary" {
            // Derivatives (83..=86: DerivCoarseX/Y, DerivFineX/Y) depend on neighbouring
            // lanes even though their declaration is ReadNone; never speculate them.
            return args
                .first()
                .and_then(|&op| self.int_k(op))
                .is_some_and(|(_, code)| !matches!(code, 83..=86));
        }
        matches!(
            base,
            "unaryBits"
                | "binary"
                | "binaryWithTwoOuts"
                | "tertiary"
                | "quaternary"
                | "isSpecialFloat"
                | "legacyF16ToF32"
                | "legacyF32ToF16"
                | "bitcastI16toF16"
                | "bitcastF16toI16"
                | "makeDouble"
                | "splitDouble"
                | "dot2AddHalf"
                | "dot2"
                | "dot3"
                | "dot4"
        )
    }

    fn is_scalar_ty(&self, ty: Ty) -> bool {
        matches!(
            self.types[ty.0 as usize],
            TypeDef::Int(_) | TypeDef::Float | TypeDef::Double | TypeDef::Ptr(..)
        )
    }

    fn trace_ptr(&self, mut v: V, escaped: &[bool]) -> (PtrRoot, PtrPath) {
        let mut hops: Vec<(Ty, Ty, Vec<V>)> = Vec::new();
        for _ in 0..=self.insts.len() {
            match v {
                V::Global(g) => {
                    let global = &self.globals[g as usize];
                    let root = if global.init.is_some() {
                        PtrRoot::ConstGlobal(g)
                    } else if escaped.get(g as usize).copied().unwrap_or(true) {
                        PtrRoot::Unknown
                    } else if global.space == 0 {
                        PtrRoot::PrivateGlobal(g)
                    } else if global.space == 3 {
                        PtrRoot::SharedGlobal(g)
                    } else {
                        PtrRoot::Unknown
                    };
                    let mut cur_ty = global.ty;
                    let g_space = global.space;
                    let mut path: Vec<u64> = Vec::new();
                    let mut parent_array_len: Option<u32> = None;
                    for (gep_ty, res_ty, idx) in hops.into_iter().rev() {
                        if gep_ty != cur_ty || idx.is_empty() {
                            return (root, PtrPath::Dynamic);
                        }
                        let mut consts = Vec::with_capacity(idx.len());
                        for ix in idx {
                            let Some((bits, k)) = self.int_k(ix) else {
                                return (root, PtrPath::Dynamic);
                            };
                            if bits == 0 {
                                return (root, PtrPath::Dynamic);
                            }
                            consts.push(signed(bits, k));
                        }
                        let s0 = consts[0];
                        if s0 != 0 {
                            let (Some(len), Some(last)) = (parent_array_len, path.last_mut()) else {
                                return (root, PtrPath::Dynamic);
                            };
                            let next = i128::from(*last) + i128::from(s0);
                            if next < 0 || next >= i128::from(len) {
                                return (root, PtrPath::Dynamic);
                            }
                            *last = next as u64;
                        }
                        for &s in &consts[1..] {
                            if s < 0 {
                                return (root, PtrPath::Dynamic);
                            }
                            match &self.types[cur_ty.0 as usize] {
                                TypeDef::Array(len, elem) if (s as u64) < u64::from(*len) => {
                                    path.push(s as u64);
                                    parent_array_len = Some(*len);
                                    cur_ty = *elem;
                                }
                                TypeDef::Struct(_, fields) if (s as u64) < fields.len() as u64 => {
                                    path.push(s as u64);
                                    parent_array_len = None;
                                    cur_ty = fields[s as usize];
                                }
                                _ => return (root, PtrPath::Dynamic),
                            }
                        }
                        if !matches!(
                            self.types[res_ty.0 as usize],
                            TypeDef::Ptr(pt, sp) if pt == cur_ty && sp == g_space
                        ) {
                            return (root, PtrPath::Dynamic);
                        }
                    }
                    if !self.is_scalar_ty(cur_ty) {
                        return (root, PtrPath::Dynamic);
                    }
                    return (root, PtrPath::Const(cur_ty, path));
                }
                V::Inst(id) => {
                    let inst = &self.insts[id as usize];
                    let Op::Gep(gep_ty, base, idx) = &inst.op else {
                        return (PtrRoot::Unknown, PtrPath::Dynamic);
                    };
                    hops.push((*gep_ty, inst.ty, idx.clone()));
                    v = *base;
                }
                _ => return (PtrRoot::Unknown, PtrPath::Dynamic),
            }
        }
        (PtrRoot::Unknown, PtrPath::Dynamic)
    }

    fn escaped_globals(&self, order: &[usize]) -> Vec<bool> {
        let mut escaped = vec![false; self.globals.len()];
        if escaped.is_empty() {
            return escaped;
        }
        let mut gep_root: Vec<Option<u32>> = vec![None; self.insts.len()];
        let root_of = |gep_root: &[Option<u32>], v: V| match v {
            V::Global(g) => Some(g),
            V::Inst(i) => gep_root[i as usize],
            _ => None,
        };
        for &b in order {
            for &i in &self.blocks[b].body {
                if let Op::Gep(_, base, _) = self.insts[i as usize].op {
                    gep_root[i as usize] = root_of(&gep_root, base);
                }
            }
        }
        let mark = |escaped: &mut [bool], gep_root: &[Option<u32>], v: V| {
            if let Some(g) = root_of(gep_root, v) {
                escaped[g as usize] = true;
            }
        };
        for &b in order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                match &self.insts[i as usize].op {
                    Op::Gep(_, _, idx) => {
                        for &ix in idx {
                            mark(&mut escaped, &gep_root, ix);
                        }
                    }
                    Op::Load(_) => {}
                    Op::Store(_, val) | Op::AtomicRmw(_, _, val) => {
                        mark(&mut escaped, &gep_root, *val);
                    }
                    Op::CmpXchg(_, exp, new) => {
                        mark(&mut escaped, &gep_root, *exp);
                        mark(&mut escaped, &gep_root, *new);
                    }
                    other => {
                        for_each_operand(other, |v| mark(&mut escaped, &gep_root, v));
                    }
                }
            }
        }
        escaped
    }

    fn is_in_bounds_const_global_ptr(&self, p: V, val_ty: Ty) -> bool {
        matches!(
            self.trace_ptr(p, &[]),
            (PtrRoot::ConstGlobal(_), PtrPath::Const(leaf_ty, _)) if leaf_ty == val_ty
        )
    }

    fn is_ro_handle(&self, h: V) -> bool {
        let V::Inst(id) = h else { return false };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return false;
        };
        match self.funcs[*f as usize].name.as_str() {
            "dx.op.annotateHandle" => {
                let Some(&V::Const(props)) = args.get(2) else {
                    return false;
                };
                let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                    return false;
                };
                let Some(&kind_c) = fields.first() else {
                    return false;
                };
                if !matches!(
                    self.int_k(V::Const(kind_c)),
                    Some((32, k)) if (k & 0x7000) == 0 && (1..=13).contains(&(k & 0xff))
                ) {
                    return false;
                }
                if let Some(&V::Inst(inner)) = args.get(1)
                    && let Op::Call(inner_f, _) = &self.insts[inner as usize].op
                    && self.funcs[*inner_f as usize].name == "dx.op.createHandleFromBinding"
                {
                    return self.is_ro_handle(V::Inst(inner));
                }
                true
            }
            "dx.op.createHandleFromBinding" => {
                let Some(&V::Const(bind)) = args.get(1) else {
                    return false;
                };
                let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                    return false;
                };
                let Some(&class_c) = fields.get(3) else {
                    return false;
                };
                if !matches!(self.int_k(V::Const(class_c)), Some((_, 0 | 2))) {
                    return false;
                }
                let is_slot_memory = matches!(
                    (
                        fields.first().and_then(|&c| self.int_k(V::Const(c))),
                        fields.get(1).and_then(|&c| self.int_k(V::Const(c))),
                        fields.get(2).and_then(|&c| self.int_k(V::Const(c))),
                    ),
                    (Some((_, lo)), Some((_, hi)), Some((_, space)))
                        if space == u64::from(ROOT_CBV_SPACE)
                            && lo <= u64::from(SLOT_MEMORY)
                            && u64::from(SLOT_MEMORY) <= hi
                );
                !is_slot_memory
            }
            _ => false,
        }
    }

    fn natural_loops(&self, tree: &Tree) -> Vec<NaturalLoop> {
        let mut latches_by_header: HashMap<usize, Vec<usize>> = HashMap::default();
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if dominates(&tree.idom, s, b) {
                    latches_by_header.entry(s).or_default().push(b);
                }
            }
        }
        let n_blocks = self.blocks.len();
        let mut loops: Vec<NaturalLoop> = Vec::with_capacity(latches_by_header.len());
        for (header, latches) in latches_by_header {
            if header == 0 {
                continue;
            }
            let mut in_loop = vec![false; n_blocks];
            in_loop[header] = true;
            let mut work = Vec::new();
            for latch in latches {
                if !in_loop[latch] {
                    in_loop[latch] = true;
                    work.push(latch);
                }
            }
            while let Some(b) = work.pop() {
                for &p in &tree.preds[b] {
                    if !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            let size = in_loop.iter().filter(|&&x| x).count();
            loops.push(NaturalLoop { header, in_loop, size });
        }
        loops.sort_by_key(|l| (l.size, l.header));
        loops
    }

    fn can_hoist(
        &self,
        effects: &[Effect],
        global_uni: &[bool],
        raw_srv_handles: &[bool],
        fixed_every: Option<bool>,
        fixed_tex: Option<bool>,
        i: u32,
        guaranteed: bool,
        loop_has_no_writes: bool,
    ) -> bool {
        let is_u = |v: V| match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(u) => global_uni[u as usize],
        };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::UDiv | Bin::URem, _, rhs, _) => {
                self.int_k(*rhs).is_some_and(|(_, k)| k != 0)
            }
            Op::Bin(Bin::SDiv, _, rhs, _) => self
                .int_k(*rhs)
                .is_some_and(|(bits, k)| k != 0 && signed(bits, k) != -1),
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => true,
            Op::Load(p) => {
                self.class(effects, i) == Effect::Pure
                    && (guaranteed
                        || self.is_in_bounds_const_global_ptr(*p, self.insts[i as usize].ty))
            }
            Op::Call(f, args) => {
                let cls = self.class(effects, i);
                if cls == Effect::Reads {
                    let tune_licm = crate::emit::by_hash::tune_table::current_tune()
                        .and_then(|tv| tv.licm_mode);
                    if matches!(
                        tune_licm,
                        Some(crate::emit::by_hash::tune_table::LicmMode::PureOnly)
                    ) {
                        return false;
                    }
                    let allow_spec = !matches!(
                        tune_licm,
                        Some(crate::emit::by_hash::tune_table::LicmMode::GuaranteedReads)
                    );
                    let allow_uncond = guaranteed
                        || (allow_spec
                            && !crate::emit::demand_sink_exit_loads_on()
                            && self.is_slot_table_shift_or_stride_read(i));
                    if allow_uncond
                        && (fixed_every.is_some_and(|every| self.fixed_read(i, every))
                            || fixed_tex.is_some_and(|no_tex| self.fixed_texture_read(i, no_tex)))
                    {
                        return true;
                    }
                    if !guaranteed {
                        return false;
                    }
                    if !loop_has_no_writes {
                        return false;
                    }
                    let name = self.funcs[*f as usize].name.as_str();
                    let name = name.strip_prefix("dx.op.").unwrap_or(name);
                    if name.starts_with("cbufferLoad") {
                        return true;
                    }
                    if name.starts_with("rawBufferLoad")
                        || name.starts_with("bufferLoad")
                        || name.starts_with("textureLoad")
                    {
                        return args.get(1).is_some_and(|&h| self.is_ro_handle(h));
                    }
                    return false;
                }
                if cls != Effect::Pure {
                    return false;
                }
                let name = self.funcs[*f as usize].name.as_str();
                let short = name.strip_prefix("dx.op.").unwrap_or(name);
                if short.starts_with("deriv") {
                    return false;
                }
                if name == "dx.op.createHandleFromHeap" {
                    let non_uniform = args.get(3).is_some_and(|&v| self.int_k(v) == Some((1, 1)));
                    if non_uniform {
                        return false;
                    }
                    if guaranteed && raw_srv_handles.get(i as usize).copied().unwrap_or(false) {
                        return true;
                    }
                    if !args.get(1).is_some_and(|&v| is_u(v)) {
                        return false;
                    }
                    return guaranteed
                        || (licm_cbuf() >= 2 && args.get(1).is_some_and(|&v| self.is_clamped_heap_index(v)));
                }
                if name == "dx.op.createHandleFromBinding" {
                    let non_uniform = args.get(3).is_some_and(|&v| self.int_k(v) == Some((1, 1)));
                    if non_uniform || !args.get(2).is_none_or(|&v| is_u(v)) {
                        return false;
                    }
                    return guaranteed || licm_cbuf() >= 2;
                }
                if self.is_host_table_read(i) {
                    return guaranteed;
                }
                if guaranteed {
                    return true;
                }
                if self.is_speculatable_pure_call(short, args) {
                    return true;
                }
                (licm_cbuf() >= 1
                    && short.starts_with("cbufferLoadLegacy")
                    && args.get(2).is_some_and(|&ix| self.int_k(ix).is_some()))
                    || (licm_cbuf() >= 2 && short == "annotateHandle")
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Phi(_) => false,
        }
    }

    fn operands_invariant(
        &self,
        i: u32,
        in_loop: &[bool],
        def_block: &[usize],
        idom: &[usize],
        dom_target: usize,
    ) -> bool {
        let mut ok = true;
        for_each_operand(&self.insts[i as usize].op, |v| {
            if let V::Inst(op) = v {
                let b = def_block[op as usize];
                if b == usize::MAX || in_loop[b] || !dominates(idom, b, dom_target) {
                    ok = false;
                }
            }
        });
        ok
    }

    fn split_preheader(
        &mut self,
        entry_pred: usize,
        header: usize,
        tree: &mut Tree,
        loops: &mut [NaturalLoop],
        cur_idx: usize,
    ) -> usize {
        let ph = self.new_block();
        self.blocks[ph].term = Some(Term::Br(header));
        match self.blocks[entry_pred].term {
            Some(Term::CondBr(c, t, f)) => {
                let t = if t == header { ph } else { t };
                let f = if f == header { ph } else { f };
                self.blocks[entry_pred].term = Some(Term::CondBr(c, t, f));
            }
            _ => unreachable!("split_preheader called on non-CondBr predecessor"),
        }
        for n in 0..self.blocks[header].phis.len() {
            let p = self.blocks[header].phis[n];
            if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                for (_, from) in incoming {
                    if *from == entry_pred {
                        *from = ph;
                    }
                }
            }
        }
        tree.idom.push(entry_pred);
        tree.idom[header] = ph;
        tree.preds.push(vec![entry_pred]);
        for p in &mut tree.preds[header] {
            if *p == entry_pred {
                *p = ph;
            }
        }
        tree.children.push(vec![header]);
        for c in &mut tree.children[entry_pred] {
            if *c == header {
                *c = ph;
            }
        }
        if let Some(pos) = tree.order.iter().position(|&b| b == header) {
            tree.order.insert(pos, ph);
        }
        for (k, lp) in loops.iter_mut().enumerate() {
            let in_outer = k != cur_idx && lp.in_loop[entry_pred] && lp.in_loop[header];
            lp.in_loop.push(in_outer);
            if in_outer {
                lp.size += 1;
            }
        }
        ph
    }

    /// [`LICM`]: hoists pure, non-trapping loop-invariant instructions out of
    /// natural loops (innermost first) to their dominating preheader (splitting
    /// conditional entry edges as needed, capped at 32 cheap ops/header).
    fn licm(&mut self, passes: u32, pressure_v2: bool, licm_cheap: &mut HashMap<usize, usize>) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        if !sm120_picks::Pick::of(crate::emit::by_hash::current_hash())
            .hoists(crate::emit::by_hash::tune_table::current_tune().and_then(|tv| tv.licm_mode))
        {
            return false;
        }
        let mut tree = self.dominator_tree();
        let mut loops = self.natural_loops(&tree);
        if loops.is_empty() {
            return false;
        }
        let effects = self.effects();
        let global_uni = self.wave_uniform_set();
        let raw_srv_handles = self.raw_srv_heap_handles();
        let fixed_every = (passes & FIXED != 0).then(|| !self.stores_to_buffers(&tree.order));
        let fixed_tex = (passes & FIXED != 0).then(|| !self.stores_to_textures(&tree.order));

        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }

        let mut any_changed = false;
        for idx in 0..loops.len() {
            let header = loops[idx].header;
            let outside_preds: Vec<usize> = tree.preds[header]
                .iter()
                .copied()
                .filter(|&p| !loops[idx].in_loop[p])
                .collect();
            if outside_preds.len() != 1 {
                continue;
            }
            let entry_pred = outside_preds[0];
            let mut preheader = match self.blocks[entry_pred].term {
                Some(Term::Br(t)) if t == header => Some(entry_pred),
                Some(Term::CondBr(_, t, f)) if (t == header) != (f == header) => None,
                _ => continue,
            };

            let mut guaranteed_blocks = vec![false; self.blocks.len()];
            let mut cur = header;
            loop {
                if guaranteed_blocks[cur] {
                    break;
                }
                guaranteed_blocks[cur] = true;
                let has_barrier_exit = self.blocks[cur].body.iter().any(|&inst_id| {
                    matches!(self.insts[inst_id as usize].op, Op::Call(f, _)
                        if effects[f as usize] == Effect::Writes
                            && write_kind(&self.funcs[f as usize]) == WriteKind::All)
                });
                if has_barrier_exit {
                    break;
                }
                match self.blocks[cur].term {
                    Some(Term::Br(next))
                        if loops[idx].in_loop[next]
                            && next != header
                            && tree.preds[next].len() == 1
                            && tree.preds[next][0] == cur =>
                    {
                        cur = next;
                    }
                    _ => break,
                }
            }
            let loop_blocks: Vec<usize> = tree
                .order
                .iter()
                .copied()
                .filter(|&b| loops[idx].in_loop[b])
                .collect();
            let loop_has_no_writes = !loop_blocks.iter().any(|&lb| {
                self.blocks[lb].body.iter().any(|&inst_id| {
                    match &self.insts[inst_id as usize].op {
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                        Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
                        _ => false,
                    }
                })
            });

            const MAX_CHEAP_HOIST: usize = 32;
            let tune_force_licm = matches!(
                crate::emit::by_hash::tune_table::current_tune().and_then(|tv| tv.licm_mode),
                Some(crate::emit::by_hash::tune_table::LicmMode::GuaranteedReads)
            );
            let cliff = self.cliff_cap.is_some();
            // Precedence: explicit sm_120 cliff cap > per-hash `pressure_hoist` > global switch (unless GuaranteedReads).
            let tune_ph = crate::emit::by_hash::tune_table::current_tune()
                .and_then(|tv| tv.pressure_hoist);
            let pressure_hoist = resolve_pressure_hoist(
                cliff,
                tune_ph,
                crate::emit::w32_pressure_hoist_enabled(),
                tune_force_licm,
            );
            let v2 = pressure_v2 && pressure_hoist && !cliff;
            let width = |m: &Self, id: u32| {
                if cliff {
                    m.cliff_width(id)
                } else {
                    1
                }
            };
            let loop_inst_count: usize = if pressure_hoist {
                loop_blocks.iter().map(|&lb| self.blocks[lb].body.len()).sum()
            } else {
                0
            };
            let restrained = pressure_hoist && !(v2 && loop_inst_count < MEGA_LOOP_INSTS);
            let live_in_cap = self.cliff_cap.unwrap_or(32).min(if loop_inst_count >= 500 { 24 } else { 32 });
            let mut loop_live_in: usize = if restrained || crate::emit::demand_sink_exit_loads_on() {
                let mut li = crate::det::HashSet::default();
                for &lb in &loop_blocks {
                    for &id in self.blocks[lb].phis.iter().chain(&self.blocks[lb].body) {
                        for_each_operand(&self.insts[id as usize].op, |v| {
                            if let V::Inst(u) = v
                                && def_block[u as usize] != usize::MAX
                                && !loops[idx].in_loop[def_block[u as usize]]
                            {
                                li.insert(u);
                            }
                        });
                    }
                    if let Some(Term::CondBr(V::Inst(u), ..)) = self.blocks[lb].term
                        && def_block[u as usize] != usize::MAX
                        && !loops[idx].in_loop[def_block[u as usize]]
                    {
                        li.insert(u);
                    }
                }
                if cliff { li.into_iter().map(|id| width(self, id)).sum() } else { li.len() }
            } else {
                0
            };
            let hoisted_cheap = licm_cheap.entry(header).or_insert(0);
            loop {
                let mut round_changed = false;
                for &b in &loop_blocks {
                    let mut guaranteed = guaranteed_blocks[b];
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut kept = Vec::with_capacity(body.len());
                    for i in body {
                        if let Op::Call(f, _) = self.insts[i as usize].op
                            && effects[f as usize] == Effect::Writes
                            && write_kind(&self.funcs[f as usize]) == WriteKind::All
                        {
                            guaranteed = false;
                        }
                        let dom_target = preheader.unwrap_or(entry_pred);
                        let is_mem_load = matches!(
                            &self.insts[i as usize].op,
                            Op::Call(f, _) if {
                                let nm = self.funcs[*f as usize].name.as_str();
                                let sn = nm.strip_prefix("dx.op.").unwrap_or(nm);
                                sn.starts_with("rawBufferLoad")
                                    || sn.starts_with("bufferLoad")
                                    || sn.starts_with("textureLoad")
                            }
                        );
                        let is_expensive =
                            matches!(self.insts[i as usize].op, Op::Call(..) | Op::Load(..));
                        // P2 fix: check projected live-in count (`loop_live_in + 1 <= 32`) before hoisting.
                        let is_cheap_alu = matches!(
                            self.insts[i as usize].op,
                            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..)
                        );
                        let load_live_ok = if restrained {
                            (!cliff || guaranteed) && loop_live_in + width(self, i) <= live_in_cap
                                && !(loop_inst_count >= 400 && is_cheap_alu)
                        } else {
                            !crate::emit::demand_sink_exit_loads_on()
                                || !is_mem_load
                                || loop_live_in < 32
                        };
                        let under_budget =
                            load_live_ok && (is_expensive || *hoisted_cheap < MAX_CHEAP_HOIST);
                        if under_budget
                            && self.can_hoist(
                                &effects,
                                &global_uni,
                                &raw_srv_handles,
                                fixed_every,
                                fixed_tex,
                                i,
                                guaranteed,
                                loop_has_no_writes,
                            )
                            && self.operands_invariant(
                                i,
                                &loops[idx].in_loop,
                                &def_block,
                                &tree.idom,
                                dom_target,
                            )
                        {
                            if !is_expensive {
                                *hoisted_cheap += 1;
                            }
                            if restrained || is_mem_load {
                                loop_live_in += width(self, i);
                            }
                            let ph = match preheader {
                                Some(ph) => ph,
                                None => {
                                    let ph = self.split_preheader(
                                        entry_pred,
                                        header,
                                        &mut tree,
                                        &mut loops,
                                        idx,
                                    );
                                    preheader = Some(ph);
                                    ph
                                }
                            };
                            self.blocks[ph].body.push(i);
                            def_block[i as usize] = ph;
                            round_changed = true;
                            any_changed = true;
                        } else {
                            kept.push(i);
                        }
                    }
                    self.blocks[b].body = kept;
                }
                if !round_changed {
                    break;
                }
            }
        }
        any_changed
    }

    /// [`FOLD`]: retypes `i32` block-entry PHIs that strictly carry float bit
    /// patterns directly to `f32` (#3883).
    fn retype_float_phis(&mut self) -> bool {
        let Some(i32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(32))
            .map(|i| Ty(i as u32))
        else {
            return false;
        };
        let Some(f32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Float)
            .map(|i| Ty(i as u32))
        else {
            return false;
        };

        let mut candidates: HashSet<u32> = HashSet::default();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if self.insts[p as usize].ty == i32t
                    && matches!(&self.insts[p as usize].op, Op::Phi(inc) if !inc.is_empty())
                {
                    candidates.insert(p);
                }
            }
        }
        if candidates.is_empty() {
            return false;
        }

        let mut non_phi_users: HashMap<u32, Vec<u32>> = HashMap::default();
        let mut phi_consumers: HashMap<u32, Vec<u32>> = HashMap::default();
        let mut bad_phi_term: HashSet<u32> = HashSet::default();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for &(v, _) in inc {
                        if let V::Inst(src) = v
                            && candidates.contains(&src)
                        {
                            phi_consumers.entry(src).or_default().push(p);
                        }
                    }
                }
            }
            for &id in &blk.body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v
                        && candidates.contains(&src)
                    {
                        non_phi_users.entry(src).or_default().push(id);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(src), _, _)) = blk.term
                && candidates.contains(&src)
            {
                bad_phi_term.insert(src);
            }
        }

        let is_bitcast_f32_to_i32 = |m: &Self, v: V| -> Option<V> {
            let V::Inst(src) = v else { return None };
            match m.insts[src as usize].op {
                Op::Cast(Cast::Bitcast, f_val) if m.type_of(f_val) == f32t => Some(f_val),
                _ => None,
            }
        };
        let is_bitcast_i32_to_f32 = |m: &Self, uid: u32, pid: u32| -> bool {
            matches!(
                m.insts[uid as usize].op,
                Op::Cast(Cast::Bitcast, V::Inst(src)) if src == pid && m.insts[uid as usize].ty == f32t
            )
        };

        candidates.retain(|&p| {
            !bad_phi_term.contains(&p)
                && non_phi_users
                    .get(&p)
                    .is_none_or(|us| us.iter().all(|&u| is_bitcast_i32_to_f32(self, u, p)))
        });

        let prune = |candidates: &mut HashSet<u32>| loop {
            let before = candidates.len();
            let snap = candidates.clone();
            candidates.retain(|&p| {
                let consumers_ok = phi_consumers
                    .get(&p)
                    .is_none_or(|qs| qs.iter().all(|q| snap.contains(q)));
                if !consumers_ok {
                    return false;
                }
                let Op::Phi(inc) = &self.insts[p as usize].op else {
                    return false;
                };
                inc.iter().all(|&(v, _)| match v {
                    V::Inst(src) => snap.contains(&src) || is_bitcast_f32_to_i32(self, v).is_some(),
                    V::Const(c) => match self.consts[c as usize].1 {
                        Const::Int(bits) => {
                            let b32 = bits as u32;
                            !((b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0)
                        }
                        Const::Undef => true,
                        _ => false,
                    },
                    _ => false,
                })
            });
            if candidates.len() == before {
                break;
            }
        };
        prune(&mut candidates);

        let mut reaches_bitcast: HashSet<u32> = candidates
            .iter()
            .copied()
            .filter(|p| !non_phi_users.get(p).is_none_or(Vec::is_empty))
            .collect();
        loop {
            let before = reaches_bitcast.len();
            for &p in &candidates {
                if !reaches_bitcast.contains(&p)
                    && phi_consumers
                        .get(&p)
                        .is_some_and(|qs| qs.iter().any(|q| reaches_bitcast.contains(q)))
                {
                    reaches_bitcast.insert(p);
                }
            }
            if reaches_bitcast.len() == before {
                break;
            }
        }
        candidates.retain(|p| reaches_bitcast.contains(p));
        prune(&mut candidates);
        if candidates.is_empty() {
            return false;
        }

        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        for &p in &candidates {
            if let Some(users) = non_phi_users.get(&p) {
                for &u in users {
                    repl[u as usize] = Some(V::Inst(p));
                }
            }
        }
        let mut new_phis: Vec<(u32, Vec<(V, usize)>)> = Vec::with_capacity(candidates.len());
        let mut cand_list: Vec<u32> = candidates.iter().copied().collect();
        cand_list.sort_unstable();
        for p in cand_list {
            let Op::Phi(inc) = self.insts[p as usize].op.clone() else {
                continue;
            };
            let mut next_inc = Vec::with_capacity(inc.len());
            for (v, pred_blk) in inc {
                let mapped = match v {
                    V::Inst(src) if candidates.contains(&src) => V::Inst(src),
                    V::Inst(src) => match self.insts[src as usize].op {
                        Op::Cast(Cast::Bitcast, f_val) => resolve(&repl, f_val),
                        _ => unreachable!(),
                    },
                    V::Const(c) => match self.consts[c as usize].1 {
                        Const::Int(bits) => self.f32(bits as u32),
                        Const::Undef => self.undef(f32t),
                        _ => unreachable!(),
                    },
                    _ => unreachable!(),
                };
                next_inc.push((mapped, pred_blk));
            }
            new_phis.push((p, next_inc));
        }
        for (p, next_inc) in new_phis {
            self.insts[p as usize].ty = f32t;
            self.insts[p as usize].op = Op::Phi(next_inc);
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&id| repl[id as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    pub(super) fn gather_guarded_stores(&mut self) -> bool {
        let n = self.blocks.len();
        let reached = self.reached();
        let effects = self.effects();
        let mut preds = vec![0usize; n];
        for b in (0..n).filter(|&b| reached[b]) {
            for &s in successors(self.blocks[b].term).iter() {
                preds[s] += 1;
            }
        }
        let mut changed = false;
        for a in (0..n).filter(|&a| reached[a]) {
            let Some(Term::CondBr(test, arm, join)) = self.blocks[a].term else { continue };
            let Some(Term::CondBr(again, next_arm, next_join)) = self.blocks[join].term else { continue };
            let apart = [a, arm, join, next_arm, next_join];
            if (0..4).any(|i| apart[i + 1..].contains(&apart[i])) || arm == 0 || next_arm == 0 {
                continue;
            }
            let alone = |m: &Self, b: usize, from: usize| {
                preds[b] == from && m.blocks[b].phis.is_empty()
            };
            if again != test
                || !alone(self, arm, 1)
                || !alone(self, join, 2)
                || !alone(self, next_arm, 1)
                || !matches!(self.blocks[arm].term, Some(Term::Br(to)) if to == join)
                || self.blocks[arm].body.is_empty()
                || !self.blocks[arm].body.iter().all(|&i| matches!(self.insts[i as usize].op, Op::Store(..) | Op::Gep(..)))
            {
                continue;
            }
            let computes = self.blocks[join].body.iter().all(|&i| match &self.insts[i as usize].op {
                Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) | Op::Gep(..) => true,
                Op::Call(f, _) => effects[*f as usize] == Effect::Pure,
                _ => false,
            });
            if !computes {
                continue;
            }
            let mut moved = std::mem::take(&mut self.blocks[arm].body);
            moved.append(&mut self.blocks[next_arm].body);
            self.blocks[next_arm].body = moved;
            self.blocks[a].term = Some(Term::Br(join));
            preds[arm] = 0;
            preds[join] = 1;
            changed = true;
        }
        changed
    }

    /// Simplifies the CFG in place (`CondBr(_, t, t)` -> `Br(t)`, single-pred
    /// chain coalescing, empty phi-free trampoline threading, #3758).
    fn simplify_cfg(&mut self) -> bool {
        let n = self.blocks.len();
        if n <= 1 {
            return false;
        }
        let mut reached = self.reached();
        let mut pred_count = vec![0usize; n];
        for b in 0..n {
            if !reached[b] {
                continue;
            }
            for &s in successors(self.blocks[b].term).iter() {
                pred_count[s] += 1;
            }
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut any_changed = false;
        let mut any_phi_replaced = false;

        loop {
            let mut round = false;

            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                    continue;
                };
                if t != f {
                    continue;
                }
                let mut can_fold = true;
                for &p in &self.blocks[t].phis {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        can_fold = false;
                        break;
                    };
                    let mut vals = incoming
                        .iter()
                        .filter(|&&(_, from)| from == b)
                        .map(|&(v, _)| resolve(&repl, v));
                    if let Some(first) = vals.next()
                        && !vals.all(|v| v == first)
                    {
                        can_fold = false;
                        break;
                    }
                }
                if !can_fold {
                    continue;
                }
                for &p in &self.blocks[t].phis {
                    if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                        let mut kept_one = false;
                        incoming.retain(|&(_, from)| {
                            if from == b {
                                if kept_one {
                                    return false;
                                }
                                kept_one = true;
                            }
                            true
                        });
                    }
                }
                self.blocks[b].term = Some(Term::Br(t));
                pred_count[t] -= 1;
                round = true;
                any_changed = true;
            }

            for a in 0..n {
                if !reached[a] {
                    continue;
                }
                while let Some(Term::Br(b)) = self.blocks[a].term {
                    if b == 0 || b == a || pred_count[b] != 1 {
                        break;
                    }
                    let mut phi_vals: Vec<(u32, V)> = Vec::new();
                    let mut ok = true;
                    for &p in &self.blocks[b].phis {
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            ok = false;
                            break;
                        };
                        let mut from_a = incoming
                            .iter()
                            .filter(|&&(_, from)| from == a)
                            .map(|&(v, _)| resolve(&repl, v));
                        let Some(first) = from_a.next() else {
                            ok = false;
                            break;
                        };
                        if !from_a.all(|v| v == first) {
                            ok = false;
                            break;
                        }
                        if let V::Inst(id) = first
                            && self.blocks[b].phis.contains(&id)
                        {
                            ok = false;
                            break;
                        }
                        phi_vals.push((p, first));
                    }
                    if !ok {
                        break;
                    }
                    for (p, v) in phi_vals {
                        repl[p as usize] = Some(v);
                        any_phi_replaced = true;
                    }
                    let b_body = std::mem::take(&mut self.blocks[b].body);
                    let b_term = self.blocks[b].term.take();
                    self.blocks[b].phis.clear();
                    self.blocks[a].body.extend(b_body);
                    self.blocks[a].term = b_term;
                    reached[b] = false;
                    pred_count[b] = 0;

                    let succs = successors(b_term);
                    for (idx, &s) in succs.iter().enumerate() {
                        if succs[..idx].contains(&s) {
                            continue;
                        }
                        for &q in &self.blocks[s].phis {
                            if let Op::Phi(incoming) = &mut self.insts[q as usize].op {
                                for (_, from) in incoming.iter_mut() {
                                    if *from == b {
                                        *from = a;
                                    }
                                }
                            }
                        }
                    }
                    round = true;
                    any_changed = true;
                }
            }

            for e in 1..n {
                if !reached[e] {
                    continue;
                }
                if !self.blocks[e].phis.is_empty() || !self.blocks[e].body.is_empty() {
                    continue;
                }
                let Some(Term::Br(t)) = self.blocks[e].term else {
                    continue;
                };
                if t == e || !self.blocks[t].phis.is_empty() {
                    continue;
                }
                for p in 0..n {
                    if !reached[p] || p == e {
                        continue;
                    }
                    match self.blocks[p].term {
                        Some(Term::Br(dst)) if dst == e => {
                            self.blocks[p].term = Some(Term::Br(t));
                            pred_count[e] -= 1;
                            pred_count[t] += 1;
                        }
                        Some(Term::CondBr(c, mut a, mut b)) if a == e || b == e => {
                            if a == e {
                                a = t;
                                pred_count[e] -= 1;
                                pred_count[t] += 1;
                            }
                            if b == e {
                                b = t;
                                pred_count[e] -= 1;
                                pred_count[t] += 1;
                            }
                            self.blocks[p].term = Some(Term::CondBr(c, a, b));
                        }
                        _ => {}
                    }
                }
                debug_assert_eq!(pred_count[e], 0);
                reached[e] = false;
                self.blocks[e].term = None;
                pred_count[t] -= 1;
                round = true;
                any_changed = true;
            }

            if !round {
                break;
            }
        }

        if any_phi_replaced {
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for (b, blk) in blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                }
            }
        }

        any_changed
    }

    fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
        loop {
            if b == a {
                return true;
            }
            let p = idom[b];
            if p == b || p == usize::MAX {
                return false;
            }
            b = p;
        }
    }

    /// True if `idx` can execute in the loop preheader without altering faults or
    /// wave/quad semantics (`in_header`: block unconditionally executes whenever
    /// the loop header runs).
    /// True if `v` is provably a clamped/constant heap descriptor index so
    /// speculating `createHandleFromHeap` stays in-bounds and fault-free.
    fn is_clamped_heap_index(&self, v: V) -> bool {
        if self.int_k(v).is_some() {
            return true;
        }
        let V::Inst(id) = v else {
            return false;
        };
        match &self.insts[id as usize].op {
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                (name == "dx.op.binary.i32"
                    && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 40)))
                    && args.get(2).is_some_and(|&lim| self.int_k(lim).is_some()))
                    || (name == "dx.op.waveReadLaneFirst.i32"
                        && args.get(1).is_some_and(|&src| self.is_clamped_heap_index(src)))
            }
            Op::Bin(Bin::Or | Bin::Add, a, b, _) => {
                (self.int_k(*b).is_some() && self.is_clamped_heap_index(*a))
                    || (self.int_k(*a).is_some() && self.is_clamped_heap_index(*b))
            }
            _ => false,
        }
    }

    fn is_hoistable_pure(
        &self,
        effects: &[Effect],
        global_uni: &[bool],
        idx: u32,
        in_header: bool,
    ) -> bool {
        if self.class(effects, idx) != Effect::Pure {
            return false;
        }
        let is_u = |v: V| match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(u) => global_uni[u as usize],
        };
        match &self.insts[idx as usize].op {
            Op::Bin(op, ..) => {
                in_header || !matches!(op, Bin::SDiv | Bin::UDiv | Bin::URem)
            }
            Op::Call(f, args) => {
                let name = self.func_name(*f);
                let short = name.strip_prefix("dx.op.").unwrap_or(name);
                if short.starts_with("deriv") {
                    return false;
                }
                if name == "dx.op.createHandleFromHeap" {
                    let non_uniform = args
                        .get(3)
                        .is_some_and(|&v| self.int_k(v) == Some((1, 1)));
                    if non_uniform {
                        return false;
                    }
                    let idx_uniform = args.get(1).is_some_and(|&v| is_u(v));
                    return idx_uniform
                        && (in_header || args.get(1).is_some_and(|&v| self.is_clamped_heap_index(v)));
                }
                if name == "dx.op.createHandleFromBinding" {
                    let non_uniform = args
                        .get(3)
                        .is_some_and(|&v| self.int_k(v) == Some((1, 1)));
                    if non_uniform || !args.get(2).is_none_or(|&v| is_u(v)) {
                        return false;
                    }
                }
                if self.is_host_table_read(idx) {
                    return in_header;
                }
                true
            }
            _ => true,
        }
    }

    fn operands_outside_loop(&self, def_block: &[usize], in_loop: &[bool], op: &Op) -> bool {
        let mut ok = true;
        for_each_operand(op, |v| {
            if let V::Inst(d) = v {
                let db = def_block[d as usize];
                if db == usize::MAX || in_loop[db] {
                    ok = false;
                }
            }
        });
        ok
    }

    /// [`REUSE`]: hoists pure loop-invariant instructions (handles, annotations,
    /// cbuffer/immutable-table loads, invariant address arithmetic) out of
    /// natural loops into their single unconditional preheader.
    fn hoist_loop_invariant(&mut self) -> bool {
        let n = self.blocks.len();
        if n == 0 {
            return false;
        }
        let tree = self.dominator_tree();
        let mut headers: HashMap<usize, Vec<usize>> = HashMap::default();
        for &h in &tree.order {
            for &p in &tree.preds[h] {
                if Self::dominates(&tree.idom, h, p) {
                    headers.entry(h).or_default().push(p);
                }
            }
        }
        if headers.is_empty() {
            return false;
        }
        let effects = self.effects();
        let global_uni = self.wave_uniform_set();
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for &id in &blk.body {
                def_block[id as usize] = b;
            }
        }
        let mut any_changed = false;
        // Innermost headers appear latest in reverse postorder; outer loops may
        // still inherit newly hoisted instructions, so iterate while progress holds.
        loop {
            let mut round_changed = false;
            for &h in tree.order.iter().rev() {
                let Some(tails) = headers.get(&h) else {
                    continue;
                };
                let preheader = tree.idom[h];
                if preheader == h
                    || preheader >= n
                    || !matches!(self.blocks[preheader].term, Some(Term::Br(t)) if t == h)
                {
                    continue;
                }
                let mut in_loop = vec![false; n];
                in_loop[h] = true;
                let mut work = Vec::new();
                for &t in tails {
                    if !in_loop[t] {
                        in_loop[t] = true;
                        work.push(t);
                    }
                }
                while let Some(b) = work.pop() {
                    for &p in &tree.preds[b] {
                        if p < n && !in_loop[p] {
                            in_loop[p] = true;
                            work.push(p);
                        }
                    }
                }
                if !tree.preds[h].iter().all(|&p| in_loop[p] || p == preheader) {
                    continue;
                }
                let loop_blocks: Vec<usize> = tree
                    .order
                    .iter()
                    .copied()
                    .filter(|&b| in_loop[b])
                    .collect();
                let mut hoisted = Vec::new();
                for &b in &loop_blocks {
                    let in_header = b == h;
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut keep = Vec::with_capacity(body.len());
                    for id in body {
                        if self.is_hoistable_pure(&effects, &global_uni, id, in_header)
                            && self.operands_outside_loop(&def_block, &in_loop, &self.insts[id as usize].op)
                        {
                            def_block[id as usize] = preheader;
                            hoisted.push(id);
                            round_changed = true;
                            any_changed = true;
                        } else {
                            keep.push(id);
                        }
                    }
                    self.blocks[b].body = keep;
                }
                if !hoisted.is_empty() {
                    self.blocks[preheader].body.extend(hoisted);
                }
            }
            if !round_changed {
                break;
            }
        }
        any_changed
    }

    fn emit_dx_op(
        &mut self,
        block: usize,
        suffix: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        args: &[V],
    ) -> V {
        let i32t = self.int(32);
        let mut params = Vec::with_capacity(args.len() + 1);
        params.push(i32t);
        for &a in args {
            params.push(self.type_of(a));
        }
        let fty = self.func_ty(ret, params);
        self.ptr(fty);
        let fn_v = self.function(&format!("dx.op.{suffix}"), fty, Some(attr), false);
        let mut call_args = Vec::with_capacity(args.len() + 1);
        call_args.push(self.i32(opcode));
        call_args.extend_from_slice(args);
        self.call(block, fn_v, call_args)
    }

    /// Computes which SSA values are guaranteed wave-uniform across all active lanes.
    fn wave_uniform_set(&self) -> Vec<bool> {
        self.wave_uniformity(Scope::plain(), Self::wave_uniform_set_from).1
    }

    fn wave_uniform_set_from(&self, unified: &UniformAnalysis) -> Vec<bool> {
        let mut uni = vec![false; self.insts.len()];
        let tree = (!self.blocks.is_empty()).then(|| self.dominator_tree());
        let mut def_block = vec![usize::MAX; self.insts.len()];
        let mut entry_before_discard = vec![false; self.insts.len()];
        let entry_has_no_preds = tree.as_ref().is_some_and(|t| t.preds[0].is_empty());
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            let mut saw_discard = false;
            for &id in &blk.body {
                def_block[id as usize] = b;
                if b == 0 && entry_has_no_preds && !saw_discard {
                    if let Op::Call(f, _) = &self.insts[id as usize].op
                        && self.funcs[*f as usize].name == "dx.op.discard"
                    {
                        saw_discard = true;
                    } else {
                        entry_before_discard[id as usize] = true;
                    }
                }
            }
        }
        let op_uniform = |id: u32, uni: &[bool]| -> bool {
            let is_u = |v: V| match v {
                V::Const(_) | V::Global(_) | V::Func(_) => true,
                V::Inst(i) => uni[i as usize],
            };
            match &self.insts[id as usize].op {
                Op::Bin(_, a, b, _) | Op::Cmp(_, a, b) => is_u(*a) && is_u(*b),
                Op::Cast(_, v) | Op::Extract(v, _) => is_u(*v),
                // Only addrspace 3 (LDS group-shared) loads/GEPs can be wave-uniform;
                // addrspace 0 (`alloca`) is thread-private and must NEVER be marked uniform.
                Op::Load(p) => {
                    matches!(self.types[self.type_of(*p).0 as usize], TypeDef::Ptr(_, 3))
                        && is_u(*p)
                }
                Op::Gep(_, p, idx) => {
                    matches!(self.types[self.type_of(*p).0 as usize], TypeDef::Ptr(_, 3))
                        && is_u(*p)
                        && idx.iter().all(|&i| is_u(i))
                }
                Op::Select(c, t, f) => {
                    (is_u(*t) && is_u(*f))
                        && (is_u(*c)
                            || self.wave_rlf_arg(*t) == Some(*f)
                            || self.wave_rlf_arg(*f) == Some(*t))
                }
                Op::Phi(incoming) => {
                    let Some(ref tree) = tree else {
                        return false;
                    };
                    let b = def_block[id as usize];
                    if b == usize::MAX || b == 0 || tree.idom[b] == usize::MAX {
                        return false;
                    }
                    if !incoming.iter().all(|&(v, _)| is_u(v)) {
                        return false;
                    }
                    let n_blocks = self.blocks.len();
                    let mut visited = vec![false; n_blocks];
                    let mut can_escape = vec![false; n_blocks];
                    let mut region = Vec::new();
                    let mut stack = Vec::new();
                    for &(_, pred) in incoming {
                        if pred >= n_blocks || tree.idom[pred] == usize::MAX {
                            return false;
                        }
                        let stop = if Self::dominates(&tree.idom, b, pred) {
                            b
                        } else {
                            tree.idom[b]
                        };
                        for &u in &region {
                            visited[u] = false;
                            can_escape[u] = false;
                        }
                        region.clear();
                        stack.clear();
                        stack.push(pred);
                        visited[pred] = true;
                        region.push(pred);
                        while let Some(x) = stack.pop() {
                            if x == stop {
                                continue;
                            }
                            if x == 0 {
                                return false;
                            }
                            for &p in &tree.preds[x] {
                                if !visited[p] {
                                    visited[p] = true;
                                    region.push(p);
                                    stack.push(p);
                                }
                            }
                        }
                        let mut changed_esc = true;
                        while changed_esc {
                            changed_esc = false;
                            for &u in &region {
                                if u == pred || u == stop || can_escape[u] {
                                    continue;
                                }
                                let escapes = successors(self.blocks[u].term).iter().any(|&s| {
                                    !visited[s]
                                        || (stop == b && s == stop)
                                        || (s != pred && s != stop && can_escape[s])
                                });
                                if escapes {
                                    can_escape[u] = true;
                                    changed_esc = true;
                                }
                            }
                        }
                        for &x in &region {
                            let Some(Term::CondBr(c, t, f)) = self.blocks[x].term else {
                                continue;
                            };
                            if is_u(c) {
                                continue;
                            }
                            if x == pred || x == stop {
                                return false;
                            }
                            if !visited[t]
                                || !visited[f]
                                || (stop == b && (t == stop || f == stop))
                                || can_escape[t]
                                || can_escape[f]
                            {
                                return false;
                            }
                        }
                    }
                    true
                }
                Op::Call(f, args) => {
                    let name = self.funcs[*f as usize].name.as_str();
                    let short = name.strip_prefix("dx.op.").unwrap_or(name);
                    if short.starts_with("groupId.") {
                        true
                    } else if short.starts_with("waveReadLaneFirst.") {
                        args.get(1).is_some_and(|&x| is_u(x))
                    } else if entry_before_discard[id as usize]
                        && (short.starts_with("waveActiveAllEqual.")
                            || short.starts_with("waveActiveOp.")
                            || short.starts_with("waveActiveBit.")
                            || short == "waveAnyTrue"
                            || short == "waveAllTrue"
                            || short == "waveActiveBallot")
                    {
                        true
                    } else if short == "createHandleFromBinding" {
                        args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0)))
                            && args.get(2).is_none_or(|&idx| is_u(idx))
                    } else if short.starts_with("cbufferLoadLegacy.") {
                        args.get(1).is_some_and(|&h| is_u(h))
                            && args.get(2).is_some_and(|&row| is_u(row))
                    } else if short == "createHandleFromHeap" {
                        args.get(1).is_some_and(|&idx| is_u(idx))
                    } else if short == "annotateHandle" {
                        args.get(1).is_some_and(|&h| is_u(h))
                    } else if short.starts_with("rawBufferLoad.") {
                        self.raw_srv_load(id).is_some()
                            && args.get(1).is_some_and(|&h| is_u(h))
                            && args.get(2).is_some_and(|&idx| is_u(idx))
                            && args.get(3).is_none_or(|&off| {
                                matches!(
                                    off,
                                    V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef)
                                ) || is_u(off)
                            })
                    } else if short.starts_with("unary.") {
                        args.first()
                            .and_then(|&op| self.int_k(op))
                            .is_some_and(|(_, code)| !matches!(code, 83..=86))
                            && args.iter().skip(1).all(|&a| is_u(a))
                    } else if short.starts_with("unaryBits.")
                        || short.starts_with("binary.")
                        || short.starts_with("binaryWithTwoOuts.")
                        || short.starts_with("tertiary.")
                        || short.starts_with("isSpecialFloat.")
                        || short.starts_with("dot")
                    {
                        args.iter().skip(1).all(|&a| is_u(a))
                    } else {
                        false
                    }
                }
                _ => false,
            }
        };
        for id in 0..self.insts.len() as u32 {
            if def_block[id as usize] != usize::MAX
                && matches!(
                    self.insts[id as usize].op,
                    Op::Bin(..)
                        | Op::Cmp(..)
                        | Op::Cast(..)
                        | Op::Extract(..)
                        | Op::Select(..)
                        | Op::Phi(..)
                        | Op::Call(..)
                )
                && (!unified.reached(V::Inst(id)) || unified.level(V::Inst(id)) <= Level::Wave)
            {
                uni[id as usize] = true;
            }
        }
        loop {
            let mut changed = false;
            for id in 0..self.insts.len() as u32 {
                if uni[id as usize] && !op_uniform(id, &uni) {
                    uni[id as usize] = false;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        #[cfg(test)]
        super::uniform_analysis::oracle::values(
            self,
            super::uniform_analysis::Scope::plain(),
            &[("wave_uniform_set", super::uniform_analysis::Level::Wave, uni.as_slice())],
        );
        uni
    }

    /// Eliminates `dx.op.waveReadLaneFirst.*(v)` when `v` is provably wave-uniform,
    /// and clears `nonUniformIndex` on `dx.op.createHandleFromHeap` when its index is
    /// provably wave-uniform. Wave-intrinsic uniformity is tracked strictly block-locally
    /// (and cleared on `dx.op.discard`) so uniformity inside a divergent loop cannot leak
    /// across loop exits.
    fn fold_uniform_wave_reads(&mut self) -> bool {
        let (unified, uni) = self.wave_uniformity(Scope::plain(), Self::wave_uniform_set_from);
        let admit = |local: &mut crate::det::HashSet<u32>, id: u32| {
            if !unified.reached(V::Inst(id)) || unified.defined_level(V::Inst(id)) <= Level::Wave {
                local.insert(id);
            }
        };
        // Keep `nonUniformIndex = true` on handles that feed `dx.op.getDimensions`
        // (directly or via `annotateHandle`) to prevent AMD `amdxc64.dll+0x861b9f` crashes.
        let mut keep_nu = vec![false; self.insts.len()];
        for blk in &self.blocks {
            for &id in &blk.body {
                let Some(inst) = self.insts.get(id as usize) else { continue };
                if let Op::Call(f, args) = &inst.op
                    && self.funcs.get(*f as usize).is_some_and(|func| func.name == "dx.op.getDimensions")
                    && let Some(&V::Inst(mut h)) = args.get(1)
                {
                    if let Some(slot) = keep_nu.get_mut(h as usize) {
                        *slot = true;
                    }
                    if let Some(h_inst) = self.insts.get(h as usize)
                        && let Op::Call(af, aargs) = &h_inst.op
                        && self.funcs.get(*af as usize).is_some_and(|func| func.name == "dx.op.annotateHandle")
                        && let Some(&V::Inst(inner)) = aargs.get(1)
                    {
                        h = inner;
                        if let Some(slot) = keep_nu.get_mut(h as usize) {
                            *slot = true;
                        }
                    }
                }
            }
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut clear_nu: Vec<usize> = Vec::new();
        let mut all_equal_ids: Vec<u32> = Vec::new();
        let mut substituted: Vec<u32> = Vec::new();
        let is_u = |v: V, local: &crate::det::HashSet<u32>| match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(u) => uni[u as usize] || local.contains(&u),
        };
        #[cfg(test)]
        let mut oracle_local: Vec<u32> = Vec::new();
        for blk in &self.blocks {
            let mut local_uni: crate::det::HashSet<u32> = crate::det::HashSet::default();
            for &id in &blk.body {
                match &self.insts[id as usize].op {
                    Op::Bin(_, a, b, _) | Op::Cmp(_, a, b) => {
                        if is_u(*a, &local_uni) && is_u(*b, &local_uni) {
                            admit(&mut local_uni, id);
                        }
                    }
                    Op::Cast(_, v) | Op::Extract(v, _) => {
                        if is_u(*v, &local_uni) {
                            admit(&mut local_uni, id);
                        }
                    }
                    Op::Load(p) => {
                        if matches!(self.types[self.type_of(*p).0 as usize], TypeDef::Ptr(_, 3))
                            && is_u(*p, &local_uni)
                        {
                            admit(&mut local_uni, id);
                        }
                    }
                    Op::Gep(_, p, idx) => {
                        if matches!(self.types[self.type_of(*p).0 as usize], TypeDef::Ptr(_, 3))
                            && is_u(*p, &local_uni)
                            && idx.iter().all(|&i| is_u(i, &local_uni))
                        {
                            admit(&mut local_uni, id);
                        }
                    }
                    Op::Select(c, t, f) => {
                        if is_u(*c, &local_uni) && is_u(*t, &local_uni) && is_u(*f, &local_uni) {
                            admit(&mut local_uni, id);
                        }
                    }
                    Op::Call(f, args) => {
                        let name = self.funcs[*f as usize].name.as_str();
                        let short = name.strip_prefix("dx.op.").unwrap_or(name);
                        if short == "discard" {
                            #[cfg(test)]
                            oracle_local.extend(local_uni.iter().copied());
                            local_uni.clear();
                        } else if ((name.starts_with("dx.op.waveReadLaneFirst.")
                            && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 118))))
                            || (name.starts_with("dx.op.waveReadLaneAt.")
                                && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 117))))
                            || (name == "dx.op.waveAnyTrue"
                                && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 113))))
                            || (name == "dx.op.waveAllTrue"
                                && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 114)))))
                            && let Some(&arg) = args.get(1)
                        {
                            if is_u(arg, &local_uni) {
                                repl[id as usize] = Some(arg);
                                substituted.push(id);
                            }
                            if !name.starts_with("dx.op.waveReadLaneAt.")
                                || args.get(2).is_some_and(|&lane| is_u(lane, &local_uni))
                                || is_u(arg, &local_uni)
                            {
                                admit(&mut local_uni, id);
                            }
                        } else if name.starts_with("dx.op.waveActiveAllEqual.")
                            && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 115)))
                        {
                            // Restrict folding to integer types so float NaN != NaN is preserved.
                            if let Some(&arg) = args.get(1)
                                && self.int_bits(self.type_of(arg)).is_some()
                                && is_u(arg, &local_uni)
                            {
                                all_equal_ids.push(id);
                            }
                            admit(&mut local_uni, id);
                        } else if name.starts_with("dx.op.waveActiveOp.")
                            && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 119)))
                        {
                            if let Some(&arg) = args.get(1)
                                && args
                                    .get(2)
                                    .is_some_and(|&kind| matches!(self.int_k(kind), Some((8, 2 | 3))))
                                && is_u(arg, &local_uni)
                            {
                                repl[id as usize] = Some(arg);
                                substituted.push(id);
                            }
                            admit(&mut local_uni, id);
                        } else if name.starts_with("dx.op.waveActiveBit.")
                            && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 120)))
                        {
                            if let Some(&arg) = args.get(1)
                                && args
                                    .get(2)
                                    .is_some_and(|&kind| matches!(self.int_k(kind), Some((8, 0 | 1))))
                                && is_u(arg, &local_uni)
                            {
                                repl[id as usize] = Some(arg);
                                substituted.push(id);
                            }
                            admit(&mut local_uni, id);
                        } else if name == "dx.op.createHandleFromHeap" {
                            if let Some(&idx) = args.get(1)
                                && is_u(idx, &local_uni)
                            {
                                if !keep_nu[id as usize]
                                    && args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 1)))
                                {
                                    clear_nu.push(id as usize);
                                }
                                admit(&mut local_uni, id);
                            }
                        } else if short == "waveActiveBallot" {
                            admit(&mut local_uni, id);
                        } else if short == "annotateHandle" {
                            if args.get(1).is_some_and(|&h| is_u(h, &local_uni)) {
                                admit(&mut local_uni, id);
                            }
                        } else if short.starts_with("cbufferLoadLegacy.") {
                            if args.get(1).is_some_and(|&h| is_u(h, &local_uni))
                                && args.get(2).is_some_and(|&row| is_u(row, &local_uni))
                            {
                                admit(&mut local_uni, id);
                            }
                        } else if short.starts_with("rawBufferLoad.") {
                            if self.raw_srv_load(id).is_some()
                                && args.get(1).is_some_and(|&h| is_u(h, &local_uni))
                                && args.get(2).is_some_and(|&idx| is_u(idx, &local_uni))
                                && args.get(3).is_none_or(|&off| {
                                    matches!(
                                        off,
                                        V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef)
                                    ) || is_u(off, &local_uni)
                                })
                            {
                                admit(&mut local_uni, id);
                            }
                        } else if short.starts_with("unary.") {
                            if args
                                .first()
                                .and_then(|&op| self.int_k(op))
                                .is_some_and(|(_, code)| !matches!(code, 83..=86))
                                && args.iter().skip(1).all(|&a| is_u(a, &local_uni))
                            {
                                admit(&mut local_uni, id);
                            }
                        } else if short.starts_with("unaryBits.")
                            || short.starts_with("binary.")
                            || short.starts_with("binaryWithTwoOuts.")
                            || short.starts_with("tertiary.")
                            || short.starts_with("isSpecialFloat.")
                            || short.starts_with("dot")
                        {
                            if args.iter().skip(1).all(|&a| is_u(a, &local_uni)) {
                                admit(&mut local_uni, id);
                            }
                        }
                    }
                    _ => {}
                }
            }
            #[cfg(test)]
            oracle_local.extend(local_uni.iter().copied());
        }
        #[cfg(test)]
        super::uniform_analysis::oracle::fold(self, &uni, &oracle_local);
        unified.keep_uniform_substitutions(&mut repl, &substituted);
        let mut any_repl = repl.iter().any(Option::is_some);
        if !all_equal_ids.is_empty() {
            let kt = self.bool(true);
            for id in all_equal_ids {
                repl[id as usize] = Some(kt);
            }
            any_repl = true;
        }
        if !any_repl && clear_nu.is_empty() {
            return false;
        }
        if !clear_nu.is_empty() {
            let f_false = self.bool(false);
            for id in clear_nu {
                if let Op::Call(_, ref mut args) = self.insts[id].op {
                    args[3] = f_false;
                }
            }
        }
        if any_repl {
            for inst in &mut self.insts {
                map_operands(&mut inst.op, |v| resolve(&repl, v));
            }
            for blk in &mut self.blocks {
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
        }
        true
    }

    fn wave_rlf_arg(&self, v: V) -> Option<V> {
        let V::Inst(id) = v else { return None };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return None;
        };
        if self.funcs[*f as usize]
            .name
            .starts_with("dx.op.waveReadLaneFirst.")
            && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 118)))
        {
            args.get(1).copied()
        } else {
            None
        }
    }

    /// Checks that `rlf_v`, after replacing `dx.op.waveReadLaneFirst(118, arg)`
    /// calls inside `hdr` with `arg`, is structurally equal to loop-invariant `inv_v`.
    fn strip_rlf_eq(&self, in_hdr: &[bool], rlf_v: V, inv_v: V, depth: u8) -> bool {
        if depth > 16 {
            return false;
        }
        if let Some(arg) = self.wave_rlf_arg(rlf_v) {
            return self.strip_rlf_eq(in_hdr, arg, inv_v, depth + 1);
        }
        if let V::Inst(ri) = rlf_v
            && let Op::Select(_, t, f) = &self.insts[ri as usize].op
            && (self.wave_rlf_arg(*t) == Some(*f) || self.wave_rlf_arg(*f) == Some(*t))
        {
            let inner = if self.wave_rlf_arg(*t) == Some(*f) {
                *f
            } else {
                *t
            };
            return self.strip_rlf_eq(in_hdr, inner, inv_v, depth + 1);
        }
        if let (Some(ka), Some(kb)) = (self.int_k(rlf_v), self.int_k(inv_v)) {
            return ka == kb;
        }
        if let V::Inst(ri) = rlf_v
            && !in_hdr[ri as usize]
        {
            return rlf_v == inv_v;
        }
        let (V::Inst(ri), V::Inst(ii)) = (rlf_v, inv_v) else {
            return rlf_v == inv_v;
        };
        if in_hdr[ii as usize] {
            return false;
        }
        match (&self.insts[ri as usize].op, &self.insts[ii as usize].op) {
            (Op::Cast(ca, xa), Op::Cast(cb, xb)) => {
                ca == cb && self.strip_rlf_eq(in_hdr, *xa, *xb, depth + 1)
            }
            (Op::Extract(xa, ia), Op::Extract(xb, ib)) => {
                ia == ib && self.strip_rlf_eq(in_hdr, *xa, *xb, depth + 1)
            }
            (Op::Bin(oa, la, ra, fa), Op::Bin(ob, lb, rb, fb)) if oa == ob && fa == fb => {
                let direct = self.strip_rlf_eq(in_hdr, *la, *lb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *rb, depth + 1);
                if direct {
                    return true;
                }
                matches!(
                    oa,
                    Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor
                ) && self.strip_rlf_eq(in_hdr, *la, *rb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *lb, depth + 1)
            }
            (Op::Cmp(pa, la, ra), Op::Cmp(pb, lb, rb)) if pa == pb => {
                let direct = self.strip_rlf_eq(in_hdr, *la, *lb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *rb, depth + 1);
                if direct {
                    return true;
                }
                matches!(
                    *pa,
                    pred::EQ | pred::NE | pred::OEQ | pred::ONE | pred::UEQ | pred::UNE
                ) && self.strip_rlf_eq(in_hdr, *la, *rb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *lb, depth + 1)
            }
            (Op::Select(ca, ta, fa), Op::Select(cb, tb, fb)) => {
                self.strip_rlf_eq(in_hdr, *ca, *cb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ta, *tb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *fa, *fb, depth + 1)
            }
            _ => false,
        }
    }

    fn flatten_bool_and(&self, v: V, out: &mut Vec<V>, depth: u8) {
        if depth < 16
            && let V::Inst(id) = v
            && let Op::Bin(Bin::And, a, b, _) = self.insts[id as usize].op
        {
            self.flatten_bool_and(a, out, depth + 1);
            self.flatten_bool_and(b, out, depth + 1);
            return;
        }
        out.push(v);
    }

    fn collect_negated_conjuncts(&self, v: V, out: &mut Vec<V>, depth: u8) -> bool {
        if depth > 16 {
            return false;
        }
        let V::Inst(id) = v else { return false };
        match self.insts[id as usize].op {
            Op::Bin(Bin::Xor, a, b, _) => {
                if self.int_k(b) == Some((1, 1)) {
                    self.flatten_bool_and(a, out, 0);
                    true
                } else if self.int_k(a) == Some((1, 1)) {
                    self.flatten_bool_and(b, out, 0);
                    true
                } else {
                    false
                }
            }
            Op::Select(cond, t, f) if self.int_k(f) == Some((1, 1)) => {
                self.flatten_bool_and(cond, out, 0);
                self.collect_negated_conjuncts(t, out, depth + 1)
            }
            Op::Select(cond, t, f) if self.int_k(t) == Some((1, 1)) => {
                let V::Inst(cid) = cond else { return false };
                let Op::Bin(Bin::Xor, a, b, _) = self.insts[cid as usize].op else {
                    return false;
                };
                if self.int_k(b) == Some((1, 1)) {
                    self.flatten_bool_and(a, out, 0);
                } else if self.int_k(a) == Some((1, 1)) {
                    self.flatten_bool_and(b, out, 0);
                } else {
                    return false;
                }
                self.collect_negated_conjuncts(f, out, depth + 1)
            }
            Op::Bin(Bin::Or, a, b, _) => {
                self.collect_negated_conjuncts(a, out, depth + 1)
                    && self.collect_negated_conjuncts(b, out, depth + 1)
            }
            _ => false,
        }
    }

    fn operand_use_counts(&self) -> Vec<u32> {
        let mut uses = vec![0u32; self.insts.len()];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term {
                uses[c as usize] += 1;
            }
        }
        uses
    }

    /// [`FOLD`]: collapses single-block `dx.op.waveReadLaneFirst` waterfall
    /// self-loops whose match payload is loop-invariant (pure ALU / reads) and
    /// whose match condition compares `waveReadLaneFirst`-scalarized tuple words
    /// against the lane's own pre-loop tuple over `>= 64` iterations.
    fn collapse_invariant_wave_waterfalls(&mut self) -> bool {
        let n_blocks = self.blocks.len();
        if n_blocks < 3 {
            return false;
        }
        let has_self_loop_header = self.blocks.iter().enumerate().skip(1).any(|(b, blk)| {
            !blk.phis.is_empty()
                && matches!(blk.term, Some(Term::CondBr(_, t, f)) if (t == b) != (f == b))
        });
        if !has_self_loop_header {
            return false;
        }
        let effects = self.effects();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &s in successors(blk.term).iter() {
                preds[s].push(b);
            }
        }
        let mut entry_uses: Option<Vec<u32>> = None;
        let mut global_uni: Option<Vec<bool>> = None;

        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut any = false;

        for hdr in 1..n_blocks {
            if preds[hdr].len() != 2 {
                continue;
            }
            let pre = if preds[hdr][0] == hdr && preds[hdr][1] != hdr {
                preds[hdr][1]
            } else if preds[hdr][1] == hdr && preds[hdr][0] != hdr {
                preds[hdr][0]
            } else {
                continue;
            };
            if !matches!(self.blocks[pre].term, Some(Term::Br(t)) if t == hdr) {
                continue;
            }
            let Some(Term::CondBr(cond_v, t_blk, f_blk)) = self.blocks[hdr].term else {
                continue;
            };
            let (cont_on_true, exit_b) = if t_blk == hdr && f_blk != hdr {
                (true, f_blk)
            } else if f_blk == hdr && t_blk != hdr {
                (false, t_blk)
            } else {
                continue;
            };
            if self.blocks[hdr].phis.is_empty() {
                continue;
            }

            // Ensure no writes or unsupported wave/quad ops inside `hdr`.
            let effects_ok = self.blocks[hdr].body.iter().all(|&id| {
                match self.class(&effects, id) {
                    Effect::Pure | Effect::Reads => true,
                    Effect::Lanes => self.wave_rlf_arg(V::Inst(id)).is_some(),
                    Effect::Writes => false,
                }
            });
            if !effects_ok {
                continue;
            }

            let mut in_hdr = vec![false; self.insts.len()];
            for &id in self.blocks[hdr]
                .phis
                .iter()
                .chain(&self.blocks[hdr].body)
            {
                in_hdr[id as usize] = true;
            }

            // Identify counter PHI (`i_phi = phi(0, i_phi + 1)`) and accumulator PHIs
            // (`acc = phi(init, select(match_cond, val_m, acc))`).
            let two_arm = |phi_id: u32| -> Option<(V, V)> {
                let Op::Phi(inc) = &self.insts[phi_id as usize].op else {
                    return None;
                };
                if inc.len() != 2 {
                    return None;
                }
                if inc[0].1 == pre && inc[1].1 == hdr {
                    Some((inc[0].0, inc[1].0))
                } else if inc[1].1 == pre && inc[0].1 == hdr {
                    Some((inc[1].0, inc[0].0))
                } else {
                    None
                }
            };

            let mut counter: Option<(u32, u32, u32)> = None;
            let mut acc_phis: Vec<(u32, u32)> = Vec::new();
            let mut match_cond: Option<V> = None;
            let mut phis_ok = true;
            for &phi_id in &self.blocks[hdr].phis {
                let Some((pre_v, back_v)) = two_arm(phi_id) else {
                    phis_ok = false;
                    break;
                };
                if let Some((w, 0)) = self.int_k(pre_v)
                    && let V::Inst(next_id) = back_v
                    && in_hdr[next_id as usize]
                    && let Op::Bin(Bin::Add, a, b, _) = self.insts[next_id as usize].op
                    && ((a == V::Inst(phi_id) && self.int_k(b) == Some((w, 1)))
                        || (b == V::Inst(phi_id) && self.int_k(a) == Some((w, 1))))
                {
                    if counter.is_some() {
                        phis_ok = false;
                        break;
                    }
                    counter = Some((phi_id, w, next_id));
                    continue;
                }
                let V::Inst(upd_id) = back_v else {
                    phis_ok = false;
                    break;
                };
                let Op::Select(sel_c, _, sel_f) = self.insts[upd_id as usize].op else {
                    phis_ok = false;
                    break;
                };
                if !in_hdr[upd_id as usize] || sel_f != V::Inst(phi_id) {
                    phis_ok = false;
                    break;
                }
                match match_cond {
                    None => match_cond = Some(sel_c),
                    Some(prev_c) if prev_c == sel_c => {}
                    Some(_) => {
                        phis_ok = false;
                        break;
                    }
                }
                acc_phis.push((phi_id, upd_id));
            }
            if !phis_ok {
                continue;
            }
            let Some((i_phi, cnt_w, i_next)) = counter else {
                continue;
            };
            if acc_phis.is_empty() != match_cond.is_none() {
                continue;
            }

            // Check either `cond_v == And(no_match, i_next < K)` (when looping on true)
            // or `cond_v == Or(match_cond, i_next >= K)` (when exiting on true), with `K >= 64`.
            let V::Inst(cond_id) = cond_v else {
                continue;
            };
            let is_bound = |v: V| -> bool {
                let V::Inst(id) = v else { return false };
                let Op::Cmp(p, x, y) = self.insts[id as usize].op else {
                    return false;
                };
                let next_v = V::Inst(i_next);
                if cont_on_true {
                    match (p, x == next_v, y == next_v) {
                        (pred::IULT, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IULE, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        (pred::IUGT, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IUGE, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        _ => false,
                    }
                } else {
                    match (p, x == next_v, y == next_v) {
                        (pred::IUGE, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IUGT, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        (pred::IULE, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IULT, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        _ => false,
                    }
                }
            };
            let mut conjs = Vec::new();
            let mut branch_ok = false;
            match self.insts[cond_id as usize].op {
                Op::Bin(Bin::And, ca, cb, _) if cont_on_true => {
                    let no_match = if is_bound(cb) {
                        Some(ca)
                    } else if is_bound(ca) {
                        Some(cb)
                    } else {
                        None
                    };
                    if let (Some(no_match), Some(mc)) = (no_match, match_cond) {
                        self.flatten_bool_and(mc, &mut conjs, 0);
                        let mut neg_conjs = Vec::new();
                        if self.collect_negated_conjuncts(no_match, &mut neg_conjs, 0)
                            && conjs.len() == neg_conjs.len()
                            && conjs.iter().all(|c| neg_conjs.contains(c))
                            && neg_conjs.iter().all(|c| conjs.contains(c))
                        {
                            branch_ok = true;
                        }
                    }
                }
                Op::Bin(Bin::Or, ca, cb, _) if !cont_on_true => {
                    let pos_match = if is_bound(cb) {
                        Some(ca)
                    } else if is_bound(ca) {
                        Some(cb)
                    } else {
                        None
                    };
                    if let Some(pm) = pos_match {
                        self.flatten_bool_and(pm, &mut conjs, 0);
                        if let Some(mc) = match_cond {
                            let mut mc_conjs = Vec::new();
                            self.flatten_bool_and(mc, &mut mc_conjs, 0);
                            branch_ok = conjs.len() == mc_conjs.len()
                                && conjs.iter().all(|c| mc_conjs.contains(c))
                                && mc_conjs.iter().all(|c| conjs.contains(c));
                        } else {
                            branch_ok = !conjs.is_empty();
                        }
                    }
                }
                _ => {}
            }
            if !branch_ok {
                continue;
            }

            // Every conjunct in `match_cond` must compare a `waveReadLaneFirst`
            // expression against the matching pre-loop expression, ensuring the
            // first active lane matches on every iteration and every active
            // lane exits within <= 64 <= K iterations.
            let conjuncts_ok = conjs.iter().all(|&c| {
                let V::Inst(cid) = c else { return false };
                let Op::Cmp(pred::EQ, lhs, rhs) = self.insts[cid as usize].op else {
                    return false;
                };
                let inv_lhs = !matches!(lhs, V::Inst(i) if in_hdr[i as usize]);
                let inv_rhs = !matches!(rhs, V::Inst(i) if in_hdr[i as usize]);
                (inv_rhs && self.strip_rlf_eq(&in_hdr, lhs, rhs, 0))
                    || (inv_lhs && self.strip_rlf_eq(&in_hdr, rhs, lhs, 0))
            });
            if !conjuncts_ok {
                continue;
            }

            // Counter and accumulator PHIs must stay internal to `hdr`:
            // `i_phi` used only by `i_next`, `acc_m` used only by `upd_m`.
            let uses = entry_uses.get_or_insert_with(|| self.operand_use_counts());
            if uses[i_phi as usize] != 1 || acc_phis.iter().any(|&(acc, _)| uses[acc as usize] != 1)
            {
                continue;
            }

            // Collect all instructions inside `hdr` that may be observed outside
            // `hdr`: all `val_m`s of accumulator selects plus any `hdr.body`
            // instruction other than `upd_m`s used outside `hdr`.
            let mut is_upd = vec![false; self.insts.len()];
            let mut roots = Vec::new();
            for &(_, upd_id) in &acc_phis {
                is_upd[upd_id as usize] = true;
                let Op::Select(_, val_m, _) = self.insts[upd_id as usize].op else {
                    unreachable!();
                };
                roots.push(val_m);
            }
            let mut ext_uses = vec![0u32; self.insts.len()];
            for &id in self.blocks[hdr]
                .phis
                .iter()
                .chain(&self.blocks[hdr].body)
            {
                ext_uses[id as usize] = uses[id as usize];
            }
            for &id in self.blocks[hdr]
                .phis
                .iter()
                .chain(&self.blocks[hdr].body)
            {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && in_hdr[u as usize]
                    {
                        ext_uses[u as usize] -= 1;
                    }
                });
            }
            if let Term::CondBr(V::Inst(c), _, _) = self.blocks[hdr].term.unwrap()
                && in_hdr[c as usize]
            {
                ext_uses[c as usize] -= 1;
            }
            if ext_uses[i_phi as usize] != 0
                || ext_uses[i_next as usize] != 0
                || acc_phis
                    .iter()
                    .any(|&(acc, _)| ext_uses[acc as usize] != 0)
            {
                continue;
            }
            for &id in &self.blocks[hdr].body {
                if !is_upd[id as usize] && ext_uses[id as usize] > 0 {
                    roots.push(V::Inst(id));
                }
            }

            // Traverse operands inside `hdr` backwards from `roots`: none may
            // depend on any PHI of `hdr` or on any `Effect::Writes`/`Lanes`.
            let mut hoist_mark = vec![false; self.insts.len()];
            let mut stack = roots;
            let mut payload_ok = true;
            while let Some(v) = stack.pop() {
                let V::Inst(id) = v else { continue };
                if !in_hdr[id as usize] || hoist_mark[id as usize] {
                    continue;
                }
                let divergent_uniform_handle = matches!(
                    &self.insts[id as usize].op,
                    Op::Call(f, args)
                        if self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                            && args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0)))
                            && !args.get(1).is_some_and(|&idx| match idx {
                                V::Const(_) | V::Global(_) | V::Func(_) => true,
                                V::Inst(u) => {
                                    global_uni.get_or_insert_with(|| self.wave_uniform_set())[u as usize]
                                }
                            })
                );
                if matches!(self.insts[id as usize].op, Op::Phi(..))
                    || is_upd[id as usize]
                    || matches!(
                        self.class(&effects, id),
                        Effect::Lanes | Effect::Writes
                    )
                    || divergent_uniform_handle
                {
                    payload_ok = false;
                    break;
                }
                hoist_mark[id as usize] = true;
                for_each_operand(&self.insts[id as usize].op, |op| stack.push(op));
            }
            if !payload_ok {
                continue;
            }

            // Hoist payload instructions into `pre` in dependency order.
            let hoisted: Vec<u32> = self.blocks[hdr]
                .body
                .iter()
                .copied()
                .filter(|&id| hoist_mark[id as usize])
                .collect();
            self.blocks[pre].body.extend(hoisted);
            for &(_, upd_id) in &acc_phis {
                let Op::Select(_, val_m, _) = self.insts[upd_id as usize].op else {
                    unreachable!();
                };
                repl[upd_id as usize] = Some(val_m);
            }

            self.blocks[pre].term = Some(Term::Br(exit_b));
            for &phi_id in &self.blocks[exit_b].phis {
                if let Op::Phi(inc) = &mut self.insts[phi_id as usize].op {
                    for (_, b) in inc.iter_mut() {
                        if *b == hdr {
                            *b = pre;
                        }
                    }
                }
            }
            self.blocks[hdr].phis.clear();
            self.blocks[hdr].body.clear();
            self.blocks[hdr].term = Some(Term::Ret);
            preds[hdr].clear();
            preds[exit_b].retain(|&p| p != hdr);
            preds[exit_b].push(pre);
            global_uni = None;
            any = true;
        }

        if !any {
            return false;
        }
        for inst in &mut self.insts {
            map_operands(&mut inst.op, |v| resolve(&repl, v));
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        true
    }
    /// (`[start, start + len)` covering `tid`) into a 32-lane wave-cooperative scan.
    fn rewrite_interval_scan_loops(&mut self) -> bool {
        if self.blocks.len() < 5
            || !self
                .funcs
                .iter()
                .any(|f| f.name.starts_with("dx.op.rawBufferLoad."))
        {
            return false;
        }
        let uni = std::cell::OnceCell::new();
        let is_u = |v: V| match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(i) => uni.get_or_init(|| self.wave_uniform_set())[i as usize],
        };
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut uses = vec![0u32; self.insts.len()];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term {
                uses[c as usize] += 1;
            }
        }

        let match_add_one = |insts: &[Inst], v: V| -> Option<u32> {
            let V::Inst(id) = v else { return None };
            let Op::Bin(Bin::Add, a, b, _) = insts[id as usize].op else {
                return None;
            };
            if self.int_k(b) == Some((32, 1))
                && let V::Inst(p) = a
            {
                Some(p)
            } else if self.int_k(a) == Some((32, 1))
                && let V::Inst(p) = b
            {
                Some(p)
            } else {
                None
            }
        };

        let match_exit_cmp = |insts: &[Inst], v: V| -> Option<(u32, V)> {
            let V::Inst(id) = v else { return None };
            let Op::Cmp(pred, a, b) = insts[id as usize].op else {
                return None;
            };
            match pred {
                pred::IUGE => Some((match_add_one(insts, a)?, b)),
                pred::IULE => Some((match_add_one(insts, b)?, a)),
                _ => None,
            }
        };

        let match_bound_cmp = |insts: &[Inst], v: V| -> Option<(bool, V, V)> {
            // Returns (is_lower_bound_le, bound_val, tid)
            let V::Inst(id) = v else { return None };
            let Op::Cmp(pred, a, b) = insts[id as usize].op else {
                return None;
            };
            match pred {
                pred::IULE => Some((true, a, b)),
                pred::IUGE => Some((true, b, a)),
                pred::IUGT => Some((false, a, b)),
                pred::IULT => Some((false, b, a)),
                _ => None,
            }
        };

        struct Match {
            pre_blk: usize,
            hdr: usize,
            latch_blk: usize,
            found_blk: usize,
            miss_blk: usize,
            join_blk: usize,
            res_phi: u32,
            handle: V,
            base: V,
            count: V,
            cap: Option<u32>,
            tid: V,
        }

        let mut matches = Vec::new();
        for hdr in 0..n {
            if tree.preds.get(hdr).is_none_or(|p| p.len() != 2) {
                continue;
            }
            let Some(Term::CondBr(V::Inst(hit_id), found_blk, latch_blk)) = self.blocks[hdr].term
            else {
                continue;
            };
            if found_blk >= n
                || latch_blk >= n
                || found_blk == hdr
                || latch_blk == hdr
                || found_blk == latch_blk
                || tree.preds[latch_blk] != [hdr]
                || tree.preds[found_blk] != [hdr]
            {
                continue;
            }
            let Some(Term::CondBr(V::Inst(exit_id), miss_blk, back)) =
                self.blocks[latch_blk].term
            else {
                continue;
            };
            if back != hdr || miss_blk >= n || tree.preds[miss_blk] != [latch_blk] {
                continue;
            }
            if !self.blocks[found_blk].body.is_empty() || !self.blocks[miss_blk].body.is_empty() {
                continue;
            }
            let (Some(Term::Br(j1)), Some(Term::Br(j2))) =
                (self.blocks[found_blk].term, self.blocks[miss_blk].term)
            else {
                continue;
            };
            if j1 != j2 || j1 >= n || tree.preds[j1] != [found_blk, miss_blk] && tree.preds[j1] != [miss_blk, found_blk] {
                continue;
            }
            let join_blk = j1;
            if self.blocks[join_blk].phis.len() != 1 {
                continue;
            }
            let res_phi = self.blocks[join_blk].phis[0];
            let Op::Phi(ref join_inc) = self.insts[res_phi as usize].op else {
                continue;
            };
            let mut found_v = None;
            let mut miss_is_neg1 = false;
            for &(v, b) in join_inc {
                if b == found_blk {
                    found_v = Some(v);
                } else if b == miss_blk {
                    miss_is_neg1 = self.int_k(v) == Some((32, 0xffff_ffff));
                }
            }
            let Some(V::Inst(match_id)) = found_v else {
                continue;
            };
            if !miss_is_neg1 {
                continue;
            }
            let pre_blk = if tree.preds[hdr][0] == latch_blk {
                tree.preds[hdr][1]
            } else {
                tree.preds[hdr][0]
            };
            if !matches!(self.blocks[pre_blk].term, Some(Term::Br(b)) if b == hdr) {
                continue;
            }

            // Match `match_id = add(idx_phi, base)`.
            let Op::Bin(Bin::Add, ma, mb, _) = self.insts[match_id as usize].op else {
                continue;
            };
            let is_zero_inc_phi = |p: u32| -> bool {
                if !self.blocks[hdr].phis.contains(&p) {
                    return false;
                }
                let Op::Phi(ref inc) = self.insts[p as usize].op else {
                    return false;
                };
                let mut z = false;
                let mut s = false;
                for &(v, b) in inc {
                    if b == pre_blk && self.int_k(v) == Some((32, 0)) {
                        z = true;
                    } else if b == latch_blk && match_add_one(&self.insts, v) == Some(p) {
                        s = true;
                    }
                }
                z && s
            };
            let (idx_phi, base) = if let V::Inst(pa) = ma
                && is_zero_inc_phi(pa)
            {
                (pa, mb)
            } else if let V::Inst(pb) = mb
                && is_zero_inc_phi(pb)
            {
                (pb, ma)
            } else {
                continue;
            };

            // Verify exit condition bounds (`idx_phi + 1 >= count` and optional `k_phi + 1 >= 4096`).
            let mut exit_terms = Vec::new();
            match &self.insts[exit_id as usize].op {
                Op::Bin(Bin::Or, ea, eb, _) => {
                    if let Some(t) = match_exit_cmp(&self.insts, *ea) {
                        exit_terms.push(t);
                    }
                    if let Some(t) = match_exit_cmp(&self.insts, *eb) {
                        exit_terms.push(t);
                    }
                }
                _ => {
                    if let Some(t) = match_exit_cmp(&self.insts, V::Inst(exit_id)) {
                        exit_terms.push(t);
                    }
                }
            }
            let Some(&(_, count)) = exit_terms
                .iter()
                .find(|&&(p, lim)| p == idx_phi && self.int_k(lim).is_none())
            else {
                continue;
            };
            let cap = if exit_terms.len() == 2 {
                let other = exit_terms
                    .iter()
                    .find(|&&(p, lim)| is_zero_inc_phi(p) && self.int_k(lim).is_some());
                let Some(&(_, lim)) = other else { continue };
                let Some((32, cap_v)) = self.int_k(lim) else {
                    continue;
                };
                Some(cap_v as u32)
            } else if exit_terms.len() == 1 {
                None
            } else {
                continue;
            };

            // Match `hit_id = and(ule(start, tid), ugt(add(start, len), tid))`
            let Op::Bin(Bin::And, hc1, hc2, _) = self.insts[hit_id as usize].op else {
                continue;
            };
            let Some((b1_le, v1, tid1)) = match_bound_cmp(&self.insts, hc1) else {
                continue;
            };
            let Some((b2_le, v2, tid2)) = match_bound_cmp(&self.insts, hc2) else {
                continue;
            };
            if tid1 != tid2 || b1_le == b2_le {
                continue;
            }
            let tid = tid1;
            let (start_v, end_v) = if b1_le { (v1, v2) } else { (v2, v1) };
            let (V::Inst(start_cast), V::Inst(end_add)) = (start_v, end_v) else {
                continue;
            };
            let Op::Bin(Bin::Add, ea, eb, _) = self.insts[end_add as usize].op else {
                continue;
            };
            let len_v = if ea == start_v {
                eb
            } else if eb == start_v {
                ea
            } else {
                continue;
            };
            let V::Inst(len_cast) = len_v else { continue };
            let (Op::Cast(Cast::Bitcast, f_start), Op::Cast(Cast::Bitcast, f_len)) = (
                self.insts[start_cast as usize].op.clone(),
                self.insts[len_cast as usize].op.clone(),
            ) else {
                continue;
            };
            let (V::Inst(ex0), V::Inst(ex1)) = (f_start, f_len) else {
                continue;
            };
            let (Op::Extract(raw0, 0), Op::Extract(raw1, 1)) = (
                self.insts[ex0 as usize].op.clone(),
                self.insts[ex1 as usize].op.clone(),
            ) else {
                continue;
            };
            if raw0 != raw1 {
                continue;
            }
            let V::Inst(raw_id) = raw0 else { continue };
            let Op::Call(raw_f, ref raw_args) = self.insts[raw_id as usize].op else {
                continue;
            };
            if !self.funcs[raw_f as usize]
                .name
                .starts_with("dx.op.rawBufferLoad.")
                || raw_args.len() < 6
                || self.int_k(raw_args[4]) != Some((8, 3))
            {
                continue;
            }
            let handle = raw_args[1];
            let byte_off = raw_args[2];
            let V::Inst(off_add) = byte_off else {
                continue;
            };
            let Op::Bin(Bin::Add, oa, ob, _) = self.insts[off_add as usize].op else {
                continue;
            };
            let mul_v = if self.int_k(ob) == Some((32, 64)) {
                oa
            } else if self.int_k(oa) == Some((32, 64)) {
                ob
            } else {
                continue;
            };
            let V::Inst(mul_id) = mul_v else { continue };
            let Op::Bin(Bin::Mul, ma2, mb2, _) = self.insts[mul_id as usize].op else {
                continue;
            };
            let mul_ok = (ma2 == V::Inst(match_id) && self.int_k(mb2) == Some((32, 176)))
                || (mb2 == V::Inst(match_id) && self.int_k(ma2) == Some((32, 176)));
            if !mul_ok {
                continue;
            }

            // Soundness: `handle`, `base`, and `count` must be wave-uniform and outside the loop;
            // `pre_blk` must be reached by all lanes in the wave (no divergent skip around it);
            // no value inside `{hdr, latch_blk}` except `match_id` in `res_phi` may escape.
            if !is_u(handle) || !is_u(base) || !is_u(count) {
                continue;
            }
            let pre_uniform = {
                let mut ok = pre_blk == 0 || tree.idom[pre_blk] != usize::MAX;
                if ok && pre_blk != 0 {
                    let mut visited = vec![false; n];
                    let mut region = Vec::new();
                    let mut stack = vec![pre_blk];
                    visited[pre_blk] = true;
                    region.push(pre_blk);
                    while let Some(x) = stack.pop() {
                        if x == 0 {
                            continue;
                        }
                        for &p in &tree.preds[x] {
                            if !visited[p] {
                                visited[p] = true;
                                region.push(p);
                                stack.push(p);
                            }
                        }
                    }
                    if !visited[0] {
                        ok = false;
                    } else {
                        let mut can_escape = vec![false; n];
                        let mut changed_esc = true;
                        while changed_esc {
                            changed_esc = false;
                            for &u in &region {
                                if u == pre_blk || can_escape[u] {
                                    continue;
                                }
                                let escapes = successors(self.blocks[u].term).iter().any(|&s| {
                                    !visited[s] || (s != pre_blk && can_escape[s])
                                });
                                if escapes {
                                    can_escape[u] = true;
                                    changed_esc = true;
                                }
                            }
                        }
                        for &x in &region {
                            if x == pre_blk {
                                continue;
                            }
                            if let Some(Term::CondBr(c, t, f)) = self.blocks[x].term
                                && !is_u(c)
                                && (!visited[t] || !visited[f] || can_escape[t] || can_escape[f])
                            {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                ok
            };
            if !pre_uniform {
                continue;
            }
            let in_loop = |v: V| -> bool {
                let V::Inst(i) = v else { return false };
                self.blocks[hdr].phis.contains(&i)
                    || self.blocks[hdr].body.contains(&i)
                    || self.blocks[latch_blk].body.contains(&i)
            };
            if in_loop(handle) || in_loop(base) || in_loop(count) || in_loop(tid) {
                continue;
            }
            let mut internal_uses = vec![0u32; self.insts.len()];
            for b in [hdr, latch_blk] {
                for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            internal_uses[u as usize] += 1;
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(c), _, _)) = self.blocks[b].term {
                    internal_uses[c as usize] += 1;
                }
            }
            let mut leaks = false;
            for b in [hdr, latch_blk] {
                for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    let allowed_extra = u32::from(id == match_id);
                    if uses[id as usize] > internal_uses[id as usize] + allowed_extra {
                        leaks = true;
                        break;
                    }
                }
                if leaks {
                    break;
                }
            }
            if leaks {
                continue;
            }
            matches.push(Match {
                pre_blk,
                hdr,
                latch_blk,
                found_blk,
                miss_blk,
                join_blk,
                res_phi,
                handle,
                base,
                count,
                cap,
                tid,
            });
        }

        if matches.is_empty() {
            return false;
        }

        let i32t = self.int(32);
        let i1t = self.int(1);
        let i8t = self.int(8);
        let fouri32 = self.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let f32t = self.float();
        let ret_load_ty = self.named_struct(
            "dx.types.ResRet.f32",
            vec![f32t, f32t, f32t, f32t, i32t],
        );

        for m in matches {
            let k0 = self.i32(0);
            let k1 = self.i32(1);
            let k32 = self.i32(32);
            let k64 = self.i32(64);
            let k176 = self.i32(176);
            let kneg1 = self.i32((-1i32) as u32);
            let u32_undef = self.undef(i32t);
            let mask3 = self.i8(3);
            let align4 = self.i32(4);

            // In `pre_blk`: compute `eff_limit`, `lane`, `lo_tid`, `hi_tid`.
            let eff_limit = if let Some(cap_v) = m.cap {
                let kcap = self.i32(cap_v);
                self.emit_dx_op(m.pre_blk, "binary.i32", Attr::ReadNone, i32t, 40, &[m.count, kcap])
            } else {
                m.count
            };
            let has_items = self.cmp(m.pre_blk, pred::NE, eff_limit, k0);
            let lane = self.emit_dx_op(m.pre_blk, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
            let op_min = self.k(i8t, 8, 2);
            let op_max = self.k(i8t, 8, 3);
            let op_unsigned = self.k(i8t, 8, 1);
            let lo_tid = self.emit_dx_op(
                m.pre_blk,
                "waveActiveOp.i32",
                Attr::NoUnwind,
                i32t,
                119,
                &[m.tid, op_min, op_unsigned],
            );
            let hi_tid = self.emit_dx_op(
                m.pre_blk,
                "waveActiveOp.i32",
                Attr::NoUnwind,
                i32t,
                119,
                &[m.tid, op_max, op_unsigned],
            );

            let coop_hdr = self.new_block();
            let coop_inner = self.new_block();
            let coop_inner_latch = self.new_block();
            let coop_next = self.new_block();
            let coop_exit = self.new_block();

            self.terminate(m.pre_blk, Term::CondBr(has_items, coop_hdr, m.join_blk));

            // `coop_hdr`
            let iter_k = self.phi(coop_hdr, i32t);
            let cur_match = self.phi(coop_hdr, i32t);
            let my_i = self.bin(coop_hdr, Bin::Add, iter_k, lane);
            let in_range = self.cmp(coop_hdr, pred::IULT, my_i, eff_limit);
            let safe_i = self.select(coop_hdr, in_range, my_i, k0);
            let safe_idx = self.bin(coop_hdr, Bin::Add, safe_i, m.base);
            let scaled = self.bin(coop_hdr, Bin::Mul, safe_idx, k176);
            let addr = self.bin(coop_hdr, Bin::Add, scaled, k64);
            let raw = self.emit_dx_op(
                coop_hdr,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                ret_load_ty,
                139,
                &[m.handle, addr, u32_undef, mask3, align4],
            );
            let f_s = self.extract(coop_hdr, raw, 0);
            let start = self.cast(coop_hdr, Cast::Bitcast, f_s, i32t);
            let f_l = self.extract(coop_hdr, raw, 1);
            let len = self.cast(coop_hdr, Cast::Bitcast, f_l, i32t);
            let end = self.bin(coop_hdr, Bin::Add, start, len);
            let hit_lo = self.cmp(coop_hdr, pred::IULE, start, hi_tid);
            let hit_hi = self.cmp(coop_hdr, pred::IUGT, end, lo_tid);
            let hit_nonempty = self.cmp(coop_hdr, pred::NE, len, k0);
            let hit_both = self.bin(coop_hdr, Bin::And, hit_lo, hit_hi);
            let hit_ne_both = self.bin(coop_hdr, Bin::And, hit_nonempty, hit_both);
            let hit_wave = self.bin(coop_hdr, Bin::And, in_range, hit_ne_both);
            let ballot = self.emit_dx_op(
                coop_hdr,
                "waveActiveBallot",
                Attr::NoUnwind,
                fouri32,
                116,
                &[hit_wave],
            );
            let init_mask = self.extract(coop_hdr, ballot, 0);
            let any_hit = self.cmp(coop_hdr, pred::NE, init_mask, k0);
            self.terminate(coop_hdr, Term::CondBr(any_hit, coop_inner, coop_next));

            // `coop_inner`
            let cur_mask = self.phi(coop_inner, i32t);
            let in_match = self.phi(coop_inner, i32t);
            let b = self.emit_dx_op(coop_inner, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[cur_mask]);
            let s = self.emit_dx_op(
                coop_inner,
                "waveReadLaneAt.i32",
                Attr::NoUnwind,
                i32t,
                117,
                &[start, b],
            );
            let e = self.emit_dx_op(
                coop_inner,
                "waveReadLaneAt.i32",
                Attr::NoUnwind,
                i32t,
                117,
                &[end, b],
            );
            let unmatched = self.cmp(coop_inner, pred::EQ, in_match, kneg1);
            let ge_s = self.cmp(coop_inner, pred::IULE, s, m.tid);
            let lt_e = self.cmp(coop_inner, pred::IUGT, e, m.tid);
            let in_span = self.bin(coop_inner, Bin::And, ge_s, lt_e);
            let hit_me = self.bin(coop_inner, Bin::And, unmatched, in_span);
            let base_k = self.bin(coop_inner, Bin::Add, iter_k, m.base);
            let cand_idx = self.bin(coop_inner, Bin::Add, base_k, b);
            let upd_match = self.select(coop_inner, hit_me, cand_idx, in_match);
            let bit = self.bin(coop_inner, Bin::Shl, k1, b);
            let rem_mask = self.bin(coop_inner, Bin::Xor, cur_mask, bit);
            self.terminate(coop_inner, Term::Br(coop_inner_latch));

            // `coop_inner_latch`
            let have_bits = self.cmp(coop_inner_latch, pred::NE, rem_mask, k0);
            let still_need = self.cmp(coop_inner_latch, pred::EQ, upd_match, kneg1);
            let any_need = self.emit_dx_op(
                coop_inner_latch,
                "waveAnyTrue",
                Attr::NoUnwind,
                i1t,
                113,
                &[still_need],
            );
            let keep_inner = self.bin(coop_inner_latch, Bin::And, have_bits, any_need);
            self.terminate(coop_inner_latch, Term::CondBr(keep_inner, coop_inner, coop_next));

            // `coop_next`
            let next_match_outer = self.phi(coop_next, i32t);
            let next_k = self.bin(coop_next, Bin::Add, iter_k, k32);
            let more_items = self.cmp(coop_next, pred::IULT, next_k, eff_limit);
            let outer_need = self.cmp(coop_next, pred::EQ, next_match_outer, kneg1);
            let outer_any_need = self.emit_dx_op(
                coop_next,
                "waveAnyTrue",
                Attr::NoUnwind,
                i1t,
                113,
                &[outer_need],
            );
            let keep_outer = self.bin(coop_next, Bin::And, more_items, outer_any_need);
            self.terminate(coop_next, Term::CondBr(keep_outer, coop_hdr, coop_exit));

            // `coop_exit`
            self.terminate(coop_exit, Term::Br(m.join_blk));

            // Wire PHIs and disconnect old blocks.
            self.set_phi(iter_k, vec![(k0, m.pre_blk), (next_k, coop_next)]);
            self.set_phi(
                cur_match,
                vec![(kneg1, m.pre_blk), (next_match_outer, coop_next)],
            );
            self.set_phi(
                cur_mask,
                vec![(init_mask, coop_hdr), (rem_mask, coop_inner_latch)],
            );
            self.set_phi(
                in_match,
                vec![(cur_match, coop_hdr), (upd_match, coop_inner_latch)],
            );
            self.set_phi(
                next_match_outer,
                vec![(cur_match, coop_hdr), (upd_match, coop_inner_latch)],
            );
            self.set_phi(
                V::Inst(m.res_phi),
                vec![(next_match_outer, coop_exit), (kneg1, m.pre_blk)],
            );
            for old in [m.hdr, m.latch_blk, m.found_blk, m.miss_blk] {
                self.blocks[old].term = Some(Term::Ret);
                self.blocks[old].phis.clear();
                self.blocks[old].body.clear();
            }
        }
        true
    }

    /// Raw-buffer SRV (`{11, 0}`) heap handle pairs `(createHandleFromHeap, annotateHandle)`
    /// eligible for guaranteed [`LICM`] outside `Rule::LanePairs`.
    fn raw_srv_heap_handles(&self) -> Vec<bool> {
        let n = self.insts.len();
        if self.lane_pairs || n == 0 {
            return vec![false; n];
        }
        let is_raw_srv_annotate = |i: u32| -> Option<u32> {
            let Op::Call(f, args) = &self.insts[i as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let &V::Inst(src_h) = args.get(1)? else {
                return None;
            };
            let &V::Const(props_c) = args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props_c as usize].1 else {
                return None;
            };
            if fields.len() != 2
                || self.int_k(V::Const(fields[0])) != Some((32, 11))
                || self.int_k(V::Const(fields[1])) != Some((32, 0))
            {
                return None;
            }
            let Op::Call(hf, hargs) = &self.insts[src_h as usize].op else {
                return None;
            };
            if self.funcs[*hf as usize].name != "dx.op.createHandleFromHeap" {
                return None;
            }
            if self.int_k(*hargs.get(2)?) != Some((1, 0)) {
                return None;
            }
            Some(src_h)
        };

        let reached = self.reached();
        let mut has_use = vec![false; n];
        let mut has_non_raw_srv_use = vec![false; n];
        for (b, &is_reached) in reached.iter().enumerate() {
            if !is_reached {
                continue;
            }
            for &p in &self.blocks[b].phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(u) = v {
                        has_use[u as usize] = true;
                        has_non_raw_srv_use[u as usize] = true;
                    }
                });
            }
            for &c in &self.blocks[b].body {
                let allowed_src = is_raw_srv_annotate(c);
                for_each_operand(&self.insts[c as usize].op, |v| {
                    if let V::Inst(u) = v {
                        has_use[u as usize] = true;
                        if allowed_src != Some(u) {
                            has_non_raw_srv_use[u as usize] = true;
                        }
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), ..)) = self.blocks[b].term {
                has_use[u as usize] = true;
                has_non_raw_srv_use[u as usize] = true;
            }
        }

        let mut out = vec![false; n];
        for (b, &is_reached) in reached.iter().enumerate() {
            if !is_reached {
                continue;
            }
            for &i in &self.blocks[b].body {
                if let Some(src_h) = is_raw_srv_annotate(i)
                    && has_use[src_h as usize]
                    && !has_non_raw_srv_use[src_h as usize]
                {
                    out[i as usize] = true;
                    out[src_h as usize] = true;
                }
            }
        }
        out
    }

    fn is_handle_call_inst(&self, id: u32) -> bool {
        matches!(
            &self.insts[id as usize].op,
            Op::Call(f, _)
                if matches!(
                    self.funcs[*f as usize].name.as_str(),
                    "dx.op.createHandle"
                        | "dx.op.createHandleFromBinding"
                        | "dx.op.createHandleFromHeap"
                        | "dx.op.annotateHandle"
                )
        )
    }

    /// Folds small two-arm diamonds whose body contains only pure scalar/select/handle
    /// ops (`<= 6` ops) into branchless `select`s, eliminating CFG overhead and unlocking CSE/LICM.
    fn fold_simple_diamonds(&mut self) -> bool {
        let mut any_changed = false;
        for _ in 0..8 {
            if self.blocks.len() < 3 {
                break;
            }
            let reached = self.reached();
            let mut incoming_edges = vec![0usize; self.blocks.len()];
            for (b, block) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &to in successors(block.term).iter() {
                    incoming_edges[to] += 1;
                }
            }
            let mut touched = vec![false; self.blocks.len()];
            let mut repl = vec![None; self.insts.len()];
            let mut changed = false;

            for entry in 0..self.blocks.len() {
                if !reached[entry] || touched[entry] {
                    continue;
                }
                let Some(Term::CondBr(cond, t, f)) = self.blocks[entry].term else {
                    continue;
                };
                if t == f {
                    continue;
                }
                let is_arm = |b: usize, m: usize, incoming: &[usize], touched: &[bool]| {
                    b != 0
                        && b != entry
                        && b != m
                        && !touched[b]
                        && incoming[b] == 1
                        && self.blocks[b].phis.is_empty()
                        && matches!(self.blocks[b].term, Some(Term::Br(x)) if x == m)
                };

                let Some(Term::Br(m)) = self.blocks[t].term else {
                    continue;
                };
                if m == 0
                    || m == entry
                    || touched[m]
                    || !is_arm(t, m, &incoming_edges, &touched)
                    || !is_arm(f, m, &incoming_edges, &touched)
                {
                    continue;
                }

                let pure_inst = |i: u32| match &self.insts[i as usize].op {
                    Op::Extract(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Gep(..) => true,
                    Op::Bin(op, ..) => !matches!(op, Bin::SDiv | Bin::UDiv | Bin::URem),
                    Op::Call(func_id, args) => {
                        let func = &self.funcs[*func_id as usize];
                        if func.attr != Some(Attr::ReadNone) {
                            return false;
                        }
                        let short = func.name.strip_prefix("dx.op.").unwrap_or(&func.name);
                        if short.starts_with("deriv")
                            || (short.starts_with("unary.")
                                && args
                                    .first()
                                    .and_then(|&op| self.int_k(op))
                                    .is_some_and(|(_, code)| matches!(code, 83..=86)))
                        {
                            return false;
                        }
                        func.name != "dx.op.createHandleFromHeap"
                            || args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0)))
                    }
                    _ => false,
                };
                let tb = &self.blocks[t].body;
                let fb = &self.blocks[f].body;
                if tb.len() + fb.len() > 6
                    || !tb.iter().all(|&i| pure_inst(i))
                    || !fb.iter().all(|&i| pure_inst(i))
                {
                    continue;
                }

                let mut phi_pairs = Vec::with_capacity(self.blocks[m].phis.len());
                let mut phis_ok = true;
                for &p in &self.blocks[m].phis {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        phis_ok = false;
                        break;
                    };
                    let vt = incoming.iter().rfind(|&&(_, from)| from == t).map(|&(v, _)| v);
                    let vf = incoming.iter().rfind(|&&(_, from)| from == f).map(|&(v, _)| v);
                    let (Some(vt), Some(vf)) = (vt, vf) else {
                        phis_ok = false;
                        break;
                    };
                    let ty = self.insts[p as usize].ty;
                    let select_legal = matches!(
                        self.types[ty.0 as usize],
                        TypeDef::Int(_) | TypeDef::Half | TypeDef::Float | TypeDef::Double
                    );
                    if vt != vf && !select_legal {
                        phis_ok = false;
                        break;
                    }
                    phi_pairs.push((p, vt, vf));
                }
                if !phis_ok {
                    continue;
                }

                let arm_t = std::mem::take(&mut self.blocks[t]);
                self.blocks[entry].body.extend(arm_t.body);
                let arm_f = std::mem::take(&mut self.blocks[f]);
                self.blocks[entry].body.extend(arm_f.body);
                touched[t] = true;
                touched[f] = true;

                let mut remaining_phis = Vec::new();
                for (p, vt, vf) in phi_pairs {
                    let sel = if vt == vf { vt } else { self.select(entry, cond, vt, vf) };
                    let Op::Phi(incoming) = &mut self.insts[p as usize].op else {
                        unreachable!()
                    };
                    incoming.retain(|&(_, from)| reached[from] && from != t && from != f);
                    if incoming.is_empty() {
                        repl[p as usize] = Some(sel);
                    } else {
                        incoming.push((sel, entry));
                        remaining_phis.push(p);
                    }
                }
                self.blocks[m].phis = remaining_phis;
                self.blocks[entry].term = Some(Term::Br(m));
                incoming_edges[m] = incoming_edges[m].saturating_sub(1);
                touched[entry] = true;
                touched[m] = true;
                changed = true;
            }

            if !changed {
                break;
            }
            any_changed = true;
            if repl.iter().any(Option::is_some) {
                repl.resize(self.insts.len(), None);
                let (blocks, insts) = (&mut self.blocks, &mut self.insts);
                for (b, blk) in blocks.iter_mut().enumerate() {
                    if !reached[b] {
                        continue;
                    }
                    for &i in blk.phis.iter().chain(&blk.body) {
                        map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                    }
                    if let Some(Term::CondBr(c, t, f)) = blk.term {
                        blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                    }
                }
            }
        }
        any_changed
    }

    /// Collapses nested `select` chains and factors common outer `select`/`and`/`or`
    /// operations out of `select` arms so duplicated guard trees shrink and expose CSE.
    fn simplify_select_trees(&mut self) -> bool {
        let mut any_changed = false;
        let i1_ty = self.int(1);
        for _ in 0..4 {
            let reached = self.reached();
            let mut uses = vec![0u32; self.insts.len()];
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &id in blk.phis.iter().chain(&blk.body) {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            uses[u as usize] += 1;
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                    uses[u as usize] += 1;
                }
            }
            let mut round_changed = false;
            for b in 0..self.blocks.len() {
                if !reached[b] || self.blocks[b].body.is_empty() {
                    continue;
                }
                let old_body = std::mem::take(&mut self.blocks[b].body);
                let mut new_body = Vec::with_capacity(old_body.len());
                for i in old_body {
                    let ty = self.insts[i as usize].ty;
                    if let Op::Select(c, t, f) = self.insts[i as usize].op {
                        // 1. `select(c1, select(c2, a, b), b)` -> `select(c1 & c2, a, b)`
                        if let V::Inst(ti) = t
                            && uses[ti as usize] == 1
                            && let Op::Select(c2, a, b_arm) = self.insts[ti as usize].op
                            && b_arm == f
                        {
                            let m_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Bin(Bin::And, c, c2, 0),
                            });
                            uses.push(1);
                            uses[ti as usize] = 0;
                            self.insts[i as usize].op = Op::Select(V::Inst(m_id), a, f);
                            new_body.push(m_id);
                            new_body.push(i);
                            round_changed = true;
                            continue;
                        }
                        // 2. `select(c1, a, select(c2, a, b))` -> `select(c1 | c2, a, b)`
                        if let V::Inst(fi) = f
                            && uses[fi as usize] == 1
                            && let Op::Select(c2, a, b_arm) = self.insts[fi as usize].op
                            && a == t
                        {
                            let m_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Bin(Bin::Or, c, c2, 0),
                            });
                            uses.push(1);
                            uses[fi as usize] = 0;
                            self.insts[i as usize].op = Op::Select(V::Inst(m_id), t, b_arm);
                            new_body.push(m_id);
                            new_body.push(i);
                            round_changed = true;
                            continue;
                        }
                        // 3. `select(c1, or(c2, x), x)` (i1) -> `or(c1 & c2, x)`
                        if ty == i1_ty
                            && let V::Inst(ti) = t
                            && uses[ti as usize] == 1
                            && let Op::Bin(Bin::Or, oa, ob, 0) = self.insts[ti as usize].op
                            && (oa == f || ob == f)
                        {
                            let c2 = if oa == f { ob } else { oa };
                            let m_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Bin(Bin::And, c, c2, 0),
                            });
                            uses.push(1);
                            uses[ti as usize] = 0;
                            self.insts[i as usize].op = Op::Bin(Bin::Or, V::Inst(m_id), f, 0);
                            new_body.push(m_id);
                            new_body.push(i);
                            round_changed = true;
                            continue;
                        }
                        // 4. Factor identical outer select/and/or out of both arms when at least
                        //    one arm is single-use: `select(c, op(k, a), op(k, b))` -> `op(k, select(c, a, b))`.
                        if let (V::Inst(ti), V::Inst(fi)) = (t, f)
                            && ti != fi
                            && (uses[ti as usize] == 1 || uses[fi as usize] == 1)
                        {
                            let factored = match (
                                self.insts[ti as usize].op.clone(),
                                self.insts[fi as usize].op.clone(),
                            ) {
                                (Op::Select(d1, a1, b1), Op::Select(d2, a2, b2)) if d1 == d2 => {
                                    if a1 == a2 {
                                        Some((b1, b2, true, d1, a1))
                                    } else if b1 == b2 {
                                        Some((a1, a2, false, d1, b1))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };
                            if let Some((x1, x2, shared_true, d1, k)) = factored {
                                let s_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty,
                                    op: Op::Select(c, x1, x2),
                                });
                                uses.push(1);
                                for v in [d1, k, x1, x2] {
                                    if let V::Inst(u) = v {
                                        uses[u as usize] += 1;
                                    }
                                }
                                uses[ti as usize] = uses[ti as usize].saturating_sub(1);
                                uses[fi as usize] = uses[fi as usize].saturating_sub(1);
                                self.insts[i as usize].op = if shared_true {
                                    Op::Select(d1, k, V::Inst(s_id))
                                } else {
                                    Op::Select(d1, V::Inst(s_id), k)
                                };
                                new_body.push(s_id);
                                new_body.push(i);
                                round_changed = true;
                                continue;
                            }
                            if self.int_bits(ty).is_some()
                                && let (Op::Bin(bop1, a1, b1, 0), Op::Bin(bop2, a2, b2, 0)) = (
                                    self.insts[ti as usize].op.clone(),
                                    self.insts[fi as usize].op.clone(),
                                )
                                && bop1 == bop2
                                && matches!(bop1, Bin::And | Bin::Or)
                            {
                                let shared = if a1 == a2 {
                                    Some((a1, b1, b2))
                                } else if a1 == b2 {
                                    Some((a1, b1, a2))
                                } else if b1 == a2 {
                                    Some((b1, a1, b2))
                                } else if b1 == b2 {
                                    Some((b1, a1, a2))
                                } else {
                                    None
                                };
                                if let Some((k, o1, o2)) = shared {
                                    let s_id = self.insts.len() as u32;
                                    self.insts.push(Inst {
                                        ty,
                                        op: Op::Select(c, o1, o2),
                                    });
                                    uses.push(1);
                                    for v in [k, o1, o2] {
                                        if let V::Inst(u) = v {
                                            uses[u as usize] += 1;
                                        }
                                    }
                                    uses[ti as usize] = uses[ti as usize].saturating_sub(1);
                                    uses[fi as usize] = uses[fi as usize].saturating_sub(1);
                                    self.insts[i as usize].op =
                                        Op::Bin(bop1, k, V::Inst(s_id), 0);
                                    new_body.push(s_id);
                                    new_body.push(i);
                                    round_changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                    new_body.push(i);
                }
                self.blocks[b].body = new_body;
            }
            if !round_changed {
                break;
            }
            any_changed = true;
        }
        any_changed
    }

    /// Whether instruction `id` is a single-lane pure ALU/cast/select value
    /// whose operands may be narrowed when every live use requires `cond == want`.
    fn is_safe_guard_passthrough(&self, effects: &[Effect], id: u32) -> bool {
        match &self.insts[id as usize].op {
            Op::Bin(b, ..) => !matches!(b, Bin::SDiv | Bin::UDiv | Bin::URem),
            Op::Cast(..) | Op::Cmp(..) | Op::Extract(..) | Op::Select(..) => true,
            Op::Call(f, args) => {
                if effects[*f as usize] != Effect::Pure {
                    return false;
                }
                let name = self.funcs[*f as usize].name.as_str();
                let short = name.strip_prefix("dx.op.").unwrap_or(name);
                !matches!(
                    short,
                    "createHandleFromHeap"
                        | "createHandleFromBinding"
                        | "annotateHandle"
                        | "createHandle"
                ) && self.is_speculatable_pure_call(short, args)
            }
            _ => false,
        }
    }

    /// Narrows guarded `select` arms and single-guard pure DAG passthroughs
    /// backward within each block while strictly pinning resource handles.
    fn narrow_guarded_selects(&mut self) -> bool {
        let effects = self.effects();
        let reached = self.reached();
        let mut uses = vec![0u32; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                uses[u as usize] += 1;
            }
        }
        let mut is_host_table = vec![false; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &blk.body {
                if self.fixed_read(id, false) {
                    is_host_table[id as usize] = true;
                }
            }
        }
        let mut dead_q = Vec::new();
        let mut dropped = vec![false; self.insts.len()];
        let drop_dead_uses =
            |dead_q: &mut Vec<u32>, dropped: &mut [bool], uses: &mut [u32], insts: &[Inst]| {
                while let Some(d) = dead_q.pop() {
                    if uses[d as usize] != 0 || dropped[d as usize] {
                        continue;
                    }
                    dropped[d as usize] = true;
                    let is_pure = match &insts[d as usize].op {
                        Op::Call(f, _) => {
                            effects[*f as usize] == Effect::Pure || is_host_table[d as usize]
                        }
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => false,
                        _ => true,
                    };
                    if !is_pure {
                        continue;
                    }
                    for_each_operand(&insts[d as usize].op, |v| {
                        if let V::Inst(op) = v
                            && uses[op as usize] > 0
                        {
                            uses[op as usize] -= 1;
                            if uses[op as usize] == 0 && !dropped[op as usize] {
                                dead_q.push(op);
                            }
                        }
                    });
                }
            };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                if uses[id as usize] == 0 {
                    dead_q.push(id);
                }
            }
        }
        drop_dead_uses(&mut dead_q, &mut dropped, &mut uses, &self.insts);

        #[derive(Clone, Copy)]
        enum GuardUse {
            Unseen,
            Same {
                block: usize,
                cond: V,
                want: bool,
                hits: u32,
            },
            Blocked,
        }
        let mut state = vec![GuardUse::Unseen; self.insts.len()];
        let note_guard = |state: &mut [GuardUse], block: usize, v: V, cond: V, want: bool| {
            let V::Inst(u) = v else { return };
            match &mut state[u as usize] {
                s @ GuardUse::Unseen => {
                    *s = GuardUse::Same {
                        block,
                        cond,
                        want,
                        hits: 1,
                    };
                }
                GuardUse::Same {
                    block: sb,
                    cond: sc,
                    want: sw,
                    hits,
                } if *sb == block && *sc == cond && *sw == want => {
                    *hits += 1;
                }
                s => *s = GuardUse::Blocked,
            }
        };
        let unwrap_select = |insts: &[Inst], mut v: V, cond: V, want: bool| -> V {
            while let V::Inst(s2) = v
                && let Op::Select(c2, t2, f2) = insts[s2 as usize].op
                && c2 == cond
            {
                let next = if want { t2 } else { f2 };
                if next == v {
                    break;
                }
                v = next;
            }
            v
        };

        let mut changed = false;
        let block_count = self.blocks.len();
        for b in (0..block_count).rev() {
            if !reached[b] {
                continue;
            }
            for idx in (0..self.blocks[b].body.len()).rev() {
                let id = self.blocks[b].body[idx];
                if uses[id as usize] == 0 {
                    continue;
                }
                let outer_guard = match state[id as usize] {
                    GuardUse::Same {
                        block: sb,
                        cond,
                        want,
                        hits,
                    } if sb == b && hits == uses[id as usize] => Some((cond, want)),
                    _ => None,
                };

                if let Op::Select(cond, t, f) = self.insts[id as usize].op {
                    let mut new_t = unwrap_select(&self.insts, t, cond, true);
                    let mut new_f = unwrap_select(&self.insts, f, cond, false);
                    let mut new_cond = cond;
                    if let Some((outer_c, outer_w)) = outer_guard
                        && outer_c != cond
                    {
                        new_cond = unwrap_select(&self.insts, new_cond, outer_c, outer_w);
                        new_t = unwrap_select(&self.insts, new_t, outer_c, outer_w);
                        new_f = unwrap_select(&self.insts, new_f, outer_c, outer_w);
                    }
                    if new_cond != cond || new_t != t || new_f != f {
                        for (old_v, next_v) in [(cond, new_cond), (t, new_t), (f, new_f)] {
                            if old_v != next_v
                                && let V::Inst(ni) = next_v
                            {
                                uses[ni as usize] += 1;
                            }
                        }
                        for (old_v, next_v) in [(cond, new_cond), (t, new_t), (f, new_f)] {
                            if old_v != next_v
                                && let V::Inst(oi) = old_v
                                && uses[oi as usize] > 0
                            {
                                uses[oi as usize] -= 1;
                                if uses[oi as usize] == 0 && !dropped[oi as usize] {
                                    dead_q.push(oi);
                                }
                            }
                        }
                        drop_dead_uses(&mut dead_q, &mut dropped, &mut uses, &self.insts);
                        self.insts[id as usize].op = Op::Select(new_cond, new_t, new_f);
                        changed = true;
                    }
                    if new_t != new_f {
                        note_guard(&mut state, b, new_t, new_cond, true);
                        note_guard(&mut state, b, new_f, new_cond, false);
                    }
                    if let V::Inst(ci) = new_cond {
                        state[ci as usize] = GuardUse::Blocked;
                    }
                    continue;
                }

                if let Some((cond, want)) = outer_guard
                    && self.is_safe_guard_passthrough(&effects, id)
                {
                    let mut op = self.insts[id as usize].op.clone();
                    let mut local_changed = false;
                    let mut replaced_old = Vec::new();
                    map_operands(&mut op, |v| {
                        let chosen = unwrap_select(&self.insts, v, cond, want);
                        if chosen != v {
                            if let V::Inst(cn) = chosen {
                                uses[cn as usize] += 1;
                            }
                            if let V::Inst(oi) = v {
                                replaced_old.push(oi);
                            }
                            local_changed = true;
                            chosen
                        } else {
                            v
                        }
                    });
                    if local_changed {
                        for oi in replaced_old {
                            if uses[oi as usize] > 0 {
                                uses[oi as usize] -= 1;
                                if uses[oi as usize] == 0 && !dropped[oi as usize] {
                                    dead_q.push(oi);
                                }
                            }
                        }
                        drop_dead_uses(&mut dead_q, &mut dropped, &mut uses, &self.insts);
                        self.insts[id as usize].op = op;
                        changed = true;
                    }
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        note_guard(&mut state, b, v, cond, want);
                    });
                }
            }
        }
        changed
    }

    fn is_lca_sinkable_op_mode(&self, id: u32, deep: bool) -> bool {
        let inst = &self.insts[id as usize];
        if matches!(self.types[inst.ty.0 as usize], TypeDef::Void) || self.is_handle_call_inst(id) {
            return false;
        }
        if matches!(
            crate::emit::by_hash::tune_table::current_tune().and_then(|tv| tv.sink_lca),
            Some(crate::emit::by_hash::tune_table::SinkLcaMode::CbvOnly)
        ) {
            return match &inst.op {
                Op::Extract(V::Inst(sid), _) => matches!(
                    self.insts.get(*sid as usize).map(|i| &i.op),
                    Some(Op::Call(f, args))
                        if self
                            .funcs
                            .get(*f as usize)
                            .is_some_and(|func| func.name.starts_with("dx.op.cbufferLoadLegacy."))
                            && args.get(2).is_some_and(|&row| self.int_k(row).is_some())
                ),
                Op::Call(f, args) => {
                    let name = self.funcs[*f as usize].name.as_str();
                    name.starts_with("dx.op.cbufferLoadLegacy.")
                        && args.get(2).is_some_and(|&row| self.int_k(row).is_some())
                }
                _ => false,
            };
        }
        match &inst.op {
            Op::Bin(
                Bin::Add
                | Bin::Sub
                | Bin::Shl
                | Bin::LShr
                | Bin::AShr
                | Bin::And
                | Bin::Or
                | Bin::Xor,
                a,
                b,
                _,
            ) => {
                deep
                    || self.int_bits(inst.ty).is_some()
                    || !matches!(a, V::Inst(_))
                    || !matches!(b, V::Inst(_))
            }
            Op::Bin(Bin::Mul, a, b, _) => deep || !matches!(a, V::Inst(_)) || !matches!(b, V::Inst(_)),
            Op::Bin(Bin::SDiv, a, b, _) => {
                self.int_bits(inst.ty).is_none()
                    && (!matches!(a, V::Inst(_)) || !matches!(b, V::Inst(_)))
            }
            Op::Cast(_, _) => true,
            Op::Cmp(_, a, b) => {
                deep
                    || self.int_bits(self.type_of(*a)).is_some()
                    || !matches!(a, V::Inst(_))
                    || !matches!(b, V::Inst(_))
            }
            Op::Select(_, t, f) => {
                deep
                    || self.int_bits(inst.ty).is_some()
                    || (!matches!(t, V::Inst(_)) && !matches!(f, V::Inst(_)))
            }
            Op::Extract(V::Inst(sid), _) => matches!(
                self.insts.get(*sid as usize).map(|i| &i.op),
                Some(Op::Call(f, args))
                    if self
                        .funcs
                        .get(*f as usize)
                        .is_some_and(|func| func.name.starts_with("dx.op.cbufferLoadLegacy."))
                        && args.get(2).is_some_and(|&row| self.int_k(row).is_some())
            ),
            Op::Call(f, args) => {
                let name = self.func_name(*f);
                let short = name.strip_prefix("dx.op.").unwrap_or(name);
                if short == "createHandle" {
                    return false;
                }
                if short.starts_with("cbufferLoadLegacy.") {
                    return args.get(2).is_some_and(|&row| self.int_k(row).is_some());
                }
                if short == "binary.i32" {
                    return args.len() == 3
                        && self.int_k(args[0]).is_some_and(|(_, op)| matches!(op, 37..=40));
                }
                if deep && short == "binary.f32" {
                    return args.len() == 3
                        && self.int_k(args[0]).is_some_and(|(_, op)| matches!(op, 35 | 36));
                }
                if deep && short == "tertiary.f32" {
                    return args.len() == 4
                        && self.int_k(args[0]).is_some_and(|(_, op)| matches!(op, 46..=48));
                }
                if short.starts_with("unaryBits.")
                    || short.starts_with("isSpecialFloat.")
                    || matches!(short, "legacyF16ToF32" | "legacyF32ToF16")
                {
                    return true;
                }
                if short.starts_with("unary.") {
                    // Exclude quad derivatives (DerivCoarseX/Y=83..84, DerivFineX/Y=85..86).
                    return !args
                        .first()
                        .and_then(|&a| self.int_k(a))
                        .is_some_and(|(_, op)| matches!(op, 83..=86));
                }
                false
            }
            _ => false,
        }
    }

    /// Expanded 2-pass dominator-tree LCA sinking of pure `<=1` VGPR-operand ops
    /// and constant-row CBV loads (`LARP_SHADER_SINK_LCA`).
    /// Epoch-3 Lever #7: Pure load-only exit-path `DEMAND-SINK` (strict 4-rule gate):
    /// 1) `ALU_sunk == 0` — ONLY read-only `rawBufferLoad`, `bufferLoad`, `textureLoad`,
    ///    and `sampleLevel` (never gradient `sample`) on proven read-only/no-write handles,
    ///    moved together with their zero-cost `Op::Extract` projections in `b`.
    /// 2) Never sink into loops (`block_loops[lca] ⊆ block_loops[b]`).
    /// 3) Zero intervening `Effect::Writes` / `Store` / `AtomicRmw` / `CmpXchg` on any path `b -> lca`.
    /// 4) `!post_dominates(lca, b)` — mathematically guarantees at least one exit/discard path
    ///    out of `b` now skips the cold-L2 load entirely (`exit_path_mem_loads_after < before`).
    pub(crate) fn demand_sink_exit_loads(&mut self, passes: u32) -> bool {
        self.sink_loads(passes, true, false)
    }

    // Post-dominating joins offer no skipped paths. Only sink to those
    // joins when fewer operands are stretched than projections released.
    fn sink_loads(&mut self, passes: u32, exit_paths: bool, certain: bool) -> bool {
        if self.blocks.len() < 2 || self.insts.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        if tree.order.len() < 2 {
            return false;
        }
        let n_blocks = self.blocks.len();
        let n_insts = self.insts.len();
        let effects = self.effects();
        let pd = pressure::post_dominators(self, &tree);

        let post_dominates = |a: usize, mut b: usize| -> bool {
            let mut steps = 0usize;
            while b < n_blocks && steps <= n_blocks {
                if b == a {
                    return true;
                }
                let next = pd[b];
                if next == b {
                    break;
                }
                b = next;
                steps += 1;
            }
            false
        };

        let mut depth = vec![0u32; n_blocks];
        for &b in &tree.order {
            if b != 0 && tree.idom[b] != usize::MAX {
                depth[b] = depth[tree.idom[b]] + 1;
            }
        }
        let dom_lca = |mut a: usize, mut b: usize| -> usize {
            while depth[a] > depth[b] {
                a = tree.idom[a];
            }
            while depth[b] > depth[a] {
                b = tree.idom[b];
            }
            while a != b {
                a = tree.idom[a];
                b = tree.idom[b];
            }
            a
        };

        let mut block_loops: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
        let mut stack = Vec::new();
        let mut visited = vec![false; n_blocks];
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if !Self::dominates(&tree.idom, s, b) {
                    continue;
                }
                visited.fill(false);
                visited[s] = true;
                block_loops[s].push(s);
                if b != s {
                    visited[b] = true;
                    block_loops[b].push(s);
                    stack.push(b);
                    while let Some(cur) = stack.pop() {
                        for &p in &tree.preds[cur] {
                            if !visited[p] {
                                visited[p] = true;
                                block_loops[p].push(s);
                                stack.push(p);
                            }
                        }
                    }
                }
            }
        }
        for l in &mut block_loops {
            l.sort_unstable();
            l.dedup();
        }

        let is_write_inst = |m: &Self, id: u32| -> bool {
            match &m.insts[id as usize].op {
                Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
                _ => false,
            }
        };
        let mut block_has_write = vec![false; n_blocks];
        for &b in &tree.order {
            block_has_write[b] = self.blocks[b].body.iter().any(|&id| is_write_inst(self, id));
        }

        let fixed_every = (passes & FIXED != 0).then(|| !self.stores_to_buffers(&tree.order));
        let fixed_tex = (passes & FIXED != 0).then(|| !self.stores_to_textures(&tree.order));
        let is_demand_sinkable_load = |m: &Self, id: u32| -> bool {
            let Op::Call(f, args) = &m.insts[id as usize].op else {
                return false;
            };
            if effects[*f as usize] != Effect::Reads {
                return false;
            }
            let name = m.funcs[*f as usize].name.as_str();
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            let ok_op = short.starts_with("rawBufferLoad")
                || short.starts_with("bufferLoad")
                || short.starts_with("textureLoad")
                || (short.starts_with("sampleLevel")
                    && args.first().and_then(|&a| m.int_value(a)) == Some(62));
            if !ok_op {
                return false;
            }
            args.get(1).is_some_and(|&h| m.is_ro_handle(h))
                || fixed_every.is_some_and(|every| m.fixed_read(id, every))
                || fixed_tex.is_some_and(|no_tex| m.fixed_texture_read(id, no_tex))
        };

        // Collect all use sites for every instruction, and track owner block.
        let mut owner = vec![usize::MAX; n_insts];
        let mut use_sites: Vec<Vec<(u32, usize)>> = vec![Vec::new(); n_insts];
        for &b in &tree.order {
            for &id in &self.blocks[b].phis {
                owner[id as usize] = b;
                if let Op::Phi(ref inc) = self.insts[id as usize].op {
                    for &(v, pred_b) in inc {
                        if let V::Inst(op_id) = v && (op_id as usize) < n_insts {
                            use_sites[op_id as usize].push((u32::MAX, pred_b));
                        }
                    }
                }
            }
            for &id in &self.blocks[b].body {
                owner[id as usize] = b;
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(op_id) = v && (op_id as usize) < n_insts {
                        use_sites[op_id as usize].push((id, b));
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c_id), _, _)) = self.blocks[b].term
                && (c_id as usize) < n_insts
            {
                use_sites[c_id as usize].push((u32::MAX, b));
            }
        }

        // Check whether any path strictly between `b` and `lca` crosses a block with writes.
        let path_has_write = |b: usize, lca: usize| -> bool {
            let mut seen = vec![false; n_blocks];
            let mut work: Vec<usize> = tree.preds[lca].clone();
            while let Some(cur) = work.pop() {
                if cur == b || seen[cur] {
                    continue;
                }
                seen[cur] = true;
                if block_has_write[cur] {
                    return true;
                }
                work.extend_from_slice(&tree.preds[cur]);
            }
            false
        };

        let mut moved = vec![false; n_insts];
        let mut prepend: Vec<Vec<u32>> = vec![Vec::new(); n_blocks];
        let mut any_moved = false;

        for &b in tree.order.iter().rev() {
            let body_len = self.blocks[b].body.len();
            // Compute suffix write-presence in block `b` so we know in O(1) if any write follows pos.
            let mut write_after = vec![false; body_len];
            let mut seen_w = false;
            for pos in (0..body_len).rev() {
                write_after[pos] = seen_w;
                if is_write_inst(self, self.blocks[b].body[pos]) {
                    seen_w = true;
                }
            }
            for pos in (0..body_len).rev() {
                let id = self.blocks[b].body[pos];
                if moved[id as usize] || write_after[pos] || !is_demand_sinkable_load(self, id) {
                    continue;
                }
                let direct_sites = &use_sites[id as usize];
                if direct_sites.is_empty() {
                    continue;
                }
                // Gather zero-cost `Op::Extract(id, _)` projections living in `b` alongside `id`,
                // and collect all true consumer blocks.
                let mut extracts_in_b: Vec<u32> = Vec::new();
                let mut consumer_blocks: Vec<usize> = Vec::new();
                let mut abort = false;
                for &(uid, ub) in direct_sites {
                    if ub == b {
                        if uid != u32::MAX
                            && matches!(self.insts[uid as usize].op, Op::Extract(V::Inst(src), _) if src == id)
                        {
                            if !extracts_in_b.contains(&uid) {
                                extracts_in_b.push(uid);
                            }
                            for &(euid, eub) in &use_sites[uid as usize] {
                                if eub == b || (euid != u32::MAX && self.needs_neighbours(euid)) {
                                    abort = true;
                                    break;
                                }
                                consumer_blocks.push(eub);
                            }
                        } else {
                            abort = true;
                        }
                    } else if uid != u32::MAX && self.needs_neighbours(uid) {
                        abort = true;
                    } else {
                        consumer_blocks.push(ub);
                    }
                    if abort {
                        break;
                    }
                }
                if abort || consumer_blocks.is_empty() {
                    continue;
                }
                let mut lca = consumer_blocks[0];
                let mut valid = lca < n_blocks && (lca == 0 || tree.idom[lca] != usize::MAX);
                for &ub in &consumer_blocks[1..] {
                    if ub >= n_blocks || (ub != 0 && tree.idom[ub] == usize::MAX) {
                        valid = false;
                        break;
                    }
                    lca = dom_lca(lca, ub);
                }
                if !valid || lca == b || !Self::dominates(&tree.idom, b, lca) {
                    continue;
                }
                // Rule 2: Never sink into deeper loops (`block_loops[lca] ⊆ block_loops[b]`),
                // AND P2 fix: reject sinks into multi-entry/irreducible cycles where `lca` can
                // repeat without re-executing `b`.
                if !block_loops[lca]
                    .iter()
                    .all(|h| block_loops[b].binary_search(h).is_ok())
                {
                    continue;
                }
                let lca_can_repeat_without_b = {
                    let mut seen = vec![false; n_blocks];
                    let mut stack: Vec<usize> = successors(self.blocks[lca].term).to_vec();
                    let mut repeats = false;
                    while let Some(cur) = stack.pop() {
                        if cur == lca {
                            repeats = true;
                            break;
                        }
                        if cur == b || cur >= n_blocks || seen[cur] {
                            continue;
                        }
                        seen[cur] = true;
                        stack.extend(successors(self.blocks[cur].term).iter().copied());
                    }
                    repeats
                };
                if lca_can_repeat_without_b {
                    continue;
                }
                // Rule 4: Exit-path reduction proof (`!post_dominates(lca, b)`).
                if post_dominates(lca, b) {
                    if !certain || !self.sinking_narrows(id, extracts_in_b.len(), lca, &use_sites, &tree.idom) {
                        continue;
                    }
                } else if !exit_paths {
                    continue;
                }
                // Rule 3: Zero intervening writes on any path `b -> lca`.
                if path_has_write(b, lca) {
                    continue;
                }
                // Preserve relative order of extracts in `b`.
                extracts_in_b.sort_by_key(|eid| {
                    self.blocks[b]
                        .body
                        .iter()
                        .position(|x| x == eid)
                        .unwrap_or(usize::MAX)
                });
                moved[id as usize] = true;
                for &eid in &extracts_in_b {
                    moved[eid as usize] = true;
                }
                // Push in reverse since `prepend[lca]` is reversed at insertion time (or push in forward order
                // into a dedicated list of groups). We store forward order per group and reverse group order:
                let mut group = Vec::with_capacity(1 + extracts_in_b.len());
                group.push(id);
                group.extend(extracts_in_b);
                // Store reversed inside prepend[lca] so reversing prepend[lca] restores `id` before `extracts`!
                for x in group.into_iter().rev() {
                    prepend[lca].push(x);
                }
                any_moved = true;
            }
        }

        if !any_moved {
            return false;
        }
        for b in 0..n_blocks {
            if !self.blocks[b].body.is_empty() {
                self.blocks[b].body.retain(|&id| !moved[id as usize]);
            }
        }
        for (b, mut items) in prepend.into_iter().enumerate() {
            if items.is_empty() {
                continue;
            }
            items.reverse();
            let old = std::mem::take(&mut self.blocks[b].body);
            items.extend(old);
            self.blocks[b].body = items;
        }
        debug_assert!(
            self.well_formed().is_ok(),
            "demand_sink_exit_loads produced malformed SSA"
        );
        true
    }

    /// Epoch-3 Lever #10: Computes exact backward def-use + control-dependence
    /// `dx.viewIdState` bitmasks (`ni` input scalars x `no.div_ceil(32)` output words)
    /// for DXIL graphics shaders, allowing `nvgpucomp64` to prune dead inter-stage attributes.
    pub(crate) fn exact_view_id_state(
        &self,
        inputs: &[crate::emit::container::SigElement],
        outputs: &[crate::emit::container::SigElement],
        ni: u32,
        no: u32,
    ) -> Vec<u32> {
        let words_per_in = no.div_ceil(32) as usize;
        let mut table = vec![0u32; (ni as usize) * words_per_in];
        if self.blocks.is_empty() || ni == 0 || no == 0 {
            return table;
        }
        let n_insts = self.insts.len();
        let n_blocks = self.blocks.len();
        let reached = self.reached();
        let tree = self.dominator_tree();
        let pd = pressure::post_dominators(self, &tree);

        let post_dominates = |a: usize, mut b: usize| -> bool {
            let mut steps = 0usize;
            while b < n_blocks && steps <= n_blocks {
                if b == a {
                    return true;
                }
                let next = pd[b];
                if next == b {
                    break;
                }
                b = next;
                steps += 1;
            }
            false
        };

        // Precompute backward-reachable input scalar bitmask (u128 supports up to 128 input scalars = 32 vec4s)
        // for every SSA instruction! Fallback to all-1s if ni > 128.
        if ni > 128 {
            for in_idx in 0..ni as usize {
                for k in 0..words_per_in {
                    let bits = (no - 32 * k as u32).min(32);
                    table[in_idx * words_per_in + k] = if bits == 32 { u32::MAX } else { (1 << bits) - 1 };
                }
            }
            return table;
        }
        let all_in_mask: u128 = if ni == 128 { u128::MAX } else { (1u128 << ni) - 1 };

        // Map each block to its control-dependence branch conditions (conservative: any conditional
        // branch `br` such that `b` is reachable from `br` and `b` does not post-dominate `br`).
        let mut cond_blks: Vec<(usize, V)> = Vec::new();
        for &b in &tree.order {
            if let Some(Term::CondBr(c, _, _)) = self.blocks[b].term {
                cond_blks.push((b, c));
            }
        }
        let mut blk_ctrl_deps: Vec<Vec<V>> = vec![Vec::new(); n_blocks];
        for &(cb, cv) in &cond_blks {
            let mut seen = vec![false; n_blocks];
            let mut work: Vec<usize> = successors(self.blocks[cb].term).iter().copied().collect();
            while let Some(cur) = work.pop() {
                if seen[cur] || cur == cb {
                    continue;
                }
                seen[cur] = true;
                if !post_dominates(cur, cb) {
                    blk_ctrl_deps[cur].push(cv);
                    work.extend(successors(self.blocks[cur].term).iter().copied());
                }
            }
        }

        // Seed input masks for `loadInput(4)`, `attributeAtVertex(137)`, and `EvaluateAttribute*(87..=89)`
        // (plus conservative `all_in_mask` for any unmodeled signature read).
        let sig_read_mask = |args: &[V]| -> u128 {
            if args.len() >= 4
                && let Some((_, sig_id)) = self.int_k(args[1])
                && let Some(el) = inputs.get(sig_id as usize)
                && let Some(base_row) = el.row
            {
                let row_off = self.int_k(args[2]).map(|(_, r)| r as u32);
                let col_off = self.int_k(args[3]).map(|(_, c)| c as u32);
                match (row_off, col_off) {
                    (Some(ro), Some(co)) => {
                        let sc = (base_row + ro) * 4 + u32::from(el.col) + co;
                        if sc < ni { 1u128 << sc } else { 0 }
                    }
                    _ => {
                        let mut m = 0u128;
                        for c in 0..u32::from(el.cols) {
                            let sc = base_row * 4 + u32::from(el.col) + c;
                            if sc < ni {
                                m |= 1u128 << sc;
                            }
                        }
                        m
                    }
                }
            } else {
                all_in_mask
            }
        };
        let mut in_deps = vec![0u128; n_insts];
        for &b in &tree.order {
            if !reached[b] {
                continue;
            }
            for &i in &self.blocks[b].body {
                if let Op::Call(f, args) = &self.insts[i as usize].op {
                    let fname = self.funcs[*f as usize].name.as_str();
                    let code = args.first().and_then(|&a| self.int_k(a)).map(|(_, c)| c);
                    let is_indexed_sig_read = (fname.starts_with("dx.op.loadInput.")
                        && code == Some(4))
                        || (fname.starts_with("dx.op.attributeAtVertex.") && code == Some(137))
                        || ((fname.starts_with("dx.op.evalSnapped.")
                            || fname.starts_with("dx.op.evalSampleIndex.")
                            || fname.starts_with("dx.op.evalCentroid."))
                            && matches!(code, Some(87 | 88 | 89)));
                    if is_indexed_sig_read {
                        in_deps[i as usize] |= sig_read_mask(args);
                    } else if fname.starts_with("dx.op.eval")
                        || fname.starts_with("dx.op.loadInput")
                        || fname.starts_with("dx.op.attributeAtVertex")
                    {
                        in_deps[i as usize] |= all_in_mask;
                    }
                }
            }
        }
        let val_deps = |v: V, deps: &[u128]| -> u128 {
            match v {
                V::Inst(i) => deps[i as usize],
                _ => 0,
            }
        };
        loop {
            let mut changed = false;
            for &b in &tree.order {
                if !reached[b] {
                    continue;
                }
                let mut phi_ctrl = 0u128;
                for &cv in &blk_ctrl_deps[b] {
                    phi_ctrl |= val_deps(cv, &in_deps);
                }
                for &p in &self.blocks[b].phis {
                    let mut m = in_deps[p as usize] | phi_ctrl;
                    if let Op::Phi(inc) = &self.insts[p as usize].op {
                        for &(v, pred_b) in inc {
                            m |= val_deps(v, &in_deps);
                            for &cv in &blk_ctrl_deps[pred_b] {
                                m |= val_deps(cv, &in_deps);
                            }
                        }
                    }
                    if m != in_deps[p as usize] {
                        in_deps[p as usize] = m;
                        changed = true;
                    }
                }
                for &i in &self.blocks[b].body {
                    let mut m = in_deps[i as usize];
                    for_each_operand(&self.insts[i as usize].op, |v| {
                        m |= val_deps(v, &in_deps);
                    });
                    // Wave/quad ops can implicitly depend on active lane control mask!
                    if let Op::Call(f, _) = &self.insts[i as usize].op {
                        let nm = self.funcs[*f as usize].name.as_str();
                        if nm.starts_with("dx.op.wave") || nm.starts_with("dx.op.quad")
                            || nm.starts_with("dx.op.sample.") || nm.starts_with("dx.op.deriv")
                        {
                            m |= phi_ctrl;
                        }
                    }
                    if m != in_deps[i as usize] {
                        in_deps[i as usize] = m;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // Collect discard(cond) input dependencies (discard affects all PS outputs in dxv!).
        let mut discard_deps = 0u128;
        for &b in &tree.order {
            if !reached[b] {
                continue;
            }
            let mut b_ctrl = 0u128;
            for &cv in &blk_ctrl_deps[b] {
                b_ctrl |= val_deps(cv, &in_deps);
            }
            for &i in &self.blocks[b].body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && self.funcs[*f as usize].name == "dx.op.discard"
                    && args.len() >= 2
                {
                    discard_deps |= b_ctrl | val_deps(args[1], &in_deps);
                }
            }
        }

        // Accumulate output bits for every reachable storeOutput(5).
        for &b in &tree.order {
            if !reached[b] {
                continue;
            }
            let mut b_ctrl = discard_deps;
            for &cv in &blk_ctrl_deps[b] {
                b_ctrl |= val_deps(cv, &in_deps);
            }
            for &i in &self.blocks[b].body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && self.funcs[*f as usize].name.starts_with("dx.op.storeOutput.")
                    && args.len() >= 5
                    && self.int_k(args[0]) == Some((32, 5))
                {
                    let deps = b_ctrl
                        | val_deps(args[2], &in_deps)
                        | val_deps(args[3], &in_deps)
                        | val_deps(args[4], &in_deps);
                    let mut out_scalars: Vec<u32> = Vec::new();
                    if let Some((_, sig_id)) = self.int_k(args[1])
                        && let Some(el) = outputs.get(sig_id as usize)
                        && let Some(base_row) = el.row
                    {
                        match (self.int_k(args[2]), self.int_k(args[3])) {
                            (Some((_, ro)), Some((_, co))) => {
                                let sc = (base_row + ro as u32) * 4 + u32::from(el.col) + co as u32;
                                if sc < no {
                                    out_scalars.push(sc);
                                }
                            }
                            _ => {
                                for c in 0..u32::from(el.cols) {
                                    let sc = base_row * 4 + u32::from(el.col) + c;
                                    if sc < no {
                                        out_scalars.push(sc);
                                    }
                                }
                            }
                        }
                    } else {
                        out_scalars.extend(0..no);
                    }
                    for in_sc in 0..ni {
                        if (deps >> in_sc) & 1 != 0 {
                            for &out_sc in &out_scalars {
                                table[(in_sc as usize) * words_per_in + (out_sc as usize) / 32] |=
                                    1u32 << (out_sc % 32);
                            }
                        }
                    }
                }
            }
        }
        table
    }

    fn sink_to_lca(&mut self) -> bool {
        if self.blocks.len() < 2 || self.insts.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        if tree.order.len() < 2 {
            return false;
        }
        let n_blocks = self.blocks.len();
        let mut depth = vec![0u32; n_blocks];
        for &b in &tree.order {
            if b != 0 && tree.idom[b] != usize::MAX {
                depth[b] = depth[tree.idom[b]] + 1;
            }
        }
        let mut block_loops: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
        let mut stack = Vec::new();
        let mut visited = vec![false; n_blocks];
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if !Self::dominates(&tree.idom, s, b) {
                    continue;
                }
                visited.fill(false);
                visited[s] = true;
                block_loops[s].push(s);
                if b != s {
                    visited[b] = true;
                    block_loops[b].push(s);
                    stack.push(b);
                    while let Some(cur) = stack.pop() {
                        for &p in &tree.preds[cur] {
                            if !visited[p] {
                                visited[p] = true;
                                block_loops[p].push(s);
                                stack.push(p);
                            }
                        }
                    }
                }
            }
        }
        for l in &mut block_loops {
            l.sort_unstable();
            l.dedup();
        }
        let moved = self.sink_to_lca_pass(&tree, &depth, &block_loops, false);
        if moved {
            self.sink_to_lca_pass(&tree, &depth, &block_loops, false);
        }
        moved
    }

    pub(crate) fn sink_to_lca_deep(&mut self) -> bool {
        if self.blocks.len() < 2 || self.insts.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        if tree.order.len() < 2 {
            return false;
        }
        let n_blocks = self.blocks.len();
        let mut depth = vec![0u32; n_blocks];
        for &b in &tree.order {
            if b != 0 && tree.idom[b] != usize::MAX {
                depth[b] = depth[tree.idom[b]] + 1;
            }
        }
        let mut block_loops: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
        let mut stack = Vec::new();
        let mut visited = vec![false; n_blocks];
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if !Self::dominates(&tree.idom, s, b) {
                    continue;
                }
                visited.fill(false);
                visited[s] = true;
                block_loops[s].push(s);
                if b != s {
                    visited[b] = true;
                    block_loops[b].push(s);
                    stack.push(b);
                    while let Some(cur) = stack.pop() {
                        for &pred in &tree.preds[cur] {
                            if !visited[pred] {
                                visited[pred] = true;
                                block_loops[pred].push(s);
                                stack.push(pred);
                            }
                        }
                    }
                }
            }
        }
        for l in &mut block_loops {
            l.sort_unstable();
            l.dedup();
        }
        let mut any = false;
        for _ in 0..4 {
            if self.sink_to_lca_pass(&tree, &depth, &block_loops, true) {
                any = true;
            } else {
                break;
            }
        }
        any
    }

    fn sink_to_lca_pass(&mut self, tree: &Tree, depth: &[u32], block_loops: &[Vec<usize>], deep: bool) -> bool {
        let dom_lca = |mut a: usize, mut b: usize| {
            while depth[a] > depth[b] {
                a = tree.idom[a];
            }
            while depth[b] > depth[a] {
                b = tree.idom[b];
            }
            while a != b {
                a = tree.idom[a];
                b = tree.idom[b];
            }
            a
        };
        let n_insts = self.insts.len();
        let n_blocks = self.blocks.len();
        let mut use_sites: Vec<Vec<(u32, usize)>> = vec![Vec::new(); n_insts];

        for &b in &tree.order {
            for &id in &self.blocks[b].phis {
                if let Op::Phi(ref inc) = self.insts[id as usize].op {
                    for &(v, pred_b) in inc {
                        if let V::Inst(op_id) = v
                            && (op_id as usize) < n_insts
                        {
                            use_sites[op_id as usize].push((u32::MAX, pred_b));
                        }
                    }
                }
            }
            for &id in &self.blocks[b].body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(op_id) = v
                        && (op_id as usize) < n_insts
                    {
                        use_sites[op_id as usize].push((id, b));
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c_id), _, _)) = self.blocks[b].term
                && (c_id as usize) < n_insts
            {
                use_sites[c_id as usize].push((u32::MAX, b));
            }
        }

        let mut moved = vec![false; n_insts];
        let mut prepend: Vec<Vec<u32>> = vec![Vec::new(); n_blocks];
        let mut any_moved = false;

        for &b in tree.order.iter().rev() {
            for &id in self.blocks[b].body.iter().rev() {
                if !self.is_lca_sinkable_op_mode(id, deep) {
                    continue;
                }
                let sites = &use_sites[id as usize];
                if sites.is_empty() {
                    continue;
                }
                if deep && sites.iter().any(|&(user, _)| user != u32::MAX && self.needs_neighbours(user)) {
                    continue;
                }
                let mut lca = sites[0].1;
                let mut valid = lca < n_blocks && (lca == 0 || tree.idom[lca] != usize::MAX);
                for &(_, ub) in &sites[1..] {
                    if ub >= n_blocks || (ub != 0 && tree.idom[ub] == usize::MAX) {
                        valid = false;
                        break;
                    }
                    lca = dom_lca(lca, ub);
                }
                if !valid || lca == b || !Self::dominates(&tree.idom, b, lca) {
                    continue;
                }
                if !block_loops[lca].iter().all(|h| block_loops[b].binary_search(h).is_ok()) {
                    continue;
                }
                moved[id as usize] = true;
                prepend[lca].push(id);
                any_moved = true;

                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(op_id) = v
                        && (op_id as usize) < n_insts
                    {
                        for (user, ub) in &mut use_sites[op_id as usize] {
                            if *user == id {
                                *ub = lca;
                            }
                        }
                    }
                });
            }
        }

        if !any_moved {
            return false;
        }
        for &b in &tree.order {
            if self.blocks[b].body.iter().any(|&id| moved[id as usize]) {
                self.blocks[b].body.retain(|&id| !moved[id as usize]);
            }
            if !prepend[b].is_empty() {
                prepend[b].reverse();
                let mut new_body = Vec::with_capacity(prepend[b].len() + self.blocks[b].body.len());
                new_body.extend_from_slice(&prepend[b]);
                new_body.extend_from_slice(&self.blocks[b].body);
                self.blocks[b].body = new_body;
            }
        }
        true
    }

    /// [`REUSE`]: hoists duplicate pure `createHandleFromHeap` / `annotateHandle`
    /// chains across sibling branches to their lowest common dominator when all
    /// operands already dominate that block, then lets `merge()` deduplicate them.
    fn hoist_heap_handles(&mut self) -> bool {
        let effects = self.effects();
        let global_uni = self.wave_uniform_set();
        let is_u = |v: V| match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(u) => global_uni[u as usize],
        };
        let is_safe_uniform_heap_handle = |args: &[V]| -> bool {
            args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0)))
                && args
                    .get(1)
                    .is_some_and(|&idx| is_u(idx) && self.is_clamped_heap_index(idx))
        };
        let is_pure_handle_op = |id: u32| -> bool {
            if self.class(&effects, id) != Effect::Pure {
                return false;
            }
            match &self.insts[id as usize].op {
                Op::Bin(op, ..) => !matches!(op, Bin::SDiv | Bin::UDiv | Bin::URem),
                Op::Cmp(..) | Op::Select(..) | Op::Cast(..) => true,
                Op::Call(f, args) => {
                    let f = &self.funcs[*f as usize];
                    let short = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                    f.attr == Some(Attr::ReadNone)
                        && !short.starts_with("deriv")
                        && (f.name != "dx.op.createHandleFromHeap"
                            || is_safe_uniform_heap_handle(args))
                }
                _ => false,
            }
        };

        let mut needed = vec![false; self.insts.len()];
        let mut work = Vec::new();
        for blk in &self.blocks {
            for &id in &blk.body {
                if !needed[id as usize]
                    && (self.is_host_table_read(id)
                        || matches!(
                            &self.insts[id as usize].op,
                            Op::Call(f, args)
                                if self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                                    && is_safe_uniform_heap_handle(args)
                        ))
                {
                    needed[id as usize] = true;
                    work.push(id);
                }
            }
        }
        if work.is_empty() {
            return false;
        }
        while let Some(id) = work.pop() {
            for_each_operand(&self.insts[id as usize].op, |v| {
                if let V::Inst(u) = v
                    && !needed[u as usize]
                    && is_pure_handle_op(u)
                {
                    needed[u as usize] = true;
                    work.push(u);
                }
            });
        }
        for blk in &self.blocks {
            for &id in &blk.body {
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && self.funcs[*f as usize].name == "dx.op.annotateHandle"
                    && let Some(&V::Inst(h)) = args.get(1)
                    && needed[h as usize]
                {
                    needed[id as usize] = true;
                }
            }
        }

        let cap_handle_hoist = self.pixel;
        let is_handle_call = |inst: &Inst, funcs: &[Func]| -> bool {
            matches!(
                &inst.op,
                Op::Call(f, _)
                    if matches!(
                        funcs[*f as usize].name.as_str(),
                        "dx.op.createHandleFromHeap" | "dx.op.annotateHandle"
                    )
            )
        };
        let mut any_changed = false;
        for _ in 0..8 {
            let tree = self.dominator_tree();
            if tree.order.len() < 3 {
                break;
            }
            let n = self.blocks.len();
            let mut depth = vec![0usize; n];
            for &b in tree.order.iter().skip(1) {
                depth[b] = depth[tree.idom[b]] + 1;
            }
            let lca_of = |mut a: usize, mut b: usize| -> usize {
                while depth[a] > depth[b] {
                    a = tree.idom[a];
                }
                while depth[b] > depth[a] {
                    b = tree.idom[b];
                }
                while a != b {
                    a = tree.idom[a];
                    b = tree.idom[b];
                }
                a
            };

            let mut def_block = vec![usize::MAX; self.insts.len()];
            for &b in &tree.order {
                for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    def_block[id as usize] = b;
                }
            }

            let mut index_by_key: HashMap<Key, usize> = HashMap::default();
            let mut groups: Vec<Vec<(usize, u32)>> = Vec::new();
            for &b in &tree.order {
                if b == 0 {
                    continue;
                }
                for &id in &self.blocks[b].body {
                    if !needed[id as usize] {
                        continue;
                    }
                    let Some(key) = self.key(id) else {
                        continue;
                    };
                    if let Some(&gi) = index_by_key.get(&key) {
                        groups[gi].push((b, id));
                    } else {
                        index_by_key.insert(key, groups.len());
                        groups.push(vec![(b, id)]);
                    }
                }
            }

            let mut handles_in_blk = vec![0usize; n];
            if cap_handle_hoist {
                for &b in &tree.order {
                    handles_in_blk[b] = self.blocks[b]
                        .body
                        .iter()
                        .filter(|&&id| {
                            matches!(
                                &self.insts[id as usize].op,
                                Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                            )
                        })
                        .count();
                }
            }

            let mut move_out = vec![false; self.insts.len()];
            let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
            let mut hoist_to: Vec<Vec<u32>> = vec![Vec::new(); n];
            let mut round_changed = false;

            for occs in groups {
                if occs.len() < 2 {
                    continue;
                }
                let first_b = occs[0].0;
                if occs.iter().all(|&(b, _)| b == first_b) {
                    continue;
                }
                let lca = occs.iter().skip(1).fold(first_b, |acc, &(b, _)| lca_of(acc, b));
                if occs.iter().any(|&(b, _)| b == lca) {
                    continue;
                }
                let rep = occs[0].1;
                if cap_handle_hoist && is_handle_call(&self.insts[rep as usize], &self.funcs) {
                    // Only hoist across immediate sibling branches (depth delta <= 2)
                    // and never flood Block 0 / a single dominator past 6 long-lived
                    // heap handles in pixel shaders (prevents SGPR spills; `R10 fd58300`).
                    let max_delta = occs
                        .iter()
                        .map(|&(b, _)| depth[b].saturating_sub(depth[lca]))
                        .max()
                        .unwrap_or(0);
                    if lca == 0 || max_delta > 2 || handles_in_blk[lca] >= 6 {
                        continue;
                    }
                }
                let mut ready = true;
                for_each_operand(&self.insts[rep as usize].op, |v| {
                    if let V::Inst(op) = v {
                        let db = def_block[op as usize];
                        if db == usize::MAX || !Self::dominates(&tree.idom, db, lca) {
                            ready = false;
                        }
                    }
                });
                if !ready {
                    continue;
                }
                if cap_handle_hoist
                    && matches!(
                        &self.insts[rep as usize].op,
                        Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                    )
                {
                    handles_in_blk[lca] += 1;
                }
                move_out[rep as usize] = true;
                hoist_to[lca].push(rep);
                for &(_, other) in &occs[1..] {
                    repl[other as usize] = Some(V::Inst(rep));
                }
                round_changed = true;
            }

            if !round_changed {
                break;
            }
            any_changed = true;
            for &b in &tree.order {
                self.blocks[b]
                    .body
                    .retain(|&id| !move_out[id as usize] && repl[id as usize].is_none());
                if !hoist_to[b].is_empty() {
                    self.blocks[b].body.extend(hoist_to[b].iter().copied());
                }
            }
            for blk in &mut self.blocks {
                for &id in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut self.insts[id as usize].op, |v| resolve(&repl, v));
                }
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
        }
        any_changed
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let narrow16 = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Half | TypeDef::Int(16));
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.native_16bit |= narrow16(inst.ty);
                for_each_operand(&inst.op, |v| {
                    let t = self.type_of(v);
                    u.int64 |= wide(t);
                    u.native_16bit |= narrow16(t);
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("wave") || name.starts_with("quad") {
                    u.wave_ops = true;
                } else if name == "createHandleFromHeap" {
                    match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    }
                } else if name == "annotateHandle" {
                    if let Some((kind, _)) = annotation(V::Inst(i)) {
                        u.rovs |= kind & 0x2000 != 0;
                        u.raw_buffers |= matches!(kind & 0xF, 11 | 12);
                    }
                } else if name.starts_with("rawBuffer") {
                    u.raw_buffers = true;
                } else if name.starts_with("atomic") && name.ends_with(".i64") {
                    u.atomic64 = true;
                } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                    u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                        |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                    );
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let placed = self.placed();
        for (i, inst) in self.insts.iter_mut().enumerate() {
            if !placed[i]
                && let Op::Call(f, _) = &mut inst.op
            {
                *f = u32::MAX;
            }
        }
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = &mut self.insts[i as usize].op {
                    *f = new[*f as usize];
                }
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}


impl Module {
    /// For `LARP_RR_RT_BLEND`: adjusts the title's opaque RT reflection temporal
    /// history blend `FMad(history - current, history_weight, current)` (where
    /// `history_weight` derives from `FMax(0.25, ...)`):
    /// - `cap <= 0.0`: replaces the `FMad`s with `current` directly (raw 1-frame
    ///   input; `drop_dead` strips the unused history gathers).
    /// - `0.0 < cap < 1.0`: clamps `history_weight` via `FMin(weight, cap)`
    ///   (e.g. `0.75` = ~4 frames of parallax-reprojected accumulation so
    ///   half-res 0.25-spp rays reach ~1.0 spp without 31-frame lag/smearing).
    pub(crate) fn cap_rt_temporal_resolve(&mut self, cap: f32) -> usize {
        let (Some(&bin_f32), Some(&ter_f32)) = (
            self.func_ids.get("dx.op.binary.f32"),
            self.func_ids.get("dx.op.tertiary.f32"),
        ) else {
            return 0;
        };
        let is_i32 = |consts: &[(Ty, Const)], v: V, want: i64| {
            matches!(v, V::Const(c) if matches!(consts.get(c as usize), Some((_, Const::Int(k))) if *k == want))
        };
        let strip_bitcast = |insts: &[Inst], mut v: V| -> V {
            for _ in 0..4 {
                if let V::Inst(id) = v
                    && let Some(Inst { op: Op::Cast(Cast::Bitcast, inner), .. }) = insts.get(id as usize)
                {
                    v = *inner;
                } else {
                    break;
                }
            }
            v
        };
        let is_f32_bits = |insts: &[Inst], types: &[TypeDef], consts: &[(Ty, Const)], v: V, want: u32| {
            let raw = strip_bitcast(insts, v);
            let V::Const(c) = raw else { return false };
            match consts.get(c as usize) {
                Some((_, Const::Float(b))) => *b == want,
                Some((ty, Const::Int(k))) => {
                    types.get(ty.0 as usize) == Some(&TypeDef::Int(32))
                        && (*k as u32) == want
                }
                _ => false,
            }
        };
        let is_f32_ty = |types: &[TypeDef], ty: Ty| {
            matches!(types.get(ty.0 as usize), Some(TypeDef::Float))
        };
        let is_unit_f32 = |insts: &[Inst], types: &[TypeDef], consts: &[(Ty, Const)], v: V| {
            let V::Const(c) = strip_bitcast(insts, v) else { return false };
            let bits = match consts.get(c as usize) {
                Some((_, Const::Float(b))) => *b,
                Some((ty, Const::Int(k))) if types.get(ty.0 as usize) == Some(&TypeDef::Int(32)) => *k as u32,
                _ => return false,
            };
            (0.0..=1.0).contains(&f32::from_bits(bits))
        };
        let is_lerp_diff = |insts: &[Inst], types: &[TypeDef], diff: V, current: V| -> bool {
            let V::Inst(did) = strip_bitcast(insts, diff) else {
                return false;
            };
            let Some(inst) = insts.get(did as usize) else {
                return false;
            };
            is_f32_ty(types, inst.ty)
                && matches!(
                    &inst.op,
                    Op::Bin(Bin::Sub, _, rhs, _)
                        if strip_bitcast(insts, *rhs) == strip_bitcast(insts, current)
                )
        };
        let placed = self.placed();
        let mut weights = crate::det::HashSet::default();
        let mut fmax_pairs: Vec<(V, V, V)> = Vec::new();
        for (i, inst) in self.insts.iter().enumerate() {
            if placed[i]
                && let Op::Call(f, args) = &inst.op
                && *f == bin_f32
                && args.len() == 3
                && is_i32(&self.consts, args[0], 35)
                && (is_f32_bits(&self.insts, &self.types, &self.consts, args[1], 0x3E80_0000)
                    || is_f32_bits(&self.insts, &self.types, &self.consts, args[2], 0x3E80_0000))
            {
                let v = V::Inst(i as u32);
                weights.insert(v);
                fmax_pairs.push((v, args[1], args[2]));
            }
        }
        if weights.is_empty() {
            return 0;
        }
        // Only propagate through lossless bitcasts, max_min signed-zero fixup
        // Select(Oeq(a, b), bitcast(and(bitcast(a), bitcast(b))), fmax), or
        // Select/Phi where every other arm is also a weight or 0.0. Never
        // propagate through arbitrary EXEC-masked selects or register-reuse phis.
        let is_signed_zero_fixup = |insts: &[Inst], cond: V, t: V, f: V| -> bool {
            let V::Inst(cid) = cond else { return false };
            let Some(Inst { op: Op::Cmp(pred::OEQ, ca, cb), .. }) = insts.get(cid as usize) else {
                return false;
            };
            let matches_fmax = fmax_pairs.iter().any(|&(fv, a, b)| {
                f == fv && ((*ca == a && *cb == b) || (*ca == b && *cb == a))
            });
            if !matches_fmax {
                return false;
            }
            let V::Inst(tid) = strip_bitcast(insts, t) else {
                return false;
            };
            matches!(
                insts.get(tid as usize).map(|inst| &inst.op),
                Some(Op::Bin(Bin::And, ba, bb, _))
                    if (strip_bitcast(insts, *ba) == strip_bitcast(insts, *ca)
                        && strip_bitcast(insts, *bb) == strip_bitcast(insts, *cb))
                        || (strip_bitcast(insts, *ba) == strip_bitcast(insts, *cb)
                            && strip_bitcast(insts, *bb) == strip_bitcast(insts, *ca))
            )
        };
        loop {
            let before = weights.len();
            for (i, inst) in self.insts.iter().enumerate() {
                let propagate = placed[i] && match &inst.op {
                    Op::Cast(Cast::Bitcast, x) => weights.contains(x),
                    Op::Select(cond, a, b) => {
                        (weights.contains(a) && weights.contains(b))
                            || is_signed_zero_fixup(&self.insts, *cond, *a, *b)
                            || (weights.contains(a)
                                && is_f32_bits(&self.insts, &self.types, &self.consts, *b, 0))
                            || (weights.contains(b)
                                && is_f32_bits(&self.insts, &self.types, &self.consts, *a, 0))
                            || (weights.contains(a) && is_unit_f32(&self.insts, &self.types, &self.consts, *b))
                            || (weights.contains(b) && is_unit_f32(&self.insts, &self.types, &self.consts, *a))
                    }
                    Op::Phi(arms) => {
                        !arms.is_empty()
                            && arms.iter().any(|(v, _)| weights.contains(v))
                            && arms.iter().all(|(v, _)| {
                                weights.contains(v)
                                    || is_f32_bits(&self.insts, &self.types, &self.consts, *v, 0)
                            })
                    }
                    _ => false,
                };
                if propagate {
                    weights.insert(V::Inst(i as u32));
                }
            }
            if weights.len() == before {
                break;
            }
        }
        let match_lerp_fmad =
            |insts: &[Inst], types: &[TypeDef], consts: &[(Ty, Const)], op: &Op| -> Option<(usize, V, V)> {
                let Op::Call(f, args) = op else { return None };
                if *f != ter_f32 || args.len() != 4 || !is_i32(consts, args[0], 46) {
                    return None;
                }
                if weights.contains(&args[1]) && is_lerp_diff(insts, types, args[2], args[3]) {
                    Some((1, args[1], args[3]))
                } else if weights.contains(&args[2]) && is_lerp_diff(insts, types, args[1], args[3]) {
                    Some((2, args[2], args[3]))
                } else {
                    None
                }
            };
        if cap <= 0.0 {
            let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
            let mut replaced = 0usize;
            for (i, inst) in self.insts.iter().enumerate() {
                if placed[i]
                    && let Some((_, _, current)) = match_lerp_fmad(&self.insts, &self.types, &self.consts, &inst.op)
                {
                    repl[i] = Some(current);
                    replaced += 1;
                }
            }
            if replaced == 0 {
                return 0;
            }
            for blk in &mut self.blocks {
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for blk in blocks {
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                }
            }
            return replaced;
        }

        // Clamp mode (`0.0 < cap < 1.0`): insert `FMin(weight, cap)` right before
        // each matched `FMad` in its block (reusing one clamp per `(block, weight)`).
        let op_fmin = self.i32(36);
        let c_cap = self.f32(cap.to_bits());
        let f32t = self.float();
        let mut clamped_count = 0usize;
        for b in 0..self.blocks.len() {
            let mut new_body = Vec::with_capacity(self.blocks[b].body.len() + 2);
            let mut clamped_in_block: crate::det::HashMap<V, V> = crate::det::HashMap::default();
            let old_body = std::mem::take(&mut self.blocks[b].body);
            for inst_id in old_body {
                let matched_slot = match_lerp_fmad(
                    &self.insts,
                    &self.types,
                    &self.consts,
                    &self.insts[inst_id as usize].op,
                )
                .map(|(slot, w, _)| (slot, w));
                if let Some((slot, w)) = matched_slot {
                    let capped = *clamped_in_block.entry(w).or_insert_with(|| {
                        let new_id = self.insts.len() as u32;
                        self.insts.push(super::Inst {
                            ty: f32t,
                            op: Op::Call(bin_f32, vec![op_fmin, w, c_cap]),
                        });
                        new_body.push(new_id);
                        V::Inst(new_id)
                    });
                    if let Op::Call(_, args) = &mut self.insts[inst_id as usize].op {
                        args[slot] = capped;
                    }
                    clamped_count += 1;
                }
                new_body.push(inst_id);
            }
            self.blocks[b].body = new_body;
        }
        clamped_count
    }

    /// For `LARP_RR_RT_BLEND=0` (`raw`/`bypass`): forces
    /// `SpatialFilter_Std` (`63381c3250b287fa`) and `SpatialFilter`
    /// (`ff6fdf23ce0b9048`) onto their built-in `num_spatial_samples == 0`
    /// mirror fast-path by replacing the `i32` sample count feeding the
    /// `0x915F_77F5` (`-1856014347`) PCG spatial neighbor blur loop with `0`.
    ///
    /// Pre-blurring 1-ray-per-`2x2`-quad GGX Monte Carlo noise across a wide
    /// frame-animated PCG kernel turns uncorrelated pixel noise into multi-pixel
    /// flickering blotches ("boiling") that DLSS-RR Preset F preserves as real
    /// animated lighting. With `num_spatial_samples == 0`, every pixel in each
    /// `2x2` quad reads its quad's unblurred center ray (`weight = 1.0`) while
    /// keeping sky fallback, YCoCg->RGB decode, and hit-distance/normal writes.
    pub(crate) fn bypass_rt_spatial_filter(&mut self) -> usize {
        const PCG_MUL: u64 = 0x915F_77F5;
        let has_pcg_mul = |m: &Self, mut blk: usize| -> bool {
            if m.blocks[blk].body.is_empty()
                && let Some(Term::Br(next)) = m.blocks[blk].term
            {
                blk = next;
            }
            m.blocks[blk].body.iter().any(|&id| {
                matches!(
                    m.insts[id as usize].op,
                    Op::Bin(Bin::Mul, a, b, _)
                        if m.int_k(a) == Some((32, PCG_MUL)) || m.int_k(b) == Some((32, PCG_MUL))
                )
            })
        };
        let mut targets = Vec::new();
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(V::Inst(cmp_id), t_blk, f_blk)) = self.blocks[b].term else {
                continue;
            };
            if t_blk == f_blk {
                continue;
            }
            let Op::Cmp(p, a, b_op) = self.insts[cmp_id as usize].op else {
                continue;
            };
            let pcg_blk = match p {
                pred::NE => t_blk,
                pred::EQ => f_blk,
                _ => continue,
            };
            let sample_inst = if self.int_k(a) == Some((32, 0)) {
                b_op
            } else if self.int_k(b_op) == Some((32, 0)) {
                a
            } else {
                continue;
            };
            let V::Inst(sample_id) = sample_inst else {
                continue;
            };
            if self.int_bits(self.insts[sample_id as usize].ty) == Some(32)
                && has_pcg_mul(self, pcg_blk)
                && !targets.contains(&sample_id)
            {
                targets.push(sample_id);
            }
        }
        if targets.is_empty() {
            return 0;
        }
        let zero = self.i32(0);
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        for &id in &targets {
            repl[id as usize] = Some(zero);
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        targets.len()
    }
}



struct RawRead {
    inst: u32,
    func: u32,
    handle: V,
    align: V,
    terms: Vec<V>,
    offset: u32,
    width: u32,
}

impl Module {
    fn undef_value(&self, v: V) -> bool {
        matches!(v, V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef))
    }

    fn unary_arg(&self, v: V, name: &str, opcode: i64) -> Option<V> {
        let &[code, x] = self.call_args(v, name)? else {
            return None;
        };
        (self.int_value(code) == Some(opcode)).then_some(x)
    }

    fn binary_i32_operands(&self, op: &Op, opcode: i64) -> Option<(V, V)> {
        let Op::Call(f, args) = op else { return None };
        let [code, a, b] = args[..] else {
            return None;
        };
        (self.int_value(code) == Some(opcode) && self.func_name(*f) == "dx.op.binary.i32")
            .then_some((a, b))
    }

    fn umin_limit(&self, op: &Op) -> Option<(V, u64)> {
        let (a, b) = self.binary_i32_operands(op, 40)?;
        self.int_k(b)
            .map(|(_, limit)| (a, limit))
            .or_else(|| self.int_k(a).map(|(_, limit)| (b, limit)))
    }

    fn low_bits_zero_b(&self, v: V, count: u32, depth: u32) -> bool {
        if count == 0 {
            return true;
        }
        if count >= 32 {
            return self.int_k(v).is_some_and(|(_, k)| k == 0);
        }
        let mask = (1u64 << count) - 1;
        if let Some((_, k)) = self.int_k(v) {
            return k & mask == 0;
        }
        if depth == 0 {
            return false;
        }
        let Some(op) = self.op_of(v) else {
            return false;
        };
        match *op {
            Op::Bin(Bin::Shl, _, shift, _) => self.int_k(shift).is_some_and(|(_, s)| s >= u64::from(count)),
            Op::Bin(Bin::And, a, b, _) => {
                self.low_bits_zero_b(a, count, depth - 1) || self.low_bits_zero_b(b, count, depth - 1)
            }
            Op::Bin(Bin::Or | Bin::Xor | Bin::Add | Bin::Sub, a, b, _) => {
                self.low_bits_zero_b(a, count, depth - 1) && self.low_bits_zero_b(b, count, depth - 1)
            }
            Op::Bin(Bin::Mul, a, b, _) => {
                let tz = |x: V| self.int_k(x).map_or(0, |(_, k)| (k as u32).trailing_zeros());
                let ka = tz(a);
                let kb = tz(b);
                ka >= count
                    || kb >= count
                    || (ka > 0 && self.low_bits_zero_b(b, count.saturating_sub(ka), depth - 1))
                    || (kb > 0 && self.low_bits_zero_b(a, count.saturating_sub(kb), depth - 1))
                    || self.low_bits_zero_b(a, count, depth - 1)
                    || self.low_bits_zero_b(b, count, depth - 1)
            }
            Op::Select(_, a, b) => {
                self.low_bits_zero_b(a, count, depth - 1) && self.low_bits_zero_b(b, count, depth - 1)
            }
            _ => false,
        }
    }

    fn add_cannot_wrap_b(&self, a: V, b: V, bits: u32, depth: u32) -> bool {
        let cap = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
        let ma = self.unsigned_max(a, bits, depth);
        let mb = self.unsigned_max(b, bits, depth);
        ma.checked_add(mb).is_some_and(|sum| sum <= cap)
    }

    fn nonwrapping_max_sum_b(&self, op: &Op) -> Option<V> {
        let (a, b) = self.binary_i32_operands(op, 39)?;
        for (sum, term) in [(a, b), (b, a)] {
            if let Some(&Op::Bin(Bin::Add, x, y, _)) = self.op_of(sum)
                && (term == x || term == y)
                && self.add_cannot_wrap_b(x, y, 32, 8)
            {
                return Some(sum);
            }
        }
        None
    }

    fn rewrite_values_b(&mut self, repl: &[Option<V>]) {
        for blk in &mut self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut self.insts[id as usize].op, |v| resolve(repl, v));
            }
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(repl, c), t, f));
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = resolve(repl, *v);
            }
        }
    }

    fn instruction_uses_b(&self) -> Vec<u32> {
        let mut uses = vec![0u32; self.insts.len()];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term {
                uses[c as usize] += 1;
            }
        }
        uses
    }

    fn merge_linear_blocks(&mut self) -> bool {
        if self.blocks.len() < 2 {
            return false;
        }
        let reached = self.reached();
        let mut incoming_edges = vec![0usize; self.blocks.len()];
        for (b, block) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &to in successors(block.term).iter() {
                incoming_edges[to] += 1;
            }
        }
        let mut repl = vec![None; self.insts.len()];
        let mut merged_any = false;
        for b in (0..self.blocks.len()).filter(|&b| reached[b]) {
            while let Some(Term::Br(to)) = self.blocks[b].term {
                if to == 0 || to == b || incoming_edges[to] != 1 {
                    break;
                }
                let next = std::mem::take(&mut self.blocks[to]);
                for i in next.phis {
                    let Op::Phi(incoming) = &self.insts[i as usize].op else {
                        unreachable!()
                    };
                    let &[(value, from)] = incoming.as_slice() else {
                        unreachable!("one incoming edge")
                    };
                    debug_assert_eq!(from, b);
                    repl[i as usize] = Some(value);
                }
                self.blocks[b].body.extend(next.body);
                self.blocks[b].term = next.term;
                for &succ in successors(next.term).iter() {
                    for &i in &self.blocks[succ].phis {
                        let Op::Phi(incoming) = &mut self.insts[i as usize].op else {
                            unreachable!()
                        };
                        for (_, from) in incoming {
                            if *from == to {
                                *from = b;
                            }
                        }
                    }
                }
                incoming_edges[to] = 0;
                merged_any = true;
            }
        }
        if repl.iter().any(Option::is_some) {
            self.rewrite_values_b(&repl);
        }
        merged_any
    }

    /// #2512: a discard is idempotent for the exact same SSA predicate in one
    /// block. Keep its first position relative to every side effect.
    fn dedup_discards(&mut self) -> bool {
        if !self.pixel {
            return false;
        }
        let Some(discard) = self.funcs.iter().position(|f| f.name == "dx.op.discard") else {
            return false;
        };
        let mut seen = Vec::new();
        let mut changed = false;
        for b in 0..self.blocks.len() {
            seen.clear();
            let mut body = std::mem::take(&mut self.blocks[b].body);
            let before = body.len();
            body.retain(|&id| {
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    return true;
                };
                if *f as usize != discard || args.len() != 2 {
                    return true;
                }
                let cond = args[1];
                if self.int_k(cond) == Some((1, 0)) || seen.contains(&cond) {
                    return false;
                }
                if matches!(cond, V::Inst(_)) {
                    seen.push(cond);
                }
                true
            });
            changed |= body.len() != before;
            self.blocks[b].body = body;
        }
        changed
    }

    /// Contracts single-use, same-block `fmul` + `fadd` (and `fmul` + `fsub`
    /// with a finite constant) into `dx.op.tertiary.f32(FMad)` ONLY for
    /// instructions outside [`Module::strict_fp_insts`], preserving 100%
    /// bit-exact `SV_Position`, `SV_Depth*`, and `isSpecialFloat`/`ord`/`uno`.
    fn contract_non_strict_fmad(&mut self) -> bool {
        let strict_fp = self.strict_fp_insts();
        let reached = self.reached();
        let mut uses = vec![0u32; self.insts.len()];
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for &id in &blk.body {
                def_block[id as usize] = b;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                uses[u as usize] += 1;
            }
        }
        let mut fmad_decl: Option<(u32, V)> = None;
        let mut contracted: HashSet<u32> = HashSet::default();
        let mut changed = false;
        let num_blocks = self.blocks.len();
        for b in 0..num_blocks {
            if !reached[b] {
                continue;
            }
            for pos in 0..self.blocks[b].body.len() {
                let i = self.blocks[b].body[pos];
                if strict_fp[i as usize]
                    || !matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float)
                {
                    continue;
                }
                let fmad_operands = match self.insts[i as usize].op {
                    Op::Bin(Bin::Add, a, b_op, _) => {
                        let single_mul = |v: V| -> Option<(V, V)> {
                            let V::Inst(mi) = v else { return None };
                            if uses[mi as usize] != 1
                                || def_block[mi as usize] != b
                                || strict_fp[mi as usize]
                            {
                                return None;
                            }
                            match self.insts[mi as usize].op {
                                Op::Bin(Bin::Mul, x, y, _) => Some((x, y)),
                                _ => None,
                            }
                        };
                        if let Some((x, y)) = single_mul(a) {
                            Some((x, y, b_op))
                        } else if let Some((x, y)) = single_mul(b_op) {
                            Some((x, y, a))
                        } else {
                            None
                        }
                    }
                    Op::Bin(Bin::Sub, a, b_op, _) => {
                        let single_mul = |v: V| -> Option<(V, V)> {
                            let V::Inst(mi) = v else { return None };
                            if uses[mi as usize] != 1
                                || def_block[mi as usize] != b
                                || strict_fp[mi as usize]
                            {
                                return None;
                            }
                            match self.insts[mi as usize].op {
                                Op::Bin(Bin::Mul, x, y, _) => Some((x, y)),
                                _ => None,
                            }
                        };
                        if let Some((x, y)) = single_mul(a)
                            && let Some(kb) = self.float_k(b_op).filter(|v| v.is_finite())
                        {
                            Some((x, y, self.f32((-kb).to_bits())))
                        } else if let Some((x, y)) = single_mul(b_op) {
                            if let Some(kx) = self.float_k(x).filter(|v| v.is_finite()) {
                                Some((self.f32((-kx).to_bits()), y, a))
                            } else if let Some(ky) = self.float_k(y).filter(|v| v.is_finite()) {
                                Some((x, self.f32((-ky).to_bits()), a))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some((x, y, z)) = fmad_operands {
                    let (fmad_fn, k46) = *fmad_decl.get_or_insert_with(|| {
                        let f32t = self.float();
                        let i32t = self.int(32);
                        let sig = self.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
                        self.ptr(sig);
                        let V::Func(f) =
                            self.function("dx.op.tertiary.f32", sig, Some(Attr::ReadNone), false)
                        else {
                            unreachable!()
                        };
                        (f, self.i32(46))
                    });
                    self.insts[i as usize].op = Op::Call(fmad_fn, vec![k46, x, y, z]);
                    contracted.insert(i);
                    changed = true;
                }
            }
        }
        self.forget_hints(|id| contracted.contains(&id));
        changed
    }

    fn is_diamond_movable_pure(&self, effects: &[Effect], idx: u32) -> bool {
        if self.class(effects, idx) != Effect::Pure {
            return false;
        }
        match &self.insts[idx as usize].op {
            Op::Bin(Bin::SDiv | Bin::UDiv | Bin::URem, ..) => false,
            Op::Call(f, args) => {
                let name = self.func_name(*f);
                let short = name.strip_prefix("dx.op.").unwrap_or(name);
                if short.starts_with("deriv")
                    || short.starts_with("quad")
                    || short.starts_with("wave")
                {
                    return false;
                }
                if name == "dx.op.unary.f32"
                    && args
                        .first()
                        .and_then(|&v| self.int_k(v))
                        .is_some_and(|(_, k)| matches!(k, 83..=86))
                {
                    return false;
                }
                if name == "dx.op.createHandleFromHeap" {
                    let non_uniform = args
                        .get(3)
                        .is_some_and(|&v| self.int_k(v) == Some((1, 1)));
                    return !non_uniform && args.get(1).is_some_and(|&v| self.int_k(v).is_some());
                }
                if self.is_host_table_read(idx) {
                    return false;
                }
                if short.starts_with("cbufferLoadLegacy") {
                    // Only bound constant views are guaranteed safe to relocate across arms.
                    let is_bound = args.get(1).is_some_and(|&h| {
                        self.call_args(h, "dx.op.createHandleFromBinding").is_some()
                            || self
                                .call_args(h, "dx.op.annotateHandle")
                                .and_then(|a| a.get(1))
                                .is_some_and(|&inner| {
                                    self.call_args(inner, "dx.op.createHandleFromBinding").is_some()
                                })
                    });
                    return is_bound;
                }
                true
            }
            _ => true,
        }
    }

    fn fuse_same_cond_diamonds(&mut self) -> bool {
        let mut any_changed = false;
        for _round in 0..32 {
            if self.blocks.len() < 4 {
                break;
            }
            let tree = self.dominator_tree();
            let effects = self.effects();
            let nb = self.blocks.len();
            let mut use_sites: Vec<Vec<(usize, Option<u32>)>> = vec![Vec::new(); self.insts.len()];
            for &b in &tree.order {
                for &p in &self.blocks[b].phis {
                    for_each_operand(&self.insts[p as usize].op, |v| {
                        if let V::Inst(u) = v {
                            use_sites[u as usize].push((b, Some(p)));
                        }
                    });
                }
                for &id in &self.blocks[b].body {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            use_sites[u as usize].push((b, Some(id)));
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(u), _, _)) = self.blocks[b].term {
                    use_sites[u as usize].push((b, None));
                }
            }

            let collect_region = |start: usize,
                                  entry: usize,
                                  join: usize,
                                  blocks: &[super::Block],
                                  tree: &Tree|
             -> Option<(Vec<usize>, usize)> {
                if start == join {
                    return Some((Vec::new(), entry));
                }
                if start == 0
                    || start == entry
                    || tree.preds[start].len() != 1
                    || tree.preds[start][0] != entry
                    || tree.idom[start] != entry
                {
                    return None;
                }
                let mut reg = Vec::new();
                let mut seen = HashSet::default();
                let mut stack = vec![start];
                seen.insert(start);
                let mut exit: Option<usize> = None;
                while let Some(b) = stack.pop() {
                    if !Self::dominates(&tree.idom, start, b) {
                        return None;
                    }
                    reg.push(b);
                    let Some(term) = blocks[b].term else {
                        return None;
                    };
                    for &s in successors(Some(term)).iter() {
                        if s == join {
                            if !matches!(term, Term::Br(x) if x == join) {
                                return None;
                            }
                            if let Some(prev) = exit
                                && prev != b
                            {
                                return None;
                            }
                            exit = Some(b);
                        } else if seen.insert(s) {
                            stack.push(s);
                        }
                    }
                }
                let exit = exit?;
                Some((reg, exit))
            };

            let mut touched = vec![false; nb];
            let mut round_changed = false;

            for &entry in &tree.order {
                if touched[entry] {
                    continue;
                }
                let Some(Term::CondBr(c1, t1, f1)) = self.blocks[entry].term else {
                    continue;
                };
                if t1 == f1 {
                    continue;
                }
                let join1_cand = if tree.preds[t1].len() == 2 && tree.preds[t1].contains(&entry) {
                    Some(t1)
                } else if tree.preds[f1].len() == 2 && tree.preds[f1].contains(&entry) {
                    Some(f1)
                } else {
                    let mut cur = t1;
                    let mut steps = 0;
                    let mut found = None;
                    while steps < 16 {
                        steps += 1;
                        match self.blocks[cur].term {
                            Some(Term::Br(next)) => {
                                if tree.preds[next].len() == 2
                                    && Self::dominates(&tree.idom, entry, next)
                                {
                                    found = Some(next);
                                    break;
                                }
                                cur = next;
                            }
                            _ => break,
                        }
                    }
                    found
                };
                let Some(join1) = join1_cand else {
                    continue;
                };
                if join1 == 0
                    || join1 == entry
                    || touched[join1]
                    || tree.preds[join1].len() != 2
                    || !Self::dominates(&tree.idom, entry, join1)
                {
                    continue;
                }
                let Some((reg_t1, pred_t1)) = collect_region(t1, entry, join1, &self.blocks, &tree)
                else {
                    continue;
                };
                let Some((reg_f1, pred_f1)) = collect_region(f1, entry, join1, &self.blocks, &tree)
                else {
                    continue;
                };
                if pred_t1 == pred_f1
                    || !tree.preds[join1].contains(&pred_t1)
                    || !tree.preds[join1].contains(&pred_f1)
                {
                    continue;
                }
                if reg_t1.iter().chain(&reg_f1).any(|&b| touched[b]) {
                    continue;
                }

                let Some(Term::CondBr(c2, raw_t2, raw_f2)) = self.blocks[join1].term else {
                    continue;
                };
                if raw_t2 == raw_f2 {
                    continue;
                }
                let (t2, f2) = if c2 == c1 {
                    (raw_t2, raw_f2)
                } else if self.bool_not(c2) == Some(c1) || self.bool_not(c1) == Some(c2) {
                    (raw_f2, raw_t2)
                } else {
                    continue;
                };

                let join2_cand = if tree.preds[t2].len() == 2 && tree.preds[t2].contains(&join1) {
                    Some(t2)
                } else if tree.preds[f2].len() == 2 && tree.preds[f2].contains(&join1) {
                    Some(f2)
                } else {
                    let mut cur = t2;
                    let mut steps = 0;
                    let mut found = None;
                    while steps < 16 {
                        steps += 1;
                        match self.blocks[cur].term {
                            Some(Term::Br(next)) => {
                                if tree.preds[next].len() == 2
                                    && Self::dominates(&tree.idom, join1, next)
                                {
                                    found = Some(next);
                                    break;
                                }
                                cur = next;
                            }
                            _ => break,
                        }
                    }
                    found
                };
                let Some(join2) = join2_cand else {
                    continue;
                };
                if join2 == 0
                    || join2 == entry
                    || join2 == join1
                    || touched[join2]
                    || tree.preds[join2].len() != 2
                    || !Self::dominates(&tree.idom, join1, join2)
                {
                    continue;
                }
                let Some((reg_t2, pred_t2)) = collect_region(t2, join1, join2, &self.blocks, &tree)
                else {
                    continue;
                };
                let Some((reg_f2, pred_f2)) = collect_region(f2, join1, join2, &self.blocks, &tree)
                else {
                    continue;
                };
                if pred_t2 == pred_f2
                    || !tree.preds[join2].contains(&pred_t2)
                    || !tree.preds[join2].contains(&pred_f2)
                {
                    continue;
                }
                if reg_t2.iter().chain(&reg_f2).any(|&b| {
                    touched[b]
                        || b == entry
                        || b == join1
                        || b == join2
                        || reg_t1.contains(&b)
                        || reg_f1.contains(&b)
                }) {
                    continue;
                }
                if reg_t1.contains(&join2) || reg_f1.contains(&join2) {
                    continue;
                }
                // In large compute shaders near occupancy cliffs (e.g. GI 940c2635 at 80 GPR / 24 w/SM),
                // fusing two diamonds whose arms perform memory/texture loads extends live ranges across
                // both latency regions and pushes ptxas over the 80 -> 96 GPR cliff.
                if !self.pixel && self.insts.len() >= 1500 {
                    let arms_have_mem = reg_t1
                        .iter()
                        .chain(&reg_f1)
                        .chain(&reg_t2)
                        .chain(&reg_f2)
                        .any(|&b| {
                            self.blocks[b]
                                .body
                                .iter()
                                .any(|&id| self.class(&effects, id) != Effect::Pure)
                        });
                    if arms_have_mem {
                        continue;
                    }
                }

                let join1_phis_set: HashSet<u32> = self.blocks[join1].phis.iter().copied().collect();
                let join1_body_set: HashSet<u32> = self.blocks[join1].body.iter().copied().collect();
                let reg_t2_set: HashSet<usize> = reg_t2.iter().copied().collect();
                let reg_f2_set: HashSet<usize> = reg_f2.iter().copied().collect();
                let join2_phis_set: HashSet<u32> = self.blocks[join2].phis.iter().copied().collect();

                let mut placement: HashMap<u32, u8> = HashMap::default();
                let mut sink_t2: Vec<u32> = Vec::new();
                let mut sink_f2: Vec<u32> = Vec::new();
                let mut sink_j2: Vec<u32> = Vec::new();
                let mut hoist_e: Vec<u32> = Vec::new();
                let mut ok = true;

                for &m in self.blocks[join1].body.iter().rev() {
                    if !self.is_diamond_movable_pure(&effects, m) {
                        ok = false;
                        break;
                    }
                    let mut in_t2 = false;
                    let mut in_f2 = false;
                    let mut in_j2 = false;
                    let mut in_entry = false;
                    let mut bad_use = false;
                    for &(ub, uinst) in &use_sites[m as usize] {
                        if ub == join1 {
                            if let Some(ui) = uinst {
                                if let Some(&pl) = placement.get(&ui) {
                                    match pl {
                                        0 => in_t2 = true,
                                        1 => in_f2 = true,
                                        2 => in_j2 = true,
                                        3 => in_entry = true,
                                        _ => bad_use = true,
                                    }
                                } else {
                                    bad_use = true;
                                }
                            } else {
                                in_entry = true;
                            }
                        } else if reg_t2_set.contains(&ub) {
                            in_t2 = true;
                        } else if reg_f2_set.contains(&ub) {
                            in_f2 = true;
                        } else if ub == join2 && uinst.is_some_and(|ui| join2_phis_set.contains(&ui))
                        {
                            let ui = uinst.unwrap();
                            if let Op::Phi(inc) = &self.insts[ui as usize].op {
                                for &(val, from) in inc {
                                    if val == V::Inst(m) {
                                        if from == pred_t2 {
                                            in_t2 = true;
                                        } else if from == pred_f2 {
                                            in_f2 = true;
                                        } else {
                                            bad_use = true;
                                        }
                                    }
                                }
                            } else {
                                bad_use = true;
                            }
                        } else if Self::dominates(&tree.idom, join2, ub) {
                            in_j2 = true;
                        } else {
                            bad_use = true;
                        }
                    }
                    if bad_use {
                        ok = false;
                        break;
                    }
                    let uses_j1_phi = {
                        let mut f = false;
                        for_each_operand(&self.insts[m as usize].op, |v| {
                            if let V::Inst(u) = v
                                && join1_phis_set.contains(&u)
                            {
                                f = true;
                            }
                        });
                        f
                    };
                    let pl = if !in_entry && in_t2 && !in_f2 && !in_j2 && t2 != join2 {
                        0u8
                    } else if !in_entry && in_f2 && !in_t2 && !in_j2 && f2 != join2 {
                        1u8
                    } else if !in_entry && !in_t2 && !in_f2 {
                        2u8
                    } else if in_entry
                        && !in_t2
                        && !in_f2
                        && !in_j2
                        && !uses_j1_phi
                        && matches!(self.insts[m as usize].op, Op::Bin(Bin::Xor, _, _, _))
                    {
                        3u8
                    } else {
                        ok = false;
                        break;
                    };
                    placement.insert(m, pl);
                    match pl {
                        0 => sink_t2.push(m),
                        1 => sink_f2.push(m),
                        2 => sink_j2.push(m),
                        3 => hoist_e.push(m),
                        _ => unreachable!(),
                    }
                }
                if !ok {
                    continue;
                }
                for &m in &self.blocks[join1].body {
                    let pl_m = placement[&m];
                    for_each_operand(&self.insts[m as usize].op, |v| {
                        if let V::Inst(u) = v
                            && join1_body_set.contains(&u)
                        {
                            let pl_u = placement[&u];
                            let legal = pl_u == 3 || pl_u == pl_m;
                            if !legal {
                                ok = false;
                            }
                        }
                    });
                }
                if !ok {
                    continue;
                }

                let mut j1_phi_map: HashMap<u32, (V, V)> = HashMap::default();
                for &p in &self.blocks[join1].phis {
                    let Op::Phi(inc) = &self.insts[p as usize].op else {
                        ok = false;
                        break;
                    };
                    let vt = inc.iter().rfind(|&&(_, from)| from == pred_t1).map(|&(v, _)| v);
                    let vf = inc.iter().rfind(|&&(_, from)| from == pred_f1).map(|&(v, _)| v);
                    let (Some(vt), Some(vf)) = (vt, vf) else {
                        ok = false;
                        break;
                    };
                    j1_phi_map.insert(p, (vt, vf));
                }
                if !ok {
                    continue;
                }

                hoist_e.reverse();
                sink_t2.reverse();
                sink_f2.reverse();
                sink_j2.reverse();

                self.blocks[entry].body.extend(hoist_e);
                if !sink_t2.is_empty() {
                    let old = std::mem::take(&mut self.blocks[t2].body);
                    sink_t2.extend(old);
                    self.blocks[t2].body = sink_t2;
                }
                if !sink_f2.is_empty() {
                    let old = std::mem::take(&mut self.blocks[f2].body);
                    sink_f2.extend(old);
                    self.blocks[f2].body = sink_f2;
                }
                if !sink_j2.is_empty() {
                    let old = std::mem::take(&mut self.blocks[join2].body);
                    sink_j2.extend(old);
                    self.blocks[join2].body = sink_j2;
                }

                if !j1_phi_map.is_empty() {
                    for &b in &reg_t2 {
                        for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                            map_operands(&mut self.insts[id as usize].op, |v| {
                                if let V::Inst(u) = v
                                    && let Some(&(vt, _)) = j1_phi_map.get(&u)
                                {
                                    vt
                                } else {
                                    v
                                }
                            });
                        }
                        if let Some(Term::CondBr(V::Inst(u), bt, bf)) = self.blocks[b].term
                            && let Some(&(vt, _)) = j1_phi_map.get(&u)
                        {
                            self.blocks[b].term = Some(Term::CondBr(vt, bt, bf));
                        }
                    }
                    for &b in &reg_f2 {
                        for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                            map_operands(&mut self.insts[id as usize].op, |v| {
                                if let V::Inst(u) = v
                                    && let Some(&(_, vf)) = j1_phi_map.get(&u)
                                {
                                    vf
                                } else {
                                    v
                                }
                            });
                        }
                        if let Some(Term::CondBr(V::Inst(u), bt, bf)) = self.blocks[b].term
                            && let Some(&(_, vf)) = j1_phi_map.get(&u)
                        {
                            self.blocks[b].term = Some(Term::CondBr(vf, bt, bf));
                        }
                    }
                }

                let new_true_entry_target = if t1 != join1 {
                    t1
                } else if t2 != join2 {
                    t2
                } else {
                    join2
                };
                let new_false_entry_target = if f1 != join1 {
                    f1
                } else if f2 != join2 {
                    f2
                } else {
                    join2
                };
                self.blocks[entry].term =
                    Some(Term::CondBr(c1, new_true_entry_target, new_false_entry_target));

                if t1 != join1 {
                    self.blocks[pred_t1].term = Some(Term::Br(if t2 != join2 { t2 } else { join2 }));
                }
                if f1 != join1 {
                    self.blocks[pred_f1].term = Some(Term::Br(if f2 != join2 { f2 } else { join2 }));
                }
                if t2 != join2 {
                    let new_t2_pred = pred_t1;
                    for &p in &self.blocks[t2].phis {
                        if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                            for entry_inc in inc.iter_mut() {
                                if entry_inc.1 == join1 {
                                    entry_inc.1 = new_t2_pred;
                                }
                            }
                        }
                    }
                }
                if f2 != join2 {
                    let new_f2_pred = pred_f1;
                    for &p in &self.blocks[f2].phis {
                        if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                            for entry_inc in inc.iter_mut() {
                                if entry_inc.1 == join1 {
                                    entry_inc.1 = new_f2_pred;
                                }
                            }
                        }
                    }
                }

                let new_pred_t = if t2 != join2 { pred_t2 } else { pred_t1 };
                let new_pred_f = if f2 != join2 { pred_f2 } else { pred_f1 };
                for &q in &self.blocks[join2].phis {
                    if let Op::Phi(inc) = &mut self.insts[q as usize].op {
                        for (val, from) in inc.iter_mut() {
                            if *from == pred_t2 {
                                if let V::Inst(u) = *val
                                    && let Some(&(vt, _)) = j1_phi_map.get(&u)
                                {
                                    *val = vt;
                                }
                                *from = new_pred_t;
                            } else if *from == pred_f2 {
                                if let V::Inst(u) = *val
                                    && let Some(&(_, vf)) = j1_phi_map.get(&u)
                                {
                                    *val = vf;
                                }
                                *from = new_pred_f;
                            }
                        }
                    }
                }
                let old_j1_phis = std::mem::take(&mut self.blocks[join1].phis);
                for p in old_j1_phis {
                    let (vt, vf) = j1_phi_map[&p];
                    self.insts[p as usize].op = Op::Phi(vec![(vt, new_pred_t), (vf, new_pred_f)]);
                    self.blocks[join2].phis.push(p);
                }

                self.blocks[join1].body.clear();
                self.blocks[join1].term = None;
                touched[entry] = true;
                touched[join1] = true;
                touched[join2] = true;
                for &b in reg_t1
                    .iter()
                    .chain(&reg_f1)
                    .chain(&reg_t2)
                    .chain(&reg_f2)
                {
                    touched[b] = true;
                }
                round_changed = true;
                any_changed = true;
            }
            if !round_changed {
                break;
            }
        }
        any_changed
    }

    fn local_heap_values(&mut self) -> bool {
        let mut index_kinds = self.heap_index_kinds();
        let kinds_apart = |kinds: &[u8], i: u32, cand: V| {
            let V::Inst(f) = cand else { return false };
            let (a, b) = (kinds[i as usize], kinds[f as usize]);
            a != 0 && b != 0 && a != b
        };
        let mut repl = vec![None; self.insts.len()];
        let mut changed = false;
        for block in &self.blocks {
            let mut seen: HashMap<(u32, Vec<V>), Vec<V>> = HashMap::default();
            for &id in &block.body {
                map_operands(&mut self.insts[id as usize].op, |v| resolve(&repl, v));
                let inst = &self.insts[id as usize];
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.func_name(*f);
                if !matches!(
                    name,
                    "dx.op.createHandleFromHeap" | "dx.op.annotateHandle" | "dx.op.binary.i32"
                ) {
                    continue;
                }
                if let Some(sum) = self.nonwrapping_max_sum_b(&inst.op) {
                    if !kinds_apart(&index_kinds, id, sum) {
                        if let V::Inst(t) = sum {
                            index_kinds[t as usize] |= index_kinds[id as usize];
                        }
                        repl[id as usize] = Some(sum);
                        changed = true;
                    }
                } else if let Some((base, limit)) = self.umin_limit(&inst.op)
                    && self.unsigned_max(base, 32, 8) <= limit
                {
                    if !kinds_apart(&index_kinds, id, base) {
                        if let V::Inst(t) = base {
                            index_kinds[t as usize] |= index_kinds[id as usize];
                        }
                        repl[id as usize] = Some(base);
                        changed = true;
                    }
                } else {
                    let entry = seen.entry((*f, args.clone())).or_default();
                    if let Some(&first) = entry.iter().find(|&&v| !kinds_apart(&index_kinds, id, v))
                    {
                        if let V::Inst(t) = first {
                            index_kinds[t as usize] |= index_kinds[id as usize];
                        }
                        repl[id as usize] = Some(first);
                        changed = true;
                    } else {
                        entry.push(V::Inst(id));
                    }
                }
            }
        }
        if changed {
            self.rewrite_values_b(&repl);
        }
        changed
    }

    fn split_byte_address(&self, at: V, depth: u32, terms: &mut Vec<V>, offset: &mut u32) {
        if let Some((32, k)) = self.int_k(at) {
            *offset = offset.wrapping_add(k as u32);
            return;
        }
        if depth != 0
            && let Some(op) = self.op_of(at)
        {
            let next = depth - 1;
            if let Some((x, limit)) = self.umin_limit(op)
                && self.unsigned_max(x, 32, 8) <= limit
            {
                return self.split_byte_address(x, next, terms, offset);
            }
            if let Some(sum) = self.nonwrapping_max_sum_b(op) {
                return self.split_byte_address(sum, next, terms, offset);
            }
            if let Op::Select(c, _, sum) = *op
                && let Some(&Op::Cmp(pred::IULT, checked_sum, base)) = self.op_of(c)
                && sum == checked_sum
                && let Some(&Op::Bin(Bin::Add, a, b, _)) = self.op_of(sum)
                && (base == a || base == b)
                && self.add_cannot_wrap_b(a, b, 32, 8)
            {
                return self.split_byte_address(sum, next, terms, offset);
            }
            if let Op::Bin(Bin::Add, a, b, _) = *op
                && self.add_cannot_wrap_b(a, b, 32, 8)
            {
                self.split_byte_address(a, next, terms, offset);
                return self.split_byte_address(b, next, terms, offset);
            }
            if let Op::Bin(Bin::Or, a, b, _) = *op {
                for (base, literal) in [(a, b), (b, a)] {
                    if let Some((32, k)) = self.int_k(literal)
                        && k != 0
                        && self.low_bits_zero_b(base, u64::BITS - k.leading_zeros(), 6)
                    {
                        *offset = offset.wrapping_add(k as u32);
                        return self.split_byte_address(base, next, terms, offset);
                    }
                }
            }
        }
        terms.push(at);
    }

    fn raw_read_args(&self, v: V) -> Option<(u32, &[V], u32)> {
        let Op::Call(f, args) = self.op_of(v)? else {
            return None;
        };
        if !matches!(
            self.func_name(*f),
            "dx.op.rawBufferLoad.i32" | "dx.op.rawBufferLoad.f32"
        ) {
            return None;
        }
        let [_, _, at, element, mask, align] = args[..] else {
            return None;
        };
        if !self.undef_value(element)
            || self.undef_value(at)
            || !self
                .int_k(align)
                .is_some_and(|(bits, k)| bits == 32 && k >= 4)
        {
            return None;
        }
        let width = match self.int_k(mask) {
            Some((8, 1)) => 1,
            Some((8, 3)) => 2,
            Some((8, 7)) => 3,
            Some((8, 15)) => 4,
            _ => return None,
        };
        Some((*f, args, width))
    }

    fn raw_read(&self, i: u32) -> Option<RawRead> {
        let (func, args, width) = self.raw_read_args(V::Inst(i))?;
        if width == 4 {
            return None;
        }
        let [_, handle, at, _, _, align] = args[..] else {
            unreachable!()
        };
        let mut terms = Vec::new();
        let mut offset = 0;
        self.split_byte_address(at, 6, &mut terms, &mut offset);
        terms.sort_unstable();
        if terms.is_empty() && offset % 4 != 0 {
            return None;
        }
        Some(RawRead {
            inst: i,
            func,
            handle,
            align,
            terms,
            offset,
            width,
        })
    }

    fn coalesce_raw_reads(&mut self) -> bool {
        let effects = self.effects();
        let mut unmergeable = vec![false; self.insts.len()];
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                let op = &self.insts[i as usize].op;
                if let Op::Extract(v, lane @ 0..=3) = *op
                    && self
                        .raw_read_args(v)
                        .is_some_and(|(_, _, width)| lane < width)
                {
                    continue;
                }
                for_each_operand(op, |v| {
                    if let V::Inst(i) = v {
                        unmergeable[i as usize] = true;
                    }
                });
            }
        }
        let mut lanes = vec![None; self.insts.len()];
        let mut pending = Vec::<RawRead>::with_capacity(4);
        let mut width = 0;
        for b in 0..self.blocks.len() {
            for n in 0..self.blocks[b].body.len() {
                let i = self.blocks[b].body[n];
                if let Some(read) = self.raw_read(i) {
                    if pending.first().is_some_and(|first| {
                        first.func != read.func
                            || first.handle != read.handle
                            || first.align != read.align
                            || first.terms != read.terms
                            || first.offset.checked_add(4 * width) != Some(read.offset)
                            || read.width + width > 4
                    }) || unmergeable[i as usize]
                    {
                        self.widen_raw_reads(&mut pending, &mut lanes);
                        width = 0;
                    }
                    if !unmergeable[i as usize] {
                        width += read.width;
                        pending.push(read);
                        if width == 4 {
                            self.widen_raw_reads(&mut pending, &mut lanes);
                            width = 0;
                        }
                    }
                } else if self.class(&effects, i) == Effect::Writes {
                    self.widen_raw_reads(&mut pending, &mut lanes);
                    width = 0;
                }
            }
            self.widen_raw_reads(&mut pending, &mut lanes);
            width = 0;
        }
        if lanes.iter().all(Option::is_none) {
            return false;
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&i| lanes[i as usize].is_none());
            for &i in &blk.body {
                if let Op::Extract(V::Inst(r), lane) = &mut self.insts[i as usize].op
                    && let Some((first, component)) = lanes[*r as usize]
                {
                    *r = first;
                    *lane += component;
                }
            }
        }
        true
    }

    fn widen_raw_reads(&mut self, pending: &mut Vec<RawRead>, lanes: &mut [Option<(u32, u32)>]) {
        if let [first, later @ ..] = pending.as_slice()
            && !later.is_empty()
        {
            let mut width = first.width;
            for read in later {
                lanes[read.inst as usize] = Some((first.inst, width));
                width += read.width;
            }
            let mask = self.i8((1 << width) - 1);
            let Op::Call(_, args) = &mut self.insts[first.inst as usize].op else {
                unreachable!()
            };
            args[4] = mask;
        }
        pending.clear();
    }

    fn reuse_material_reads(&mut self) -> bool {
        if !self.funcs.iter().any(|f| {
            matches!(
                f.name.split('.').nth(2),
                Some("textureLoad" | "sampleLevel" | "sampleCmpLevelZero" | "bufferLoad")
            )
        }) {
            return false;
        }
        let tree = self.dominator_tree();
        let effects = self.effects();
        let mut repl = vec![None; self.insts.len()];
        let mut seen = HashMap::default();
        let mut changed = false;
        for &b in &tree.order {
            let &[parent] = tree.preds[b].as_slice() else {
                continue;
            };
            if parent == b || tree.idom[b] != parent {
                continue;
            }
            seen.clear();
            for (dist, &id) in self.blocks[parent].body.iter().rev().take(32).enumerate() {
                if self.class(&effects, id) == Effect::Writes {
                    break;
                }
                if let Some((f, args)) = self.material_read(id) {
                    seen.entry((f, args.to_vec())).or_insert((id, dist));
                }
            }
            if seen.is_empty() {
                continue;
            }
            for (pos, &id) in self.blocks[b].body.iter().take(32).enumerate() {
                if self.class(&effects, id) == Effect::Writes {
                    break;
                }
                if let Some((f, args)) = self.material_read(id)
                    && let Some(&(first, dist)) = seen.get(&(f, args.to_vec()))
                    && dist + pos < 32
                {
                    repl[id as usize] = Some(V::Inst(first));
                    changed = true;
                }
            }
        }
        if changed {
            self.rewrite_values_b(&repl);
        }
        changed
    }

    /// Share the remaining address range across reads of the same shifted view.
    /// For shift <= L <= INT_MAX, min(max(off, off + shift), L) is exactly
    /// min(off, L - shift) + shift.
    fn share_view_shift_bounds(&mut self) -> bool {
        let mut uses = None;
        let mut changed = false;
        for blk in &self.blocks {
            for &id in &blk.body {
                let op = &self.insts[id as usize].op;
                let Some((V::Inst(max), limit @ 0x7fff_ffc0)) = self.umin_limit(op) else {
                    continue;
                };
                let Some((a, b)) = self.binary_i32_operands(&self.insts[max as usize].op, 39)
                else {
                    continue;
                };
                for (sum, off) in [(a, b), (b, a)] {
                    let V::Inst(add) = sum else { continue };
                    let Op::Bin(Bin::Add, x, y, _) = self.insts[add as usize].op else {
                        continue;
                    };
                    let shift = if off == x {
                        y
                    } else if off == y {
                        x
                    } else {
                        continue;
                    };
                    if !matches!(shift, V::Inst(_)) || self.unsigned_max(shift, 32, 6) > limit {
                        continue;
                    }
                    let counts = uses.get_or_insert_with(|| self.instruction_uses_b());
                    if counts[add as usize] != 1 || counts[max as usize] != 1 {
                        continue;
                    }
                    let Op::Call(f, args) = &self.insts[id as usize].op else {
                        unreachable!()
                    };
                    let bound = if args[1] == V::Inst(max) {
                        args[2]
                    } else {
                        args[1]
                    };
                    let clamp = Op::Call(*f, vec![args[0], off, sum]);
                    self.insts[add as usize].op = Op::Bin(Bin::Sub, bound, shift, 0);
                    self.insts[max as usize].op = clamp;
                    self.insts[id as usize].op = Op::Bin(Bin::Add, V::Inst(max), shift, 0);
                    changed = true;
                    break;
                }
            }
        }
        changed
    }

    // Forward overlapping scalar/short reads out of an existing vector
    // without moving or widening either address.
    fn forward_raw_lanes(&mut self) -> bool {
        let effects = self.effects();
        let mut lanes = HashMap::default();
        let mut forward = HashMap::default();
        for block in &self.blocks {
            lanes.clear();
            for (pos, &id) in block.body.iter().enumerate() {
                if self.class(&effects, id) == Effect::Writes {
                    lanes.clear();
                    continue;
                }
                let Some((f, args, width)) = self.raw_read_args(V::Inst(id)) else {
                    continue;
                };
                if self.raw_srv_load(id).is_none() || self.int_k(args[5]) != Some((32, 4)) {
                    continue;
                }
                let mut terms = Vec::new();
                let mut start = 0;
                self.split_byte_address(args[2], 6, &mut terms, &mut start);
                if start & 3 != 0 {
                    continue;
                }
                terms.sort_unstable();
                for lane in 0..width {
                    let Some(byte) = start.checked_add(4 * lane) else {
                        break;
                    };
                    let key = (f, args[1], terms.clone(), byte);
                    if let Some(&(prior, component, at)) = lanes.get(&key)
                        && pos - at <= 48
                    {
                        forward.insert((id, lane), (prior, component));
                    } else if width > 1 {
                        lanes.insert(key, (id, lane, pos));
                    }
                }
            }
        }
        if forward.is_empty() {
            return false;
        }
        let mut changed = false;
        for block in &self.blocks {
            for &id in &block.body {
                if let Op::Extract(V::Inst(src), component) = &mut self.insts[id as usize].op
                    && let Some(&(from, lane)) = forward.get(&(*src, *component))
                {
                    *src = from;
                    *component = lane;
                    changed = true;
                }
            }
        }
        changed
    }

    fn guard_implies(&self, guard: V, holds: bool, target: V, depth: u32) -> Option<bool> {
        if guard == target {
            return Some(holds);
        }
        if depth == 0 {
            return None;
        }
        if let Some(op) = self.op_of(guard) {
            match *op {
                Op::Bin(Bin::And, a, b, _) if holds => {
                    if let Some(r) = self.guard_implies(a, true, target, depth - 1) {
                        return Some(r);
                    }
                    if let Some(r) = self.guard_implies(b, true, target, depth - 1) {
                        return Some(r);
                    }
                }
                Op::Bin(Bin::Or, a, b, _) if !holds => {
                    if let Some(r) = self.guard_implies(a, false, target, depth - 1) {
                        return Some(r);
                    }
                    if let Some(r) = self.guard_implies(b, false, target, depth - 1) {
                        return Some(r);
                    }
                }
                Op::Bin(Bin::Xor, a, b, _) => {
                    let inner = match (self.int_k(a), self.int_k(b)) {
                        (None, Some((1, 1))) => Some(a),
                        (Some((1, 1)), None) => Some(b),
                        _ => None,
                    };
                    if let Some(x) = inner
                        && let Some(r) = self.guard_implies(x, !holds, target, depth - 1)
                    {
                        return Some(r);
                    }
                }
                Op::Select(c, t, f) if self.int_bits(self.type_of(guard)) == Some(1) => {
                    let kt = self.int_k(t).map(|k| k.1);
                    let kf = self.int_k(f).map(|k| k.1);
                    if holds {
                        if kt == Some(0) {
                            if let Some(r) = self.guard_implies(c, false, target, depth - 1) {
                                return Some(r);
                            }
                            if let Some(r) = self.guard_implies(f, true, target, depth - 1) {
                                return Some(r);
                            }
                        } else if kf == Some(0) {
                            if let Some(r) = self.guard_implies(c, true, target, depth - 1) {
                                return Some(r);
                            }
                            if let Some(r) = self.guard_implies(t, true, target, depth - 1) {
                                return Some(r);
                            }
                        }
                    } else if kt == Some(1) {
                        if let Some(r) = self.guard_implies(c, false, target, depth - 1) {
                            return Some(r);
                        }
                        if let Some(r) = self.guard_implies(f, false, target, depth - 1) {
                            return Some(r);
                        }
                    } else if kf == Some(1) {
                        if let Some(r) = self.guard_implies(c, true, target, depth - 1) {
                            return Some(r);
                        }
                        if let Some(r) = self.guard_implies(t, false, target, depth - 1) {
                            return Some(r);
                        }
                    }
                }
                _ => {}
            }
        }
        if let Some(nt) = self.bool_not(target) {
            return self.guard_implies(guard, holds, nt, depth - 1).map(|v| !v);
        }
        None
    }

    // A single incoming branch edge fixes its predicate for every
    // participating lane. A vote on that predicate therefore has the
    // same answer. Never propagate votes through joins or pixel discards.
    fn fold_exec_masks(&mut self) -> bool {
        let tree = self.dominator_tree();
        let mut repl = vec![None; self.insts.len()];
        let mut changed = false;
        let uses = self.instruction_uses_b();
        let yes_value = self.bool(true);
        let no_value = self.bool(false);
        for &b in &tree.order {
            let mut votes = HashMap::default();
            let mut edge = None;
            let mut vote_edge = None;
            if let &[parent] = tree.preds[b].as_slice()
                && let Some(Term::CondBr(cond, yes, no)) = self.blocks[parent].term
                && yes != no
            {
                let value = self.bool(b == yes);
                votes.insert(cond, value);
                edge = Some((cond, b == yes));
                if let Some([_, predicate]) = self.call_args(cond, "dx.op.waveAnyTrue") {
                    vote_edge = Some((*predicate, b == yes));
                    votes.insert(*predicate, value);
                }
            }
            let mut previous = None;
            for &id in &self.blocks[b].body {
                let v = V::Inst(id);
                if let Some(&[_, predicate]) = self.call_args(v, "dx.op.waveAnyTrue") {
                    let mut implied = None;
                    if !votes.contains_key(&predicate) {
                        if let Some((test, holds)) = edge {
                            implied = self.guard_implies(test, holds, predicate, 4);
                        }
                        if implied.is_none()
                            && let Some((mask, any)) = vote_edge
                        {
                            implied = if any {
                                self.guard_implies(mask, true, predicate, 4).filter(|&v| v)
                            } else {
                                self.guard_implies(mask, false, predicate, 4)
                            };
                        }
                    }
                    let first = *votes.entry(predicate).or_insert(match implied {
                        Some(true) => yes_value,
                        Some(false) => no_value,
                        None => v,
                    });
                    if first != v {
                        repl[id as usize] = Some(first);
                        changed = true;
                    }
                }
                if let Op::Select(c, t, f) = self.insts[id as usize].op {
                    let mut arms = [t, f];
                    for (side, arm) in arms.iter_mut().enumerate() {
                        if Some(*arm) == previous
                            && matches!(*arm, V::Inst(i) if uses[i as usize] == 1)
                            && let Some(&Op::Select(inner, a, b)) = self.op_of(*arm)
                            && inner == c
                        {
                            *arm = [a, b][side];
                            changed = true;
                        }
                    }
                    self.insts[id as usize].op = Op::Select(c, arms[0], arms[1]);
                }
                previous = Some(v);
            }
        }
        if changed {
            self.rewrite_values_b(&repl);
        }
        changed
    }

    /// Reassociates `add(other, or/add(base, k))` into `or(add(other, base), k)`
    /// when both `other` and `base` have all low bits covering `k` provably zero.
    fn reassociate_aligned_add_or(&mut self) -> bool {
        let mut any_changed = false;
        let num_blocks = self.blocks.len();
        for b in 0..num_blocks {
            if self.blocks[b].body.is_empty() {
                continue;
            }
            let old_body = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(old_body.len());
            let mut existing_adds: HashMap<(V, V), V> = HashMap::default();
            for id in old_body {
                if let Op::Bin(Bin::Add, a, rhs, _) = self.insts[id as usize].op
                    && self.int_bits(self.insts[id as usize].ty) == Some(32)
                {
                    let mut matched = None;
                    for (other, cand) in [(a, rhs), (rhs, a)] {
                        if self.int_k(other).is_some() {
                            continue;
                        }
                        if let Some(&Op::Bin(Bin::Or | Bin::Add, x, y, _)) = self.op_of(cand) {
                            let inner = self
                                .int_k(y)
                                .filter(|&(w, k)| w == 32 && k != 0)
                                .map(|(_, k)| (x, y, k))
                                .or_else(|| {
                                    self.int_k(x)
                                        .filter(|&(w, k)| w == 32 && k != 0)
                                        .map(|(_, k)| (y, x, k))
                                });
                            if let Some((base, kv, k)) = inner
                                && self.int_k(base).is_none()
                            {
                                let m = u64::BITS - k.leading_zeros();
                                if m < 32
                                    && self.low_bits_zero_b(other, m, 6)
                                    && self.low_bits_zero_b(base, m, 6)
                                {
                                    matched = Some((other, base, kv));
                                    break;
                                }
                            }
                        }
                    }
                    if let Some((other, base, kv)) = matched {
                        let key = if other <= base {
                            (other, base)
                        } else {
                            (base, other)
                        };
                        let sum_v = if let Some(&existing) = existing_adds.get(&key) {
                            existing
                        } else {
                            let ty = self.insts[id as usize].ty;
                            let sum_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty,
                                op: Op::Bin(Bin::Add, key.0, key.1, 0),
                            });
                            new_body.push(sum_id);
                            let v = V::Inst(sum_id);
                            existing_adds.insert(key, v);
                            v
                        };
                        self.insts[id as usize].op = Op::Bin(Bin::Or, sum_v, kv, 0);
                        any_changed = true;
                        new_body.push(id);
                        continue;
                    }
                    let key = if a <= rhs { (a, rhs) } else { (rhs, a) };
                    existing_adds.entry(key).or_insert(V::Inst(id));
                }
                new_body.push(id);
            }
            self.blocks[b].body = new_body;
        }
        any_changed
    }

    fn simplify_nextgen_idioms(&mut self) -> bool {
        let reached = self.reached();
        let fast_fp = self.fast_fp_flags == super::fmf::FAST;
        let protected = if fast_fp {
            self.strict_fp_insts()
        } else {
            Vec::new()
        };

        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut any = false;
        let mut mutated = false;
        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            for pos in 0..self.blocks[b].body.len() {
                let id = self.blocks[b].body[pos];
                let op = self.insts[id as usize].op.clone();
                match op {
                    Op::Select(_, a, b_v) if a == b_v => {
                        repl[id as usize] = Some(a);
                        any = true;
                    }
                    Op::Cmp(pred::NE, x, y) => {
                        let sel = if self.int_k(y).is_some_and(|(_, k)| k == 0) {
                            Some(x)
                        } else if self.int_k(x).is_some_and(|(_, k)| k == 0) {
                            Some(y)
                        } else {
                            None
                        };
                        if let Some(s) = sel
                            && let Some(&Op::Select(c, t, f)) = self.op_of(s)
                            && self.int_k(t).is_some_and(|(_, k)| k != 0)
                            && self.int_k(f).is_some_and(|(_, k)| k == 0)
                        {
                            repl[id as usize] = Some(c);
                            any = true;
                        }
                    }
                    Op::Cmp(pred::EQ, x, y) => {
                        let sel = if self.int_k(y).is_some_and(|(_, k)| k == 0) {
                            Some(x)
                        } else if self.int_k(x).is_some_and(|(_, k)| k == 0) {
                            Some(y)
                        } else {
                            None
                        };
                        if let Some(s) = sel
                            && let Some(&Op::Select(c, t, f)) = self.op_of(s)
                            && self.int_k(t).is_some_and(|(_, k)| k == 0)
                            && self.int_k(f).is_some_and(|(_, k)| k != 0)
                        {
                            repl[id as usize] = Some(c);
                            any = true;
                        }
                    }
                    Op::Call(f, args) => {
                        let name = self.func_name(f);
                        let code = args.first().and_then(|&v| self.int_k(v)).map(|(_, k)| k);
                        match (name, code, args.as_slice()) {
                            ("dx.op.unary.f32", Some(7), [_, inner]) => {
                                if self.unary_arg(*inner, "dx.op.unary.f32", 7).is_some() {
                                    repl[id as usize] = Some(*inner);
                                    any = true;
                                }
                            }
                            ("dx.op.unary.f32", Some(6), [_, inner]) => {
                                if self.unary_arg(*inner, "dx.op.unary.f32", 6).is_some()
                                    || self.unary_arg(*inner, "dx.op.unary.f32", 7).is_some()
                                {
                                    repl[id as usize] = Some(*inner);
                                    any = true;
                                }
                            }
                            ("dx.op.binary.f32", Some(35 | 36), [_, a, b_v]) if a == b_v => {
                                repl[id as usize] = Some(*a);
                                any = true;
                            }
                            ("dx.op.binary.i32", Some(op_k @ (39 | 40)), [_, a, b_v]) => {
                                let pair = if let Some((32, c2)) = self.int_k(*b_v) {
                                    Some((*a, c2 as u32))
                                } else if let Some((32, c2)) = self.int_k(*a) {
                                    Some((*b_v, c2 as u32))
                                } else {
                                    None
                                };
                                if let Some((inner, c2)) = pair
                                    && let Some((ia, ib)) = self
                                        .op_of(inner)
                                        .and_then(|o| self.binary_i32_operands(o, op_k as i64))
                                {
                                    let inner_pair = if let Some((32, c1)) = self.int_k(ib) {
                                        Some((ia, c1 as u32))
                                    } else if let Some((32, c1)) = self.int_k(ia) {
                                        Some((ib, c1 as u32))
                                    } else {
                                        None
                                    };
                                    if let Some((x, c1)) = inner_pair {
                                        let combined =
                                            if op_k == 40 { c1.min(c2) } else { c1.max(c2) };
                                        if combined == c1 {
                                            repl[id as usize] = Some(inner);
                                            any = true;
                                        } else {
                                            let c_val = self.i32(combined);
                                            if let Op::Call(_, ref mut cargs) =
                                                self.insts[id as usize].op
                                            {
                                                cargs[1] = x;
                                                cargs[2] = c_val;
                                                mutated = true;
                                            }
                                        }
                                    }
                                }
                            }
                            ("dx.op.tertiary.f32", Some(46), [_, a, b_v, c])
                                if fast_fp && !protected[id as usize] =>
                            {
                                let a_zero = self.float_k(*a).map(f32::to_bits) == Some(0);
                                let b_zero = self.float_k(*b_v).map(f32::to_bits) == Some(0);
                                if (a_zero && self.bounded(*b_v, 6).is_some())
                                    || (b_zero && self.bounded(*a, 6).is_some())
                                {
                                    repl[id as usize] = Some(*c);
                                    any = true;
                                }
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
        }
        if any {
            for blk in &mut self.blocks {
                blk.body.retain(|&i| repl[i as usize].is_none());
            }
            self.rewrite_values_b(&repl);
        }
        any || mutated
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shader_with_calls_dropped_by_dead_code_elimination() -> (crate::emit::shader::Shader, [u32; 2]) {
        use crate::emit::shader::Shader;
        let mut s = Shader::new(false);
        let entry = s.entry;
        let header = s.m.new_block();
        let exit = s.m.new_block();
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let end = s.m.i32(4);
        let fone = s.m.f32(1.0f32.to_bits());
        let V::Inst(bits) = s.op(entry, "unaryBits.i32", Attr::ReadNone, s.t.i32, 31, &[one]) else { unreachable!() };
        let V::Inst(sqrt) = s.op(entry, "unary.f32", Attr::ReadNone, s.t.f32, 24, &[fone]) else { unreachable!() };
        s.m.terminate(entry, Term::Br(header));
        let iv = s.m.phi(header, s.t.i32);
        let next = s.m.bin(header, Bin::Add, iv, one);
        s.m.set_phi(iv, vec![(zero, entry), (next, header)]);
        let more = s.m.cmp(header, pred::IULT, next, end);
        s.m.terminate(header, Term::CondBr(more, header, exit));
        s.m.terminate(exit, Term::Ret);
        s.m.drop_dead();
        for dead in [bits, sqrt] {
            assert!(!s.m.placed()[dead as usize]);
            assert!(matches!(s.m.insts[dead as usize].op, Op::Call(f, _) if f as usize >= s.m.funcs.len()));
        }
        (s, [bits, sqrt])
    }

    #[test]
    fn wave_uniform_set_skips_calls_dropped_by_dead_code_elimination() {
        let (s, dead) = shader_with_calls_dropped_by_dead_code_elimination();
        let uni = s.m.wave_uniform_set();
        assert_eq!(uni.len(), s.m.insts.len());
        for id in dead {
            assert!(!uni[id as usize]);
        }
        let placed = s.m.placed();
        assert!(placed.iter().zip(&uni).any(|(&p, &u)| p && u));
    }

    #[test]
    fn cap_rt_temporal_resolve_counts_only_lerps_still_in_a_block() {
        use crate::emit::shader::Shader;
        let build = || {
            let mut s = Shader::new(false);
            let b0 = s.entry;
            let x = s.m.f32(1.5f32.to_bits());
            let quarter = s.m.f32(0.25f32.to_bits());
            let hist = s.m.f32(3.0f32.to_bits());
            let curr = s.m.f32(2.0f32.to_bits());
            let weight = s.op(b0, "binary.f32", Attr::ReadNone, s.t.f32, 35, &[x, quarter]);
            let diff = s.m.bin(b0, Bin::Sub, hist, curr);
            let lerp = s.op(b0, "tertiary.f32", Attr::ReadNone, s.t.f32, 46, &[diff, weight, curr]);
            let V::Inst(user) = s.m.bin(b0, Bin::Add, lerp, x) else { unreachable!() };
            s.m.terminate(b0, Term::Ret);
            let V::Inst(lerp) = lerp else { unreachable!() };
            (s, lerp, user, curr, x)
        };
        let reads_current = |s: &crate::emit::shader::Shader, user: u32, curr: V, x: V| {
            matches!(s.m.insts[user as usize].op, Op::Bin(Bin::Add, a, b, _) if a == curr && b == x)
        };
        let (mut placed_only, _, user, curr, x) = build();
        assert_eq!(placed_only.m.cap_rt_temporal_resolve(0.0), 1);
        assert!(reads_current(&placed_only, user, curr, x));
        let (mut with_unplaced, lerp, user, curr, x) = build();
        let copy = with_unplaced.m.insts[lerp as usize].clone();
        with_unplaced.m.insts.push(copy);
        assert_eq!(with_unplaced.m.cap_rt_temporal_resolve(0.0), 1);
        assert!(reads_current(&with_unplaced, user, curr, x));
    }

    #[test]
    fn cap_rt_temporal_resolve_follows_a_weight_selected_against_a_fixed_one() {
        use crate::emit::shader::Shader;
        let build = |fixed: f32| {
            let mut s = Shader::new(false);
            let b0 = s.entry;
            let x = s.m.f32(1.5f32.to_bits());
            let quarter = s.m.f32(0.25f32.to_bits());
            let hist = s.m.f32(3.0f32.to_bits());
            let curr = s.m.f32(2.0f32.to_bits());
            let other = s.m.f32(fixed.to_bits());
            let weight = s.op(b0, "binary.f32", Attr::ReadNone, s.t.f32, 35, &[x, quarter]);
            let cond = s.m.cmp(b0, pred::OEQ, x, quarter);
            let picked = s.m.select(b0, cond, weight, other);
            let diff = s.m.bin(b0, Bin::Sub, hist, curr);
            let lerp = s.op(b0, "tertiary.f32", Attr::ReadNone, s.t.f32, 46, &[diff, picked, curr]);
            let V::Inst(user) = s.m.bin(b0, Bin::Add, lerp, x) else { unreachable!() };
            s.m.terminate(b0, Term::Ret);
            let V::Inst(lerp) = lerp else { unreachable!() };
            (s, lerp, user, picked, curr)
        };
        let (mut raw, _, user, _, curr) = build(0.98);
        assert_eq!(raw.m.cap_rt_temporal_resolve(0.0), 1);
        assert!(matches!(raw.m.insts[user as usize].op, Op::Bin(Bin::Add, a, _, _) if a == curr));
        let (mut capped, lerp, _, picked, _) = build(0.98);
        assert_eq!(capped.m.cap_rt_temporal_resolve(0.5), 1);
        let Op::Call(_, args) = &capped.m.insts[lerp as usize].op else { unreachable!() };
        let V::Inst(clamp) = args[2] else { panic!("the weight is not clamped: {:?}", args[2]) };
        let Op::Call(_, clamp_args) = &capped.m.insts[clamp as usize].op else { unreachable!() };
        assert_eq!(clamp_args[1], picked);
        for outside in [1.5, -0.5] {
            let (mut kept, ..) = build(outside);
            assert_eq!(kept.m.cap_rt_temporal_resolve(0.0), 0, "{outside}");
        }
    }

    /// `main` with one block and a function of each kind of effect.
    struct Kit {
        m: Module,
        b: usize,
        pure: V,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let pure = m.function("dx.op.pure.i32", fty, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            pure,
            reads,
            writes,
        }
    }

    fn body(m: &Module, b: usize) -> usize {
        m.blocks[b].body.len()
    }

    #[test]
    fn unread_results_without_effect_are_dropped() {
        let Kit {
            mut m,
            b,
            pure,
            reads,
            writes,
        } = kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let used = m.call(b, reads, vec![one, two]);
        let dead = m.call(b, reads, vec![two, one]);
        let chain = m.bin(b, Bin::Add, dead, one);
        let _unread = m.call(b, pure, vec![chain, two]);
        // A store's result is unread and stays, with what it reads.
        let kept = m.bin(b, Bin::Add, used, two);
        m.call(b, writes, vec![kept, one]);
        m.terminate(b, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(body(&m, b), 3, "the load, the add and the store");
        m.write();
    }

    #[test]
    fn branch_conditions_and_phi_cycles() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let (zero, one) = (m.i32(0), m.i32(1));
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        // A counter that decides the branch, and a register that only
        // feeds itself round the loop.
        let count = m.phi(head, i32t);
        let idle = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, count, one);
        let idle_next = m.call(head, reads, vec![idle, one]);
        let more = m.cmp(head, pred::IULT, next, one);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(count, vec![(zero, b), (next, head)]);
        m.set_phi(idle, vec![(zero, b), (idle_next, head)]);
        m.call(exit, writes, vec![zero, one]);
        m.terminate(exit, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(m.blocks[head].phis.len(), 1, "the counter");
        assert_eq!(body(&m, head), 2, "the step and the test");
        assert_eq!(body(&m, exit), 1);
        m.write();
    }

    #[test]
    fn half_joins_drop_only_masks_with_fully_converted_uses() {
        let Kit { mut m, b, .. } = kit();
        m.half();
        let i16t = m.int(16);
        let (c, a, z, mask) = (m.bool(true), m.i32(0x3c00), m.i32(0), m.i32(0xffff));
        let join = m.select(b, c, a, z);
        let other = m.select(b, c, z, a);
        let blocked = m.bin(b, Bin::And, other, mask);
        m.bin(b, Bin::Add, blocked, a);
        m.cast(b, Cast::Trunc, blocked, i16t);
        let mut casts = Vec::new();
        for (x, y) in [(join, mask), (mask, join)] {
            let masked = m.bin(b, Bin::And, x, y);
            for _ in 0..2 {
                casts.push(m.cast(b, Cast::Trunc, masked, i16t));
            }
        }
        m.terminate(b, Term::Ret);
        assert!(m.retype_half_joins());
        assert_eq!(m.verify(), Ok(()));
        for v in casts {
            let V::Inst(i) = v else { unreachable!() };
            assert!(matches!(m.insts[i as usize].op, Op::Cast(Cast::Bitcast, v) if v == join));
        }
        let masks: Vec<_> = m.blocks[b].body.iter().filter_map(|&i| {
            matches!(m.insts[i as usize].op, Op::Bin(Bin::And, ..)).then_some(V::Inst(i))
        }).collect();
        assert_eq!(masks, [blocked]);
    }

    #[test]
    fn wave_operations_have_no_effect_of_their_own() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let first = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let barrier =
            k.m.function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let one = k.m.i32(1);
        k.m.call(k.b, first, vec![one, one]);
        k.m.call(k.b, barrier, vec![one, one]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(DEAD);
        assert_eq!(body(&k.m, k.b), 1, "the barrier");
        // The declarations nothing calls any more are gone, and the call
        // that stayed names its function by the new number.
        let names: Vec<&str> = k.m.funcs.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["main", "dx.op.barrier"]);
        let Op::Call(f, _) = k.m.insts[k.m.blocks[k.b].body[0] as usize].op else {
            panic!("a call");
        };
        assert_eq!(k.m.funcs[f as usize].name, "dx.op.barrier");
        k.m.write();
    }

    /// The operands of each store left in block `b`.
    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn constants_and_identities_fold() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (zero, one, all) = (m.i32(0), m.i32(1), m.i32(u32::MAX));
        let x = m.call(b, reads, vec![one, one]);
        // x + 0, -1 & x, x >> 0, x * 1, x | x: all x.
        let a = m.bin(b, Bin::Add, x, zero);
        let a = m.bin(b, Bin::And, all, a);
        let a = m.bin(b, Bin::LShr, a, zero);
        let a = m.bin(b, Bin::Mul, a, one);
        let a = m.bin(b, Bin::Or, a, a);
        // There and back.
        let f = m.cast(b, Cast::Bitcast, a, f32t);
        let a = m.cast(b, Cast::Bitcast, f, i32t);
        // Constants: (262168 >> 16) & 127 = 4, 7 & 31 = 7, -8 >>s 1 = -4.
        let k = m.i32(262168);
        let sixteen = m.i32(16);
        let k = m.bin(b, Bin::LShr, k, sixteen);
        let k127 = m.i32(127);
        let k = m.bin(b, Bin::And, k, k127);
        let minus8 = m.i32(-8i32 as u32);
        let s = m.bin(b, Bin::AShr, minus8, one);
        // A shift by the width is left alone.
        let k32 = m.i32(32);
        let wide = m.bin(b, Bin::Shl, one, k32);
        // A select between a value and itself, and on a constant.
        let c = m.cmp(b, pred::IULT, zero, one);
        let sel = m.select(b, c, a, wide);
        let same = m.select(b, c, sel, sel);
        m.call(b, writes, vec![same, k]);
        m.call(b, writes, vec![s, wide]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | DEAD);
        assert_eq!(body(&m, b), 4, "the read, the wide shift and two stores");
        let four = m.i32(4);
        let minus4 = m.i32(-4i32 as u32);
        let stores = stores(&m, b);
        assert_eq!(stores, [vec![x, four], vec![minus4, wide]]);
        m.write();
    }

    #[test]
    fn float_arithmetic_is_not_folded() {
        let Kit { mut m, b, .. } = kit();
        let f32t = m.float();
        let fty = m.func_ty(f32t, vec![f32t, f32t]);
        let input = m.function("dx.op.loadInput.f32", fty, Some(Attr::ReadNone), false);
        let void = m.void();
        let sink_ty = m.func_ty(void, vec![f32t, f32t]);
        let writes = m.function("dx.op.bufferStore.f32", sink_ty, Some(Attr::NoUnwind), false);
        let (zero, one, two) = (m.f32(0), m.f32(1.0f32.to_bits()), m.f32(2.0f32.to_bits()));
        let x = m.call(b, input, vec![zero, zero]);
        let y = m.call(b, input, vec![one, one]);
        let a = m.bin(b, Bin::Add, x, zero);
        let p = m.bin(b, Bin::Mul, a, one);
        // The same sum the other way round is another instruction.
        let xy = m.bin(b, Bin::Add, x, y);
        let yx = m.bin(b, Bin::Add, y, x);
        // Constants compare here: 1 < 2, and nothing equals a NaN.
        let nan = m.f32(f32::NAN.to_bits());
        let lt = m.cmp(b, pred::OLT, one, two);
        let eq = m.cmp(b, pred::OEQ, nan, nan);
        let une = m.cmp(b, pred::UNE, nan, one);
        let sel = m.select(b, lt, xy, yx);
        let sel = m.select(b, eq, p, sel);
        let sel = m.select(b, une, sel, p);
        m.call(b, writes, vec![sel, p]);
        m.terminate(b, Term::Ret);
        m.optimise(ALL);
        // Two inputs, x + 0.0, * 1.0, x + y and the store: y + x and the
        // selects are gone.
        assert_eq!(body(&m, b), 6);
        assert_eq!(stores(&m, b), [[xy, p]]);
        m.write();
    }

    /// entry: `c = x < y`, branch to `then` or `other`, which join.
    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        c: V,
        then: usize,
        other: usize,
        join: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            c,
            then,
            other,
            join,
        }
    }

    #[test]
    fn a_value_is_reused_below_its_block_and_not_beside_it() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    pure,
                    writes,
                    ..
                },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        // The entry's value again in a branch; a branch's value again in
        // the other branch and in the join (neither is on every path).
        let top = m.call(b, pure, vec![x, y]);
        m.call(b, writes, vec![top, top]);
        let again = m.call(then, pure, vec![x, y]);
        let side = m.bin(then, Bin::Add, y, x);
        m.call(then, writes, vec![again, side]);
        let beside = m.bin(other, Bin::Add, x, y);
        m.call(other, writes, vec![beside, beside]);
        let after = m.bin(join, Bin::Add, x, y);
        m.call(join, writes, vec![after, after]);
        m.optimise(REUSE);
        assert_eq!(stores(&m, then), [[top, side]]);
        assert_eq!(body(&m, then), 2);
        assert_eq!(body(&m, other), 2);
        assert_eq!(body(&m, join), 2);
        m.write();
    }

    #[test]
    fn a_branch_taken_says_what_its_condition_is() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        // Behind the branch: the condition again (a guard), its opposite
        // comparison, and a guarded write.
        let guard = m.bin(then, Bin::And, c, d);
        let old = m.select(then, guard, x, y);
        let not = m.cmp(then, pred::IUGE, x, y);
        let new = m.select(then, not, y, old);
        m.call(then, writes, vec![new, new]);
        let kept = m.select(other, c, x, y);
        m.call(other, writes, vec![kept, kept]);
        // After the join nothing is known.
        let open = m.select(join, c, x, y);
        m.call(join, writes, vec![open, open]);
        m.optimise(FOLD | FACTS);
        // then: select(d, x, y) and the store; other: y is stored.
        assert_eq!(body(&m, then), 2);
        let V::Inst(sel) = stores(&m, then)[0][0] else {
            panic!()
        };
        assert!(matches!(m.insts[sel as usize].op, Op::Select(g, a, z) if (g, a, z) == (d, x, y)));
        assert_eq!(stores(&m, other), [[y, y]]);
        assert_eq!(body(&m, join), 2);
        let _ = both;
        m.write();

        // Both terms of an `and` that held hold behind it.
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            ..
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        let (inner, out) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(both, inner, out));
        let a = m.select(inner, c, x, y);
        let z = m.select(inner, d, a, y);
        m.call(inner, writes, vec![z, z]);
        m.terminate(inner, Term::Br(out));
        // Where the `and` did not hold either term may.
        let w = m.select(out, d, x, y);
        m.call(out, writes, vec![w, w]);
        m.terminate(out, Term::Ret);
        m.optimise(FOLD | FACTS);
        assert_eq!(stores(&m, inner), [[x, x]]);
        assert_eq!(body(&m, out), 2);
        m.write();
    }

    #[test]
    fn a_branch_on_a_constant_goes_one_way() {
        let Diamond {
            k: Kit {
                mut m, b, writes, ..
            },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let i32t = m.int(32);
        // Behind the branch the same test again: its other side is never
        // run, and the join behind it has one value.
        let (deep, never, meet) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(then, Term::CondBr(c, deep, never));
        m.terminate(deep, Term::Br(meet));
        m.call(never, writes, vec![y, y]);
        m.terminate(never, Term::Br(meet));
        let p = m.phi(meet, i32t);
        m.set_phi(p, vec![(x, deep), (y, never)]);
        m.call(meet, writes, vec![p, p]);
        m.terminate(meet, Term::Br(join));
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(p, meet), (y, other)]);
        m.call(join, writes, vec![q, q]);
        m.optimise(ALL);
        // `then -> deep -> meet` coalesces directly into `then` via `simplify_cfg`.
        assert!(matches!(m.blocks[then].term, Some(Term::Br(t)) if t == join));
        assert_eq!(stores(&m, then), [[x, x]]);
        assert!(m.blocks[meet].phis.is_empty());
        assert_eq!(body(&m, never), 0, "emptied: nothing reaches it");
        assert_eq!(body(&m, deep), 0, "coalesced into then");
        assert_eq!(body(&m, meet), 0, "coalesced into then");
        let Op::Phi(incoming) = &m.insts[m.blocks[join].phis[0] as usize].op else {
            panic!()
        };
        assert_eq!(incoming, &vec![(x, then), (y, other)]);
        let _ = b;
        m.write();
    }

    #[test]
    fn a_read_is_reused_within_its_block_until_a_store() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            then,
            ..
        } = diamond();
        let i32t = m.int(32);
        // The entry reads (1, 1) for x: again in the entry it is x; in the
        // next block it is read again.
        let one = m.i32(1);
        let again = m.call(b, reads, vec![one, one]);
        m.call(b, writes, vec![again, y]);
        let after = m.call(b, reads, vec![one, one]);
        let twice = m.call(b, reads, vec![one, one]);
        let sum = m.bin(b, Bin::Add, after, twice);
        m.call(b, writes, vec![sum, sum]);
        let below = m.call(then, reads, vec![one, one]);
        m.call(then, writes, vec![below, below]);
        // A constant buffer cannot change: one load for the function.
        let cfty = m.func_ty(i32t, vec![i32t, i32t]);
        let cb = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            cfty,
            Some(Attr::ReadOnly),
            false,
        );
        let top = m.call(b, cb, vec![one, one]);
        m.call(b, writes, vec![top, top]);
        let under = m.call(then, cb, vec![one, one]);
        m.call(then, writes, vec![under, under]);
        m.optimise(REUSE | LOADS);
        let stores = stores(&m, b);
        assert_eq!(stores[0], [x, y], "the second read is the first");
        let V::Inst(sum) = stores[1][0] else { panic!() };
        assert!(
            matches!(m.insts[sum as usize].op, Op::Bin(Bin::Add, a, z, _) if a == after && z == after),
            "read again after the store, once"
        );
        assert_eq!(stores[2], [top, top]);
        assert_eq!(
            super::tests::stores(&m, then),
            [vec![below, below], vec![top, top]]
        );
        m.write();
    }

    #[test]
    fn guarded_lds_zero_reuses_a_read_only_across_paths_with_no_lds_write_or_barrier() {
        for (write_lds, sync) in [(false, false), (true, false), (false, true)] {
            let Diamond { k: Kit { mut m, b, writes, .. }, x, y, other, join, .. } = diamond();
            let i32t = m.int(32);
            let array = m.array(32, i32t);
            let lds = m.global("lds", array, 3);
            let zero = m.i32(0);
            let ptr = m.element(b, lds, zero);
            m.guarded_lds_zero = true;
            let first = m.load(b, ptr);
            m.call(other, writes, vec![x, y]);
            if write_lds {
                m.store(other, ptr, x);
            }
            if sync {
                let void = m.void();
                let ty = m.func_ty(void, vec![i32t, i32t]);
                let barrier = m.function("dx.op.barrier", ty, Some(Attr::NoDuplicate), false);
                let (op, mode) = (m.i32(80), m.i32(9));
                m.call(other, barrier, vec![op, mode]);
            }
            let second = m.load(join, ptr);
            m.call(join, writes, vec![first, second]);
            m.optimise(DOM_LOADS);
            let expected = if write_lds || sync { second } else { first };
            assert_eq!(stores(&m, join), [vec![first, expected]]);
        }
    }

    #[test]
    fn raw_srv_reuse_requires_dominance_and_an_unbroken_memory_region() {
        for (uav, write, back_edge, different_offset, same) in [
            (false, false, false, false, true),
            (false, true, false, false, false),
            (false, false, true, false, false),
            (true, false, false, false, false),
            (false, false, false, true, false),
        ] {
            let Diamond {
                k: Kit {
                    mut m, b, writes, ..
                },
                then,
                other,
                join,
                x,
                y,
                c,
            } = diamond();
            let i32t = m.int(32);
            let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let ty = m.func_ty(i32t, vec![i32t, i32t, props]);
            let annotate = m.function("dx.op.annotateHandle", ty, Some(Attr::ReadNone), false);
            let ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let load = m.function("dx.op.rawBufferLoad.i32", ty, Some(Attr::ReadOnly), false);
            let (op, zero) = (m.i32(216), m.i32(0));
            let kind = m.i32(if uav { 0x100b } else { 11 });
            let desc = m.aggregate(props, &[kind, zero]);
            let h = m.call(b, annotate, vec![op, x, desc]);
            let op = m.i32(139);
            let first = m.call(b, load, vec![op, h, x]);
            if write {
                m.call(other, writes, vec![x, y]);
            }
            if back_edge {
                let tail = m.new_block();
                m.terminate(join, Term::CondBr(c, then, tail));
                m.terminate(tail, Term::Ret);
                // The next iteration observes this store before reaching join.
                m.call(then, writes, vec![y, x]);
            }
            let second = m.call(
                join,
                load,
                vec![op, h, if different_offset { y } else { x }],
            );
            m.call(join, writes, vec![first, second]);
            m.optimise(DOM_LOADS);
            assert_eq!(
                stores(&m, join),
                [vec![first, if same { first } else { second }]]
            );
        }
    }

    #[test]
    fn host_table_raw_srv_reads_are_reused_across_writes_and_back_edges() {
        for (slot, space, kind, expected_pure) in [
            (u32::from(SLOT_STRIDES), ROOT_CBV_SPACE, 0i8, true),
            (u32::from(SLOT_SHIFTS), ROOT_CBV_SPACE, 0i8, true),
            (u32::from(SLOT_TABLES), ROOT_CBV_SPACE, 0i8, true),
            (u32::from(SLOT_MEMORY), ROOT_CBV_SPACE, 0i8, true),
            // SLOT_FAULTS shares slot 253 with SLOT_SHIFTS, but is a UAV (kind 2), not an SRV.
            (u32::from(SLOT_SHIFTS), ROOT_CBV_SPACE, 2i8, false),
            (u32::from(SLOT_STRIDES), 0, 0i8, false),
            (10, ROOT_CBV_SPACE, 0i8, false),
        ] {
            let Diamond {
                k: Kit {
                    mut m, b, writes, ..
                },
                then,
                join,
                x,
                y,
                c,
                ..
            } = diamond();
            let i8t = m.int(8);
            let i1t = m.int(1);
            let i32t = m.int(32);
            let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let create_ty = m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
            let create = m.function(
                "dx.op.createHandleFromBinding",
                create_ty,
                Some(Attr::ReadNone),
                false,
            );
            let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
            let annotate = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let load_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let load = m.function("dx.op.rawBufferLoad.i32", load_ty, Some(Attr::ReadOnly), false);

            let slot_c = m.i32(slot);
            let space_c = m.i32(space);
            let srv_kind = m.i8(kind as u8);
            let bind = m.aggregate(bind_ty, &[slot_c, slot_c, space_c, srv_kind]);
            let zero = m.i32(0);
            let eleven = m.i32(11);
            let props = m.aggregate(props_ty, &[eleven, zero]);
            let op_create = m.i32(217);
            let op_ann = m.i32(216);
            let op_load = m.i32(139);
            let non_unif = m.bool(false);

            let raw_h = m.call(b, create, vec![op_create, bind, slot_c, non_unif]);
            let h = m.call(b, annotate, vec![op_ann, raw_h, props]);
            let first = m.call(b, load, vec![op_load, h, x]);
            let tail = m.new_block();
            m.terminate(join, Term::CondBr(c, then, tail));
            m.terminate(tail, Term::Ret);
            m.call(then, writes, vec![y, x]);
            let second = m.call(join, load, vec![op_load, h, x]);
            m.call(join, writes, vec![first, second]);
            m.optimise(REUSE);
            assert_eq!(
                stores(&m, join),
                [vec![first, if expected_pure { first } else { second }]]
            );
        }
    }

    #[test]
    fn contiguous_scalar_raw_srv_loads_coalesce_unless_separated_by_write() {
        let Diamond {
            k: Kit {
                mut m, b, writes, ..
            },
            x,
            y,
            ..
        } = diamond();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ret_ty = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let create_ty = m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
        let create = m.function(
            "dx.op.createHandleFromBinding",
            create_ty,
            Some(Attr::ReadNone),
            false,
        );
        let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
        let annotate = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(ret_ty, vec![i32t, i32t, i32t, i32t, i8t, i32t]);
        let load = m.function("dx.op.rawBufferLoad.f32", load_ty, Some(Attr::ReadOnly), false);

        let zero = m.i32(0);
        let srv_kind = m.i8(0);
        let bind = m.aggregate(bind_ty, &[zero, zero, zero, srv_kind]);
        let eleven = m.i32(11);
        let props = m.aggregate(props_ty, &[eleven, zero]);
        let op_create = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let undef = m.undef(i32t);
        let mask1 = m.i8(1);
        let align4 = m.i32(4);
        let non_unif = m.bool(false);
        let raw_h = m.call(b, create, vec![op_create, bind, zero, non_unif]);
        let h = m.call(b, annotate, vec![op_ann, raw_h, props]);

        // Out-of-order base offsets (x + 12, x + 0, x + 8, x + 4) coalesce to one mask=15 load
        // when the base is bounded below CONSTANTS_REACH (proving no u32 wrap).
        let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let bin_fn = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
        let op_umin = m.i32(40);
        let reach = m.i32(crate::emit::shader::CONSTANTS_REACH as u32);
        let x_clamped = m.call(b, bin_fn, vec![op_umin, x, reach]);
        let y_clamped = m.call(b, bin_fn, vec![op_umin, y, reach]);
        let o12 = m.i32(12);
        let o8 = m.i32(8);
        let o4 = m.i32(4);
        let a12 = m.bin(b, Bin::Add, x_clamped, o12);
        let l12 = m.call(b, load, vec![op_load, h, a12, undef, mask1, align4]);
        let l0 = m.call(b, load, vec![op_load, h, x_clamped, undef, mask1, align4]);
        let a8 = m.bin(b, Bin::Add, x_clamped, o8);
        let l8 = m.call(b, load, vec![op_load, h, a8, undef, mask1, align4]);
        let a4 = m.bin(b, Bin::Add, x_clamped, o4);
        let l4 = m.call(b, load, vec![op_load, h, a4, undef, mask1, align4]);
        let e12 = m.extract(b, l12, 0);
        let e0 = m.extract(b, l0, 0);
        let e8 = m.extract(b, l8, 0);
        let e4 = m.extract(b, l4, 0);
        let v12 = m.cast(b, Cast::Bitcast, e12, i32t);
        let v0 = m.cast(b, Cast::Bitcast, e0, i32t);
        let v8 = m.cast(b, Cast::Bitcast, e8, i32t);
        let v4 = m.cast(b, Cast::Bitcast, e4, i32t);
        m.call(b, writes, vec![v0, v4]);
        m.call(b, writes, vec![v8, v12]);

        // Constant offsets separated by a write stay two separate loads.
        let c0 = m.i32(64);
        let c4 = m.i32(68);
        let lc0 = m.call(b, load, vec![op_load, h, c0, undef, mask1, align4]);
        m.call(b, writes, vec![x, y]);
        let lc4 = m.call(b, load, vec![op_load, h, c4, undef, mask1, align4]);
        let ec0 = m.extract(b, lc0, 0);
        let ec4 = m.extract(b, lc4, 0);
        let vc0 = m.cast(b, Cast::Bitcast, ec0, i32t);
        let vc4 = m.cast(b, Cast::Bitcast, ec4, i32t);
        m.call(b, writes, vec![vc0, vc4]);

        // Loads separated by a 1-dword gap (y + 16, y + 24) merge into mask=7 (lanes 0 and 2).
        let o16 = m.i32(16);
        let o24 = m.i32(24);
        let g16 = m.bin(b, Bin::Add, y_clamped, o16);
        let g24 = m.bin(b, Bin::Add, y_clamped, o24);
        let lg16 = m.call(b, load, vec![op_load, h, g16, undef, mask1, align4]);
        let lg24 = m.call(b, load, vec![op_load, h, g24, undef, mask1, align4]);
        let eg16 = m.extract(b, lg16, 0);
        let eg24 = m.extract(b, lg24, 0);
        let vg16 = m.cast(b, Cast::Bitcast, eg16, i32t);
        let vg24 = m.cast(b, Cast::Bitcast, eg24, i32t);
        m.call(b, writes, vec![vg16, vg24]);

        m.optimise(WIDE | DEAD | FOLD | REUSE);

        let raw_loads: Vec<_> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32" => {
                    Some((args[2], m.int_k(args[4]).unwrap().1))
                }
                _ => None,
            })
            .collect();
        assert_eq!(raw_loads, vec![(x_clamped, 15), (c0, 1), (c4, 1), (g16, 7)]);
        let lanes: Vec<_> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match m.insts[id as usize].op {
                Op::Extract(V::Inst(_), lane) => Some(lane),
                _ => None,
            })
            .collect();
        assert_eq!(lanes, vec![3, 0, 2, 1, 0, 0, 0, 2]);
    }

    fn fptoui_uitofp_round_trip(value: impl FnOnce(&mut Module, usize, V) -> V) -> (Module, V, V) {
        let Kit { mut m, b, reads, writes, .. } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let zero = m.i32(0);
        let loaded = m.call(b, reads, vec![zero, zero]);
        let x = value(&mut m, b, loaded);
        let f = m.cast(b, Cast::UiToFp, x, f32t);
        let back = m.cast(b, Cast::FpToUi, f, i32t);
        m.call(b, writes, vec![zero, back]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | DEAD);
        let stored = m.blocks[b]
            .body
            .iter()
            .find_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.bufferStore.i32" => Some(args[1]),
                _ => None,
            })
            .unwrap();
        (m, x, stored)
    }

    fn masked(mask: u32) -> impl FnOnce(&mut Module, usize, V) -> V {
        move |m, b, loaded| {
            let k = m.i32(mask);
            m.bin(b, Bin::And, loaded, k)
        }
    }

    #[test]
    fn fptoui_uitofp_bounded_folds_to_identity() {
        let (m, x, stored) = fptoui_uitofp_round_trip(masked(0x00FF_FFFF));
        assert_eq!(stored, x);
        assert!(!m.insts.iter().zip(0..).any(|(inst, id)| {
            matches!(inst.op, Op::Cast(Cast::UiToFp | Cast::FpToUi, _))
                && m.blocks.iter().any(|blk| blk.body.contains(&id))
        }));
    }

    #[test]
    fn fptoui_uitofp_unbounded_does_not_fold() {
        let (m, x, stored) = fptoui_uitofp_round_trip(masked(0x01FF_FFFF));
        assert_ne!(stored, x);
        let V::Inst(back) = stored else { panic!("the round trip stays an instruction") };
        assert!(matches!(m.insts[back as usize].op, Op::Cast(Cast::FpToUi, _)));
    }

    #[test]
    fn fptoui_uitofp_of_a_group_thread_index_folds_to_identity() {
        let (_, x, stored) = fptoui_uitofp_round_trip(|m, b, _| {
            let i32t = m.int(32);
            let ty = m.func_ty(i32t, vec![i32t, i32t]);
            let f = m.function("dx.op.threadIdInGroup.i32", ty, Some(Attr::ReadNone), false);
            let (op, x, four) = (m.i32(95), m.i32(0), m.i32(4));
            let tid = m.call(b, f, vec![op, x]);
            m.bin(b, Bin::LShr, tid, four)
        });
        assert_eq!(stored, x);
    }

    #[test]
    fn a_group_thread_index_mask_outside_the_cast_round_trip_stays() {
        let (m, x, stored) = fptoui_uitofp_round_trip(|m, b, _| {
            let i32t = m.int(32);
            let ty = m.func_ty(i32t, vec![i32t, i32t]);
            let f = m.function("dx.op.threadIdInGroup.i32", ty, Some(Attr::ReadNone), false);
            let (op, x, mask) = (m.i32(95), m.i32(0), m.i32(1023));
            let tid = m.call(b, f, vec![op, x]);
            m.bin(b, Bin::And, tid, mask)
        });
        assert_eq!(stored, x);
        let V::Inst(and) = x else { panic!("the mask is an instruction") };
        assert!(matches!(m.insts[and as usize].op, Op::Bin(Bin::And, ..)));
        assert!(m.blocks.iter().any(|blk| blk.body.contains(&and)), "the mask stays live");
    }

    #[test]
    fn binary_umin_and_const_heap_handle_fold() {
        let Kit { mut m, b, writes, .. } = kit();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let bin_fn = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
        let heap_ty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
        let heap_fn = m.function(
            "dx.op.createHandleFromHeap",
            heap_ty,
            Some(Attr::ReadNone),
            false,
        );
        let op_bin = m.i32(40); // UMin
        let c75 = m.i32(75);
        let c2047 = m.i32(2047);
        let clamped = m.call(b, bin_fn, vec![op_bin, c75, c2047]);
        let op_heap = m.i32(218);
        let f_false = m.bool(false);
        let f_true = m.bool(true);
        let h = m.call(b, heap_fn, vec![op_heap, clamped, f_false, f_true]);
        m.call(b, writes, vec![h, clamped]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | DEAD);

        let heap_args = m.blocks[b]
            .body
            .iter()
            .find_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.createHandleFromHeap" => {
                    Some(args.clone())
                }
                _ => None,
            })
            .unwrap();
        assert_eq!(m.int_k(heap_args[1]), Some((32, 75)));
        assert_eq!(m.int_k(heap_args[3]), Some((1, 0)));
    }

    #[test]
    fn loop_invariant_handles_and_host_table_reads_hoist_to_preheader() {
        let Kit { mut m, b: pre, writes, .. } = kit();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let create_ty = m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
        let create = m.function(
            "dx.op.createHandleFromBinding",
            create_ty,
            Some(Attr::ReadNone),
            false,
        );
        let heap_ty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
        let create_heap = m.function(
            "dx.op.createHandleFromHeap",
            heap_ty,
            Some(Attr::ReadNone),
            false,
        );
        let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
        let annotate = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let load = m.function("dx.op.rawBufferLoad.i32", load_ty, Some(Attr::ReadOnly), false);

        let slot_c = m.i32(u32::from(SLOT_MEMORY));
        let space_c = m.i32(ROOT_CBV_SPACE);
        let srv_kind = m.i8(0);
        let bind = m.aggregate(bind_ty, &[slot_c, slot_c, space_c, srv_kind]);
        let zero = m.i32(0);
        let one = m.i32(1);
        let limit = m.i32(4);
        let eleven = m.i32(11);
        let props = m.aggregate(props_ty, &[eleven, zero]);
        let op_create = m.i32(217);
        let op_heap = m.i32(218);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let f_false = m.bool(false);
        let f_true = m.bool(true);

        let hdr = m.new_block();
        let exit = m.new_block();
        let gid_ty = m.func_ty(i32t, vec![i32t]);
        let gid_fn = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);
        let idx = m.call(pre, gid_fn, vec![zero]);
        m.terminate(pre, Term::Br(hdr));

        let iv = m.phi(hdr, i32t);
        let raw_tbl = m.call(hdr, create, vec![op_create, bind, slot_c, f_false]);
        let tbl = m.call(hdr, annotate, vec![op_ann, raw_tbl, props]);
        let inv_read = m.call(hdr, load, vec![op_load, tbl, idx]);
        let var_read = m.call(hdr, load, vec![op_load, tbl, iv]);
        let raw_heap = m.call(hdr, create_heap, vec![op_heap, inv_read, f_false, f_false]);
        let h_heap = m.call(hdr, annotate, vec![op_ann, raw_heap, props]);
        m.call(hdr, writes, vec![h_heap, var_read]);
        // Non-uniform heap handle with variant index must stay in the loop.
        let raw_nu = m.call(hdr, create_heap, vec![op_heap, idx, f_false, f_true]);
        m.call(hdr, writes, vec![raw_nu, var_read]);
        let next_iv = m.bin(hdr, Bin::Add, iv, one);
        m.set_phi(iv, vec![(zero, pre), (next_iv, hdr)]);
        let cond = m.cmp(hdr, pred::IULT, next_iv, limit);
        m.terminate(hdr, Term::CondBr(cond, hdr, exit));
        m.terminate(exit, Term::Ret);

        m.optimise(REUSE);

        let pre_calls: Vec<&str> = m.blocks[pre]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, _) => Some(m.funcs[*f as usize].name.as_str()),
                _ => None,
            })
            .collect();
        assert!(pre_calls.contains(&"dx.op.createHandleFromBinding"));
        assert!(pre_calls.contains(&"dx.op.rawBufferLoad.i32"));
        assert!(pre_calls.contains(&"dx.op.createHandleFromHeap"));
        assert_eq!(
            pre_calls.iter().filter(|&&n| n == "dx.op.annotateHandle").count(),
            2
        );
        // Only the variant table read and non-uniform handle call remain in hdr.
        let hdr_loads = m.blocks[hdr]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.rawBufferLoad.i32"))
            .count();
        assert_eq!(hdr_loads, 1);
    }

    #[test]
    fn a_join_of_one_value_and_two_equal_joins() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        let i32t = m.int(32);
        let one = m.phi(join, i32t);
        m.set_phi(one, vec![(x, then), (x, other)]);
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (y, other)]);
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(y, other), (x, then)]);
        m.call(join, writes, vec![one, p]);
        let sum = m.bin(join, Bin::Add, p, q);
        m.call(join, writes, vec![sum, q]);
        m.optimise(FOLD | REUSE);
        assert_eq!(
            m.blocks[join].phis,
            [match p {
                V::Inst(i) => i,
                _ => unreachable!(),
            }]
        );
        let stores = stores(&m, join);
        assert_eq!(stores[0], [x, p]);
        assert_eq!(stores[1][1], p);
        m.write();
    }

    // ---- the passes against an interpreter, on random programs ----

    /// Runs `m` on `inputs`: the stores it makes, in order (and how it
    /// ended). Reads a value before its definition ran: a panic.
    pub(super) fn run(m: &Module, inputs: &[u32]) -> Vec<(String, Vec<u64>)> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut memory = [0u64; 16];
        let mut trace = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                V::Const(c) => {
                    match (&m.consts[c as usize].1, m.int_bits(m.consts[c as usize].0)) {
                        (Const::Int(x), Some(bits)) => *x as u64 & mask(bits),
                        (Const::Half(bits), _) => u64::from(*bits),
                        (Const::Float(bits), _) => u64::from(*bits),
                        _ => 0,
                    }
                }
                _ => panic!("a global or function as a value"),
            }
        };
        let (mut b, mut from) = (0usize, usize::MAX);
        for _ in 0..4000 {
            let blk = &m.blocks[b];
            // Joins take their values together, before any is assigned.
            let joined: Vec<(u32, u64)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else {
                        panic!("a join")
                    };
                    let v = incoming
                        .iter()
                        .find(|x| x.1 == from)
                        .expect("a value for the edge taken");
                    (p, eval(&vals, v.0))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = Some(x);
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let bits = m.int_bits(inst.ty);
                let float = |x: u64| f32::from_bits(x as u32);
                let r = match &inst.op {
                    Op::Bin(op, x, y, _) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        match bits {
                            Some(bits) => {
                                let r = match op {
                                    Bin::Add => x.wrapping_add(y),
                                    Bin::Sub => x.wrapping_sub(y),
                                    Bin::Mul => x.wrapping_mul(y),
                                    Bin::And => x & y,
                                    Bin::Or => x | y,
                                    Bin::Xor => x ^ y,
                                    Bin::Shl => x << y,
                                    Bin::LShr => x >> y,
                                    Bin::AShr => (signed(bits, x) >> y) as u64,
                                    _ => panic!("no divisions here"),
                                };
                                r & mask(bits)
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                let r = match op {
                                    Bin::Add => x + y,
                                    Bin::Sub => x - y,
                                    Bin::SDiv => x / y,
                                    _ => x * y,
                                };
                                u64::from(r.to_bits())
                            }
                        }
                    }
                    Op::Cmp(p, x, y) => {
                        let wide = m.int_bits(m.type_of(*x));
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let holds = match wide {
                            Some(bits) => {
                                let (sx, sy) = (signed(bits, x), signed(bits, y));
                                match *p {
                                    pred::EQ => x == y,
                                    pred::NE => x != y,
                                    pred::IUGT => x > y,
                                    pred::IUGE => x >= y,
                                    pred::IULT => x < y,
                                    pred::IULE => x <= y,
                                    pred::SGT => sx > sy,
                                    pred::SGE => sx >= sy,
                                    pred::SLT => sx < sy,
                                    _ => sx <= sy,
                                }
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                if x.is_nan() || y.is_nan() {
                                    p & 8 != 0
                                } else {
                                    (p & 1 != 0 && x == y)
                                        || (p & 2 != 0 && x > y)
                                        || (p & 4 != 0 && x < y)
                                }
                            }
                        };
                        u64::from(holds)
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Cast(op, x) => {
                        let from_bits = m.int_bits(m.type_of(*x));
                        let x = eval(&vals, *x);
                        match (op, from_bits, bits) {
                            (Cast::Bitcast, _, _) => x,
                            (Cast::ZExt, _, _) => x,
                            (Cast::SExt, Some(f), Some(t)) => signed(f, x) as u64 & mask(t),
                            (Cast::Trunc, _, Some(t)) => x & mask(t),
                            (Cast::UiToFp, Some(_), None) => u64::from((x as f32).to_bits()),
                            (Cast::SiToFp, Some(f), None) => {
                                u64::from((signed(f, x) as f32).to_bits())
                            }
                            _ => panic!("a cast the generator does not make"),
                        }
                    }
                    Op::Call(f, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        let name = m.funcs[*f as usize].name.as_str();
                        match name {
                            "dx.op.loadInput.i32" => {
                                u64::from(inputs[(a[0] ^ a[1]) as usize % inputs.len()])
                            }
                            "dx.op.loadInput.f16" => {
                                u64::from(inputs[(a[0] ^ a[1]) as usize % inputs.len()] as u16)
                            }
                            "dx.op.unaryBits.i32" if a[0] == 31 => {
                                u64::from((a[1] as u32).count_ones())
                            }
                            "dx.op.pure.i32" => a[0].min(a[1]),
                            "dx.op.cbufferLoadLegacy.i32" => u64::from(
                                inputs[a[0] as usize % inputs.len()].rotate_left(a[1] as u32 & 31),
                            ),
                            "dx.op.bufferLoad.i32" => memory[(a[0] ^ a[1]) as usize % 16],
                            "dx.op.waveReadLaneFirst.i32" => a[0] ^ a[1],
                            "dx.op.loadInput.f32" | "dx.op.sampleLevel.f32" => {
                                u64::from(inputs[a[1] as usize % inputs.len()])
                            }
                            "dx.op.unary.f32" | "dx.op.binary.f32" | "dx.op.tertiary.f32" => {
                                u64::from(float_op(a[0], &a[1..]).to_bits())
                            }
                            _ => {
                                memory[a[0] as usize % 16] = a[1];
                                trace.push((name.to_owned(), a));
                                0
                            }
                        }
                    }
                    Op::Extract(x, _) => eval(&vals, *x),
                    _ => panic!("an instruction the generator does not make"),
                };
                vals[i as usize] = Some(r);
            }
            from = b;
            b = match blk.term.expect("a terminator") {
                Term::Ret => {
                    trace.push(("ret".into(), Vec::new()));
                    return trace;
                }
                Term::Br(t) => t,
                Term::CondBr(c, t, f) => {
                    if eval(&vals, c) != 0 {
                        t
                    } else {
                        f
                    }
                }
            };
        }
        trace.push(("still running".into(), Vec::new()));
        trace
    }

    fn float_op(code: u64, a: &[u64]) -> f32 {
        let f: Vec<f32> = a.iter().map(|&x| f32::from_bits(x as u32)).collect();
        match (code, f.as_slice()) {
            (6, [x]) => x.abs(),
            (7, [x]) if x.is_nan() => 0.0,
            (7, [x]) => x.clamp(0.0, 1.0),
            (35, [x, y]) => x.max(*y),
            (36, [x, y]) => x.min(*y),
            (46, [x, y, z]) => x.mul_add(*y, *z),
            _ => panic!("a float operation the interpreter does not run"),
        }
    }

    /// A random structured program over a few registers, as the lowering
    /// makes them: every register joined at every join, conditions tested
    /// again behind their branch, values computed again.
    struct Gen {
        k: Kit,
        rng: u64,
        regs: Vec<V>,
        conds: Vec<V>,
        cur: usize,
        input: V,
        table: V,
        wave: V,
        /// The operands of the block's last read (to read the place again,
        /// and to store to it).
        last: Option<(V, V)>,
    }

    impl Gen {
        fn next(&mut self, n: u64) -> u64 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            (self.rng >> 11) % n
        }

        fn reg(&mut self) -> V {
            let n = self.next(self.regs.len() as u64) as usize;
            self.regs[n]
        }

        /// A register or a small constant.
        fn value(&mut self) -> V {
            match self.next(4) {
                0 => {
                    let k = [0u32, 1, 2, 31, u32::MAX, 0x8000_0000, 7][self.next(7) as usize];
                    self.k.m.i32(k)
                }
                _ => self.reg(),
            }
        }

        fn cond(&mut self) -> V {
            let c = self.cur;
            let made = match self.next(6) {
                0 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    return self.conds[n];
                }
                1 if self.conds.len() > 1 => {
                    let (a, b) = (
                        self.next(self.conds.len() as u64),
                        self.next(self.conds.len() as u64),
                    );
                    let op = [Bin::And, Bin::Or, Bin::Xor][self.next(3) as usize];
                    self.k
                        .m
                        .bin(c, op, self.conds[a as usize], self.conds[b as usize])
                }
                2 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    let t = self.k.m.bool(true);
                    self.k.m.bin(c, Bin::Xor, self.conds[n], t)
                }
                _ => {
                    let p = pred::EQ + self.next(10) as u8;
                    let (x, y) = (self.reg(), self.value());
                    self.k.m.cmp(c, p, x, y)
                }
            };
            self.conds.push(made);
            made
        }

        fn statement(&mut self) {
            let c = self.cur;
            let d = self.next(self.regs.len() as u64) as usize;
            let i32t = self.k.m.int(32);
            let f32t = self.k.m.float();
            let r = match self.next(14) {
                0..=3 => {
                    let op = [Bin::Add, Bin::Sub, Bin::Mul, Bin::And, Bin::Or, Bin::Xor]
                        [self.next(6) as usize];
                    let (x, y) = (self.value(), self.value());
                    self.k.m.bin(c, op, x, y)
                }
                4 => {
                    let op = [Bin::Shl, Bin::LShr, Bin::AShr][self.next(3) as usize];
                    let x = self.value();
                    let by = self.next(32) as u32;
                    let by = self.k.m.i32(by);
                    self.k.m.bin(c, op, x, by)
                }
                5 | 6 => {
                    // A guarded write: the old value where the guard fails.
                    let g = self.cond();
                    let x = self.value();
                    self.k.m.select(self.cur, g, x, self.regs[d])
                }
                7 => {
                    let (x, y) = (self.value(), self.value());
                    let f = [self.k.pure, self.input, self.table, self.wave][self.next(4) as usize];
                    self.k.m.call(c, f, vec![x, y])
                }
                8 | 9 => {
                    let again = self.next(2) == 0;
                    let (x, y) = match self.last {
                        Some(last) if again => last,
                        _ => (self.value(), self.value()),
                    };
                    self.last = Some((x, y));
                    self.k.m.call(c, self.k.reads, vec![x, y])
                }
                10 => {
                    // A store, half the time to the place read last.
                    let (mut x, y) = (self.value(), self.value());
                    let there = self.next(2) == 0;
                    if let Some((a, b)) = self.last
                        && there
                    {
                        x = self.k.m.bin(c, Bin::Xor, a, b);
                    }
                    self.k.m.call(c, self.k.writes, vec![x, y]);
                    return;
                }
                11 => {
                    // Float arithmetic, read back as bits.
                    let (x, y) = (self.value(), self.value());
                    let (x, y) = (
                        self.k.m.cast(c, Cast::Bitcast, x, f32t),
                        self.k.m.cast(c, Cast::Bitcast, y, f32t),
                    );
                    let op = [Bin::Add, Bin::Sub, Bin::Mul][self.next(3) as usize];
                    let f = self.k.m.bin(c, op, x, y);
                    if self.next(2) == 0 {
                        let p = self.next(16) as u8;
                        let t = self.k.m.cmp(c, p, f, y);
                        self.conds.push(t);
                    }
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
                12 => {
                    let g = self.cond();
                    self.k.m.cast(self.cur, Cast::ZExt, g, i32t)
                }
                _ => {
                    let x = self.value();
                    let f = self.k.m.cast(c, Cast::Bitcast, x, f32t);
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
            };
            self.regs[d] = r;
        }

        fn code(&mut self, depth: u32) {
            for _ in 0..1 + self.next(6) {
                match self.next(8) {
                    0 | 1 if depth > 0 => self.branch(depth - 1),
                    2 if depth > 0 => self.repeat(depth - 1),
                    _ => self.statement(),
                }
            }
        }

        /// if / else, every register joined.
        fn branch(&mut self, depth: u32) {
            let c = self.cond();
            let i32t = self.k.m.int(32);
            let (then, other, join) = (
                self.k.m.new_block(),
                self.k.m.new_block(),
                self.k.m.new_block(),
            );
            self.k.m.terminate(self.cur, Term::CondBr(c, then, other));
            let (before, known) = (self.regs.clone(), self.conds.len());
            self.cur = then;
            self.last = None;
            self.code(depth);
            let (then_regs, then_end) = (std::mem::replace(&mut self.regs, before), self.cur);
            self.k.m.terminate(then_end, Term::Br(join));
            self.conds.truncate(known);
            self.cur = other;
            self.last = None;
            if self.next(3) != 0 {
                self.code(depth);
            }
            let other_end = self.cur;
            self.k.m.terminate(other_end, Term::Br(join));
            self.conds.truncate(known);
            for (r, &t) in then_regs.iter().enumerate() {
                let p = self.k.m.phi(join, i32t);
                self.k
                    .m
                    .set_phi(p, vec![(t, then_end), (self.regs[r], other_end)]);
                self.regs[r] = p;
            }
            self.cur = join;
            self.last = None;
        }

        /// A loop that runs at most a few times, every register joined at
        /// its head.
        fn repeat(&mut self, depth: u32) {
            let i32t = self.k.m.int(32);
            let (head, exit) = (self.k.m.new_block(), self.k.m.new_block());
            let before = self.cur;
            self.k.m.terminate(before, Term::Br(head));
            let entering = self.regs.clone();
            let joins: Vec<V> = (0..self.regs.len())
                .map(|_| self.k.m.phi(head, i32t))
                .collect();
            let count = self.k.m.phi(head, i32t);
            self.regs = joins.clone();
            let known = self.conds.len();
            self.cur = head;
            self.last = None;
            self.code(depth);
            let one = self.k.m.i32(1);
            let next = self.k.m.bin(self.cur, Bin::Add, count, one);
            let limit = 1 + self.next(3) as u32;
            let limit = self.k.m.i32(limit);
            let mut more = self.k.m.cmp(self.cur, pred::IULT, next, limit);
            if self.next(2) == 0 {
                let c = self.cond();
                more = self.k.m.bin(self.cur, Bin::And, more, c);
            }
            let latch = self.cur;
            self.k.m.terminate(latch, Term::CondBr(more, head, exit));
            for (r, &p) in joins.iter().enumerate() {
                self.k
                    .m
                    .set_phi(p, vec![(entering[r], before), (self.regs[r], latch)]);
            }
            let zero = self.k.m.i32(0);
            self.k.m.set_phi(count, vec![(zero, before), (next, latch)]);
            self.conds.truncate(known);
            self.cur = exit;
            self.last = None;
        }
    }

    fn random_program(seed: u64) -> Module {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let input =
            k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let table = k.m.function(
            "dx.op.cbufferLoadLegacy.i32",
            fty,
            Some(Attr::ReadOnly),
            false,
        );
        let wave = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let b = k.b;
        let mut g = Gen {
            k,
            rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            regs: Vec::new(),
            conds: Vec::new(),
            cur: b,
            input,
            table,
            wave,
            last: None,
        };
        for r in 0..5 {
            let (x, y) = (g.k.m.i32(r), g.k.m.i32(r * 3));
            let v = g.k.m.call(b, input, vec![x, y]);
            g.regs.push(v);
        }
        g.code(3);
        g.code(2);
        // Every register is read at the end.
        for r in 0..g.regs.len() {
            let at = g.k.m.i32(r as u32);
            g.k.m.call(g.cur, g.k.writes, vec![at, g.regs[r]]);
        }
        g.k.m.terminate(g.cur, Term::Ret);
        g.k.m
    }

    #[test]
    fn redundant_barriers_collapse_unless_separated_by_memory_ops() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let void = k.m.void();
        let fty = k.m.func_ty(void, vec![i32t, i32t]);
        k.m.ptr(fty);
        let barrier = k
            .m
            .function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let op80 = k.m.i32(80);
        let m9 = k.m.i32(9);
        let m1 = k.m.i32(1);
        let zero = k.m.i32(0);
        k.m.call(k.b, barrier, vec![op80, m1]);
        k.m.call(k.b, barrier, vec![op80, m9]);
        k.m.call(k.b, barrier, vec![op80, m9]);
        k.m.call(k.b, k.writes, vec![zero, zero]);
        k.m.call(k.b, barrier, vec![op80, m9]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(DEAD);
        let barriers: Vec<u32> = k.m.blocks[k.b]
            .body
            .iter()
            .filter_map(|&idx| k.m.barrier_mode(idx))
            .collect();
        assert_eq!(barriers, vec![9, 9]);
        k.m.write();
    }

    #[test]
    fn every_pass_leaves_what_random_programs_store() {
        let mut removed = 0;
        for seed in 1..=400u64 {
            let plain = random_program(seed);
            let inputs: Vec<Vec<u32>> = (0..6u32)
                .map(|n| {
                    (0..7u32)
                        .map(|i| match n {
                            0 => 0,
                            1 => i,
                            2 => u32::MAX - i,
                            _ => {
                                (seed as u32 ^ n)
                                    .wrapping_mul(0x9E37_79B9)
                                    .rotate_left(i * 5)
                                    ^ (i << 28)
                            }
                        })
                        .collect()
                })
                .collect();
            let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
            let written: usize = plain
                .blocks
                .iter()
                .map(|b| b.body.len() + b.phis.len())
                .sum();
            for passes in [
                DEAD,
                FOLD,
                REUSE,
                FACTS,
                LOADS,
                FIXED,
                DOM_LOADS,
                WIDE,
                FOLD | FACTS,
                FOLD | REUSE | DEAD,
                ALL,
            ] {
                let mut m = random_program(seed);
                m.optimise(passes);
                for (i, want) in inputs.iter().zip(&expected) {
                    assert_eq!(&run(&m, i), want, "seed {seed}, passes {passes}");
                }
                if passes == ALL {
                    let left: usize = m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum();
                    removed += written - left;
                }
                m.write();
            }
        }
        // The programs are of the wasteful kind: the passes find work.
        assert!(removed > 4000, "{removed} instructions removed");
    }

    #[test]
    fn a_tree_kept_across_rounds_writes_what_a_fresh_tree_writes() {
        for seed in 0..60u64 {
            let mut kept = random_program(seed);
            kept.optimise(ALL);
            let mut fresh = random_program(seed);
            FRESH_TREES.set(true);
            fresh.optimise(ALL);
            FRESH_TREES.set(false);
            assert_eq!(kept.write(), fresh.write(), "seed {seed}");
        }
    }

    #[test]
    fn joins_of_sibling_blocks_reuse_keys_and_start_each_one_empty() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let ks: Vec<V> = (0..7).map(|n| k.m.i32(n)).collect();
        let reads: Vec<V> = (0..4).map(|n| k.m.call(k.b, k.reads, vec![ks[n], ks[n]])).collect();
        let c0 = k.m.cmp(k.b, pred::IULT, reads[0], reads[1]);
        let (p, q, j1, j2) = (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c0, p, q));
        let cp = k.m.cmp(p, pred::IULT, reads[1], reads[2]);
        k.m.terminate(p, Term::CondBr(cp, j1, j2));
        let cq = k.m.cmp(q, pred::IULT, reads[2], reads[3]);
        k.m.terminate(q, Term::CondBr(cq, j1, j2));
        let mut joins = Vec::new();
        for (j, (x, y, z, w)) in [
            (j1, (reads[0], reads[1], reads[2], reads[3])),
            (j2, (reads[3], reads[2], reads[1], reads[0])),
        ] {
            let ab = [k.m.phi(j, i32t), k.m.phi(j, i32t)];
            let cd = [k.m.phi(j, i32t), k.m.phi(j, i32t)];
            for &phi in &ab {
                k.m.set_phi(phi, vec![(x, p), (y, q)]);
            }
            for &phi in &cd {
                k.m.set_phi(phi, vec![(z, p), (w, q)]);
            }
            k.m.call(j, k.writes, ab.to_vec());
            k.m.call(j, k.writes, cd.to_vec());
            k.m.terminate(j, Term::Ret);
            joins.push((j, ab, cd));
        }
        let tree = k.m.dominator_tree();
        assert_eq!(tree.children[k.b].iter().filter(|c| [j1, j2].contains(c)).count(), 2);
        joins.sort_by_key(|&(j, ..)| tree.order.iter().position(|&o| o == j));

        assert!(k.m.merge(REUSE, &mut Some(tree)));
        let id = |v: V| match v {
            V::Inst(i) => i,
            _ => panic!("expected a phi"),
        };
        let left: Vec<_> = joins.iter().map(|&(j, ..)| k.m.blocks[j].phis.clone()).collect();
        let want: Vec<_> = joins.iter().map(|&(_, [a, _], [c, _])| vec![id(a), id(c)]).collect();
        assert_eq!(left, want, "phis left in the blocks walked first and second");
        for &(j, [a, _], [c, _]) in &joins {
            assert_eq!(stores(&k.m, j), [[a, a], [c, c]], "block {j}");
        }
        k.m.write();
    }

    #[test]
    fn a_branch_gone_one_way_leaves_facts_to_the_next_rounds_tree() {
        let mut k = kit();
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let yes = k.m.bool(true);
        let (a, dead, b, e, b_then, b_else) = (
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
        );
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        k.m.terminate(k.b, Term::CondBr(yes, a, dead));
        k.m.terminate(dead, Term::Br(b));
        k.m.terminate(a, Term::CondBr(c, b, e));
        k.m.call(e, k.writes, vec![x, k0]);
        k.m.terminate(e, Term::Ret);
        k.m.terminate(b, Term::CondBr(c, b_then, b_else));
        k.m.call(b_then, k.writes, vec![x, k1]);
        k.m.terminate(b_then, Term::Ret);
        k.m.call(b_else, k.writes, vec![y, k2]);
        k.m.terminate(b_else, Term::Ret);
        assert_eq!(k.m.dominator_tree().preds[b].len(), 2);

        k.m.optimise(FOLD | FACTS);
        let reached = k.m.reached();
        assert!(!reached[dead]);
        assert!(!reached[b_else], "c holds in b once b has one way in");
        assert!(reached[e]);
        k.m.write();
    }

    #[test]
    fn countbits_mask_lt_pair_folds_to_console_lane() {
        let Kit {
            mut m,
            b: entry,
            pure: _,
            reads: _,
            writes,
        } = kit();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let unary_bits = m.function("dx.op.unaryBits.i32", fty, Some(Attr::ReadNone), false);
        let k63 = m.i32(63);
        let k32 = m.i32(32);
        let k31 = m.i32(31);
        let k1 = m.i32(1);
        let k0 = m.i32(0);
        let km1 = m.i32(u32::MAX);
        let k_cb = m.i32(31);

        let tid = m.call(entry, load_input, vec![k0, k0]);
        let cl = m.bin(entry, Bin::And, tid, k63);
        // Low half mask < cl
        let sh_lo = m.bin(entry, Bin::And, cl, k31);
        let s1_lo = m.bin(entry, Bin::Shl, k1, sh_lo);
        let sub_lo = m.bin(entry, Bin::Sub, s1_lo, k1);
        let uge_lo = m.cmp(entry, pred::IUGE, cl, k32);
        let sel_lo = m.select(entry, uge_lo, km1, sub_lo);
        let cnt_lo = m.call(entry, unary_bits, vec![k_cb, sel_lo]);
        // High half mask < cl
        let ult_cl = m.cmp(entry, pred::IULT, cl, k32);
        let cl_m32 = m.bin(entry, Bin::Sub, cl, k32);
        let below_hi = m.select(entry, ult_cl, k0, cl_m32);
        let sh_hi = m.bin(entry, Bin::And, below_hi, k31);
        let s1_hi = m.bin(entry, Bin::Shl, k1, sh_hi);
        let sub_hi = m.bin(entry, Bin::Sub, s1_hi, k1);
        let uge_hi = m.cmp(entry, pred::IUGE, below_hi, k32);
        let sel_hi = m.select(entry, uge_hi, km1, sub_hi);
        let cnt_hi = m.call(entry, unary_bits, vec![k_cb, sel_hi]);
        let total = m.bin(entry, Bin::Add, cnt_hi, cnt_lo);
        m.call(entry, writes, vec![total, k0]);
        m.terminate(entry, Term::Ret);

        let expected: Vec<_> = [0u32, 1, 17, 31, 32, 45, 63, 64, 127]
            .into_iter()
            .map(|x| run(&m, &[x])[0].1[0])
            .collect();
        m.optimise(ALL);
        let kept: Vec<_> = m.blocks[entry]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.unaryBits.i32" => Some(id),
                _ => None,
            })
            .collect();
        assert!(kept.is_empty(), "expected Countbits pair to fold away: {kept:?}");
        for (x, want) in [0u32, 1, 17, 31, 32, 45, 63, 64, 127].into_iter().zip(expected) {
            assert_eq!(want, (x & 63) as u64);
            assert_eq!(run(&m, &[x])[0].1[0], want);
        }
    }

    #[test]
    fn shared_sibling_heap_handles_hoist_to_lca() {
        let Diamond {
            k: Kit {
                mut m,
                b: entry,
                pure,
                reads: _,
                writes,
            },
            x: base,
            y: _,
            c: _,
            then: left,
            other: right,
            join: _,
        } = diamond();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let heap_ty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
        let heap = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
        let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let (k11, k0, k448, k5, k40, k999999, k218, k216) = (
            m.i32(11),
            m.i32(0),
            m.i32(448),
            m.i32(5),
            m.i32(40),
            m.i32(999999),
            m.i32(218),
            m.i32(216),
        );
        let f_false = m.bool(false);
        let props = m.aggregate(props_ty, &[k11, k0]);
        let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let bin_fn = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
        let gid = m.emit_dx_op(entry, "groupId.i32", Attr::ReadNone, i32t, 94, &[k0]);
        let _ = (base, pure);

        for b in [left, right] {
            let sum = m.bin(b, Bin::Add, gid, k448);
            let idx = m.bin(b, Bin::LShr, sum, k5);
            let clamped = m.call(b, bin_fn, vec![k40, idx, k999999]);
            let h = m.call(b, heap, vec![k218, clamped, f_false, f_false]);
            let ah = m.call(b, ann, vec![k216, h, props]);
            let bk = m.i32(b as u32);
            m.call(b, writes, vec![ah, bk]);
        }

        m.optimise(ALL);
        let count_in = |blk: usize, op_name: &str| {
            m.blocks[blk]
                .body
                .iter()
                .filter(|&&id| match &m.insts[id as usize].op {
                    Op::Call(f, _) => m.funcs[*f as usize].name == op_name,
                    _ => false,
                })
                .count()
        };
        assert_eq!(count_in(entry, "dx.op.createHandleFromHeap"), 1);
        assert_eq!(count_in(entry, "dx.op.annotateHandle"), 1);
        assert_eq!(count_in(left, "dx.op.createHandleFromHeap"), 0);
        assert_eq!(count_in(right, "dx.op.createHandleFromHeap"), 0);
    }

    #[test]
    fn bitcast_select_and_guarded_select_chains_collapse() {
        let Kit {
            mut m,
            b: entry,
            pure: _,
            reads,
            writes,
        } = kit();
        let f32t = m.float();
        let i32t = m.int(32);
        let zero_i = m.i32(0);
        let one_i = m.i32(1);
        let half_f = m.f32(0.5f32.to_bits());
        let scale_f = m.f32(2.0f32.to_bits());

        let raw_a = m.call(entry, reads, vec![zero_i, zero_i]);
        let raw_b = m.call(entry, reads, vec![one_i, one_i]);
        let cond = m.cmp(entry, pred::NE, raw_a, zero_i);
        let a_f = m.cast(entry, Cast::Bitcast, raw_a, f32t);
        let sel1_i = m.select(entry, cond, raw_a, zero_i);
        let sel1_f = m.cast(entry, Cast::Bitcast, sel1_i, f32t);
        let sum_f = m.bin(entry, Bin::Add, sel1_f, half_f);
        let sum_i = m.cast(entry, Cast::Bitcast, sum_f, i32t);
        let sel2_i = m.select(entry, cond, sum_i, raw_b);
        let sel2_f = m.cast(entry, Cast::Bitcast, sel2_i, f32t);
        let prod_f = m.bin(entry, Bin::Mul, scale_f, sel2_f);
        let prod_i = m.cast(entry, Cast::Bitcast, prod_f, i32t);
        let final_i = m.select(entry, cond, prod_i, zero_i);
        let _ = a_f;
        m.call(entry, writes, vec![final_i, zero_i]);
        m.terminate(entry, Term::Ret);

        let expected: Vec<_> = [(0u32, 7u32), (1065353216, 99)]
            .into_iter()
            .map(|(a, b)| run(&m, &[a, b])[0].1[0])
            .collect();
        m.optimise(ALL);
        let selects = m.blocks[entry]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 1, "expected intermediate guarded selects to collapse");
        for ((a, b), want) in [(0u32, 7u32), (1065353216, 99)].into_iter().zip(expected) {
            assert_eq!(run(&m, &[a, b])[0].1[0], want);
        }
    }

    #[test]
    fn uniform_wave_read_lane_first_folds() {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        let main = m.function("main", fty, None, true);
        let entry = m.new_block();
        let k0 = m.i32(0);
        let k5 = m.i32(5);
        let gid = m.emit_dx_op(entry, "groupId.i32", Attr::ReadNone, i32t, 94, &[k0]);
        let scaled = m.bin(entry, Bin::Shl, gid, k5);
        let rd = m.emit_dx_op(
            entry,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[scaled],
        );
        let (_, _, writes, _) = {
            let _ = main;
            let write_ty = m.func_ty(void, vec![i32t, i32t]);
            m.ptr(write_ty);
            let wf = m.function("test.write", write_ty, Some(Attr::NoUnwind), false);
            ((), (), wf, ())
        };
        m.call(entry, writes, vec![rd, k0]);
        m.terminate(entry, Term::Ret);
        m.optimise(ALL);
        assert!(
            !m.blocks[entry].body.iter().any(|&id| {
                matches!(&m.insts[id as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.waveReadLaneFirst.i32")
            }),
            "uniform waveReadLaneFirst should fold away"
        );
    }

    #[test]
    fn wave32_cooperative_interval_scan_rewrites_176b_lookup() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4 = m.i32(4);
        let k5 = m.i32(5);
        let k64 = m.i32(64);
        let k176 = m.i32(176);
        let k4096 = m.i32(4096);
        let kneg1 = m.i32((-1i32) as u32);
        let bfalse = m.bool(false);
        let undef32 = m.undef(i32t);
        let k3_i8 = m.k(i8t, 8, 3);
        let res_ty = m.named_struct(
            "dx.types.ResRet.f32",
            vec![f32t, f32t, f32t, f32t, i32t],
        );
        let handle = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadOnly,
            i32t,
            218,
            &[k0, k0, bfalse, bfalse],
        );
        let gid = m.emit_dx_op(entry, "groupId.i32", Attr::ReadNone, i32t, 94, &[k0]);
        let lid = m.emit_dx_op(entry, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[k0]);
        let gbase = m.bin(entry, Bin::Shl, gid, k5);
        let tid = m.bin(entry, Bin::Add, gbase, lid);
        let base = k4;
        let cbuf_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let cbuf = m.emit_dx_op(
            entry,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            cbuf_ty,
            59,
            &[handle, k0],
        );
        let count = m.extract(entry, cbuf, 0);
        let pre = m.new_block();
        let hdr = m.new_block();
        let latch = m.new_block();
        let found = m.new_block();
        let miss = m.new_block();
        let join = m.new_block();

        m.terminate(entry, Term::Br(pre));
        m.terminate(pre, Term::Br(hdr));

        let k_phi = m.phi(hdr, i32t);
        let i_phi = m.phi(hdr, i32t);
        let idx = m.bin(hdr, Bin::Add, i_phi, base);
        let off_mul = m.bin(hdr, Bin::Mul, idx, k176);
        let byte_off = m.bin(hdr, Bin::Add, off_mul, k64);
        let raw = m.emit_dx_op(
            hdr,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            res_ty,
            139,
            &[handle, byte_off, undef32, k3_i8, k4],
        );
        let fs = m.extract(hdr, raw, 0);
        let start = m.cast(hdr, Cast::Bitcast, fs, i32t);
        let fl = m.extract(hdr, raw, 1);
        let len = m.cast(hdr, Cast::Bitcast, fl, i32t);
        let end = m.bin(hdr, Bin::Add, start, len);
        let c1 = m.cmp(hdr, pred::IULE, start, tid);
        let c2 = m.cmp(hdr, pred::IUGT, end, tid);
        let hit = m.bin(hdr, Bin::And, c1, c2);
        m.terminate(hdr, Term::CondBr(hit, found, latch));

        let next_i = m.bin(latch, Bin::Add, i_phi, k1);
        let dc = m.cmp(latch, pred::IUGE, next_i, count);
        let next_k = m.bin(latch, Bin::Add, k_phi, k1);
        let dl = m.cmp(latch, pred::IUGE, next_k, k4096);
        let exit = m.bin(latch, Bin::Or, dc, dl);
        m.terminate(latch, Term::CondBr(exit, miss, hdr));

        m.terminate(found, Term::Br(join));
        m.terminate(miss, Term::Br(join));
        let res = m.phi(join, i32t);
        m.set_phi(k_phi, vec![(k0, pre), (next_k, latch)]);
        m.set_phi(i_phi, vec![(k0, pre), (next_i, latch)]);
        m.set_phi(res, vec![(idx, found), (kneg1, miss)]);
        m.call(join, writes, vec![res, k0]);
        m.terminate(join, Term::Ret);

        m.optimise(ALL);
        assert!(
            m.funcs.iter().any(|f| f.name == "dx.op.waveActiveBallot"),
            "expected cooperative interval scan rewrite to introduce waveActiveBallot"
        );
    }

    #[test]
    fn invariant_wave_waterfall_loop_collapses() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let i64t = m.int(64);
        let f32t = m.float();
        let bfalse = m.bool(false);
        let btrue = m.bool(true);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k32 = m.k(i64t, 64, 32);
        let k256 = m.i32(256);
        let h_ty = m.named_struct("dx.types.Handle", vec![i32t]);
        let res_ty = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let coord = m.emit_dx_op(entry, "loadInput.f32", Attr::ReadNone, f32t, 4, &[k0, k0]);
        let d0 = m.emit_dx_op(entry, "loadInput.i32", Attr::ReadNone, i32t, 4, &[k1, k0]);
        let d1 = m.emit_dx_op(entry, "loadInput.i32", Attr::ReadNone, i32t, 4, &[k1, k1]);
        let d2 = m.emit_dx_op(entry, "loadInput.i32", Attr::ReadNone, i32t, 4, &[k0, k1]);
        let d3 = m.emit_dx_op(entry, "loadInput.i32", Attr::ReadNone, i32t, 4, &[k0, k0]);
        let srv = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadOnly,
            h_ty,
            218,
            &[k0, bfalse, bfalse],
        );
        let smp = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadOnly,
            h_ty,
            218,
            &[k1, btrue, bfalse],
        );
        let z0 = m.cast(entry, Cast::ZExt, d0, i64t);
        let z1 = m.cast(entry, Cast::ZExt, d1, i64t);
        let s1 = m.bin(entry, Bin::Shl, z1, k32);
        let p0 = m.bin(entry, Bin::Or, z0, s1);
        let z2 = m.cast(entry, Cast::ZExt, d2, i64t);
        let z3 = m.cast(entry, Cast::ZExt, d3, i64t);
        let s3 = m.bin(entry, Bin::Shl, z3, k32);
        let p1 = m.bin(entry, Bin::Or, z2, s3);

        let hdr = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(hdr));

        let i_phi = m.phi(hdr, i32t);
        let acc0 = m.phi(hdr, i32t);
        let acc1 = m.phi(hdr, i32t);
        let r0 = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[d0]);
        let r1 = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[d1]);
        let r2 = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[d2]);
        let r3 = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[d3]);
        let rz0 = m.cast(hdr, Cast::ZExt, r0, i64t);
        let rz1 = m.cast(hdr, Cast::ZExt, r1, i64t);
        let rs1 = m.bin(hdr, Bin::Shl, rz1, k32);
        let rp0 = m.bin(hdr, Bin::Or, rz0, rs1);
        let eq0 = m.cmp(hdr, pred::EQ, rp0, p0);
        let rz2 = m.cast(hdr, Cast::ZExt, r2, i64t);
        let rz3 = m.cast(hdr, Cast::ZExt, r3, i64t);
        let rs3 = m.bin(hdr, Bin::Shl, rz3, k32);
        let rp1 = m.bin(hdr, Bin::Or, rz2, rs3);
        let eq1 = m.cmp(hdr, pred::EQ, rp1, p1);
        let mcond = m.bin(hdr, Bin::And, eq0, eq1);
        let samp = m.emit_dx_op(
            hdr,
            "sampleLevel.f32",
            Attr::ReadOnly,
            res_ty,
            62,
            &[srv, smp, coord, coord, coord, coord, k0, k0, k0, coord],
        );
        let ex0 = m.extract(hdr, samp, 0);
        let ex1 = m.extract(hdr, samp, 1);
        let b0 = m.cast(hdr, Cast::Bitcast, ex0, i32t);
        let b1 = m.cast(hdr, Cast::Bitcast, ex1, i32t);
        let upd0 = m.select(hdr, mcond, b0, acc0);
        let upd1 = m.select(hdr, mcond, b1, acc1);
        let neg1 = m.bin(hdr, Bin::Xor, eq1, btrue);
        let nomatch = m.select(hdr, eq0, neg1, btrue);
        let i_next = m.bin(hdr, Bin::Add, i_phi, k1);
        let bound = m.cmp(hdr, pred::IULT, i_next, k256);
        let cont = m.bin(hdr, Bin::And, nomatch, bound);
        m.terminate(hdr, Term::CondBr(cont, hdr, exit));
        m.set_phi(i_phi, vec![(k0, entry), (i_next, hdr)]);
        m.set_phi(acc0, vec![(k0, entry), (upd0, hdr)]);
        m.set_phi(acc1, vec![(k1, entry), (upd1, hdr)]);

        let sum = m.bin(exit, Bin::Add, upd0, upd1);
        let _w = m.call(exit, writes, vec![sum, k0]);
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);
        let reached = m.reached();
        assert!(!reached[hdr], "waterfall loop header should be bypassed");
        let has_rlf = (0..m.blocks.len())
            .filter(|&b| reached[b])
            .flat_map(|b| m.blocks[b].body.iter().copied())
            .any(|id| m.wave_rlf_arg(V::Inst(id)).is_some());
        assert!(!has_rlf, "collapsed waterfall should leave no waveReadLaneFirst");
    }

    #[test]
    fn empty_wave_waterfall_spinloop_collapses() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4096 = m.i32(4096);
        let idx = m.emit_dx_op(entry, "loadInput.i32", Attr::ReadNone, i32t, 4, &[k0, k0]);
        let hdr = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(hdr));

        let i_phi = m.phi(hdr, i32t);
        let rlf = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[idx]);
        let eq = m.cmp(hdr, pred::EQ, rlf, idx);
        let i_next = m.bin(hdr, Bin::Add, i_phi, k1);
        let bound = m.cmp(hdr, pred::IUGE, i_next, k4096);
        let exit_cond = m.bin(hdr, Bin::Or, eq, bound);
        m.terminate(hdr, Term::CondBr(exit_cond, exit, hdr));
        m.set_phi(i_phi, vec![(k0, entry), (i_next, hdr)]);

        let _w = m.call(exit, writes, vec![idx, k0]);
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);
        let reached = m.reached();
        assert!(!reached[hdr], "empty waterfall spinloop should collapse");
    }

    #[test]
    fn folds_add_sub_shift_mask_bfrev_float_ops_and_uniform_heap_nu() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let f32t = m.float();
        let h_ty = m.named_struct("dx.types.Handle", vec![i32t]);
        let r_ty = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let cbuf_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4 = m.i32(4);
        let k8 = m.i32(8);
        let k16 = m.i32(16);
        let k255 = m.i32(255);
        let k65535 = m.i32(65535);
        let k17336 = m.i32(17336);
        let bfalse = m.bool(false);
        let btrue = m.bool(true);

        let tid = m.emit_dx_op(
            entry,
            "threadId.i32",
            Attr::ReadNone,
            i32t,
            93,
            &[k0],
        );
        // (tid + 17336) - 17336 -> tid
        let add_k = m.bin(entry, Bin::Add, tid, k17336);
        let cancel_k = m.bin(entry, Bin::Sub, add_k, k17336);
        // zext(tid < 10) + (tid & 255) <= 256 -> ((x << 16) >> 16) -> x
        let cmp = m.cmp(entry, pred::IULT, cancel_k, k8);
        let z = m.cast(entry, Cast::ZExt, cmp, i32t);
        let lo = m.bin(entry, Bin::And, cancel_k, k255);
        let sum_bounded = m.bin(entry, Bin::Add, z, lo);
        let shl16 = m.bin(entry, Bin::Shl, sum_bounded, k16);
        let lshr16 = m.bin(entry, Bin::LShr, shl16, k16);
        // ((tid << 16) >> 16) & 65535 -> tid & 65535
        let shl_u = m.bin(entry, Bin::Shl, tid, k16);
        let lshr_u = m.bin(entry, Bin::LShr, shl_u, k16);
        let masked = m.bin(entry, Bin::And, lshr_u, k65535);
        // Bfrev(1) -> 0x80000000
        let bfrev = m.emit_dx_op(entry, "unary.i32", Attr::ReadNone, i32t, 30, &[k1]);

        // FMax / FMin / FMad
        let f1 = m.f32(1.0f32.to_bits());
        let f2 = m.f32(2.0f32.to_bits());
        let f3 = m.f32(3.0f32.to_bits());
        let fmax_const = m.emit_dx_op(entry, "binary.f32", Attr::ReadNone, f32t, 35, &[f1, f2]);
        let fmad_const =
            m.emit_dx_op(entry, "tertiary.f32", Attr::ReadNone, f32t, 46, &[f2, f3, fmax_const]);
        let f_in = m.cast(entry, Cast::SiToFp, tid, f32t);
        let fmax1 = m.emit_dx_op(entry, "binary.f32", Attr::ReadNone, f32t, 35, &[f_in, f1]);
        let fmax2 = m.emit_dx_op(entry, "binary.f32", Attr::ReadNone, f32t, 35, &[fmax1, f2]);
        let fmin1 = m.emit_dx_op(entry, "binary.f32", Attr::ReadNone, f32t, 36, &[fmax2, fmad_const]);
        let fmin2 = m.emit_dx_op(entry, "binary.f32", Attr::ReadNone, f32t, 36, &[fmin1, fmad_const]);
        let f_bits = m.cast(entry, Cast::Bitcast, fmin2, i32t);

        // Uniform heap handle with nonUniformIndex = true -> cleared to false
        let cbuf_h = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadNone,
            h_ty,
            218,
            &[k0, bfalse, bfalse],
        );
        let cb_load = m.emit_dx_op(
            entry,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            cbuf_ty,
            59,
            &[cbuf_h, k0],
        );
        let cb_w = m.extract(entry, cb_load, 0);
        let cb_idx = m.bin(entry, Bin::Add, cb_w, k4);
        let nu_h = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadNone,
            h_ty,
            218,
            &[cb_idx, bfalse, btrue],
        );
        let ann = m.emit_dx_op(
            entry,
            "annotateHandle",
            Attr::ReadNone,
            h_ty,
            216,
            &[nu_h, k0],
        );
        let mask1 = m.i8(1);
        let buf = m.emit_dx_op(
            entry,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            r_ty,
            139,
            &[ann, lshr16, k0, mask1, k4],
        );
        let bw = m.extract(entry, buf, 0);

        let a1 = m.bin(entry, Bin::Add, bw, masked);
        let a2 = m.bin(entry, Bin::Add, a1, bfrev);
        let a3 = m.bin(entry, Bin::Add, a2, f_bits);
        let _w = m.call(entry, writes, vec![a3, k0]);
        m.terminate(entry, Term::Ret);
        let _ = i1t;

        m.optimise(ALL);

        let mut heap_calls = 0usize;
        let mut heap_nu_true = 0usize;
        let mut shl_count = 0usize;
        let mut lshr_count = 0usize;
        let mut bfrev_count = 0usize;
        let mut fmax_count = 0usize;
        let mut fmin_count = 0usize;
        let mut fmad_count = 0usize;
        let mut has_80000000 = false;
        let mut has_17336 = false;
        for &id in &m.blocks[entry].body {
            match &m.insts[id as usize].op {
                Op::Bin(Bin::Shl, _, _, _) => shl_count += 1,
                Op::Bin(Bin::LShr, _, _, _) => lshr_count += 1,
                Op::Bin(Bin::Add, _, k, _) | Op::Bin(Bin::Sub, _, k, _) => {
                    if m.int_k(*k) == Some((32, 0x8000_0000)) {
                        has_80000000 = true;
                    }
                    if m.int_k(*k) == Some((32, 17336)) {
                        has_17336 = true;
                    }
                }
                Op::Call(f, args) => match m.funcs[*f as usize].name.as_str() {
                    "dx.op.createHandleFromHeap" => {
                        heap_calls += 1;
                        if args.get(3).is_some_and(|&nu| m.int_k(nu) == Some((1, 1))) {
                            heap_nu_true += 1;
                        }
                    }
                    "dx.op.unary.i32" => bfrev_count += 1,
                    "dx.op.binary.f32" => {
                        if m.int_k(args[0]) == Some((32, 35)) {
                            fmax_count += 1;
                        } else if m.int_k(args[0]) == Some((32, 36)) {
                            fmin_count += 1;
                        }
                    }
                    "dx.op.tertiary.f32" => fmad_count += 1,
                    _ => {}
                },
                _ => {}
            }
        }
        assert!(!has_17336, "17336 add/sub pair should cancel");
        assert_eq!(shl_count, 0, "both shl(16) should fold away");
        assert_eq!(lshr_count, 0, "both lshr(16) should fold away");
        assert_eq!(bfrev_count, 0, "Bfrev(1) should constant fold");
        assert!(has_80000000, "folded Bfrev(1) constant 0x80000000 should be used");
        assert_eq!(fmax_count, 1, "nested FMax should collapse to one");
        assert_eq!(fmin_count, 1, "redundant FMin should collapse to one");
        assert_eq!(fmad_count, 0, "constant FMad should fold");
        assert!(heap_calls >= 1);
        assert_eq!(heap_nu_true, 0, "wave-uniform heap handle should clear nonUniformIndex");
    }

    #[test]
    fn folds_urem_pow2_add_low_mask_umin_cmp0_and_bool_selects() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let k0 = m.i32(0);
        let kneg1 = m.k(i32t, 32, u64::from(u32::MAX));
        let kneg32 = m.k(i32t, 32, u64::from((-32i32) as u32));
        let k32 = m.i32(32);
        let k4096 = m.i32(4096);
        let bfalse = m.bool(false);
        let btrue = m.bool(true);

        let tid = m.emit_dx_op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
        let lane = m.emit_dx_op(entry, "waveGetLaneIndex", Attr::ReadNone, i32t, 111, &[]);
        // ((tid & -32) + (lane & 31)) % 32 -> (lane & 31)
        let aligned = m.bin(entry, Bin::And, tid, kneg32);
        let k31 = m.k(i32t, 32, 31);
        let lane_bound = m.bin(entry, Bin::And, lane, k31);
        let sum = m.bin(entry, Bin::Add, aligned, lane_bound);
        let urem = m.bin(entry, Bin::URem, sum, k32);

        // cmp ne (UMin(tid, 4096)), 0 inside known != 0 branch -> folds
        let not_zero = m.cmp(entry, pred::EQ, tid, k0);
        let nz_blk = m.new_block();
        let join = m.new_block();
        m.terminate(entry, Term::CondBr(not_zero, join, nz_blk));

        let umin_z = m.emit_dx_op(nz_blk, "binary.i32", Attr::ReadNone, i32t, 40, &[tid, k4096]);
        let cmp_umin = m.cmp(nz_blk, pred::NE, umin_z, k0);
        // select(c, -1, 0) == -1 -> c, plus select(c, false, true), select(c, true, x), select(c, x, false)
        let extra_c = m.cmp(nz_blk, pred::IULT, tid, k32);
        let neg_or_zero = m.select(nz_blk, cmp_umin, kneg1, k0);
        let is_neg = m.cmp(nz_blk, pred::EQ, neg_or_zero, kneg1);
        let inv = m.select(nz_blk, is_neg, bfalse, btrue);
        let or_x = m.select(nz_blk, inv, btrue, extra_c);
        let and_x = m.select(nz_blk, or_x, extra_c, bfalse);
        let sel_z = m.cast(nz_blk, Cast::ZExt, and_x, i32t);
        m.terminate(nz_blk, Term::Br(join));

        let phi_b = m.phi(join, i1t);
        m.set_phi(phi_b, vec![(btrue, entry), (and_x, nz_blk)]);
        let phi_res = m.phi(join, i32t);
        m.set_phi(phi_res, vec![(k0, entry), (sel_z, nz_blk)]);
        let out = m.bin(join, Bin::Add, urem, phi_res);
        let _w = m.call(join, writes, vec![out, k0]);
        m.terminate(join, Term::Ret);

        m.optimise(ALL);

        let reached = m.reached();
        for (bi, blk) in m.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in &blk.body {
                assert!(
                    !matches!(m.insts[id as usize].op, Op::Bin(Bin::URem, _, _, _)),
                    "URem pow2 should lower to And"
                );
                if matches!(m.insts[id as usize].op, Op::Select(..)) {
                    panic!("i1 selects and cmp_umin select should all simplify away");
                }
            }
        }
    }

    #[test]
    fn folds_pow2_udiv_xor_select_unary_bits_and_wave32_ballot() {
        let before = crate::emit::lower::TEST_HOST_WAVE.replace(Some(32));
        let result = std::panic::catch_unwind(|| {
            let Kit {
                mut m,
                b: entry,
                writes,
                ..
            } = kit();
            let i32t = m.int(32);
            let four = m.named_struct("dx.types.fouri32", vec![i32t; 4]);
            let k0 = m.i32(0);
            let k1 = m.i32(1);
            let k8 = m.i32(8);
            let k32 = m.i32(32);
            let k_dead = m.k(i32t, 32, 0x0000_00F0);
            let btrue = m.bool(true);
            let bfalse = m.bool(false);

            let tid = m.emit_dx_op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
            let tid2 = m.emit_dx_op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[k1]);
            let lane = m.emit_dx_op(entry, "waveGetLaneIndex", Attr::ReadNone, i32t, 111, &[]);
            let lane_uge_32 = m.cmp(entry, pred::IUGE, lane, k32);
            let div8 = m.bin(entry, Bin::UDiv, tid, k8);

            let ballot = m.emit_dx_op(entry, "waveActiveBallot", Attr::NoUnwind, four, 116, &[btrue]);
            let hi = m.extract(entry, ballot, 1);
            let lo = m.extract(entry, ballot, 0);
            let c = m.cmp(entry, pred::IULT, tid, k32);
            let s0 = m.select(entry, c, k0, lo);
            let s1 = m.select(entry, c, lo, k0);
            let cb0 = m.emit_dx_op(entry, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[s0]);
            let cb1 = m.emit_dx_op(entry, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[s1]);
            let sum_cb = m.bin(entry, Bin::Add, cb0, cb1);
            let any_set = m.cmp(entry, pred::NE, sum_cb, k0);

            let c_neg = m.bin(entry, Bin::Xor, c, btrue);
            let c2 = m.cmp(entry, pred::IULT, tid2, k32);
            let sel_not = m.select(entry, c_neg, bfalse, c2);
            let sel_not_neg = m.bin(entry, Bin::Xor, sel_not, btrue);
            let taut = m.bin(entry, Bin::Or, sel_not, sel_not_neg);

            let fbl0 = m.emit_dx_op(entry, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[k0]);
            let fbl4 = m.emit_dx_op(entry, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[k_dead]);

            let sel_not_i = m.cast(entry, Cast::ZExt, sel_not, i32t);
            let any_set_i = m.cast(entry, Cast::ZExt, any_set, i32t);
            let lane_guard_i = m.select(entry, lane_uge_32, k32, k8);
            let taut_i = m.select(entry, taut, k1, hi);

            let _w0 = m.call(entry, writes, vec![div8, hi]);
            let _w1 = m.call(entry, writes, vec![any_set_i, sel_not_i]);
            let _w2 = m.call(entry, writes, vec![lane_guard_i, taut_i]);
            let _w3 = m.call(entry, writes, vec![fbl0, fbl4]);
            m.terminate(entry, Term::Ret);

            m.optimise(ALL);

            let mut saw_lshr = false;
            let body = &m.blocks[entry].body;
            for &id in body {
                let op = &m.insts[id as usize].op;
                if let Op::Bin(Bin::LShr, _, sh, _) = op
                    && m.int_k(*sh) == Some((32, 3))
                {
                    saw_lshr = true;
                }
                assert!(!matches!(op, Op::Bin(Bin::UDiv, _, _, _)), "pow2 UDiv should lower to LShr");
                assert!(!matches!(op, Op::Extract(_, 1)), "Wave32 ballot extract 1 should fold to 0");
                if let Op::Call(f, args) = op
                    && m.funcs[*f as usize].name == "dx.op.unaryBits.i32"
                {
                    panic!("all unaryBits (countbits + const FirstbitLo) should fold or be eliminated, found {:?}", args);
                }
                assert!(!matches!(op, Op::Select(..)), "inverted/constant i1 select and lane_uge_32 select should fold");
            }
            assert!(saw_lshr, "div8 should become lshr by 3");
        });
        crate::emit::lower::TEST_HOST_WAVE.set(before);
        result.unwrap();
    }

    #[test]
    fn wave_uniform_tracks_srv_loads_and_uniform_phis_and_rejects_divergent_phis() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let h_ty = m.named_struct("dx.types.Handle", vec![i32t]);
        let r_ty = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let i8t = m.int(8);
        let k8_0 = m.i8(0);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k11 = m.i32(11);
        let u_undef = m.undef(i32t);
        let mask1 = m.i8(1);
        let k4 = m.i32(4);
        let k32 = m.i32(32);
        let bfalse = m.bool(false);
        let btrue = m.bool(true);
        let props = m.aggregate(props_ty, &[k11, k0]);
        let bind = m.aggregate(bind_ty, &[k0, k0, k0, k8_0]);

        let gid = m.emit_dx_op(entry, "groupId.i32", Attr::ReadNone, i32t, 94, &[k0]);
        let tid = m.emit_dx_op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
        let srv_b = m.emit_dx_op(entry, "createHandleFromBinding", Attr::ReadNone, h_ty, 217, &[bind, k0, bfalse]);
        let srv_h = m.emit_dx_op(entry, "annotateHandle", Attr::ReadNone, h_ty, 216, &[srv_b, props]);

        // Uniform diamond: uniform groupId branch + uniform SRV rawBufferLoad -> Phi -> uniform heap index.
        let uni_c = m.cmp(entry, pred::NE, gid, k0);
        let u_left = m.new_block();
        let u_right = m.new_block();
        let u_join = m.new_block();
        m.terminate(entry, Term::CondBr(uni_c, u_left, u_right));

        let off_l = m.bin(u_left, Bin::Shl, gid, k4);
        let load_l = m.emit_dx_op(u_left, "rawBufferLoad.i32", Attr::ReadOnly, r_ty, 139, &[srv_h, off_l, u_undef, mask1, k4]);
        let val_l = m.extract(u_left, load_l, 0);
        m.terminate(u_left, Term::Br(u_join));

        let load_r = m.emit_dx_op(u_right, "rawBufferLoad.i32", Attr::ReadOnly, r_ty, 139, &[srv_h, k32, u_undef, mask1, k4]);
        let val_r = m.extract(u_right, load_r, 0);
        m.terminate(u_right, Term::Br(u_join));

        let phi_u = m.phi(u_join, i32t);
        m.set_phi(phi_u, vec![(val_l, u_left), (val_r, u_right)]);
        let nu_cleared = m.emit_dx_op(u_join, "createHandleFromHeap", Attr::ReadNone, h_ty, 218, &[phi_u, bfalse, btrue]);
        let ann_u = m.emit_dx_op(u_join, "annotateHandle", Attr::ReadNone, h_ty, 216, &[nu_cleared, props]);
        let use_u = m.emit_dx_op(u_join, "rawBufferLoad.i32", Attr::ReadOnly, r_ty, 139, &[ann_u, k0, u_undef, mask1, k4]);
        let use_u0 = m.extract(u_join, use_u, 0);

        // Divergent diamond: divergent threadId branch joining constant inputs -> Phi must stay non-uniform.
        let div_c = m.cmp(u_join, pred::NE, tid, k0);
        let d_left = m.new_block();
        let d_right = m.new_block();
        let d_join = m.new_block();
        m.terminate(u_join, Term::CondBr(div_c, d_left, d_right));
        m.terminate(d_left, Term::Br(d_join));
        m.terminate(d_right, Term::Br(d_join));

        let phi_d = m.phi(d_join, i32t);
        m.set_phi(phi_d, vec![(k0, d_left), (k1, d_right)]);
        let nu_kept = m.emit_dx_op(d_join, "createHandleFromHeap", Attr::ReadNone, h_ty, 218, &[phi_d, bfalse, btrue]);
        let ann_d = m.emit_dx_op(d_join, "annotateHandle", Attr::ReadNone, h_ty, 216, &[nu_kept, props]);
        let use_d = m.emit_dx_op(d_join, "rawBufferLoad.i32", Attr::ReadOnly, r_ty, 139, &[ann_d, k0, u_undef, mask1, k4]);
        let use_d0 = m.extract(d_join, use_d, 0);
        let _w = m.call(d_join, writes, vec![use_u0, use_d0]);
        m.terminate(d_join, Term::Ret);

        m.optimise(ALL);

        let heap_nu_flag = |target: V| -> Option<bool> {
            let V::Inst(id) = target else { return None };
            let Op::Call(f, args) = &m.insts[id as usize].op else { return None };
            if m.funcs[*f as usize].name != "dx.op.createHandleFromHeap" {
                return None;
            }
            let &nu = args.get(3)?;
            let (1, v) = m.int_k(nu)? else { return None };
            Some(v != 0)
        };
        assert_eq!(heap_nu_flag(nu_cleared), Some(false), "uniform SRV + uniform Phi should clear nonUniformIndex");
        assert_eq!(heap_nu_flag(nu_kept), Some(true), "divergent diamond Phi must keep nonUniformIndex=true");
    }

    #[test]
    fn wave_uniform_and_rlf_fold_collapse_helper_lane_select() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k8 = m.i32(8);

        let lp = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(lp));

        let idx = m.phi(lp, i32t);
        let rlf = m.emit_dx_op(lp, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[idx]);
        let helper = m.emit_dx_op(lp, "isHelperLane.i1", Attr::ReadNone, i1t, 221, &[]);
        let sel = m.select(lp, helper, idx, rlf);
        let next = m.bin(lp, Bin::Add, sel, k1);
        m.set_phi(idx, vec![(k0, entry), (next, lp)]);
        let done = m.cmp(lp, pred::IULT, next, k8);
        m.terminate(lp, Term::CondBr(done, lp, exit));

        let _w = m.call(exit, writes, vec![next, k0]);
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);

        for b in [entry, lp, exit] {
            for &id in &m.blocks[b].body {
                if let Op::Call(f, _) = &m.insts[id as usize].op {
                    let name = &m.funcs[*f as usize].name;
                    assert!(
                        !name.starts_with("dx.op.waveReadLaneFirst"),
                        "uniform helper-lane RLF select should fold away, found {name}"
                    );
                    assert_ne!(name, "dx.op.isHelperLane.i1", "isHelperLane guard should fold away");
                }
            }
        }
    }

    #[test]
    fn select_facts_and_or_pairs_collapse_exec_chains() {
        let Kit {
            mut m,
            b: entry,
            reads,
            writes,
            ..
        } = kit();
        let kt = m.bool(true);
        let kf = m.bool(false);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k2 = m.i32(2);

        let guard = m.call(entry, reads, vec![k0, k1]);
        let a = m.cmp(entry, pred::NE, guard, k0);
        let b = m.cmp(entry, pred::NE, guard, k1);
        let not_b = m.bin(entry, Bin::Xor, b, kt);
        // !a || !b == false on false branch => both `a` and `b` hold.
        let exit_cond = m.select(entry, a, not_b, kt);
        let body = m.new_block();
        let early = m.new_block();
        m.terminate(entry, Term::CondBr(exit_cond, early, body));
        m.terminate(early, Term::Ret);

        let g2 = m.call(body, reads, vec![k1, k0]);
        let p = m.cmp(body, pred::EQ, g2, k0);
        let q = m.cmp(body, pred::EQ, g2, k1);
        let not_q = m.bin(body, Bin::Xor, q, kt);
        // !p && !q == false on false branch => `p || q` holds.
        let pair_cond = m.select(body, p, kf, not_q);
        let inner = m.new_block();
        m.terminate(body, Term::CondBr(pair_cond, early, inner));

        let x = m.call(inner, reads, vec![k2, k0]);
        let flag = m.cmp(inner, pred::EQ, x, k2);
        let and_inner = m.bin(inner, Bin::And, q, flag);
        let sel_or = m.select(inner, p, flag, and_inner);
        let exec_and = m.bin(inner, Bin::And, b, sel_or);
        let exec_final = m.bin(inner, Bin::And, a, exec_and);
        let out = m.select(inner, exec_final, x, k0);
        let _w = m.call(inner, writes, vec![out, k0]);
        m.terminate(inner, Term::Ret);

        m.optimise(ALL);

        let writes_arg = m.blocks[inner]
            .body
            .iter()
            .rev()
            .find_map(|&id| match &m.insts[id as usize].op {
                Op::Call(_, args) => Some(args[0]),
                _ => None,
            })
            .unwrap();
        let V::Inst(si) = writes_arg else { panic!("expected select") };
        assert!(
            matches!(m.insts[si as usize].op, Op::Select(c, t, f) if c == flag && t == x && f == k0),
            "expected select and or-pair chain to collapse directly to `flag`"
        );
    }

    #[test]
    fn reconvergent_divergent_branch_in_loop_preserves_uniform_counter_phi() {
        let Kit {
            mut m,
            b: entry,
            reads,
            writes,
            ..
        } = kit();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let k0 = m.i32(0);
        let k1 = m.i32(1);

        let start = m.emit_dx_op(entry, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[k0]);
        let limit = m.emit_dx_op(entry, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[k1]);
        let hdr = m.new_block();
        let body = m.new_block();
        let arm_t = m.new_block();
        let arm_f = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(hdr));

        let idx = m.phi(hdr, i32t);
        let rlf = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[idx]);
        let helper = m.emit_dx_op(hdr, "isHelperLane.i1", Attr::ReadNone, i1t, 221, &[]);
        let uni_idx = m.select(hdr, helper, idx, rlf);
        let next = m.bin(hdr, Bin::Add, uni_idx, k1);
        let more = m.cmp(hdr, pred::IULT, uni_idx, limit);
        m.terminate(hdr, Term::CondBr(more, body, exit));

        // Divergent if/else diamond inside loop that reconverges cleanly at `latch`.
        let lane_val = m.call(body, reads, vec![uni_idx, k0]);
        let div_cond = m.cmp(body, pred::EQ, lane_val, k0);
        m.terminate(body, Term::CondBr(div_cond, arm_t, arm_f));
        let _wt = m.call(arm_t, writes, vec![uni_idx, k0]);
        m.terminate(arm_t, Term::Br(latch));
        let _wf = m.call(arm_f, writes, vec![uni_idx, k1]);
        m.terminate(arm_f, Term::Br(latch));
        m.terminate(latch, Term::Br(hdr));

        m.set_phi(idx, vec![(start, entry), (next, latch)]);
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);

        for b in [entry, hdr, body, arm_t, arm_f, latch, exit] {
            for &id in &m.blocks[b].body {
                if let Op::Call(f, _) = &m.insts[id as usize].op {
                    let name = &m.funcs[*f as usize].name;
                    assert!(
                        !name.starts_with("dx.op.waveReadLaneFirst"),
                        "uniform loop counter Phi with reconvergent inner branch should fold {name}"
                    );
                }
            }
        }
    }

    #[test]
    fn divergent_cbuffer_load_keeps_wave_read_lane_first() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let cbuf_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let h_ty = m.named_struct("dx.types.Handle", vec![i32t]);
        let k0 = m.i32(0);
        let bfalse = m.bool(false);

        let tid = m.emit_dx_op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
        let h = m.emit_dx_op(entry, "createHandleFromHeap", Attr::ReadNone, h_ty, 218, &[k0, bfalse, bfalse]);
        let cb = m.emit_dx_op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, cbuf_ty, 59, &[h, tid]);
        let w0 = m.extract(entry, cb, 0);
        let rlf = m.emit_dx_op(entry, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[w0]);
        let _w = m.call(entry, writes, vec![rlf, k0]);
        m.terminate(entry, Term::Ret);

        m.optimise(ALL);
        let has_rlf = m.blocks[entry]
            .body
            .iter()
            .any(|&id| m.wave_rlf_arg(V::Inst(id)).is_some());
        assert!(has_rlf, "divergent cbufferLoadLegacy row must not fold waveReadLaneFirst");
    }

    #[test]
    fn fixed_reuses_reads_across_blocks_only_without_buffer_stores() {
        for has_store in [false, true] {
            let Diamond {
                k: Kit { mut m, b, reads, writes, .. },
                x,
                y,
                other,
                join,
                ..
            } = diamond();
            let i32t = m.int(32);
            let fty = m.func_ty(i32t, vec![i32t, i32t]);
            let store_out = m.function("dx.op.storeOutput.i32", fty, Some(Attr::NoUnwind), false);
            let first = m.call(b, reads, vec![x, y]);
            if has_store {
                m.call(other, writes, vec![x, y]);
            }
            let second = m.call(join, reads, vec![x, y]);
            m.call(join, store_out, vec![first, second]);
            m.optimise(FIXED);
            let out_args = m.blocks[join]
                .body
                .iter()
                .find_map(|&i| match &m.insts[i as usize].op {
                    Op::Call(g, args) if m.funcs[*g as usize].name == "dx.op.storeOutput.i32" => {
                        Some(args.clone())
                    }
                    _ => None,
                })
                .unwrap();
            assert_eq!(out_args, vec![first, if has_store { second } else { first }]);
        }
    }

    #[test]
    fn divergent_guarded_interval_scan_is_not_rewritten() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4 = m.i32(4);
        let k5 = m.i32(5);
        let k64 = m.i32(64);
        let k176 = m.i32(176);
        let kneg1 = m.i32((-1i32) as u32);
        let bfalse = m.bool(false);
        let undef32 = m.undef(i32t);
        let k3_i8 = m.k(i8t, 8, 3);
        let res_ty = m.named_struct(
            "dx.types.ResRet.f32",
            vec![f32t, f32t, f32t, f32t, i32t],
        );
        let handle = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadOnly,
            i32t,
            218,
            &[k0, k0, bfalse, bfalse],
        );
        let gid = m.emit_dx_op(entry, "groupId.i32", Attr::ReadNone, i32t, 94, &[k0]);
        let lid = m.emit_dx_op(entry, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[k0]);
        let gbase = m.bin(entry, Bin::Shl, gid, k5);
        let tid = m.bin(entry, Bin::Add, gbase, lid);
        let cbuf_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let cbuf = m.emit_dx_op(
            entry,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            cbuf_ty,
            59,
            &[handle, k0],
        );
        let count = m.extract(entry, cbuf, 0);
        let div_guard = m.cmp(entry, pred::NE, lid, k0);
        let pre = m.new_block();
        let hdr = m.new_block();
        let latch = m.new_block();
        let found = m.new_block();
        let miss = m.new_block();
        let join = m.new_block();
        let outer_exit = m.new_block();

        m.terminate(entry, Term::CondBr(div_guard, pre, outer_exit));
        m.terminate(pre, Term::Br(hdr));

        let i_phi = m.phi(hdr, i32t);
        let idx = m.bin(hdr, Bin::Add, i_phi, k4);
        let off_mul = m.bin(hdr, Bin::Mul, idx, k176);
        let byte_off = m.bin(hdr, Bin::Add, off_mul, k64);
        let raw = m.emit_dx_op(
            hdr,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            res_ty,
            139,
            &[handle, byte_off, undef32, k3_i8, k4],
        );
        let fs = m.extract(hdr, raw, 0);
        let start = m.cast(hdr, Cast::Bitcast, fs, i32t);
        let fl = m.extract(hdr, raw, 1);
        let len = m.cast(hdr, Cast::Bitcast, fl, i32t);
        let end = m.bin(hdr, Bin::Add, start, len);
        let c1 = m.cmp(hdr, pred::IULE, start, tid);
        let c2 = m.cmp(hdr, pred::IUGT, end, tid);
        let hit = m.bin(hdr, Bin::And, c1, c2);
        m.terminate(hdr, Term::CondBr(hit, found, latch));

        let next_i = m.bin(latch, Bin::Add, i_phi, k1);
        let dc = m.cmp(latch, pred::IUGE, next_i, count);
        m.terminate(latch, Term::CondBr(dc, miss, hdr));

        m.terminate(found, Term::Br(join));
        m.terminate(miss, Term::Br(join));
        let res = m.phi(join, i32t);
        m.set_phi(i_phi, vec![(k0, pre), (next_i, latch)]);
        m.set_phi(res, vec![(idx, found), (kneg1, miss)]);
        m.call(join, writes, vec![res, k0]);
        m.terminate(join, Term::Br(outer_exit));
        m.terminate(outer_exit, Term::Ret);

        m.optimise(ALL);
        assert!(
            !m.funcs.iter().any(|f| f.name == "dx.op.waveActiveBallot"),
            "divergent-guarded interval scan must not be rewritten to waveActiveBallot"
        );
    }

    #[test]
    fn literal_quad_zero_does_not_absorb_exceptional_operands() {
        use crate::emit::shader::Shader;

        let mut s = Shader::new(true);
        s.m.set_pixel(true);
        let b = s.entry;
        let zero = s.m.f32(0);
        let lane = s.m.i32(0);
        let read = s.op(
            b,
            "quadReadLaneAt.f32",
            Attr::NoUnwind,
            s.t.f32,
            122,
            &[zero, lane],
        );
        let V::Inst(i) = read else { unreachable!() };
        assert_eq!(s.m.simplify(i, &mut false, false), Some(zero));
        for bits in [0x8000_0000, 0xbf80_0000, 0x7f80_0000, 0x7fc0_1234, 1] {
            let other = s.m.f32(bits);
            for op in [Bin::Mul, Bin::Add] {
                let V::Inst(i) = s.m.bin(b, op, other, zero) else {
                    unreachable!()
                };
                assert_eq!(s.m.simplify(i, &mut false, false), None);
            }
        }
    }

    #[test]
    fn literal_quad_keeps_screened_regressor() {
        use crate::emit::{by_hash, shader::Shader};

        let _hash = by_hash::enter_hash(0xd1ba_b293_b985_5d7a);
        let mut s = Shader::new(true);
        s.m.set_pixel(true);
        let zero = s.m.i32(0);
        let dir = s.m.i8(0);
        let x = s.op(
            s.entry,
            "quadOp.i32",
            Attr::NoUnwind,
            s.t.i32,
            123,
            &[zero, dir],
        );
        let V::Inst(i) = x else { unreachable!() };
        assert_eq!(s.m.simplify(i, &mut false, false), None);
    }

    #[test]
    fn literal_quad_zeros_propagate_through_averaging() {
        use crate::emit::shader::Shader;

        let mut s = Shader::new(true);
        s.m.set_pixel(true);
        let b = s.entry;
        let zero = s.m.i32(0);
        let dir = s.m.i8(0);
        let x = s.op(b, "quadOp.i32", Attr::NoUnwind, s.t.i32, 123, &[zero, dir]);
        let x = s.m.cast(b, Cast::Bitcast, x, s.t.f32);
        let sum = s.m.bin(b, Bin::Add, x, x);
        let scale = s.m.f32(0.25f32.to_bits());
        let avg = s.m.bin(b, Bin::Mul, scale, sum);
        let z = s.m.f32(0);
        let ptr = s.m.global("out", s.t.f32, 3);
        s.m.store(b, ptr, avg);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(FOLD);
        assert!(
            s.m.blocks[b]
                .body
                .iter()
                .any(|&i| { matches!(s.m.insts[i as usize].op, Op::Store(_, v) if v == z) })
        );
    }

    #[test]
    fn literal_quad_reads_preserve_bits_after_discard() {
        use crate::emit::shader::Shader;

        let mut s = Shader::new(true);
        s.m.set_pixel(true);
        let b = s.entry;
        let ptr = s.m.global("out", s.t.i32, 3);
        let input = s.m.load(b, ptr);
        let zero = s.m.i32(0);
        let cond = s.m.cmp(b, pred::EQ, input, zero);
        s.op(b, "discard", Attr::NoUnwind, s.t.void, 82, &[cond]);
        let mut value = zero;
        for mode in 0..=2 {
            let dir = s.m.i8(mode);
            value = s.op(b, "quadOp.i32", Attr::NoUnwind, s.t.i32, 123, &[value, dir]);
        }
        s.m.store(b, ptr, value);
        let out = s.m.global("bits", s.t.f32, 3);
        let mut expected = vec![zero];
        for (lane, bits) in [0x8000_0000, 0x7fc0_1234, 0x7f80_0001, 1]
            .into_iter()
            .enumerate()
        {
            let f = s.m.f32(bits);
            let k = s.m.i32(lane as u32);
            let r = s.op(
                b,
                "quadReadLaneAt.f32",
                Attr::NoUnwind,
                s.t.f32,
                122,
                &[f, k],
            );
            let dir = s.m.i8(2);
            let d = s.op(b, "quadOp.f32", Attr::NoUnwind, s.t.f32, 123, &[r, dir]);
            s.m.store(b, out, d);
            expected.push(f);
        }
        s.m.terminate(b, Term::Ret);
        s.m.optimise(FOLD | DEAD);
        let stored: Vec<_> = s.m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match s.m.insts[i as usize].op {
                Op::Store(_, v) => Some(v),
                _ => None,
            })
            .collect();
        assert_eq!(stored, expected);
    }

    #[test]
    fn literal_quad_reads_require_pixel_literals_and_valid_immediates() {
        use crate::emit::shader::Shader;

        let mut s = Shader::new(true);
        let b = s.entry;
        let ty = s.t.i32;
        let ptr = s.m.global("in", ty, 3);
        let dynamic = s.m.load(b, ptr);
        let undef = s.m.undef(ty);
        let value = s.m.i32(0xdead_beef);
        let dir = s.m.i8(0);
        let bad_dir = s.m.i8(3);
        let lane = s.m.i32(3);
        let bad_lane = s.m.i32(4);
        for (name, opcode, x, k, folds) in [
            ("quadOp.i32", 123, value, dir, true),
            ("quadOp.i32", 123, undef, dir, false),
            ("quadOp.i32", 123, dynamic, dir, false),
            ("quadOp.i32", 123, value, bad_dir, false),
            ("quadOp.i32", 122, value, dir, false),
            ("quadReadLaneAt.i32", 122, value, lane, true),
            ("quadReadLaneAt.i32", 122, value, bad_lane, false),
            ("quadReadLaneAt.i32", 122, value, dynamic, false),
            ("quadReadLaneAt.i32", 122, undef, lane, false),
            ("quadReadLaneAt.i32", 123, value, lane, false),
        ] {
            let V::Inst(i) = s.op(b, name, Attr::NoUnwind, ty, opcode, &[x, k]) else {
                unreachable!()
            };
            for pixel in [false, true] {
                s.m.set_pixel(pixel);
                assert_eq!(
                    s.m.simplify(i, &mut false, false),
                    (pixel && folds).then_some(value)
                );
            }
        }
    }

    #[test]
    fn quad_differences_fold_to_fine_derivatives() {
        use crate::emit::shader::Shader;
        for (whole, split) in [(true, false), (false, false), (true, true)] {
            let mut s = Shader::new(true);
            let b = s.entry;
            let p = s.m.global("out", s.t.f32, 3);
            let f = s.m.load(b, p);
            let x = s.m.cast(b, Cast::Bitcast, f, s.t.i32);
            let lanes = std::array::from_fn::<_, 4, _>(|lane| {
                let lane = s.m.i32(lane as u32);
                let r = s.op(
                    b,
                    "quadReadLaneAt.i32",
                    Attr::NoUnwind,
                    s.t.i32,
                    122,
                    &[x, lane],
                );
                s.m.cast(b, Cast::Bitcast, r, s.t.f32)
            });
            let body = if split {
                let next = s.m.new_block();
                s.m.terminate(b, Term::Br(next));
                next
            } else {
                b
            };
            if whole {
                s.m.mark_whole_quad(b);
                s.m.mark_whole_quad(body);
            }
            let pairs = [(1, 0, 85), (2, 0, 86), (3, 2, 85), (3, 1, 86), (0, 1, 0)];
            for (a, z, _) in pairs {
                let difference = s.m.bin(body, Bin::Sub, lanes[a], lanes[z]);
                s.m.store(body, p, difference);
            }
            s.m.terminate(body, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            let broadcast: Vec<u32> = s.m.blocks[body]
                .body
                .iter()
                .copied()
                .filter(|&id| {
                    matches!(
                        &s.m.insts[id as usize].op,
                        Op::Call(fn_id, _) if s.m.funcs[*fn_id as usize].name == "dx.op.quadReadLaneAt.f32"
                    )
                })
                .collect();
            if !whole || split {
                assert!(broadcast.is_empty());
                continue;
            }
            assert_eq!(broadcast.len(), 4);
            for (&bc_id, (_, lane, der)) in broadcast.iter().zip(pairs) {
                let Op::Call(_, ref args) = s.m.insts[bc_id as usize].op else {
                    unreachable!()
                };
                assert_eq!(s.m.int_k(args[2]), Some((32, lane as u64)));
                let V::Inst(fine_id) = args[1] else {
                    panic!("expected derivative call");
                };
                let Op::Call(df, ref dargs) = s.m.insts[fine_id as usize].op else {
                    panic!("expected derivative call");
                };
                assert_eq!(s.m.funcs[df as usize].name, "dx.op.unary.f32");
                assert_eq!(s.m.int_k(dargs[0]), Some((32, der as u64)));
                assert_eq!(dargs[1], f);
            }
        }
    }

    #[test]
    fn guarded_uses_keep_derivatives_sound() {
        use crate::emit::shader::Shader;
        let mut s = Shader::new(true);
        let entry = s.entry;
        let ptr = s.m.global("v", s.t.i32, 3);
        let x = s.m.load(entry, ptr);
        let y = s.m.load(entry, ptr);
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let guard = s.m.cmp(entry, pred::NE, x, zero);
        let inner = s.m.select(entry, guard, x, y);
        let sum = s.m.bin(entry, Bin::Add, inner, one);
        let float = s.m.cast(entry, Cast::Bitcast, sum, s.t.f32);
        let deriv = s.op(entry, "unary.f32", Attr::ReadNone, s.t.f32, 83, &[float]);
        let bits = s.m.cast(entry, Cast::Bitcast, deriv, s.t.i32);
        let result = s.m.select(entry, guard, bits, x);
        s.m.store(entry, ptr, result);
        s.m.terminate(entry, Term::Ret);
        s.m.optimise(FOLD | DEAD);
        let V::Inst(sum_id) = sum else { unreachable!() };
        assert!(
            matches!(s.m.insts[sum_id as usize].op, Op::Bin(Bin::Add, v, _, _) if v == inner),
            "guarded_facts must not eliminate select feeding DerivCoarseX (opcode 83)"
        );
    }

    #[test]
    fn coalesce_raw_loads_peels_umin_and_slot_shifts() {
        use crate::emit::shader::{CONSTANTS_REACH, SLOT_SHIFTS, Shader};
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let reach = s.m.i32(CONSTANTS_REACH as u32);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
        let uav = s.root_uav_handle(0);
        let sh_h = s.root_srv_handle(SLOT_SHIFTS);
        let srv = s.root_srv_handle(1);
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let al4 = s.m.i32(4);

        let res_ret_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![s.t.i32; 5]);
        let sh_load = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_ret_i32, 139, &[sh_h, zero, u, m1, al4]);
        let slot_shift = s.m.extract(b, sh_load, 0);

        let dyn_raw = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_ret_i32, 139, &[srv, tid, u, m1, al4]);
        let dyn_base = s.m.extract(b, dyn_raw, 0);
        let clamped_base = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[dyn_base, reach]);
        let base_sum = s.m.bin(b, Bin::Add, clamped_base, slot_shift);

        let mut xs = Vec::new();
        for k in [0u32, 4, 8, 12] {
            let off = if k == 0 {
                base_sum
            } else {
                let kv = s.m.i32(k);
                s.m.bin(b, Bin::Add, base_sum, kv)
            };
            s.clamped.insert(off);
            let ld = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv, off, u, m1, al4]);
            xs.push(s.m.extract(b, ld, 0));
        }
        let s0 = s.m.bin(b, Bin::Add, xs[0], xs[1]);
        let s1 = s.m.bin(b, Bin::Add, xs[2], xs[3]);
        let sum = s.m.bin(b, Bin::Add, s0, s1);
        let bits = s.m.cast(b, Cast::Bitcast, sum, s.t.i32);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[uav, zero, u, bits, u, u, u, m1, al4]);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL);

        let masks: Vec<u64> = s.m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match &s.m.insts[id as usize].op {
                Op::Call(f, args) if s.m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32" => {
                    s.m.int_k(args[4]).map(|(_, k)| k)
                }
                _ => None,
            })
            .collect();
        assert_eq!(masks, vec![15], "expected 4 clamped_base + slot_shift loads to coalesce to mask=15");
    }

    #[derive(Clone, Copy, Debug)]
    enum Through {
        All,
        AllD2,
        Finish,
    }

    const SATURATING_PAIRS: [[u32; 2]; 2] = [[80, 84], [92, 96]];
    const THROUGH: [Through; 3] = [Through::All, Through::AllD2, Through::Finish];

    fn saturating_clamp_pair_masks(base_mask: Option<u32>, offsets: [u32; 2], through: Through) -> Vec<u64> {
        use crate::emit::shader::Shader;
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
        let uav = s.root_uav_handle(0);
        let srv = s.root_srv_handle(1);
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let al4 = s.m.i32(4);
        let four = s.m.i32(4);
        let limit = s.m.i32(0x7FFF_FFC0);
        let res_ret_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![s.t.i32; 5]);
        let dyn_raw = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_ret_i32, 139, &[srv, tid, u, m1, al4]);
        let mut dyn_v = s.m.extract(b, dyn_raw, 0);
        if let Some(mask) = base_mask {
            let mask_v = s.m.i32(mask);
            dyn_v = s.m.bin(b, Bin::And, dyn_v, mask_v);
        }
        let base = s.m.bin(b, Bin::Shl, dyn_v, four);
        let mut xs = Vec::new();
        for k in offsets {
            let kv = s.m.i32(k);
            let addr = s.m.bin(b, Bin::Add, base, kv);
            let clamped = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[addr, limit]);
            let ld = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv, clamped, u, m1, al4]);
            xs.push(s.m.extract(b, ld, 0));
        }
        let sum = s.m.bin(b, Bin::Add, xs[0], xs[1]);
        let bits = s.m.cast(b, Cast::Bitcast, sum, s.t.i32);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[uav, zero, u, bits, u, u, u, m1, al4]);
        s.m.terminate(b, Term::Ret);
        match through {
            Through::All => s.m.optimise(ALL),
            Through::AllD2 => {
                let ctx = OptContext {
                    is_compute: true,
                    threads: Some([64, 1, 1]),
                    host_wave: 32,
                    ..OptContext::default()
                };
                s.m.optimise_with(ALL | D2, &ctx);
            }
            Through::Finish => {
                s.optimise_for_finish();
            }
        }
        s.m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match &s.m.insts[id as usize].op {
                Op::Call(f, args) if s.m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32" => {
                    s.m.int_k(args[4]).map(|(_, k)| k)
                }
                _ => None,
            })
            .collect()
    }

    #[derive(Clone, Copy, Debug)]
    enum Route {
        Fold,
        Wavesplit,
        AllD2,
        Finish,
    }

    #[derive(Clone, Copy, Debug)]
    enum Broadcast {
        Counter,
        FirstLane,
    }

    fn loop_exit_broadcast_reads(divergent_exit: bool, of: Broadcast, route: Route) -> usize {
        use crate::emit::shader::Shader;
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let entry = s.entry;
        let header = s.m.new_block();
        let latch = s.m.new_block();
        let exit = s.m.new_block();
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let four = s.m.i32(4);
        let tid = s.op(entry, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
        let gid = s.op(entry, "groupId.i32", Attr::ReadNone, s.t.i32, 94, &[zero]);
        let bound = if divergent_exit { tid } else { gid };
        s.m.terminate(entry, Term::Br(header));
        let counter = s.m.phi(header, s.t.i32);
        let source = match of {
            Broadcast::Counter => counter,
            Broadcast::FirstLane => s.op(header, "waveReadLaneFirst.i32", Attr::NoUnwind, s.t.i32, 118, &[tid]),
        };
        let more = s.m.cmp(header, pred::IULT, counter, bound);
        s.m.terminate(header, Term::CondBr(more, latch, exit));
        let next = s.m.bin(latch, Bin::Add, counter, one);
        s.m.terminate(latch, Term::Br(header));
        s.m.set_phi(counter, vec![(zero, entry), (next, latch)]);
        let broadcast = s.op(exit, "waveReadLaneFirst.i32", Attr::NoUnwind, s.t.i32, 118, &[source]);
        let uav = s.root_uav_handle(0);
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let addr = s.m.bin(exit, Bin::Mul, tid, four);
        s.op(exit, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[uav, addr, u, broadcast, u, u, u, m1, four]);
        s.m.terminate(exit, Term::Ret);
        let ctx = OptContext {
            is_compute: true,
            threads: Some([64, 1, 1]),
            host_wave: 32,
            ..OptContext::default()
        };
        match route {
            Route::Fold => {
                s.m.fold_uniform_wave_reads();
            }
            Route::Wavesplit => {
                s.m.pass_wavesplit(&ctx);
            }
            Route::AllD2 => s.m.optimise_with(ALL | D2, &ctx),
            Route::Finish => {
                s.optimise_for_finish();
            }
        }
        let reached = s.m.reached();
        let callee = |v: V| match v {
            V::Inst(i) => match &s.m.insts[i as usize].op {
                Op::Call(f, args) => Some((s.m.funcs[*f as usize].name.as_str(), args.clone())),
                _ => None,
            },
            _ => None,
        };
        let stored: Vec<V> = s
            .m
            .blocks
            .iter()
            .enumerate()
            .filter(|&(b, _)| reached[b])
            .flat_map(|(_, blk)| blk.body.iter().copied())
            .filter_map(|i| callee(V::Inst(i)))
            .filter(|(name, _)| name.starts_with("dx.op.rawBufferStore."))
            .map(|(_, args)| args[4])
            .collect();
        assert_eq!(stored.len(), 1);
        let mut v = stored[0];
        let mut reads = 0;
        while let Some((name, args)) = callee(v)
            && name.starts_with("dx.op.waveReadLaneFirst.")
        {
            reads += 1;
            v = args[1];
        }
        reads
    }

    const ROUTES: [Route; 4] = [Route::Fold, Route::Wavesplit, Route::AllD2, Route::Finish];

    #[test]
    fn keeps_a_first_lane_read_of_a_value_that_left_a_divergent_loop() {
        for route in ROUTES {
            assert_eq!(loop_exit_broadcast_reads(true, Broadcast::Counter, route), 1, "{route:?}");
            assert_eq!(loop_exit_broadcast_reads(true, Broadcast::FirstLane, route), 2, "{route:?}");
        }
    }

    #[test]
    fn folds_a_first_lane_read_of_a_value_that_left_a_uniform_loop() {
        let counter: Vec<usize> =
            ROUTES.iter().map(|&route| loop_exit_broadcast_reads(false, Broadcast::Counter, route)).collect();
        assert_eq!(counter, [0, 1, 0, 0]);
        let first_lane: Vec<usize> =
            ROUTES.iter().map(|&route| loop_exit_broadcast_reads(false, Broadcast::FirstLane, route)).collect();
        assert_eq!(first_lane, [2, 1, 1, 1]);
    }

    fn loop_exit_ballot_of_a_first_lane_read(route: Route) -> usize {
        use crate::emit::shader::Shader;
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let entry = s.entry;
        let header = s.m.new_block();
        let side = s.m.new_block();
        let tail = s.m.new_block();
        let exit = s.m.new_block();
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let four = s.m.i32(4);
        let sixty_four = s.m.i32(64);
        let yes = s.m.bool(true);
        let uav = s.root_uav_handle(0);
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let fouri32 = s.m.named_struct("dx.types.fouri32", vec![s.t.i32; 4]);
        let id = s.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
        let gid = s.op(entry, "groupId.i32", Attr::ReadNone, s.t.i32, 94, &[zero]);
        s.m.terminate(entry, Term::Br(header));
        let i = s.m.phi(header, s.t.i32);
        let first = s.m.cmp(header, pred::EQ, id, zero);
        let x = s.op(header, "waveReadLaneFirst.i1", Attr::NoUnwind, s.t.i1, 118, &[first]);
        let odd = s.m.bin(header, Bin::And, gid, one);
        let take = s.m.cmp(header, pred::NE, odd, zero);
        s.m.terminate(header, Term::CondBr(take, side, tail));
        let slot = s.m.bin(side, Bin::Add, id, sixty_four);
        let side_addr = s.m.bin(side, Bin::Mul, slot, four);
        s.op(side, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[uav, side_addr, u, i, u, u, u, m1, four]);
        s.m.terminate(side, Term::Br(tail));
        let y = s.op(tail, "waveReadLaneFirst.i1", Attr::NoUnwind, s.t.i1, 118, &[x]);
        let next = s.m.bin(tail, Bin::Add, i, one);
        let more = s.m.cmp(tail, pred::IULT, i, id);
        s.m.terminate(tail, Term::CondBr(more, header, exit));
        s.m.set_phi(i, vec![(zero, entry), (next, tail)]);
        let all = s.op(exit, "waveActiveBallot", Attr::NoUnwind, fouri32, 116, &[yes]);
        let a = s.m.extract(exit, all, 0);
        let some = s.op(exit, "waveActiveBallot", Attr::NoUnwind, fouri32, 116, &[y]);
        let c = s.m.extract(exit, some, 0);
        let out = s.m.bin(exit, Bin::Xor, a, c);
        let addr = s.m.bin(exit, Bin::Mul, id, four);
        s.op(exit, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[uav, addr, u, out, u, u, u, m1, four]);
        s.m.terminate(exit, Term::Ret);
        let ctx = OptContext {
            is_compute: true,
            threads: Some([64, 1, 1]),
            host_wave: 32,
            ..OptContext::default()
        };
        match route {
            Route::Fold => {
                s.m.fold_uniform_wave_reads();
            }
            Route::Wavesplit => {
                s.m.pass_wavesplit(&ctx);
            }
            Route::AllD2 => s.m.optimise_with(ALL | D2, &ctx),
            Route::Finish => {
                s.optimise_for_finish();
            }
        }
        let reached = s.m.reached();
        let stored: Vec<V> = s
            .m
            .blocks
            .iter()
            .enumerate()
            .filter(|&(b, _)| reached[b])
            .flat_map(|(_, blk)| blk.body.iter().copied())
            .filter_map(|i| match &s.m.insts[i as usize].op {
                Op::Call(f, args) if s.m.funcs[*f as usize].name.starts_with("dx.op.rawBufferStore.") => Some(args[4]),
                _ => None,
            })
            .collect();
        assert_eq!(stored.len(), 2);
        let mut seen = HashSet::default();
        let mut stack = stored;
        let mut live_predicate_ballots = 0;
        while let Some(v) = stack.pop() {
            let V::Inst(k) = v else { continue };
            if !seen.insert(k) {
                continue;
            }
            let op = &s.m.insts[k as usize].op;
            if let Op::Call(f, args) = op
                && s.m.funcs[*f as usize].name == "dx.op.waveActiveBallot"
                && !matches!(args[1], V::Const(_))
            {
                live_predicate_ballots += 1;
            }
            for_each_operand(op, |w| stack.push(w));
        }
        live_predicate_ballots
    }

    #[test]
    fn keeps_an_exit_ballot_of_a_first_lane_read_that_left_a_divergent_loop() {
        for route in [Route::Wavesplit, Route::AllD2, Route::Finish] {
            assert_eq!(loop_exit_ballot_of_a_first_lane_read(route), 1, "{route:?}");
        }
    }

    #[test]
    fn coalesce_raw_loads_refuses_saturable_peeled_clamps() {
        for offsets in SATURATING_PAIRS {
            for through in THROUGH {
                assert_eq!(saturating_clamp_pair_masks(None, offsets, through), vec![1, 1], "{offsets:?} {through:?}");
            }
        }
    }

    #[test]
    fn coalesce_raw_loads_keeps_peeled_clamps_proven_inactive() {
        for offsets in SATURATING_PAIRS {
            for through in THROUGH {
                assert_eq!(saturating_clamp_pair_masks(Some(0xFFFF), offsets, through), vec![3], "{offsets:?} {through:?}");
            }
        }
    }

    #[test]
    fn raw_run_range_counts_the_base_bound_offset_span_and_shift() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let b = m.new_block();
        let wide = m.i32(0xFFFF_FFFF);
        let narrow = m.i32(0xFFFF);
        let tid = m.undef(i32t);
        let bounded = m.bin(b, Bin::And, tid, narrow);
        let unbounded = m.bin(b, Bin::Or, tid, wide);
        assert!(m.raw_run_in_range(None, 0x7FFF_FFA4, 12, 0));
        assert!(!m.raw_run_in_range(None, 0x7FFF_FFA4, 12, 4));
        assert!(!m.raw_run_in_range(None, u32::MAX, 12, 0));
        assert!(m.raw_run_in_range(Some(bounded), 92, 4, 12));
        assert!(!m.raw_run_in_range(Some(unbounded), 92, 4, 0));
    }

    #[test]
    fn coalesce_raw_loads_handles_constant_runs_at_the_top_of_u32() {
        use crate::emit::shader::Shader;
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let uav = s.root_uav_handle(0);
        let srv = s.root_srv_handle(1);
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let al4 = s.m.i32(4);
        let mut xs = Vec::new();
        for (k, mask) in [(u32::MAX - 7, 1), (u32::MAX - 3, 3)] {
            let addr = s.m.i32(k);
            let mask = s.m.i8(mask);
            let ld = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv, addr, u, mask, al4]);
            if let V::Inst(id) = ld
                && let Op::Call(_, args) = &mut s.m.insts[id as usize].op
            {
                args[2] = addr;
            }
            xs.push(s.m.extract(b, ld, 0));
        }
        let sum = s.m.bin(b, Bin::Add, xs[0], xs[1]);
        let bits = s.m.cast(b, Cast::Bitcast, sum, s.t.i32);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[uav, zero, u, bits, u, u, u, m1, al4]);
        s.m.terminate(b, Term::Ret);
        assert!(!s.m.coalesce_raw_loads());
        let loads = s.m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(&s.m.insts[id as usize].op, Op::Call(f, _) if s.m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32"))
            .count();
        assert_eq!(loads, 2);
    }

    #[test]
    fn table_word_join_preserves_selected_addresses_and_access_scope() {
        use crate::emit::shader::{Shader, SLOT_TABLES};
        for case in ["merge", "other binding", "extra use", "side exit", "after read", "quad", "alignment",
                     "shared allocation", "wave64", "graphics"] {
            let mut s = Shader::new(false);
            let left = s.m.new_block();
            let right = s.m.new_block();
            let join = s.m.new_block();
            let edge = s.m.new_block();
            let ret = s.m.named_struct("dx.types.ResRet.i32", vec![s.t.i32; 5]);
            let handle = s.root_srv_handle(SLOT_TABLES);
            let alt = if case == "other binding" { s.root_srv_handle(SLOT_SHIFTS) } else { handle };
            let cond = s.m.bool(true);
            let zero = s.m.i32(0);
            let four = s.m.i32(4);
            let undef = s.m.undef(s.t.i32);
            let mask = s.m.i8(1);
            let rhs_align = if case == "alignment" { s.m.i32(8) } else { four };
            s.m.terminate(s.entry, Term::CondBr(cond, left, right));
            let mut words = Vec::new();
            for (block, h, addr, align) in [(left, handle, zero, four), (right, alt, four, rhs_align)] {
                let raw = s.op(block, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[h, addr, undef, mask, align]);
                words.push(s.m.extract(block, raw, 0));
                s.m.terminate(block, Term::Br(join));
            }
            if case == "after read" {
                s.m.bin(left, Bin::Add, zero, four);
            }
            if case == "side exit" {
                s.m.terminate(right, Term::CondBr(cond, join, edge));
            }
            s.m.terminate(edge, Term::Ret);
            if case == "quad" {
                s.m.whole_quad.insert(right);
            }
            let phi = s.m.phi(join, s.t.i32);
            s.m.set_phi(phi, vec![(words[0], left), (words[1], right)]);
            if case == "extra use" {
                let other = s.m.phi(join, s.t.i32);
                s.m.set_phi(other, vec![(words[0], left), (zero, right)]);
            }
            s.m.terminate(join, Term::Ret);
            let ctx = OptContext {
                is_compute: case != "graphics",
                host_wave: if case == "wave64" { 64 } else { 32 },
                total_lds_dwords: u32::from(case == "shared allocation"),
                ..OptContext::default()
            };
            assert_eq!(s.m.merge_table_word_edges(&ctx), case == "merge", "{case}");
            if case == "merge" {
                let addr = s.m.blocks[join].phis[0];
                assert!(matches!(&s.m.insts[addr as usize].op, Op::Phi(edges)
                    if *edges == [(zero, left), (four, right)]));
                assert!(s.m.blocks[left].body.is_empty() && s.m.blocks[right].body.is_empty());
                let Op::Call(_, args) = &s.m.insts[s.m.blocks[join].body[0] as usize].op else { panic!() };
                assert_eq!(args[2], V::Inst(addr));
            }
            assert!(s.m.well_formed().is_ok(), "{case}");
        }
    }

    #[test]
    fn e3_demand_sink_sinks_only_exit_path_loads_and_obeys_4_rules() {
        use crate::emit::shader::Shader;
        use crate::emit::with_e3_demand_sink;

        // CFG: entry(b0) -> CondBr(c, work(b1), early_exit(b2))
        // b0 performs a read-only rawBufferLoad + Extract used ONLY in b1 (not b2!).
        // DEMAND-SINK must sink the load + extract into b1 (reducing exit-path loads 1 -> 0).
        let mut s = Shader::new(false);
        let b0 = s.entry;
        let b1 = s.m.new_block();
        let b2 = s.m.new_block();
        let h = s.root_srv_handle(crate::emit::shader::SLOT_TABLES);
        let z = s.m.i32(0);
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let a4 = s.m.i32(4);
        let ld = s.op(b0, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, z, u, m1, a4]);
        let ex = s.m.extract(b0, ld, 0);
        let tid = s.op(b0, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
        let cond = s.m.cmp(b0, pred::NE, tid, z);
        s.m.terminate(b0, Term::CondBr(cond, b1, b2));
        // b1 consumes `ex` and stores to UAV
        let uh = s.root_uav_handle(0);
        s.op(b1, "rawBufferStore.f32", Attr::NoUnwind, s.t.void, 140, &[uh, z, u, ex, u, u, u, m1, a4]);
        s.m.terminate(b1, Term::Ret);
        // b2 exits early without using `ld`!
        s.m.terminate(b2, Term::Ret);

        let V::Inst(ld_id) = ld else { unreachable!() };
        let V::Inst(ex_id) = ex else { unreachable!() };
        assert!(s.m.blocks[b0].body.contains(&ld_id));
        let moved = with_e3_demand_sink(true, || s.m.demand_sink_exit_loads(ALL));
        assert!(moved, "exit-path load must sink into b1");
        assert!(!s.m.blocks[b0].body.contains(&ld_id), "load must leave entry b0");
        assert!(s.m.blocks[b1].body.contains(&ld_id), "load must land in b1");
        assert!(s.m.blocks[b1].body.contains(&ex_id), "extract must land in b1");
        assert!(s.m.well_formed().is_ok());

        // Rule 4 negative test: if b1 post-dominates b0 (unconditional Br(b1)), must NOT sink!
        let mut s2 = Shader::new(false);
        let e0 = s2.entry;
        let e1 = s2.m.new_block();
        let h2 = s2.root_srv_handle(crate::emit::shader::SLOT_TABLES);
        let z2 = s2.m.i32(0);
        let u2 = s2.m.undef(s2.t.i32);
        let m2 = s2.m.i8(1);
        let a2 = s2.m.i32(4);
        let ld2 = s2.op(e0, "rawBufferLoad.f32", Attr::ReadOnly, s2.t.res_ret, 139, &[h2, z2, u2, m2, a2]);
        let ex2 = s2.m.extract(e0, ld2, 0);
        s2.m.terminate(e0, Term::Br(e1));
        let uh2 = s2.root_uav_handle(0);
        s2.op(e1, "rawBufferStore.f32", Attr::NoUnwind, s2.t.void, 140, &[uh2, z2, u2, ex2, u2, u2, u2, m2, a2]);
        s2.m.terminate(e1, Term::Ret);
        assert!(!with_e3_demand_sink(true, || s2.m.demand_sink_exit_loads(ALL)), "post-dominated block must NOT sink");
    }

    #[test]
    fn deep_sink_and_demand_sink_block_quad_neighbour_consumers() {
        use crate::emit::shader::Shader;

        // Case A: `sink_to_lca_deep` must NOT sink 2-operand f32 coordinate math into a conditional
        // block when consumed by `dx.op.sample.f32` or `dx.op.unary.f32` DerivCoarseX (opcode 83),
        // while an identical 2-operand f32 op feeding a non-neighbour `rawBufferStore` DOES sink.
        let mut s = Shader::new(false);
        let b0 = s.entry;
        let b1 = s.m.new_block();
        let b2 = s.m.new_block();
        let h = s.root_srv_handle(crate::emit::shader::SLOT_TABLES);
        let z = s.m.i32(0);
        let k4 = s.m.i32(4);
        let ui = s.m.undef(s.t.i32);
        let uf = s.m.undef(s.t.f32);
        let m1 = s.m.i8(1);
        let a4 = s.m.i32(4);
        let ld0 = s.op(b0, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, z, ui, m1, a4]);
        let ld1 = s.op(b0, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, k4, ui, m1, a4]);
        let x = s.m.extract(b0, ld0, 0);
        let y = s.m.extract(b0, ld1, 0);
        let uv_for_sample = s.m.bin(b0, Bin::Mul, x, y);
        let val_for_deriv = s.m.bin(b0, Bin::Add, x, y);
        let plain_alu = s.m.bin(b0, Bin::Mul, y, x);
        let tid = s.op(b0, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
        let cond = s.m.cmp(b0, pred::NE, tid, z);
        s.m.terminate(b0, Term::CondBr(cond, b1, b2));

        let samp_h = s.root_srv_handle(1);
        let smp_res = s.op(
            b1,
            "sample.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            60,
            &[h, samp_h, uv_for_sample, uf, uf, uf, ui, ui, ui, uf],
        );
        let smp_x = s.m.extract(b1, smp_res, 0);
        let ddx = s.op(b1, "unary.f32", Attr::ReadNone, s.t.f32, 83, &[val_for_deriv]);
        let uh = s.root_uav_handle(0);
        s.op(b1, "rawBufferStore.f32", Attr::NoUnwind, s.t.void, 140, &[uh, z, ui, plain_alu, smp_x, ddx, uf, m1, a4]);
        s.m.terminate(b1, Term::Ret);
        s.m.terminate(b2, Term::Ret);

        let (V::Inst(uv_id), V::Inst(deriv_id), V::Inst(plain_id)) = (uv_for_sample, val_for_deriv, plain_alu) else {
            unreachable!();
        };
        assert!(s.m.sink_to_lca_deep(), "positive control: non-neighbour ALU must sink");
        assert!(s.m.blocks[b0].body.contains(&uv_id), "sample coordinate must stay in b0");
        assert!(s.m.blocks[b0].body.contains(&deriv_id), "DerivCoarseX input must stay in b0");
        assert!(!s.m.blocks[b0].body.contains(&plain_id) && s.m.blocks[b1].body.contains(&plain_id), "plain ALU must sink into b1");
        assert!(s.m.well_formed().is_ok());

        // Case B: `demand_sink_exit_loads` must NOT sink a load+extract into a conditional block
        // when its extract directly feeds an implicit-derivative `dx.op.sample.f32`.
        let mut s2 = Shader::new(false);
        let e0 = s2.entry;
        let e1 = s2.m.new_block();
        let e2 = s2.m.new_block();
        let h2 = s2.root_srv_handle(crate::emit::shader::SLOT_TABLES);
        let z2 = s2.m.i32(0);
        let ui2 = s2.m.undef(s2.t.i32);
        let uf2 = s2.m.undef(s2.t.f32);
        let m2 = s2.m.i8(1);
        let a2 = s2.m.i32(4);
        let ld2 = s2.op(e0, "rawBufferLoad.f32", Attr::ReadOnly, s2.t.res_ret, 139, &[h2, z2, ui2, m2, a2]);
        let ex2 = s2.m.extract(e0, ld2, 0);
        let tid2 = s2.op(e0, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s2.t.i32, 96, &[]);
        let cond2 = s2.m.cmp(e0, pred::NE, tid2, z2);
        s2.m.terminate(e0, Term::CondBr(cond2, e1, e2));
        let samp_h2 = s2.root_srv_handle(1);
        let smp2 = s2.op(
            e1,
            "sample.f32",
            Attr::ReadOnly,
            s2.t.res_ret,
            60,
            &[h2, samp_h2, ex2, uf2, uf2, uf2, ui2, ui2, ui2, uf2],
        );
        let smp2_x = s2.m.extract(e1, smp2, 0);
        let uh2 = s2.root_uav_handle(0);
        s2.op(e1, "rawBufferStore.f32", Attr::NoUnwind, s2.t.void, 140, &[uh2, z2, ui2, smp2_x, uf2, uf2, uf2, m2, a2]);
        s2.m.terminate(e1, Term::Ret);
        s2.m.terminate(e2, Term::Ret);

        let (V::Inst(ld2_id), V::Inst(ex2_id)) = (ld2, ex2) else { unreachable!() };
        assert!(!s2.m.demand_sink_exit_loads(ALL), "load feeding sample.f32 must NOT sink into conditional block");
        assert!(s2.m.blocks[e0].body.contains(&ld2_id));
        assert!(s2.m.blocks[e0].body.contains(&ex2_id));
        assert!(s2.m.well_formed().is_ok());
    }

    #[test]
    fn cap_rt_temporal_resolve_matches_pre_fold_bitcast_and_guards_non_lerp_fmad() {
        use crate::emit::shader::Shader;
        let build = || {
            let mut s = Shader::new(false);
            let b0 = s.entry;
            let h = s.root_srv_handle(crate::emit::shader::SLOT_TABLES);
            let z = s.m.i32(0);
            let k4 = s.m.i32(4);
            let k8 = s.m.i32(8);
            let k12 = s.m.i32(12);
            let ui = s.m.undef(s.t.i32);
            let uf = s.m.undef(s.t.f32);
            let m1 = s.m.i8(1);
            let align = s.m.i32(4);
            let ld_x = s.op(b0, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, z, ui, m1, align]);
            let x = s.m.extract(b0, ld_x, 0);
            let ld_hist = s.op(b0, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, k4, ui, m1, align]);
            let hist = s.m.extract(b0, ld_hist, 0);
            let ld_curr = s.op(b0, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, k8, ui, m1, align]);
            let curr = s.m.extract(b0, ld_curr, 0);
            let ld_other = s.op(b0, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, k12, ui, m1, align]);
            let other = s.m.extract(b0, ld_other, 0);

            // Pre-FOLD RDNA2 lowering form: bitcast i32 0x3E80_0000 -> float, FMax(0.25, x),
            // plus max_min signed-zero fixup Select(Oeq(c, x), bitcast(and(bitcast(c), bitcast(x))), fmax).
            let k025_i = s.m.i32(0x3E80_0000);
            let k025 = s.m.cast(b0, Cast::Bitcast, k025_i, s.t.f32);
            let fmax = s.op(b0, "binary.f32", Attr::ReadNone, s.t.f32, 35, &[k025, x]);
            let eq = s.m.cmp(b0, pred::OEQ, k025, x);
            let bc_a = s.m.cast(b0, Cast::Bitcast, k025, s.t.i32);
            let bc_b = s.m.cast(b0, Cast::Bitcast, x, s.t.i32);
            let and_ab = s.m.bin(b0, Bin::And, bc_a, bc_b);
            let joined = s.m.cast(b0, Cast::Bitcast, and_ab, s.t.f32);
            let weight = s.m.select(b0, eq, joined, fmax);

            // Real temporal lerp FMad(hist - curr, weight, curr) with bitcast roundtrip on both diff and curr.
            let curr_i = s.m.cast(b0, Cast::Bitcast, curr, s.t.i32);
            let curr_sub = s.m.cast(b0, Cast::Bitcast, curr_i, s.t.f32);
            let curr_acc = s.m.cast(b0, Cast::Bitcast, curr_i, s.t.f32);
            let diff = s.m.bin(b0, Bin::Sub, hist, curr_sub);
            let diff_i = s.m.cast(b0, Cast::Bitcast, diff, s.t.i32);
            let diff_f = s.m.cast(b0, Cast::Bitcast, diff_i, s.t.f32);
            let lerp_fmad = s.op(b0, "tertiary.f32", Attr::ReadNone, s.t.f32, 46, &[diff_f, weight, curr_acc]);

            // Negative case 1: unrelated EXEC-masked VGPR reuse Select + non-lerp FMad.
            let cond = s.m.cmp(b0, pred::ONE, x, curr);
            let reused = s.m.select(b0, cond, other, weight);
            let k_luma = s.m.f32(0.0722f32.to_bits());
            let non_lerp_fmad = s.op(b0, "tertiary.f32", Attr::ReadNone, s.t.f32, 46, &[k_luma, reused, other]);

            // Negative case 2 (P1-2): integer subtraction bitcast to f32 MUST NOT match as f32 lerp.
            let k_int = s.m.i32(0x7F00_0000);
            let int_sub = s.m.bin(b0, Bin::Sub, k_int, curr_i);
            let int_sub_f = s.m.cast(b0, Cast::Bitcast, int_sub, s.t.f32);
            let int_sub_fmad = s.op(b0, "tertiary.f32", Attr::ReadNone, s.t.f32, 46, &[int_sub_f, weight, curr_acc]);

            // Negative case 3 (P2-1): all-zero Phi MUST NOT become a temporal weight.
            let b1 = s.m.new_block();
            let b2 = s.m.new_block();
            let b3 = s.m.new_block();
            s.m.terminate(b0, Term::CondBr(cond, b1, b2));
            s.m.terminate(b1, Term::Br(b3));
            s.m.terminate(b2, Term::Br(b3));
            let zero_f = s.m.f32(0);
            let zero_phi = s.m.phi(b3, s.t.f32);
            s.m.set_phi(zero_phi, vec![(zero_f, b1), (zero_f, b2)]);
            let zero_phi_fmad = s.op(b3, "tertiary.f32", Attr::ReadNone, s.t.f32, 46, &[diff, zero_phi, curr_acc]);

            let uh = s.root_uav_handle(0);
            let s1 = s.m.bin(b3, Bin::Add, lerp_fmad, non_lerp_fmad);
            let s2 = s.m.bin(b3, Bin::Add, int_sub_fmad, zero_phi_fmad);
            let sum = s.m.bin(b3, Bin::Add, s1, s2);
            s.op(b3, "rawBufferStore.f32", Attr::NoUnwind, s.t.void, 140, &[uh, z, ui, sum, uf, uf, uf, m1, align]);
            s.m.terminate(b3, Term::Ret);
            (s, lerp_fmad, non_lerp_fmad, int_sub_fmad, zero_phi_fmad)
        };

        // Clamp mode (cap = 0.5): ONLY the 1 genuine f32 lerp FMad is clamped via FMin(weight, 0.5).
        let (mut s_clamp, lerp_v, non_lerp_v, int_sub_v, zero_phi_v) = build();
        assert_eq!(s_clamp.m.cap_rt_temporal_resolve(0.5), 1);
        assert!(s_clamp.m.well_formed().is_ok());
        let V::Inst(lerp_id) = lerp_v else { unreachable!() };
        let Op::Call(_, ref lerp_args) = s_clamp.m.insts[lerp_id as usize].op else { unreachable!() };
        let V::Inst(clamped_w) = lerp_args[2] else { panic!("expected FMin instruction") };
        assert!(matches!(
            &s_clamp.m.insts[clamped_w as usize].op,
            Op::Call(f, args) if s_clamp.m.funcs[*f as usize].name == "dx.op.binary.f32"
                && s_clamp.m.int_k(args[0]) == Some((32, 36))
                && s_clamp.m.float_bits(args[2]) == Some(0.5f32.to_bits())
        ));
        for untouched in [non_lerp_v, int_sub_v, zero_phi_v] {
            let V::Inst(uid) = untouched else { unreachable!() };
            let Op::Call(_, ref uargs) = s_clamp.m.insts[uid as usize].op else { unreachable!() };
            assert_ne!(uargs[2], lerp_args[2], "negative-case FMad must not receive FMin clamp");
        }

        // Raw bypass mode (cap = 0.0): ONLY the 1 genuine f32 lerp FMad is elided; all 3 negative-case FMads stay intact.
        let (mut s_raw, lerp_r, non_lerp_r, int_sub_r, zero_phi_r) = build();
        assert_eq!(s_raw.m.cap_rt_temporal_resolve(0.0), 1);
        assert!(s_raw.m.well_formed().is_ok());
        s_raw.m.optimise(FOLD | DEAD);
        let remaining_fmads: Vec<u32> = s_raw.m.blocks.iter().flat_map(|b| &b.body).copied().filter(|&id| {
            matches!(&s_raw.m.insts[id as usize].op, Op::Call(f, args)
                if s_raw.m.funcs[*f as usize].name == "dx.op.tertiary.f32"
                && s_raw.m.int_k(args[0]) == Some((32, 46)))
        }).collect();
        let inst_id = |v| match v { V::Inst(id) => id, _ => panic!("expected V::Inst") };
        assert!(!remaining_fmads.contains(&inst_id(lerp_r)), "genuine f32 lerp FMad must be elided at cap=0");
        assert!(remaining_fmads.contains(&inst_id(non_lerp_r)), "non-lerp FMad must remain intact");
        assert!(remaining_fmads.contains(&inst_id(int_sub_r)), "int-sub bitcast FMad must remain intact");
        assert!(remaining_fmads.contains(&inst_id(zero_phi_r)), "all-zero Phi FMad must remain intact");
        assert_eq!(remaining_fmads.len(), 3, "exact 3 negative-case FMads remain");
    }

    struct Restraint {
        m: Module,
        pre: usize,
        load: V,
        uniform_alu: V,
        divergent_alu: V,
        swap: V,
    }

    fn restraint(pad: usize, uniform_live_ins: bool) -> Restraint {
        let Kit { mut m, b: pre, pure, reads, writes } = kit();
        let i32t = m.int(32);
        let gid_ty = m.func_ty(i32t, vec![i32t]);
        let gid_fn = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);
        let i1t = m.int(1);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let heap_ty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
        let heap = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
        let annotate = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let (zero, one, seven, limit) = (m.i32(0), m.i32(1), m.i32(7), m.i32(4));
        let (op218, op216, eleven, no) = (m.i32(218), m.i32(216), m.i32(11), m.bool(false));
        let props = m.aggregate(props_ty, &[eleven, zero]);
        let raw = m.call(pre, heap, vec![op218, zero, no, no]);
        let srv = m.call(pre, annotate, vec![op216, raw, props]);
        let gid = m.call(pre, gid_fn, vec![zero]);
        let live: Vec<V> = (0..32)
            .map(|k| {
                let k = m.i32(k);
                if uniform_live_ins {
                    m.bin(pre, Bin::Add, gid, k)
                } else {
                    m.call(pre, reads, vec![gid, k])
                }
            })
            .collect();
        let sole = m.call(pre, reads, vec![gid, seven]);
        let hdr = m.new_block();
        let exit = m.new_block();
        m.terminate(pre, Term::Br(hdr));
        let iv = m.phi(hdr, i32t);
        let acc = m.phi(hdr, i32t);
        let load = m.call(hdr, reads, vec![live[0], srv]);
        let uniform_alu = m.bin(hdr, Bin::Add, gid, seven);
        let divergent_alu = m.bin(hdr, Bin::Mul, live[1], seven);
        let swap = m.bin(hdr, Bin::Add, sole, seven);
        let mut t = m.call(hdr, pure, vec![acc, load]);
        for v in live.iter().copied().chain([uniform_alu, divergent_alu, swap]) {
            t = m.call(hdr, pure, vec![t, v]);
        }
        for _ in 0..pad {
            t = m.bin(hdr, Bin::Xor, t, iv);
        }
        let next = m.bin(hdr, Bin::Add, iv, one);
        m.set_phi(iv, vec![(zero, pre), (next, hdr)]);
        m.set_phi(acc, vec![(zero, pre), (t, hdr)]);
        let cond = m.cmp(hdr, pred::IULT, next, limit);
        m.terminate(hdr, Term::CondBr(cond, hdr, exit));
        m.call(exit, writes, vec![t, zero]);
        m.terminate(exit, Term::Ret);
        Restraint { m, pre, load, uniform_alu, divergent_alu, swap }
    }

    fn hoisted(pad: usize, uniform_live_ins: bool, pressure: bool, v2: bool) -> [bool; 4] {
        let Restraint { mut m, pre, load, uniform_alu, divergent_alu, swap } = restraint(pad, uniform_live_ins);
        crate::emit::with_w32_pressure_hoist(pressure, || m.licm(LICM, v2, &mut HashMap::default()));
        [load, uniform_alu, divergent_alu, swap]
            .map(|v| matches!(v, V::Inst(u) if m.blocks[pre].body.contains(&u)))
    }

    const MID_LOOP: usize = 600;
    const MEGA_LOOP: usize = MEGA_LOOP_INSTS;

    #[test]
    fn plain_licm_hoists_every_invariant_of_the_restraint_fixture() {
        assert_eq!(hoisted(MEGA_LOOP, false, false, false), [true; 4]);
        assert_eq!(hoisted(MID_LOOP, false, false, false), [true; 4]);
    }

    #[test]
    fn pressure_hoist_v1_restrains_every_invariant_past_the_live_in_cap() {
        assert_eq!(hoisted(MEGA_LOOP, false, true, false), [false; 4]);
        assert_eq!(hoisted(MID_LOOP, false, true, false), [false; 4]);
    }

    #[test]
    fn pressure_hoist_v2_leaves_loops_short_of_mega_to_plain_licm() {
        assert_eq!(hoisted(MID_LOOP, false, true, true), hoisted(MID_LOOP, false, false, false));
    }

    #[test]
    fn pressure_hoist_v2_keeps_the_v1_restraint_on_mega_loops() {
        assert_eq!(hoisted(MEGA_LOOP, false, true, true), [false; 4]);
        assert_eq!(hoisted(MEGA_LOOP, true, true, true), [false; 4]);
    }

    #[test]
    fn pressure_hoist_precedence_cliff_over_tune_over_global() {
        // Explicit cliff cap always wins, even over per-hash pressure_hoist=false.
        assert!(resolve_pressure_hoist(true, Some(false), false, true));
        assert!(resolve_pressure_hoist(true, None, false, true));
        // Per-hash override beats global switch and GuaranteedReads suppression.
        assert!(!resolve_pressure_hoist(false, Some(false), true, false));
        assert!(resolve_pressure_hoist(false, Some(true), false, true));
        // Without cliff or per-hash override, global switch applies unless GuaranteedReads suppresses it.
        assert!(resolve_pressure_hoist(false, None, true, false));
        assert!(!resolve_pressure_hoist(false, None, true, true));
        assert!(!resolve_pressure_hoist(false, None, false, false));
    }

    #[test]
    fn coalesce_raw_loads_is_deterministic_across_multiple_groups() {
        use crate::emit::shader::Shader;
        let compile_once = || {
            let mut s = Shader::new(false);
            let b0 = s.entry;
            let h1 = s.root_srv_handle(crate::emit::shader::SLOT_TABLES);
            let h2 = s.root_srv_handle(crate::emit::shader::SLOT_TABLES + 1);
            let ui = s.m.undef(s.t.i32);
            let uf = s.m.undef(s.t.f32);
            let m1 = s.m.i8(1);
            let align = s.m.i32(4);
            let a0 = s.m.i32(0);
            let a1 = s.m.i32(4);
            let la0 = s.op(b0, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h1, a0, ui, m1, align]);
            let la1 = s.op(b0, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h1, a1, ui, m1, align]);
            let ea0 = s.m.extract(b0, la0, 0);
            let ea1 = s.m.extract(b0, la1, 0);
            let b0o = s.m.i32(16);
            let b1o = s.m.i32(20);
            let b2o = s.m.i32(24);
            let lb0 = s.op(b0, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h2, b0o, ui, m1, align]);
            let lb1 = s.op(b0, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h2, b1o, ui, m1, align]);
            let lb2 = s.op(b0, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h2, b2o, ui, m1, align]);
            let eb0 = s.m.extract(b0, lb0, 0);
            let eb1 = s.m.extract(b0, lb1, 0);
            let eb2 = s.m.extract(b0, lb2, 0);
            let s0 = s.m.bin(b0, Bin::Add, ea0, ea1);
            let s1 = s.m.bin(b0, Bin::Add, eb0, eb1);
            let s2 = s.m.bin(b0, Bin::Add, s0, s1);
            let s3 = s.m.bin(b0, Bin::Add, s2, eb2);
            let uh = s.root_uav_handle(0);
            s.op(b0, "rawBufferStore.f32", Attr::NoUnwind, s.t.void, 140, &[uh, a0, ui, s3, uf, uf, uf, m1, align]);
            s.m.terminate(b0, Term::Ret);
            assert!(s.m.coalesce_raw_loads());
            assert!(s.m.well_formed().is_ok());
            s.m.write()
        };
        let first = compile_once();
        for _ in 0..20 {
            assert_eq!(compile_once(), first);
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum HighLane {
        Swapped,
        Raw,
    }

    fn packed_lane_loop(high: HighLane, store_register: bool) -> Module {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i16t = m.int(16);
        let half = m.half();
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let input_ty = m.func_ty(half, vec![i32t, i32t]);
        m.ptr(input_ty);
        let half_input = m.function("dx.op.loadInput.f16", input_ty, Some(Attr::ReadNone), false);
        let hty = m.func_ty(void, vec![i32t, half]);
        m.ptr(hty);
        let write_half = m.function("dx.op.storeHalf.f16", hty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let (entry, body, exit) = (m.new_block(), m.new_block(), m.new_block());
        let (zero, one, three) = (m.i32(0), m.i32(1), m.i32(3));
        let (eight, sixteen) = (m.i32(8), m.i32(16));
        let to_half = |m: &mut Module, b: usize, v: V| {
            let w = m.cast(b, Cast::Trunc, v, i16t);
            m.cast(b, Cast::Bitcast, w, half)
        };
        let word = |m: &mut Module, b: usize, h: V| {
            let w = m.cast(b, Cast::Bitcast, h, i16t);
            m.cast(b, Cast::ZExt, w, i32t)
        };
        let pack = |m: &mut Module, b: usize, lo: V, hi: V| {
            let s = m.bin(b, Bin::Shl, hi, sixteen);
            m.bin(b, Bin::Or, lo, s)
        };
        let hx = m.call(entry, half_input, vec![zero, zero]);
        let hy = m.call(entry, half_input, vec![one, zero]);
        let y = m.call(entry, input, vec![one, zero]);
        let (wx, wy) = (word(&mut m, entry, hx), word(&mut m, entry, hy));
        let init = pack(&mut m, entry, wx, wy);
        m.terminate(entry, Term::Br(body));
        let reg = m.phi(body, i32t);
        let iv = m.phi(body, i32t);
        let lo = to_half(&mut m, body, reg);
        let shifted = m.bin(body, Bin::LShr, reg, sixteen);
        let hi = to_half(&mut m, body, shifted);
        m.call(body, write_half, vec![iv, lo]);
        let hi_slot = m.bin(body, Bin::Add, iv, eight);
        m.call(body, write_half, vec![hi_slot, hi]);
        let new_lo = word(&mut m, body, hi);
        let new_hi = match high {
            HighLane::Swapped => word(&mut m, body, lo),
            HighLane::Raw => y,
        };
        let next = pack(&mut m, body, new_lo, new_hi);
        let step = m.bin(body, Bin::Add, iv, one);
        m.set_phi(reg, vec![(init, entry), (next, body)]);
        m.set_phi(iv, vec![(zero, entry), (step, body)]);
        let more = m.cmp(body, pred::IULT, step, three);
        m.terminate(body, Term::CondBr(more, body, exit));
        if store_register {
            m.call(exit, writes, vec![three, reg]);
        }
        m.terminate(exit, Term::Ret);
        m
    }

    const LANE_INPUTS: [[u32; 2]; 3] =
        [[0x3C00_4000, 0xC500_7BFF], [0x7E01_8001, 0x0001_FC00], [0, 0xFFFF_FFFF]];

    fn lane_traces(m: &Module) -> Vec<Vec<(String, Vec<u64>)>> {
        LANE_INPUTS.iter().map(|inputs| run(m, inputs)).collect()
    }

    fn joins_by_type(high: HighLane, store_register: bool, f16_ssa: bool) -> (usize, usize) {
        let mut m = packed_lane_loop(high, store_register);
        let want = lane_traces(&m);
        crate::emit::with_f16_ssa(f16_ssa, || m.optimise(ALL));
        assert_eq!(lane_traces(&m), want, "f16_ssa={f16_ssa}");
        let (half, i32t) = (m.half(), m.int(32));
        let phis_of = |ty: Ty| {
            m.blocks.iter().flat_map(|b| &b.phis).filter(|&&i| m.insts[i as usize].ty == ty).count()
        };
        (phis_of(half), phis_of(i32t))
    }

    #[test]
    fn f16_ssa_carries_a_packed_loop_register_as_two_half_joins() {
        assert_eq!(joins_by_type(HighLane::Swapped, false, true), (2, 1));
        assert_eq!(joins_by_type(HighLane::Swapped, false, false), (0, 2));
    }

    #[test]
    fn f16_ssa_leaves_a_packed_register_read_as_i32_exact_and_unsplit() {
        assert_eq!(joins_by_type(HighLane::Swapped, true, true), (0, 2));
        assert_eq!(joins_by_type(HighLane::Swapped, true, false), (0, 2));
    }

    #[test]
    fn f16_ssa_does_not_split_a_register_whose_high_lane_is_not_a_half() {
        assert_eq!(joins_by_type(HighLane::Raw, false, true), (0, 2));
        assert_eq!(joins_by_type(HighLane::Raw, false, false), (0, 2));
    }

    fn packed_lane_select() -> Module {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i16t = m.int(16);
        let half = m.half();
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let input_ty = m.func_ty(half, vec![i32t, i32t]);
        m.ptr(input_ty);
        let half_input = m.function("dx.op.loadInput.f16", input_ty, Some(Attr::ReadNone), false);
        let hty = m.func_ty(void, vec![i32t, half]);
        m.ptr(hty);
        let write_half = m.function("dx.op.storeHalf.f16", hty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let entry = m.new_block();
        let (zero, one, eight, sixteen) = (m.i32(0), m.i32(1), m.i32(8), m.i32(16));
        let word = |m: &mut Module, h: V| {
            let w = m.cast(entry, Cast::Bitcast, h, i16t);
            m.cast(entry, Cast::ZExt, w, i32t)
        };
        let pack = |m: &mut Module, lo: V, hi: V| {
            let s = m.bin(entry, Bin::Shl, hi, sixteen);
            m.bin(entry, Bin::Or, lo, s)
        };
        let to_half = |m: &mut Module, v: V| {
            let w = m.cast(entry, Cast::Trunc, v, i16t);
            m.cast(entry, Cast::Bitcast, w, half)
        };
        let hx = m.call(entry, half_input, vec![zero, zero]);
        let hy = m.call(entry, half_input, vec![one, zero]);
        let x = m.call(entry, input, vec![zero, zero]);
        let y = m.call(entry, input, vec![one, zero]);
        let (wx, wy) = (word(&mut m, hx), word(&mut m, hy));
        let straight = pack(&mut m, wx, wy);
        let crossed = pack(&mut m, wy, wx);
        let pick = m.cmp(entry, pred::IULT, x, y);
        let reg = m.select(entry, pick, straight, crossed);
        let lo = to_half(&mut m, reg);
        let shifted = m.bin(entry, Bin::LShr, reg, sixteen);
        let hi = to_half(&mut m, shifted);
        m.call(entry, write_half, vec![zero, lo]);
        m.call(entry, write_half, vec![eight, hi]);
        m.terminate(entry, Term::Ret);
        m
    }

    fn selects_by_type(f16_ssa: bool) -> (usize, usize) {
        let mut m = packed_lane_select();
        let want = lane_traces(&m);
        crate::emit::with_f16_ssa(f16_ssa, || m.optimise(ALL));
        assert_eq!(lane_traces(&m), want, "f16_ssa={f16_ssa}");
        let (half, i32t) = (m.half(), m.int(32));
        let selects_of = |ty: Ty| {
            m.blocks
                .iter()
                .flat_map(|b| &b.body)
                .map(|&i| &m.insts[i as usize])
                .filter(|inst| inst.ty == ty && matches!(inst.op, Op::Select(..)))
                .count()
        };
        (selects_of(half), selects_of(i32t))
    }

    #[test]
    fn f16_ssa_carries_a_packed_select_as_two_half_selects_with_exact_lanes() {
        assert_eq!(selects_by_type(true), (2, 0));
        assert_eq!(selects_by_type(false), (0, 1));
    }
}

#[cfg(test)]
mod wavec_bucket_d_tests {
    use super::*;
    use crate::emit::bitcode::fmf;
    use crate::emit::shader::Shader;

    #[test]
    fn contract_non_strict_fmad_contracts_non_strict_and_protects_strict_outputs() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let ptr_a = s.m.global("fa", s.t.f32, 3);
        let ptr_b = s.m.global("fb", s.t.f32, 3);
        let ptr_c = s.m.global("fc", s.t.f32, 3);
        let a = s.m.load(b, ptr_a);
        let bv = s.m.load(b, ptr_b);
        let c = s.m.load(b, ptr_c);
        // Non-strict mul+add -> contracts to FMad(46)
        let prod1 = s.m.bin(b, Bin::Mul, a, bv);
        let sum1 = s.m.bin(b, Bin::Add, prod1, c);
        let o0 = s.m.i32(0);
        let zero = s.m.i32(0);
        let c0 = s.m.i8(0);
        s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[o0, zero, c0, sum1]);
        // Strict SV_Position output (sig_id 1) -> stays separate fmul + fadd
        let prod2 = s.m.bin(b, Bin::Mul, a, c);
        let sum2 = s.m.bin(b, Bin::Add, prod2, bv);
        let o1 = s.m.i32(1);
        s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[o1, zero, c0, sum2]);
        s.m.terminate(b, Term::Ret);
        s.m.set_fast_fp_flags(fmf::FAST);
        s.m.set_strict_outputs(vec![1]);

        assert!(s.m.contract_non_strict_fmad());
        let V::Inst(id1) = sum1 else { unreachable!() };
        let V::Inst(id2) = sum2 else { unreachable!() };
        assert!(
            s.m.call_args(V::Inst(id1), "dx.op.tertiary.f32").is_some(),
            "non-strict mul+add must contract to FMad"
        );
        assert!(
            matches!(s.m.insts[id2 as usize].op, Op::Bin(Bin::Add, ..)),
            "strict SV_Position output cone must never contract to FMad"
        );
    }

    #[test]
    fn contract_non_strict_fmad_forgets_the_mad_hint_of_a_contracted_add() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let ptr_a = s.m.global("ha", s.t.f32, 3);
        let ptr_b = s.m.global("hb", s.t.f32, 3);
        let ptr_c = s.m.global("hc", s.t.f32, 3);
        let a = s.m.load(b, ptr_a);
        let bv = s.m.load(b, ptr_b);
        let c = s.m.load(b, ptr_c);
        let (zero, one, col) = (s.m.i32(0), s.m.i32(1), s.m.i8(0));
        let loose_prod = s.m.bin(b, Bin::Mul, a, bv);
        let loose_sum = s.m.bin(b, Bin::Add, loose_prod, c);
        s.m.mark_legacy_mad_site(loose_sum, loose_prod);
        s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[zero, zero, col, loose_sum]);
        let strict_prod = s.m.bin(b, Bin::Mul, a, c);
        let strict_sum = s.m.bin(b, Bin::Add, strict_prod, bv);
        s.m.mark_legacy_mad_site(strict_sum, strict_prod);
        s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[one, zero, col, strict_sum]);
        s.m.terminate(b, Term::Ret);
        s.m.set_fast_fp_flags(fmf::FAST);
        s.m.set_strict_outputs(vec![1]);
        let (V::Inst(kept_sum), V::Inst(kept_prod)) = (strict_sum, strict_prod) else {
            unreachable!()
        };
        assert_eq!(s.m.verify(), Ok(()));

        assert!(s.m.contract_non_strict_fmad());
        assert_eq!(s.m.legacy_mad_sites, vec![(kept_sum, kept_prod)]);
        assert_eq!(s.m.verify(), Ok(()));
    }

    #[test]
    fn dedup_discards_collapses_duplicate_and_false_discards_in_pixel_shader() {
        let mut s = Shader::new(true);
        s.m.set_pixel(true);
        let b = s.entry;
        let ptr_x = s.m.global("dx", s.t.i32, 3);
        let x = s.m.load(b, ptr_x);
        let zero = s.m.i32(0);
        let cond = s.m.cmp(b, pred::EQ, x, zero);
        let f_false = s.m.bool(false);
        s.op(b, "discard", Attr::NoUnwind, s.t.void, 82, &[cond]);
        s.op(b, "discard", Attr::NoUnwind, s.t.void, 82, &[f_false]);
        s.op(b, "discard", Attr::NoUnwind, s.t.void, 82, &[cond]);
        s.op(b, "discard", Attr::NoUnwind, s.t.void, 82, &[cond]);
        s.m.terminate(b, Term::Ret);

        assert!(s.m.dedup_discards());
        let discards = s.m.blocks[b]
            .body
            .iter()
            .filter(|&&id| s.m.call_args(V::Inst(id), "dx.op.discard").is_some())
            .count();
        assert_eq!(discards, 1, "expected 4 discards (incl false) to collapse to 1");
    }

    #[test]
    fn fuse_same_cond_diamonds_merges_two_consecutive_diamonds() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let t1 = s.m.new_block();
        let f1 = s.m.new_block();
        let j1 = s.m.new_block();
        let t2 = s.m.new_block();
        let f2 = s.m.new_block();
        let j2 = s.m.new_block();

        let ptr_x = s.m.global("fx", s.t.i32, 3);
        let ptr_o = s.m.global("fo", s.t.i32, 3);
        let x = s.m.load(entry, ptr_x);
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let two = s.m.i32(2);
        let cond = s.m.cmp(entry, pred::NE, x, zero);
        s.m.terminate(entry, Term::CondBr(cond, t1, f1));

        let a1 = s.m.bin(t1, Bin::Add, x, one);
        s.m.terminate(t1, Term::Br(j1));
        let b1 = s.m.bin(f1, Bin::Add, x, two);
        s.m.terminate(f1, Term::Br(j1));

        let p1 = s.m.phi(j1, s.t.i32);
        s.m.set_phi(p1, vec![(a1, t1), (b1, f1)]);
        s.m.terminate(j1, Term::CondBr(cond, t2, f2));

        let a2 = s.m.bin(t2, Bin::Add, p1, one);
        s.m.terminate(t2, Term::Br(j2));
        let b2 = s.m.bin(f2, Bin::Add, p1, two);
        s.m.terminate(f2, Term::Br(j2));

        let p2 = s.m.phi(j2, s.t.i32);
        s.m.set_phi(p2, vec![(a2, t2), (b2, f2)]);
        s.m.store(j2, ptr_o, p2);
        s.m.terminate(j2, Term::Ret);

        assert!(s.m.fuse_same_cond_diamonds());
        s.m.merge_linear_blocks();
        s.m.verify_after("fuse_same_cond_diamonds");
        // Both diamonds merged: j1 is detached, t1 branches directly to t2 (then merged).
        assert!(s.m.blocks[j1].term.is_none());
    }

    #[test]
    fn reassociate_aligned_add_or_exposes_shared_base_add() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let ptr_a = s.m.global("ra", s.t.i32, 3);
        let ptr_b = s.m.global("rb", s.t.i32, 3);
        let ptr_o = s.m.global("ro", s.t.i32, 3);
        let a = s.m.load(b, ptr_a);
        let bv = s.m.load(b, ptr_b);
        let k4 = s.m.i32(4);
        let k8 = s.m.i32(8);
        let a_al = s.m.bin(b, Bin::Shl, a, k4);
        let b_al = s.m.bin(b, Bin::Shl, bv, k4);
        let b_plus_8 = s.m.bin(b, Bin::Or, b_al, k8);
        let sum = s.m.bin(b, Bin::Add, a_al, b_plus_8);
        s.m.store(b, ptr_o, sum);
        s.m.terminate(b, Term::Ret);

        assert!(s.m.reassociate_aligned_add_or());
        let V::Inst(sid) = sum else { unreachable!() };
        assert!(
            matches!(s.m.insts[sid as usize].op, Op::Bin(Bin::Or, _, k, _) if k == k8),
            "aligned add(a_al, or(b_al, 8)) must reassociate to or(add(a_al, b_al), 8)"
        );
        s.m.verify_after("reassociate_aligned_add_or");
    }

    #[test]
    fn simplify_nextgen_idioms_folds_redundant_sat_and_select_cmp() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let ptr_x = s.m.global("nx", s.t.f32, 3);
        let ptr_i = s.m.global("ni", s.t.i32, 3);
        let ptr_o = s.m.global("no", s.t.f32, 3);
        let x = s.m.load(b, ptr_x);
        let iv = s.m.load(b, ptr_i);
        let s1 = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 7, &[x]);
        let s2 = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 7, &[s1]);
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let c = s.m.cmp(b, pred::NE, iv, zero);
        let sel = s.m.select(b, c, one, zero);
        let cmp2 = s.m.cmp(b, pred::NE, sel, zero);
        let out = s.m.select(b, cmp2, s2, x);
        s.m.store(b, ptr_o, out);
        s.m.terminate(b, Term::Ret);

        assert!(s.m.simplify_nextgen_idioms());
        let V::Inst(oid) = out else { unreachable!() };
        assert!(
            matches!(s.m.insts[oid as usize].op, Op::Select(cc, t, _) if cc == c && t == s1),
            "expected sat(sat(x)) -> sat(x) and ne(select(c,1,0),0) -> c"
        );
        s.m.verify_after("simplify_nextgen_idioms");
    }
}
