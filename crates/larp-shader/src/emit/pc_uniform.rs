//! Final-expression uniformity analysis for Phase 2 Native PC SM 6.6 Bindless
//! descriptor heap handles (`dx.op.createHandleFromHeap`).
//!
//! Reuses [`super::bitcode::uniform_analysis::UniformAnalysis`] with
//! `Scope::pc_bindless()` (removing the legacy `t252`/`t253`/`t255` slot-table
//! exception) plus strict universal-root CBV provenance (`b0..=b6 space0`,
//! `b13 space50`, `b0 space51`) and dominance/cycle checking to decide
//! `non_uniform: bool` per **final heap-index expression at each use**:
//!
//! - `false` (wave-uniform -> Blackwell `ULDC -> UR*`, zero waterfall loops)
//!   for constants, literal `b4` root constants, wave-uniform `b0..=b6` CBV
//!   loads, and wave-uniform loads from read-only SRV material buffers.
//! - `true` (`NonUniformResourceIndex`) for lane-derived addresses,
//!   hit/primitive/instance/visibility-dependent reads, divergent PHIs/selects,
//!   mutable/UAV loads without proof, non-PC CBV provenance, irreducible CFG,
//!   `undef`, and unknowns.
//!
//! Applied independently to SRV, UAV, Sampler, size-probe (`getDimensions`),
//! and atomic handles, and re-run after rematerialization & CFG rewrites.

use crate::det::HashMap;

use super::bitcode::uniform_analysis::{Level, Scope, UniformAnalysis, WriteClasses};
use super::bitcode::{Const, Module, Op, V};
use larp_shader_abi::pc::{
    PC_SLOT_GLOBAL_DIRECTORY_SRV, PC_SLOT_GLOBAL_FAULT_UAV,
    PC_SLOT_GLOBAL_SHIFT_SRV, PC_SLOT_GLOBAL_STRIDE_SRV, PC_SLOT_LOOP_REPORT_UAV,
    PC_SLOT_MESH_REPORT_UAV, PcAccessFlags,
};

use super::shader::{
    LAYER_CONSTANTS_REGISTER, LAYER_CONSTANTS_SPACE, RECT_DRAW_REGISTER, RECT_DRAW_SPACE,
};

/// Provenance reason assigned to each `dx.op.createHandleFromHeap` site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PcUniformReason {
    /// Compile-time constant heap index.
    Constant,
    /// Loaded from an immutable universal PC root CBV (`b0..=b6 space0`,
    /// `b13 space50`, `b0 space51`) at a wave-uniform offset.
    ImmutableRootCbv,
    /// Pure/deterministic expression over wave-uniform operands (including
    /// wave-uniform PHIs/selects/broadcasts with valid PC provenance).
    WaveUniformExpr,
    /// Wave-uniform read from an immutable read-only SRV (e.g. material table)
    /// at a wave-uniform handle and offset.
    ImmutableReadOnlyLoad,
    /// `undef` or unknown/unclassified value.
    UndefOrUnknown,
    /// Divergent control-flow join or loop exit.
    DivergentControlFlow,
    /// Divergent PHI or Select operand/condition.
    DivergentPhiOrSelect,
    /// Lane-derived address or hit/primitive/instance/visibility/texture read.
    DivergentLaneOrHitInput,
    /// Mutable UAV or unproved memory load.
    MutableOrUavLoad,
    /// CBV load whose handle does not trace to an immutable universal PC root CBV.
    NonPcCbvProvenance,
    /// Irreducible control-flow graph (cannot prove uniform dominance).
    IrreducibleCfg,
}

impl PcUniformReason {
    pub const fn is_non_uniform(self) -> bool {
        matches!(
            self,
            Self::UndefOrUnknown
                | Self::DivergentControlFlow
                | Self::DivergentPhiOrSelect
                | Self::DivergentLaneOrHitInput
                | Self::MutableOrUavLoad
                | Self::NonPcCbvProvenance
                | Self::IrreducibleCfg
        )
    }
}

/// Uniformity verdict for one emitted `dx.op.createHandleFromHeap` instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PcHeapHandleSite {
    pub inst: u32,
    pub block: usize,
    pub is_sampler: bool,
    pub is_uav: bool,
    pub is_size_probe: bool,
    pub is_atomic: bool,
    pub non_uniform: bool,
    pub reason: PcUniformReason,
}

/// Summary of every `dx.op.createHandleFromHeap` site audited in a PC DXIL module.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PcUniformityReport {
    pub sites: Vec<PcHeapHandleSite>,
    pub uniform_count: usize,
    pub non_uniform_count: usize,
}

impl PcUniformityReport {
    pub fn srv_sites(&self) -> impl Iterator<Item = &PcHeapHandleSite> {
        self.sites.iter().filter(|s| !s.is_sampler && !s.is_uav)
    }

    pub fn uav_sites(&self) -> impl Iterator<Item = &PcHeapHandleSite> {
        self.sites.iter().filter(|s| !s.is_sampler && s.is_uav)
    }

    pub fn sampler_sites(&self) -> impl Iterator<Item = &PcHeapHandleSite> {
        self.sites.iter().filter(|s| s.is_sampler)
    }
}

/// Returns `true` iff `h` traces strictly to an immutable universal PC root CBV:
/// - Singleton class-2 registers in `space0` up to the policy's limit.
/// - `b13 space50` (Ordinal 6: HdrLayerCbv)
/// - `b0 space51` (Ordinal 7: RectDrawConstants)
fn is_immutable_pc_root_cbv(m: &Module, mut h: V, last_space0_cbv: u64) -> bool {
    let mut hops = 0u8;
    while let V::Inst(idx) = h {
        if hops >= 8 {
            return false;
        }
        hops += 1;
        let Op::Call(f, args) = &m.insts[idx as usize].op else {
            return false;
        };
        match func_name(m, *f) {
            "dx.op.annotateHandle" => {
                let Some(&inner) = args.get(1) else {
                    return false;
                };
                h = inner;
            }
            "dx.op.createHandleFromBinding" => {
                let Some(&V::Const(bind_id)) = args.get(1) else {
                    return false;
                };
                let Const::Aggregate(fields) = &m.consts[bind_id as usize].1 else {
                    return false;
                };
                let field = |n: usize| match m.consts.get(*fields.get(n)? as usize)?.1 {
                    Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                    _ => None,
                };
                let (Some(lo), Some(hi), Some(space), Some(class)) =
                    (field(0), field(1), field(2), field(3))
                else {
                    return false;
                };
                if class != 2 || lo != hi {
                    return false;
                }
                let is_universal_cbv = (space == 0 && lo <= last_space0_cbv)
                    || (space == u64::from(LAYER_CONSTANTS_SPACE)
                        && lo == u64::from(LAYER_CONSTANTS_REGISTER))
                    || (space == u64::from(RECT_DRAW_SPACE)
                        && lo == u64::from(RECT_DRAW_REGISTER));
                return is_universal_cbv;
            }
            _ => return false,
        }
    }
    false
}


fn func_name(m: &Module, f: u32) -> &str {
    m.funcs.get(f as usize).map_or("", |func| func.name.as_str())
}

fn is_readonly_srv_handle(m: &Module, h: V) -> bool {
    let V::Inst(idx) = h else {
        return false;
    };
    let Op::Call(f, args) = &m.insts[idx as usize].op else {
        return false;
    };
    if func_name(m, *f) != "dx.op.annotateHandle" {
        return false;
    }
    let Some(&V::Const(props_id)) = args.get(2) else {
        return false;
    };
    let Const::Aggregate(fields) = &m.consts[props_id as usize].1 else {
        return false;
    };
    let Some(&first_id) = fields.first() else {
        return false;
    };
    let Const::Int(props0) = m.consts[first_id as usize].1 else {
        return false;
    };
    // Bit 12 (`0x1000`) marks UAV; low byte 1..=12 or 16 are SRV/buffer/RTAS shapes.
    let shape = (props0 as u32) & 0xff;
    let is_uav = ((props0 as u32) & 0x1000) != 0;
    !is_uav && shape != 0 && shape != 13 && shape != 14
}

fn scan_write_classes(m: &Module, reached: &[bool]) -> WriteClasses {
    let mut out = WriteClasses::default();
    for (b, blk) in m.blocks.iter().enumerate() {
        if !reached[b] {
            continue;
        }
        for &inst_id in &blk.body {
            match &m.insts[inst_id as usize].op {
                Op::AtomicRmw(..) | Op::CmpXchg(..) => out.raw_or_atomic = true,
                Op::Store(ptr, _) if !m.is_lds_ptr(*ptr) => out.raw_or_atomic = true,
                Op::Call(f, _) => {
                    let name = func_name(m, *f);
                    if let Some(short) = name.strip_prefix("dx.op.") {
                        let family = short.split('.').next().unwrap_or(short);
                        match family {
                            "rawBufferStore"
                            | "atomicBinOp"
                            | "atomicCompareExchange"
                            | "bufferUpdateCounter" => out.raw_or_atomic = true,
                            "bufferStore" => out.typed_buffer = true,
                            "textureStore" => out.texture = true,
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
    }
    out
}

pub(in crate::emit) fn module_has_uav_or_memory_writes(m: &Module, reached: &[bool]) -> bool {
    let w = scan_write_classes(m, reached);
    w.raw_or_atomic || w.typed_buffer || w.texture
}

/// Returns true iff `handle` is explicitly backed by one of the immutable fixed
/// PC global metadata SRVs (`995_903..=995_905`: stride, shift, directory).
fn is_fixed_immutable_global_srv(m: &Module, mut handle: V) -> bool {
    for _ in 0..8 {
        let V::Inst(idx) = handle else {
            return false;
        };
        let Op::Call(f, args) = &m.insts[idx as usize].op else {
            return false;
        };
        match func_name(m, *f) {
            "dx.op.annotateHandle" => {
                let Some(&inner) = args.get(1) else {
                    return false;
                };
                handle = inner;
            }
            "dx.op.createHandleFromHeap" => {
                let Some(&slot_v) = args.get(1) else {
                    return false;
                };
                let is_sampler = args
                    .get(2)
                    .and_then(|&v| m.int_k(v))
                    .is_some_and(|(_, k)| k != 0);
                if is_sampler {
                    return false;
                }
                return m.int_k(slot_v).is_some_and(|(_, k)| {
                    matches!(
                        k as u32,
                        PC_SLOT_GLOBAL_STRIDE_SRV
                            | PC_SLOT_GLOBAL_SHIFT_SRV
                            | PC_SLOT_GLOBAL_DIRECTORY_SRV
                    )
                });
            }
            _ => return false,
        }
    }
    false
}

fn is_static_space4_texture_srv(m: &Module, mut handle: V) -> bool {
    let mut is_texture_srv = false;
    for _ in 0..8 {
        let V::Inst(idx) = handle else {
            return false;
        };
        let Op::Call(f, args) = &m.insts[idx as usize].op else {
            return false;
        };
        match func_name(m, *f) {
            "dx.op.annotateHandle" => {
                if let Some(&V::Const(props_id)) = args.get(2)
                    && let Const::Aggregate(fields) = &m.consts[props_id as usize].1
                    && let Some(&first_id) = fields.first()
                    && let Const::Int(props0) = m.consts[first_id as usize].1
                {
                    let shape = (props0 as u32) & 0xff;
                    let is_uav = ((props0 as u32) & 0x1000) != 0;
                    is_texture_srv = !is_uav && matches!(shape, 1..=9);
                }
                let Some(&inner) = args.get(1) else {
                    return false;
                };
                handle = inner;
            }
            "dx.op.createHandleFromBinding" => {
                if !is_texture_srv {
                    return false;
                }
                let Some(&V::Const(bind_id)) = args.get(1) else {
                    return false;
                };
                let Const::Aggregate(fields) = &m.consts[bind_id as usize].1 else {
                    return false;
                };
                let field = |n: usize| match m.consts.get(*fields.get(n)? as usize)?.1 {
                    Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                    _ => None,
                };
                let (Some(lo), Some(hi), Some(space), Some(class)) =
                    (field(0), field(1), field(2), field(3))
                else {
                    return false;
                };
                return class == 0 && lo == hi && space == u64::from(larp_shader_abi::pc::PC_STATIC_VIEW_SPACE);
            }
            _ => return false,
        }
    }
    false
}

/// Strict P1-2 immutability gate for `dx.op.rawBufferLoad.*`:
/// requires read-only SRV annotation AND either (a) a no-writer proof across the
/// module (`!module_has_writes`), OR (b) explicit fixed-immutable global buffer
/// provenance (`995_903..=995_905`). Shaders that write UAVs/memory conservatively
/// treat unproved raw SRV loads as mutable (`nonUniform = true`).
fn is_proved_immutable_srv_handle(m: &Module, handle: V, module_has_writes: bool) -> bool {
    if m.is_uav_handle(handle) || !is_readonly_srv_handle(m, handle) {
        return false;
    }
    !module_has_writes
        || is_fixed_immutable_global_srv(m, handle)
        || is_static_space4_texture_srv(m, handle)
}

fn is_divergent_intrinsic(name: &str, m: &Module, args: &[V]) -> bool {
    let Some(short) = name.strip_prefix("dx.op.") else {
        return true;
    };
    let family = short.split(".").next().unwrap_or(short);
    if family == "unary"
        && args
            .first()
            .and_then(|&op| m.int_k(op))
            .is_some_and(|(_, code)| matches!(code, 83..=86))
    {
        return true;
    }
    matches!(
        family,
        "threadId"
            | "threadIdInGroup"
            | "flattenedThreadIdInGroup"
            | "waveGetLaneIndex"
            | "loadInput"
            | "evalSnapped"
            | "evalSampleIndex"
            | "evalCentroid"
            | "sample"
            | "sampleBias"
            | "sampleLevel"
            | "sampleGrad"
            | "sampleCmp"
            | "sampleCmpLevelZero"
            | "textureGather"
            | "textureGatherCmp"
            | "coverage"
            | "innerCoverage"
            | "primitiveID"
            | "viewID"
            | "domainLocation"
            | "outputControlPointID"
            | "gsInstanceID"
    ) || family.starts_with("rayQuery_")
        || family.starts_with("atomic")
}

#[inline]
fn merge_cycle_dep(a: Option<usize>, b: Option<usize>) -> Option<usize> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

#[derive(Clone, Copy)]
struct ProofPolicy {
    writes: WriteClasses,
    last_space0_cbv: u64,
}

impl ProofPolicy {
    fn strict(writes: WriteClasses) -> Self {
        Self { writes, last_space0_cbv: 14 }
    }
}

/// Evaluates the final uniformity of expression `v` at `use_block` using
/// `UniformAnalysis` (`Scope::pc_bindless()`) + strict PC provenance checks.
///
/// Returns `(reason, cycle_dep)`:
/// - `cycle_dep == None`: finalized result (no unresolved active backedge on the
///   `visiting` stack), safe to commit to `memo`.
/// - `cycle_dep == Some(depth)`: provisional result that depends on an unresolved
///   ancestor at `visiting[depth]`. NEVER inserted into `memo` until the cycle
///   root at `visiting[depth]` resolves every non-cyclic edge!
fn eval_expr_uniformity(
    m: &Module,
    ua: &UniformAnalysis,
    policy: ProofPolicy,
    use_block: usize,
    v: V,
    visiting: &mut Vec<(u32, usize)>,
    memo: &mut HashMap<(u32, usize), PcUniformReason>,
) -> (PcUniformReason, Option<usize>) {
    if !ua.reducible() {
        return (PcUniformReason::IrreducibleCfg, None);
    }
    match v {
        V::Const(ci) => match &m.consts[ci as usize].1 {
            Const::Undef => (PcUniformReason::UndefOrUnknown, None),
            Const::Aggregate(parts) => {
                let mut dep = None;
                for &part in parts {
                    let (r, d) = eval_expr_uniformity(
                        m,
                        ua,
                        policy,
                        use_block,
                        V::Const(part),
                        visiting,
                        memo,
                    );
                    if r.is_non_uniform() {
                        return (r, None);
                    }
                    dep = merge_cycle_dep(dep, d);
                }
                (PcUniformReason::Constant, dep)
            }
            _ => (PcUniformReason::Constant, None),
        },
        V::Global(_) | V::Func(_) => (PcUniformReason::Constant, None),
        V::Inst(id) => {
            if let Some(&cached) = memo.get(&(id, use_block)) {
                return (cached, None);
            }
            if let Some(pos) = visiting.iter().position(|&(vid, _)| vid == id) {
                // Backedge inside a cycle: provisional only! Tag with `Some(pos)`
                // so NO intermediate node in the cycle can pollute `memo` before
                // the cycle root at `visiting[pos]` proves all entry edges.
                return if ua.at(v, use_block) <= Level::Wave {
                    (PcUniformReason::WaveUniformExpr, Some(pos))
                } else {
                    (PcUniformReason::DivergentPhiOrSelect, None)
                };
            }
            let my_pos = visiting.len();
            visiting.push((id, use_block));
            let (reason, dep) = eval_inst_uniformity(
                m,
                ua,
                policy,
                use_block,
                id,
                visiting,
                memo,
            );
            visiting.pop();

            // Non-uniformity is monotone and final; commit immediately.
            if reason.is_non_uniform() {
                memo.insert((id, use_block), reason);
                return (reason, None);
            }
            // Finalized iff no dependency on a strict ancestor (`d < my_pos`).
            match dep {
                None => {
                    memo.insert((id, use_block), reason);
                    (reason, None)
                }
                Some(d) if d >= my_pos => {
                    // This node IS the cycle root and every non-backedge input
                    // proved uniform; finalize it now.
                    memo.insert((id, use_block), reason);
                    (reason, None)
                }
                Some(d) => {
                    // Still depends on an unresolved ancestor cycle: DO NOT memoize!
                    (reason, Some(d))
                }
            }
        }
    }
}

fn eval_inst_uniformity(
    m: &Module,
    ua: &UniformAnalysis,
    policy: ProofPolicy,
    use_block: usize,
    id: u32,
    visiting: &mut Vec<(u32, usize)>,
    memo: &mut HashMap<(u32, usize), PcUniformReason>,
) -> (PcUniformReason, Option<usize>) {
    let level = ua.at(V::Inst(id), use_block);
    let op = &m.insts[id as usize].op;

    if level == Level::Divergent {
        if let Op::Phi(incoming) = op {
            let phi_block = ua.owner(id);
            let mut unique: Option<V> = None;
            let mut invalid = phi_block == usize::MAX;
            for &(val, pred) in incoming {
                if !ua.reached(val) && matches!(val, V::Inst(_)) {
                    continue;
                }
                if matches!(val, V::Const(ci) if matches!(m.consts[ci as usize].1, Const::Undef)) {
                    continue;
                }
                if ua.dominates(phi_block, pred) {
                    invalid = true;
                    break;
                }
                match unique {
                    None => unique = Some(val),
                    Some(prev) if prev == val => {}
                    Some(_) => {
                        invalid = true;
                        break;
                    }
                }
            }
            if !invalid
                && let Some(val) = unique
            {
                let dom_ok = match val {
                    V::Const(_) | V::Global(_) | V::Func(_) => true,
                    V::Inst(vid) => {
                        let def_block = ua.owner(vid);
                        def_block != usize::MAX
                            && def_block != phi_block
                            && ua.dominates(def_block, phi_block)
                    }
                };
                if dom_ok {
                    let (rv, dv) = eval_expr_uniformity(m, ua, policy, phi_block, val, visiting, memo);
                    if !rv.is_non_uniform() {
                        if use_block == phi_block {
                            return (PcUniformReason::WaveUniformExpr, dv);
                        }
                        let (ru, du) = eval_expr_uniformity(m, ua, policy, use_block, val, visiting, memo);
                        if !ru.is_non_uniform() {
                            return (PcUniformReason::WaveUniformExpr, merge_cycle_dep(dv, du));
                        }
                    }
                }
            }
            return (PcUniformReason::DivergentPhiOrSelect, None);
        }
        let reason = match op {
            Op::Phi(_) | Op::Select(..) => PcUniformReason::DivergentPhiOrSelect,
            Op::Load(_) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                PcUniformReason::MutableOrUavLoad
            }
            Op::Extract(a, _) | Op::Cast(_, a) => {
                let (ra, da) = eval_expr_uniformity(m, ua, policy, use_block, *a, visiting, memo);
                if !ra.is_non_uniform() && m.blocks[use_block].body.contains(&id) {
                    return (ra, da);
                }
                if ra.is_non_uniform() { ra } else { PcUniformReason::DivergentControlFlow }
            }
            Op::Bin(_, a, b, _) | Op::Cmp(_, a, b) => {
                let (ra, da) = eval_expr_uniformity(m, ua, policy, use_block, *a, visiting, memo);
                if ra.is_non_uniform() {
                    return (ra, None);
                }
                let (rb, db) = eval_expr_uniformity(m, ua, policy, use_block, *b, visiting, memo);
                if !rb.is_non_uniform() && m.blocks[use_block].body.contains(&id) {
                    return (PcUniformReason::WaveUniformExpr, merge_cycle_dep(da, db));
                }
                if rb.is_non_uniform() { rb } else { PcUniformReason::DivergentControlFlow }
            }
            Op::Call(f, args) => {
                let name = func_name(m, *f);
                if name.starts_with("dx.op.rawBufferLoad.") {
                    let alias = policy.writes.raw_or_atomic || policy.writes.typed_buffer;
                    if args.get(1).is_none_or(|&h| !is_proved_immutable_srv_handle(m, h, alias)) {
                        PcUniformReason::MutableOrUavLoad
                    } else {
                        PcUniformReason::DivergentLaneOrHitInput
                    }
                } else if name.starts_with("dx.op.bufferLoad.") {
                    let alias = policy.writes.raw_or_atomic || policy.writes.typed_buffer;
                    if args.get(1).is_none_or(|&h| !is_proved_immutable_srv_handle(m, h, alias)) {
                        PcUniformReason::MutableOrUavLoad
                    } else {
                        PcUniformReason::DivergentLaneOrHitInput
                    }
                } else if name.starts_with("dx.op.textureLoad.") {
                    if args.get(1).is_none_or(|&h| !is_proved_immutable_srv_handle(m, h, policy.writes.texture)) {
                        PcUniformReason::MutableOrUavLoad
                    } else {
                        PcUniformReason::DivergentLaneOrHitInput
                    }
                } else if is_divergent_intrinsic(name, m, args) {
                    PcUniformReason::DivergentLaneOrHitInput
                } else {
                    let mut dep = None;
                    for &arg in args.iter().skip(1) {
                        if matches!(arg, V::Const(ci) if matches!(m.consts[ci as usize].1, Const::Undef)) {
                            continue;
                        }
                        let (ra, da) = eval_expr_uniformity(
                            m,
                            ua,
                            policy,
                            use_block,
                            arg,
                            visiting,
                            memo,
                        );
                        if ra.is_non_uniform() {
                            return (ra, None);
                        }
                        dep = merge_cycle_dep(dep, da);
                    }
                    if m.blocks[use_block].body.contains(&id)
                        && (name.starts_with("dx.op.binary.")
                            || name.starts_with("dx.op.unaryBits.")
                            || name.starts_with("dx.op.tertiary."))
                    {
                        return (PcUniformReason::WaveUniformExpr, dep);
                    }
                    PcUniformReason::DivergentControlFlow
                }
            }
            _ => PcUniformReason::DivergentLaneOrHitInput,
        };
        return (reason, None);
    }

    // `UniformAnalysis` proved `at(id, use_block) <= Level::Wave`.
    // Now enforce strict PC provenance over the SSA DAG so no legacy CBV,
    // `undef`, mutable load, or unproved intrinsic slips through.
    match op {
        Op::Bin(_, a, b, _) | Op::Cmp(_, a, b) => {
            let (ra, da) = eval_expr_uniformity(m, ua, policy, use_block, *a, visiting, memo);
            if ra.is_non_uniform() {
                return (ra, None);
            }
            let (rb, db) = eval_expr_uniformity(m, ua, policy, use_block, *b, visiting, memo);
            if rb.is_non_uniform() {
                return (rb, None);
            }
            let dep = merge_cycle_dep(da, db);
            let reason = match (ra, rb) {
                (PcUniformReason::Constant, PcUniformReason::Constant) => PcUniformReason::Constant,
                (PcUniformReason::ImmutableRootCbv, _) | (_, PcUniformReason::ImmutableRootCbv) => {
                    PcUniformReason::ImmutableRootCbv
                }
                (PcUniformReason::ImmutableReadOnlyLoad, _)
                | (_, PcUniformReason::ImmutableReadOnlyLoad) => {
                    PcUniformReason::ImmutableReadOnlyLoad
                }
                _ => PcUniformReason::WaveUniformExpr,
            };
            (reason, dep)
        }
        Op::Cast(_, a) | Op::Extract(a, _) => {
            eval_expr_uniformity(m, ua, policy, use_block, *a, visiting, memo)
        }

        Op::Gep(_, base, indices) => {
            let (rb, mut dep) =
                eval_expr_uniformity(m, ua, policy, use_block, *base, visiting, memo);
            if rb.is_non_uniform() {
                return (rb, None);
            }
            for &idx in indices {
                let (ri, di) =
                    eval_expr_uniformity(m, ua, policy, use_block, idx, visiting, memo);
                if ri.is_non_uniform() {
                    return (ri, None);
                }
                dep = merge_cycle_dep(dep, di);
            }
            (PcUniformReason::WaveUniformExpr, dep)
        }
        Op::Select(cond, t, f) => {
            if t == f {
                return eval_expr_uniformity(m, ua, policy, use_block, *t, visiting, memo);
            }
            let (rc, dc) =
                eval_expr_uniformity(m, ua, policy, use_block, *cond, visiting, memo);
            if rc.is_non_uniform() {
                return (PcUniformReason::DivergentPhiOrSelect, None);
            }
            let (rt, dt) =
                eval_expr_uniformity(m, ua, policy, use_block, *t, visiting, memo);
            if rt.is_non_uniform() {
                return (rt, None);
            }
            let (rf, df) =
                eval_expr_uniformity(m, ua, policy, use_block, *f, visiting, memo);
            if rf.is_non_uniform() {
                return (rf, None);
            }
            (
                PcUniformReason::WaveUniformExpr,
                merge_cycle_dep(dc, merge_cycle_dep(dt, df)),
            )
        }
        Op::Phi(incoming) => {
            let mut dep = None;
            let mut defined = 0usize;
            for &(val, pred) in incoming {
                if !ua.reached(val) && matches!(val, V::Inst(_)) {
                    continue;
                }
                if matches!(val, V::Const(ci) if matches!(m.consts[ci as usize].1, Const::Undef)) {
                    continue;
                }
                defined += 1;
                let (rv, dv) =
                    eval_expr_uniformity(m, ua, policy, pred, val, visiting, memo);
                if rv.is_non_uniform() {
                    return (PcUniformReason::DivergentPhiOrSelect, None);
                }
                dep = merge_cycle_dep(dep, dv);
            }
            if defined == 0 {
                return (PcUniformReason::UndefOrUnknown, None);
            }
            (PcUniformReason::WaveUniformExpr, dep)
        }
        Op::Load(ptr) => {
            if !m.is_const_global_ptr(*ptr) {
                return (PcUniformReason::MutableOrUavLoad, None);
            }
            let (rp, dp) =
                eval_expr_uniformity(m, ua, policy, use_block, *ptr, visiting, memo);
            if rp.is_non_uniform() {
                (rp, None)
            } else {
                (PcUniformReason::ImmutableReadOnlyLoad, dp)
            }
        }
        Op::Call(f, args) => {
            let name = func_name(m, *f);
            if name.starts_with("dx.op.cbufferLoadLegacy.") || name.starts_with("dx.op.cbufferLoad.") {
                let Some(&handle) = args.get(1) else {
                    return (PcUniformReason::NonPcCbvProvenance, None);
                };
                if !is_immutable_pc_root_cbv(m, handle, policy.last_space0_cbv) {
                    return (PcUniformReason::NonPcCbvProvenance, None);
                }
                let mut dep = None;
                for &arg in args.iter().skip(2) {
                    let (ra, da) = eval_expr_uniformity(
                        m,
                        ua,
                        policy,
                        use_block,
                        arg,
                        visiting,
                        memo,
                    );
                    if ra.is_non_uniform() {
                        return (ra, None);
                    }
                    dep = merge_cycle_dep(dep, da);
                }
                return (PcUniformReason::ImmutableRootCbv, dep);
            }
            if name.starts_with("dx.op.rawBufferLoad.") {
                let Some(&handle) = args.get(1) else {
                    return (PcUniformReason::MutableOrUavLoad, None);
                };
                let alias = policy.writes.raw_or_atomic || policy.writes.typed_buffer;
                if !is_proved_immutable_srv_handle(m, handle, alias) {
                    return (PcUniformReason::MutableOrUavLoad, None);
                }
                // Check handle provenance & offset uniformity (skipping undef elem offset at args[3]).
                let (rh, mut dep) = eval_expr_uniformity(
                    m,
                    ua,
                    policy,
                    use_block,
                    handle,
                    visiting,
                    memo,
                );
                if rh.is_non_uniform() {
                    return (rh, None);
                }
                if let Some(&byte_off) = args.get(2) {
                    let (ro, doff) = eval_expr_uniformity(
                        m,
                        ua,
                        policy,
                        use_block,
                        byte_off,
                        visiting,
                        memo,
                    );
                    if ro.is_non_uniform() {
                        return (ro, None);
                    }
                    dep = merge_cycle_dep(dep, doff);
                }
                return (PcUniformReason::ImmutableReadOnlyLoad, dep);
            }
            if name.starts_with("dx.op.bufferLoad.") || name.starts_with("dx.op.textureLoad.") {
                let Some(&handle) = args.get(1) else {
                    return (PcUniformReason::MutableOrUavLoad, None);
                };
                let alias = if name.starts_with("dx.op.bufferLoad.") {
                    policy.writes.raw_or_atomic || policy.writes.typed_buffer
                } else {
                    policy.writes.texture
                };
                if !is_proved_immutable_srv_handle(m, handle, alias) {
                    return (PcUniformReason::MutableOrUavLoad, None);
                }
                let mut dep = None;
                for &arg in args.iter().skip(1) {
                    if matches!(arg, V::Const(ci) if matches!(m.consts[ci as usize].1, Const::Undef)) {
                        continue;
                    }
                    let (ra, da) = eval_expr_uniformity(
                        m,
                        ua,
                        policy,
                        use_block,
                        arg,
                        visiting,
                        memo,
                    );
                    if ra.is_non_uniform() {
                        return (ra, None);
                    }
                    dep = merge_cycle_dep(dep, da);
                }
                return (PcUniformReason::ImmutableReadOnlyLoad, dep);
            }
            if name.starts_with("dx.op.waveReadLaneAt.") {
                if let Some(&lane) = args.get(2) {
                    let (rl, dl) = eval_expr_uniformity(m, ua, policy, use_block, lane, visiting, memo);
                    if !rl.is_non_uniform() {
                        return (PcUniformReason::WaveUniformExpr, dl);
                    }
                }
                if let Some(&val) = args.get(1) {
                    let (rv, dv) = eval_expr_uniformity(m, ua, policy, use_block, val, visiting, memo);
                    if !rv.is_non_uniform() {
                        return (PcUniformReason::WaveUniformExpr, dv);
                    }
                }
                return (PcUniformReason::DivergentLaneOrHitInput, None);
            }
            if name.starts_with("dx.op.waveReadLaneFirst.")
                || name.starts_with("dx.op.waveActiveOp.")
                || name.starts_with("dx.op.waveActiveBit.")
                || name.starts_with("dx.op.waveActiveAllEqual.")
                || matches!(
                    name,
                    "dx.op.waveActiveBallot"
                        | "dx.op.waveAnyTrue"
                        | "dx.op.waveAllTrue"
                        | "dx.op.groupId.i32"
                        | "dx.op.waveGetLaneCount"
                )
            {
                return (PcUniformReason::WaveUniformExpr, None);
            }
            if name == "dx.op.createHandleFromHeap" {
                let Some(&idx) = args.get(1) else {
                    return (PcUniformReason::UndefOrUnknown, None);
                };
                return eval_expr_uniformity(m, ua, policy, use_block, idx, visiting, memo);
            }
            if name == "dx.op.annotateHandle" {
                let Some(&inner) = args.get(1) else {
                    return (PcUniformReason::UndefOrUnknown, None);
                };
                return eval_expr_uniformity(m, ua, policy, use_block, inner, visiting, memo);
            }
            if name == "dx.op.createHandleFromBinding" {
                return (PcUniformReason::Constant, None);
            }
            if is_divergent_intrinsic(name, m, args) {
                return (PcUniformReason::DivergentLaneOrHitInput, None);
            }
            // Pure ALU / math / UMin clamp / getDimensions / etc.
            let mut primary = PcUniformReason::WaveUniformExpr;
            let mut dep = None;
            for &arg in args.iter().skip(1) {
                if matches!(arg, V::Const(ci) if matches!(m.consts[ci as usize].1, Const::Undef)) {
                    continue;
                }
                let (ra, da) = eval_expr_uniformity(
                    m,
                    ua,
                    policy,
                    use_block,
                    arg,
                    visiting,
                    memo,
                );
                if ra.is_non_uniform() {
                    return (ra, None);
                }
                dep = merge_cycle_dep(dep, da);
                if matches!(
                    ra,
                    PcUniformReason::ImmutableReadOnlyLoad | PcUniformReason::ImmutableRootCbv
                ) {
                    primary = ra;
                }
            }
            (primary, dep)
        }
        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => {
            (PcUniformReason::MutableOrUavLoad, None)
        }
    }
}

/// Inspects how handle `handle_inst` (and any `annotateHandle` wrapper) is used
/// to classify UAV / size-probe (`getDimensions`) / atomic uses independently.
fn classify_handle_uses(m: &Module, handle_inst: u32) -> (bool, bool, bool) {
    let mut is_uav = false;
    let mut is_size_probe = false;
    let mut is_atomic = false;

    let mut derived = vec![V::Inst(handle_inst)];
    for (idx, inst) in m.insts.iter().enumerate() {
        if let Op::Call(f, args) = &inst.op
            && func_name(m, *f) == "dx.op.annotateHandle"
            && args.get(1) == Some(&V::Inst(handle_inst))
        {
            if let Some(&V::Const(props_id)) = args.get(2)
                && let Const::Aggregate(fields) = &m.consts[props_id as usize].1
                && let Some(&first_id) = fields.first()
                && let Const::Int(props0) = m.consts[first_id as usize].1
                && ((props0 as u32) & 0x1000) != 0
            {
                is_uav = true;
            }
            derived.push(V::Inst(idx as u32));
        }
    }

    for inst in &m.insts {
        if let Op::Call(f, args) = &inst.op {
            let uses_h = args.iter().any(|a| derived.contains(a));
            if !uses_h {
                continue;
            }
            let name = func_name(m, *f);
            if name.starts_with("dx.op.getDimensions") {
                is_size_probe = true;
            } else if name.starts_with("dx.op.atomic") || name.starts_with("dx.op.bufferUpdateCounter") {
                is_atomic = true;
            }
        }
    }

    (is_uav, is_size_probe, is_atomic)
}

/// Audits and rewrites the `nonUniform` boolean operand (`args[3]`) of EVERY
/// `dx.op.createHandleFromHeap` instruction in `m` according to final-expression
/// PC uniformity analysis (`Scope::pc_bindless()`).
///
/// Must be run AFTER rematerialization and CFG rewrites (including `optimise`
/// and `rect_vs` expansion) so every final heap handle (SRV, UAV, Sampler,
/// size probe, atomic) carries the exact proven `nonUniform` flag.
/// Evaluates whether value `v` used in `use_block` satisfies strict PC
/// uniformity & raw-SRV immutability provenance (`!reason.is_non_uniform()`).
///
/// Used by optimizer passes (e.g., Blackwell UR `WaveReadLaneFirst` promotion)
/// in PC mode so unproved raw-SRV loads in UAV-writing shaders are NEVER
/// speculatively broadcast into wave-uniform values before `pc_uniform` runs.
pub(in crate::emit) fn is_pc_uniform_value(
    m: &Module,
    ua: &UniformAnalysis,
    _module_has_writes: bool,
    use_block: usize,
    v: V,
) -> bool {
    let writes = ua.write_classes();
    let mut visiting = Vec::new();
    let mut memo = HashMap::default();
    let (reason, _) = eval_expr_uniformity(
        m,
        ua,
        ProofPolicy::strict(writes),
        use_block,
        v,
        &mut visiting,
        &mut memo,
    );
    !reason.is_non_uniform()
}

pub(crate) fn rewrite_heap_handle_uniformity(m: &mut Module) -> PcUniformityReport {
    let ua = m.uniform_analysis(Scope::pc_bindless());
    let reached = m.reached();
    let policy = ProofPolicy::strict(ua.write_classes());

    let mut decisions: Vec<(usize, u32, bool, PcUniformReason, bool)> = Vec::new();
    let mut visiting = Vec::new();
    let mut memo = HashMap::default();

    for (b, blk) in m.blocks.iter().enumerate() {
        if !reached[b] {
            continue;
        }
        for &inst_id in &blk.body {
            let Op::Call(f, args) = &m.insts[inst_id as usize].op else {
                continue;
            };
            if func_name(m, *f) != "dx.op.createHandleFromHeap" || args.len() < 4 {
                continue;
            }
            let index = args[1];
            let is_sampler = m.int_k(args[2]).is_some_and(|(_, k)| k != 0);
            let (reason, _) = eval_expr_uniformity(m, &ua, policy, b, index, &mut visiting, &mut memo);
            let non_uniform = reason.is_non_uniform();
            decisions.push((b, inst_id, is_sampler, reason, non_uniform));
        }
    }

    drop(ua);

    let mut report = PcUniformityReport::default();
    for (block, inst_id, is_sampler, reason, non_uniform) in decisions {
        let (is_uav, is_size_probe, is_atomic) = classify_handle_uses(m, inst_id);
        let flag_v = m.bool(non_uniform);
        if let Op::Call(_, args) = &mut m.insts[inst_id as usize].op {
            args[3] = flag_v;
        }
        if non_uniform {
            report.non_uniform_count += 1;
        } else {
            report.uniform_count += 1;
        }
        report.sites.push(PcHeapHandleSite {
            inst: inst_id,
            block,
            is_sampler,
            is_uav,
            is_size_probe,
            is_atomic,
            non_uniform,
            reason,
        });
    }

    report
}


/// Scans the final post-optimization DXIL module for all actually emitted
/// PC access flags (fixed globals `995_903..=995_906`, diagnostic UAVs
/// `999_996..=999_997`, live UAV writes/stores/atomics, RayQuery/RTAS ops,
/// and NVAPI op98 marker).
pub(crate) fn scan_emitted_pc_access_flags(m: &Module, nvapi_used: bool) -> PcAccessFlags {
    let reached = m.reached();
    let mut flags = if nvapi_used {
        PcAccessFlags::USES_NVAPI_OP98
    } else {
        PcAccessFlags::NONE
    };

    for (b, blk) in m.blocks.iter().enumerate() {
        if !reached[b] {
            continue;
        }
        for &inst_id in &blk.body {
            match &m.insts[inst_id as usize].op {
                Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                    flags = flags.union(PcAccessFlags::WRITES_UAV);
                }
                Op::Call(f, args) => {
                    let name = func_name(m, *f);
                    if name == "dx.op.createHandleFromHeap" && args.len() >= 3 {
                        let is_sampler = m.int_k(args[2]).is_some_and(|(_, k)| k != 0);
                        if !is_sampler && let Some((_, slot_k)) = m.int_k(args[1]) {
                            match slot_k as u32 {
                                PC_SLOT_GLOBAL_STRIDE_SRV => {
                                    flags = flags.union(PcAccessFlags::USES_SIDE_STRIDE);
                                }
                                PC_SLOT_GLOBAL_SHIFT_SRV => {
                                    flags = flags.union(PcAccessFlags::USES_SIDE_SHIFT);
                                }
                                PC_SLOT_GLOBAL_DIRECTORY_SRV => {
                                    flags = flags.union(PcAccessFlags::USES_SIDE_DIRECTORY);
                                }
                                PC_SLOT_GLOBAL_FAULT_UAV => {
                                    flags = flags
                                        .union(PcAccessFlags::USES_FAULT_UAV)
                                        .union(PcAccessFlags::WRITES_UAV);
                                }
                                PC_SLOT_LOOP_REPORT_UAV => {
                                    flags = flags
                                        .union(PcAccessFlags::USES_LOOP_REPORT)
                                        .union(PcAccessFlags::WRITES_UAV);
                                }
                                PC_SLOT_MESH_REPORT_UAV => {
                                    flags = flags
                                        .union(PcAccessFlags::USES_MESH_REPORT)
                                        .union(PcAccessFlags::WRITES_UAV);
                                }
                                _ => {}
                            }
                        }
                    } else if let Some(short) = name.strip_prefix("dx.op.") {
                        let family = short.split('.').next().unwrap_or(short);
                        if matches!(
                            family,
                            "rawBufferStore"
                                | "bufferStore"
                                | "textureStore"
                                | "atomicBinOp"
                                | "atomicCompareExchange"
                                | "bufferUpdateCounter"
                        ) {
                            flags = flags.union(PcAccessFlags::WRITES_UAV);
                        } else if matches!(family, "traceRayInline" | "allocateRayQuery")
                            || family.starts_with("rayQuery_")
                        {
                            flags = flags
                                .union(PcAccessFlags::USES_RTAS)
                                .union(PcAccessFlags::READS_RAYQUERY);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    flags
}

/// Golden DXIL uniformity test scenarios exercising every rule in Phase 2 §2.2.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcGoldenUniformityCase {
    /// Compile-time constant SRV & Sampler heap IDs -> both `nonUniform = false`.
    ConstantSrvAndSampler,
    /// Literal `b4 space0` inline root constants -> SRV, UAV, and Sampler all `nonUniform = false`.
    InlineB4RootConstants,
    /// Wave-uniform `b5 space0` pass ID block load -> SRV, Sampler, `getDimensions` size-probe, and atomic all `nonUniform = false`.
    PassBlockB5UniformAllKinds,
    MeshRecordB5,
    MeshRecordInlineCbv,
    /// Wave-uniform immutable read-only SRV material buffer load -> SRV & Sampler both `nonUniform = false`.
    ImmutableMaterialSrvUniform,
    /// Uniform PHI + uniform Select over `b4`/`b5` -> `nonUniform = false`.
    UniformPhiAndSelect,
    /// Lane-derived (`flattenedThreadIdInGroup`) SRV & Sampler -> both `nonUniform = true`.
    DivergentLaneIdSrvAndSampler,
    /// Hit/primitive/instance-derived (`rayQuery_StateScalar` / `loadInput`) SRV & Sampler -> both `nonUniform = true`.
    DivergentRayHitAndInput,
    /// Divergent PHI & divergent Select (both SRV and Sampler) -> all `nonUniform = true`.
    DivergentPhiAndSelect,
    /// Mutable UAV buffer load feeding heap index -> `nonUniform = true`.
    MutableUavLoadIndex,
    /// Legacy `t252 space1` slot-table load (legacy exception removed!) -> `nonUniform = true`.
    LegacySlotTableExceptionRemoved,
    /// `undef` heap index -> `nonUniform = true`.
    UndefIndex,
    /// P1-1 regression: loop PHI whose entry edge is divergent and whose backedge
    /// node is referenced by a second handle -> BOTH handles must emit `nonUniform = true`
    /// with zero provisional backedge memo pollution.
    DivergentLoopPhiBackedge,
    /// P1-2 regression: UAV-writing shader loading a handle from an unproved raw SRV
    /// (not a fixed immutable global table) -> must conservatively emit `nonUniform = true`.
    UavWriterUnprovedRawSrv,
    /// P1-2 regression: high-pressure UAV-writing compute shader run under aggressive
    /// Blackwell UR promotion (`f32-ur-aggr`) loading a heap handle from an unproved
    /// raw SRV across blocks -> UR promotion MUST NOT broadcast it with `WaveReadLaneFirst`
    /// and the target handle MUST stay `nonUniform = true`, while a fixed immutable
    /// global SRV (`995_904`) load in the same shader stays `nonUniform = false`.
    BlackwellUrPromotionUavWriterRawSrv,
    BarrierUndefPhiUniform,
    NonDominatingUndefPhi,
    DivergentLoopUndefPhi,
    PromotedB8AndTextureUavWriterRawSrv,
    TypedBufferUavWriterBlocksRawAndTypedSrv,
    TextureUavWriterBlocksTextureSrv,
}

/// Builds a minimal valid SM 6.6 PC compute/pixel shader exercising `case`,
/// runs [`rewrite_heap_handle_uniformity`], and returns `(dxil_bytes, report)`.
#[doc(hidden)]
pub fn build_golden_uniformity_fixture(case: PcGoldenUniformityCase) -> (Vec<u8>, PcUniformityReport) {
    use super::bitcode::{Attr, Bin, Cast, Term, pred};
    use super::shader::Shader;

    let is_pixel = matches!(
        case,
        PcGoldenUniformityCase::DivergentRayHitAndInput
            | PcGoldenUniformityCase::ImmutableMaterialSrvUniform
    );
    let mut s = Shader::new_pc(is_pixel);
    if !is_pixel {
        s.threads = Some([32, 1, 1]);
    } else {
        s.inputs.push(super::container::SigElement {
            name: "TEXCOORD".to_owned(),
            index: 0,
            kind: 0,
            comp: 5,
            interp: 1,
            row: Some(0),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        });
        s.outputs.push(super::container::SigElement {
            name: "SV_Target".to_owned(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xf,
            half: false,
        });
    }

    let b = s.entry;
    let i32t = s.t.i32;
    let f32t = s.t.f32;
    let zero = s.m.i32(0);
    let one = s.m.i32(1);
    let undef_i32 = s.m.undef(i32t);
    let align4 = s.m.i32(4);
    let mask1 = s.m.i8(1);

    let emit_raw_read = |s: &mut Shader, blk: usize, h: V| -> V {
        let r = s.op(
            blk,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[h, zero, undef_i32, mask1, align4],
        );
        s.m.extract(blk, r, 0)
    };
    let emit_sample_tex2d = |s: &mut Shader, blk: usize, tex_h: V, samp_h: V| -> V {
        let fzero = s.m.f32(0);
        let fu = s.m.undef(f32t);
        let r = s.op(
            blk,
            "sampleLevel.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            62,
            &[tex_h, samp_h, fzero, fzero, fu, fu, zero, zero, undef_i32, fzero],
        );
        s.m.extract(blk, r, 0)
    };
    let emit_sink = |s: &mut Shader, blk: usize, val_f32: V| {
        if s.pixel {
            for col in 0..4u8 {
                let args = [zero, zero, s.m.i8(col), val_f32];
                s.op(blk, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
            }
        } else {
            let out_uav = s.pc_global_raw_handle(blk, 999_996, true);
            let bits = s.m.cast(blk, Cast::Bitcast, val_f32, i32t);
            let void = s.t.void;
            s.op(
                blk,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void,
                140,
                &[out_uav, zero, undef_i32, bits, undef_i32, undef_i32, undef_i32, mask1, align4],
            );
        }
    };

    // Start every handle with the OPPOSITE `nonuniform` guess so the test proves
    // `rewrite_heap_handle_uniformity` actively computes and rewrites `args[3]`!
    match case {
        PcGoldenUniformityCase::ConstantSrvAndSampler => {
            let tex_id = s.m.i32(607_810);
            let samp_id = s.m.i32(260);
            let tex_h = s.heap_handle_clamped(b, tex_id, false, true, (2, 0x409), None);
            let samp_h = s.heap_handle_clamped(b, samp_id, true, true, (14, 0), None);
            let v = emit_sample_tex2d(&mut s, b, tex_h, samp_h);
            emit_sink(&mut s, b, v);
            s.m.terminate(b, Term::Ret);
        }
        PcGoldenUniformityCase::InlineB4RootConstants => {
            let b4 = s.pc_cbv_handle(4, 48);
            let row0 = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[b4, zero]);
            let srv_id = s.m.extract(b, row0, 0);
            let uav_id = s.m.extract(b, row0, 1);
            let samp_id = s.m.extract(b, row0, 2);
            let tex_h = s.heap_handle_clamped(b, srv_id, false, true, (2, 0x409), Some(999_999));
            let samp_h = s.heap_handle_clamped(b, samp_id, true, true, (14, 0), Some(2047));
            let uav_h = s.heap_handle_clamped(b, uav_id, false, true, (11 | 0x1000, 0), Some(999_999));
            let v = emit_sample_tex2d(&mut s, b, tex_h, samp_h);
            let bits = s.m.cast(b, Cast::Bitcast, v, i32t);
            let void = s.t.void;
            s.op(
                b,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void,
                140,
                &[uav_h, zero, undef_i32, bits, undef_i32, undef_i32, undef_i32, mask1, align4],
            );
            s.m.terminate(b, Term::Ret);
        }
        PcGoldenUniformityCase::MeshRecordB5 => {
            let tex_id = s.pc_id_dword(5, 8, 240);
            let samp_id = s.pc_id_dword(5, 9, 240);
            let tex_h = s.heap_handle_clamped(b, tex_id, false, true, (2, 0x409), Some(999_999));
            let samp_h = s.heap_handle_clamped(b, samp_id, true, true, (14, 0), Some(2047));
            let v = emit_sample_tex2d(&mut s, b, tex_h, samp_h);
            emit_sink(&mut s, b, v);
            s.m.terminate(b, Term::Ret);
        }
        PcGoldenUniformityCase::MeshRecordInlineCbv => {
            let samp_id = s.pc_id_dword(5, 9, 304);
            let body = s.m.new_block();
            s.m.terminate(b, Term::Br(body));
            let b5 = s.pc_cbv_handle(5, 304);
            let at = s.m.i32(17);
            let row = s.op(body, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[b5, at]);
            let tex_id = s.m.extract(body, row, 1);
            let scale = s.m.extract(body, row, 2);
            let scale = s.m.cast(body, Cast::Bitcast, scale, f32t);
            let tex_h = s.heap_handle_clamped(body, tex_id, false, true, (2, 0x409), Some(999_999));
            let samp_h = s.heap_handle_clamped(body, samp_id, true, true, (14, 0), Some(2047));
            let v = emit_sample_tex2d(&mut s, body, tex_h, samp_h);
            let v = s.m.bin(body, Bin::Add, v, scale);
            emit_sink(&mut s, body, v);
            s.m.terminate(body, Term::Ret);
        }
        PcGoldenUniformityCase::PassBlockB5UniformAllKinds => {
            let b5 = s.pc_cbv_handle(5, 64);
            let row0 = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[b5, zero]);
            let tex_id = s.m.extract(b, row0, 0);
            let samp_id = s.m.extract(b, row0, 1);
            let size_id = s.m.extract(b, row0, 2);
            let atom_id = s.m.extract(b, row0, 3);
            let tex_h = s.heap_handle_clamped(b, tex_id, false, true, (2, 0x409), Some(999_999));
            let samp_h = s.heap_handle_clamped(b, samp_id, true, true, (14, 0), Some(2047));
            let size_h = s.heap_handle_clamped(b, size_id, false, true, (2, 0x409), Some(999_999));
            let atom_h = s.heap_handle_clamped(b, atom_id, false, true, (11 | 0x1000, 0), Some(999_999));
            let dims = s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
            let d = s.op(b, "getDimensions", Attr::ReadOnly, dims, 72, &[size_h, zero]);
            let w = s.m.extract(b, d, 0);
            let _old = s.op(b, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[atom_h, zero, zero, undef_i32, undef_i32, w]);
            let v = emit_sample_tex2d(&mut s, b, tex_h, samp_h);
            emit_sink(&mut s, b, v);
            s.m.terminate(b, Term::Ret);
        }
        PcGoldenUniformityCase::ImmutableMaterialSrvUniform => {
            let b5 = s.pc_cbv_handle(5, 64);
            let row0 = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[b5, zero]);
            let mat_buf_id = s.m.extract(b, row0, 0);
            let mat_h = s.heap_handle_clamped(b, mat_buf_id, false, true, (11, 0), Some(999_999));
            let res_ret_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
            let mask3 = s.m.i8(3);
            let loaded = s.op(
                b,
                "rawBufferLoad.i32",
                Attr::ReadOnly,
                res_ret_i32,
                139,
                &[mat_h, zero, undef_i32, mask3, align4],
            );
            let tex_id = s.m.extract(b, loaded, 0);
            let samp_id = s.m.extract(b, loaded, 1);
            let tex_h = s.heap_handle_clamped(b, tex_id, false, true, (2, 0x409), Some(999_999));
            let samp_h = s.heap_handle_clamped(b, samp_id, true, true, (14, 0), Some(2047));
            let v = emit_sample_tex2d(&mut s, b, tex_h, samp_h);
            emit_sink(&mut s, b, v);
            s.m.terminate(b, Term::Ret);
        }
        PcGoldenUniformityCase::UniformPhiAndSelect => {
            let b4 = s.pc_cbv_handle(4, 48);
            let row0 = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[b4, zero]);
            let id_a = s.m.extract(b, row0, 0);
            let id_b = s.m.extract(b, row0, 1);
            let flag = s.m.extract(b, row0, 2);
            let cond = s.m.cmp(b, pred::NE, flag, zero);
            let sel_id = s.m.select(b, cond, id_a, id_b);
            let left = s.m.new_block();
            let right = s.m.new_block();
            let join = s.m.new_block();
            s.m.terminate(b, Term::CondBr(cond, left, right));
            s.m.terminate(left, Term::Br(join));
            s.m.terminate(right, Term::Br(join));
            let phi_id = s.m.phi(join, i32t);
            s.m.set_phi(phi_id, vec![(id_a, left), (sel_id, right)]);
            let h = s.heap_handle_clamped(join, phi_id, false, true, (11, 0), Some(999_999));
            let v = emit_raw_read(&mut s, join, h);
            emit_sink(&mut s, join, v);
            s.m.terminate(join, Term::Ret);
        }
        PcGoldenUniformityCase::DivergentLaneIdSrvAndSampler => {
            let lane = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
            let base = s.m.i32(607_808);
            let tex_id = s.m.bin(b, Bin::Add, base, lane);
            let samp_base = s.m.i32(256);
            let samp_id = s.m.bin(b, Bin::Add, samp_base, lane);
            let tex_h = s.heap_handle_clamped(b, tex_id, false, false, (2, 0x409), Some(999_999));
            let samp_h = s.heap_handle_clamped(b, samp_id, true, false, (14, 0), Some(2047));
            let v = emit_sample_tex2d(&mut s, b, tex_h, samp_h);
            emit_sink(&mut s, b, v);
            s.m.terminate(b, Term::Ret);
        }
        PcGoldenUniformityCase::DivergentRayHitAndInput => {
            let col0 = s.m.i8(0);
            let hit_mat = s.op(
                b,
                "loadInput.i32",
                Attr::ReadNone,
                i32t,
                4,
                &[zero, zero, col0, undef_i32],
            );
            let k256 = s.m.i32(256);
            let samp_off = s.m.bin(b, Bin::Add, hit_mat, k256);
            let tex_h = s.heap_handle_clamped(b, hit_mat, false, false, (2, 0x409), Some(999_999));
            let samp_h = s.heap_handle_clamped(b, samp_off, true, false, (14, 0), Some(2047));
            let v = emit_sample_tex2d(&mut s, b, tex_h, samp_h);
            emit_sink(&mut s, b, v);
            s.m.terminate(b, Term::Ret);
        }
        PcGoldenUniformityCase::DivergentPhiAndSelect => {
            let lane = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
            let bit0 = s.m.bin(b, Bin::And, lane, one);
            let cond = s.m.cmp(b, pred::NE, bit0, zero);
            let id_a = s.m.i32(607_808);
            let id_b = s.m.i32(607_809);
            let k256 = s.m.i32(256);
            let k257 = s.m.i32(257);
            let sel_samp = s.m.select(b, cond, k256, k257);
            let left = s.m.new_block();
            let right = s.m.new_block();
            let join = s.m.new_block();
            s.m.terminate(b, Term::CondBr(cond, left, right));
            s.m.terminate(left, Term::Br(join));
            s.m.terminate(right, Term::Br(join));
            let phi_tex = s.m.phi(join, i32t);
            s.m.set_phi(phi_tex, vec![(id_a, left), (id_b, right)]);
            let tex_h = s.heap_handle_clamped(join, phi_tex, false, false, (2, 0x409), Some(999_999));
            let samp_h = s.heap_handle_clamped(join, sel_samp, true, false, (14, 0), Some(2047));
            let v = emit_sample_tex2d(&mut s, join, tex_h, samp_h);
            emit_sink(&mut s, join, v);
            s.m.terminate(join, Term::Ret);
        }
        PcGoldenUniformityCase::MutableUavLoadIndex => {
            let uav_id = s.m.i32(607_820);
            let uav_h = s.heap_handle_clamped(b, uav_id, false, false, (11 | 0x1000, 0), None);
            let res_ret_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
            let loaded = s.op(
                b,
                "rawBufferLoad.i32",
                Attr::ReadOnly,
                res_ret_i32,
                139,
                &[uav_h, zero, undef_i32, mask1, align4],
            );
            let dyn_id = s.m.extract(b, loaded, 0);
            let target_h = s.heap_handle_clamped(b, dyn_id, false, false, (11, 0), Some(999_999));
            let v = emit_raw_read(&mut s, b, target_h);
            emit_sink(&mut s, b, v);
            s.m.terminate(b, Term::Ret);
        }
        PcGoldenUniformityCase::LegacySlotTableExceptionRemoved => {
            // Manually construct a legacy `b0 space2` CBV (non-PC provenance!) feeding a heap index.
            let r = s.m.i32(0);
            let bind = [r, r, s.m.i32(2), s.m.i8(2)];
            let bind = s.m.aggregate(s.t.bind, &bind);
            let no = s.m.bool(false);
            let raw = s.op(
                b,
                "createHandleFromBinding",
                Attr::ReadNone,
                s.t.handle,
                217,
                &[bind, r, no],
            );
            let legacy_cbv = s.annotate(b, raw, 13, 256);
            let row0 = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[legacy_cbv, zero]);
            let idx = s.m.extract(b, row0, 0);
            let h = s.heap_handle_clamped(b, idx, false, false, (11, 0), Some(999_999));
            let v = emit_raw_read(&mut s, b, h);
            emit_sink(&mut s, b, v);
            s.m.terminate(b, Term::Ret);
        }
        PcGoldenUniformityCase::UndefIndex => {
            let h = s.heap_handle_clamped(b, undef_i32, false, false, (11, 0), None);
            let v = emit_raw_read(&mut s, b, h);
            emit_sink(&mut s, b, v);
            s.m.terminate(b, Term::Ret);
        }
        PcGoldenUniformityCase::DivergentLoopPhiBackedge => {
            // Entry edge uses legacy/non-PC CBV (UniformAnalysis treats it as wave-uniform,
            // so only our strict PC provenance rejects it on the entry edge!). Backedge
            // comes FIRST in the PHI incoming list so any provisional memo pollution of
            // `next = phi + 1` before rejecting `entry_idx` would falsely mark the second
            // handle (`next`) as uniform!
            let r = s.m.i32(0);
            let bind = [r, r, s.m.i32(2), s.m.i8(2)];
            let bind = s.m.aggregate(s.t.bind, &bind);
            let no = s.m.bool(false);
            let raw = s.op(
                b,
                "createHandleFromBinding",
                Attr::ReadNone,
                s.t.handle,
                217,
                &[bind, r, no],
            );
            let legacy_cbv = s.annotate(b, raw, 13, 256);
            let row0 = s.op(
                b,
                "cbufferLoadLegacy.i32",
                Attr::ReadOnly,
                s.t.cbuf_ret,
                59,
                &[legacy_cbv, zero],
            );
            let entry_idx = s.m.extract(b, row0, 0);

            let b4 = s.pc_cbv_handle(4, 48);
            let r4 = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[b4, zero]);
            let trip_limit = s.m.extract(b, r4, 0);

            let header = s.m.new_block();
            let exit = s.m.new_block();
            s.m.terminate(b, Term::Br(header));

            let phi_idx = s.m.phi(header, i32t);
            let phi_cnt = s.m.phi(header, i32t);
            let next_idx = s.m.bin(header, Bin::Add, phi_idx, one);
            let next_cnt = s.m.bin(header, Bin::Add, phi_cnt, one);
            // Put backedge FIRST so the evaluator visits `next_idx` before `entry_idx`!
            s.m.set_phi(phi_idx, vec![(next_idx, header), (entry_idx, b)]);
            s.m.set_phi(phi_cnt, vec![(next_cnt, header), (zero, b)]);

            // Handle 1 uses `phi_idx`; Handle 2 uses `next_idx` (the backedge node!).
            let h1 = s.heap_handle_clamped(header, phi_idx, false, false, (11, 0), Some(999_999));
            let h2 = s.heap_handle_clamped(header, next_idx, false, false, (11, 0), Some(999_999));
            let v1 = emit_raw_read(&mut s, header, h1);
            let v2 = emit_raw_read(&mut s, header, h2);
            let sum = s.m.bin(header, Bin::Add, v1, v2);
            let keep = s.m.cmp(header, pred::IULT, next_cnt, trip_limit);
            s.m.terminate(header, Term::CondBr(keep, header, exit));

            emit_sink(&mut s, exit, sum);
            s.m.terminate(exit, Term::Ret);
        }
        PcGoldenUniformityCase::UavWriterUnprovedRawSrv => {
            // Compute shader that writes a UAV (via emit_sink -> 999_996 UAV store) AND
            // loads a heap ID from an arbitrary raw SRV (not a fixed immutable global table).
            let b5 = s.pc_cbv_handle(5, 64);
            let row0 = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[b5, zero]);
            let srv_id = s.m.extract(b, row0, 0);
            let srv_h = s.heap_handle_clamped(b, srv_id, false, true, (11, 0), Some(999_999));
            let res_ret_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
            let loaded = s.op(
                b,
                "rawBufferLoad.i32",
                Attr::ReadOnly,
                res_ret_i32,
                139,
                &[srv_h, zero, undef_i32, mask1, align4],
            );
            let loaded_id = s.m.extract(b, loaded, 0);
            let target_h = s.heap_handle_clamped(b, loaded_id, false, false, (11, 0), Some(999_999));
            let v = emit_raw_read(&mut s, b, target_h);
            emit_sink(&mut s, b, v);
            s.m.terminate(b, Term::Ret);
        }
        PcGoldenUniformityCase::BlackwellUrPromotionUavWriterRawSrv => {
            // Build a high-pressure multi-block compute shader (peak >= 96 GPRs) with:
            // 1. An unproved raw-SRV load (`srv_h` from `b5`) whose extracted value crosses
            //    blocks AND feeds both divergent ALU and a `createHandleFromHeap` index.
            // 2. A proven fixed-immutable global SRV (`995_904`) load crossing blocks and
            //    feeding a second `createHandleFromHeap` index.
            // 3. A UAV store sink (so `module_has_writes == true`).
            let b5 = s.pc_cbv_handle(5, 1024);
            let row0 = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[b5, zero]);
            let srv_id = s.m.extract(b, row0, 0);
            let srv_h = s.heap_handle_clamped(b, srv_id, false, true, (11, 0), Some(999_999));
            let res_ret_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
            let unproved_load = s.op(
                b,
                "rawBufferLoad.i32",
                Attr::ReadOnly,
                res_ret_i32,
                139,
                &[srv_h, zero, undef_i32, mask1, align4],
            );
            let unproved_id = s.m.extract(b, unproved_load, 0);

            // Fixed immutable global SRV (`995_904`) load in the same UAV-writing shader.
            let global_slot = s.m.i32(PC_SLOT_GLOBAL_SHIFT_SRV);
            let global_h = s.heap_handle_clamped(b, global_slot, false, true, (11, 0), None);
            let proved_load = s.op(
                b,
                "rawBufferLoad.i32",
                Attr::ReadOnly,
                res_ret_i32,
                139,
                &[global_h, zero, undef_i32, mask1, align4],
            );
            let proved_id = s.m.extract(b, proved_load, 0);

            // Divergent thread ID + 96 distinct live values crossing into block `b2`
            // so `Pressure::new` exceeds Blackwell's UR peak threshold (`>= 64` / `>= 80`).
            let tid = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
            let mut live_vals = Vec::with_capacity(96);
            for row_idx in 1..=24u32 {
                let ri = s.m.i32(row_idx);
                let row = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[b5, ri]);
                for comp in 0..4u32 {
                    let c = s.m.extract(b, row, comp);
                    let mix = s.m.bin(b, Bin::Xor, c, tid);
                    live_vals.push(mix);
                }
            }

            let b2 = s.m.new_block();
            let b3 = s.m.new_block();
            let cond = s.m.cmp(b, pred::NE, tid, zero);
            s.m.terminate(b, Term::CondBr(cond, b2, b3));

            // Cross-block + divergent uses of BOTH `unproved_id` and `proved_id`.
            let unproved_h = s.heap_handle_clamped(b2, unproved_id, false, false, (11, 0), Some(999_999));
            let proved_h = s.heap_handle_clamped(b2, proved_id, false, false, (11, 0), Some(999_999));
            let v_unproved_f = emit_raw_read(&mut s, b2, unproved_h);
            let v_proved_f = emit_raw_read(&mut s, b2, proved_h);
            let v_unproved = s.m.cast(b2, Cast::Bitcast, v_unproved_f, i32t);
            let v_proved = s.m.cast(b2, Cast::Bitcast, v_proved_f, i32t);
            let div_use_u = s.m.bin(b2, Bin::Add, unproved_id, tid);
            let div_use_p = s.m.bin(b2, Bin::Add, proved_id, tid);
            let mut acc = s.m.bin(b2, Bin::Add, v_unproved, v_proved);
            acc = s.m.bin(b2, Bin::Xor, acc, div_use_u);
            acc = s.m.bin(b2, Bin::Xor, acc, div_use_p);
            for &lv in &live_vals {
                acc = s.m.bin(b2, Bin::Xor, acc, lv);
            }
            let acc_f = s.m.cast(b2, Cast::Bitcast, acc, f32t);
            emit_sink(&mut s, b2, acc_f);
            s.m.terminate(b2, Term::Ret);

            let mut acc3 = s.m.bin(b3, Bin::Add, unproved_id, proved_id);
            for &lv in &live_vals {
                acc3 = s.m.bin(b3, Bin::Add, acc3, lv);
            }
            let acc3_f = s.m.cast(b3, Cast::Bitcast, acc3, f32t);
            emit_sink(&mut s, b3, acc3_f);
            s.m.terminate(b3, Term::Ret);
        }
        PcGoldenUniformityCase::DivergentLoopUndefPhi => {
            let b5 = s.pc_cbv_handle(5, 64);
            let row0 = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[b5, zero]);
            let base = s.m.extract(b, row0, 0);
            let tid = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
            let header = s.m.new_block();
            let latch = s.m.new_block();
            let exit = s.m.new_block();
            s.m.terminate(b, Term::Br(header));

            let phi_iter = s.m.phi(header, i32t);
            let phi_val = s.m.phi(header, i32t);
            let x = s.m.bin(header, Bin::Add, base, phi_iter);
            let done = s.m.cmp(header, pred::IUGE, phi_iter, tid);
            s.m.terminate(header, Term::CondBr(done, exit, latch));

            let next_iter = s.m.bin(latch, Bin::Add, phi_iter, one);
            s.m.terminate(latch, Term::Br(header));
            s.m.set_phi(phi_iter, vec![(zero, b), (next_iter, latch)]);
            s.m.set_phi(phi_val, vec![(undef_i32, b), (x, latch)]);

            let h_u = s.heap_handle_clamped(exit, phi_val, false, true, (11, 0), Some(999_999));
            let v_u = emit_raw_read(&mut s, exit, h_u);
            emit_sink(&mut s, exit, v_u);
            s.m.terminate(exit, Term::Ret);
        }
        PcGoldenUniformityCase::BarrierUndefPhiUniform => {
            let b5 = s.pc_cbv_handle(5, 64);
            let row0 = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[b5, zero]);
            let srv_id = s.m.extract(b, row0, 0);
            let tid = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
            let active = s.m.cmp(b, pred::IULT, tid, one);
            let body = s.m.new_block();
            let join = s.m.new_block();
            s.m.terminate(b, Term::CondBr(active, body, join));
            s.m.terminate(body, Term::Br(join));
            let phi_u = s.m.phi(join, i32t);
            s.m.set_phi(phi_u, vec![(undef_i32, b), (srv_id, body)]);
            let h_u = s.heap_handle_clamped(join, phi_u, false, true, (11, 0), Some(999_999));
            let v_u = emit_raw_read(&mut s, join, h_u);
            let v_i = s.m.cast(join, Cast::Bitcast, v_u, i32t);
            let mixed = s.m.bin(join, Bin::Add, v_i, srv_id);
            let out_f = s.m.cast(join, Cast::Bitcast, mixed, f32t);
            emit_sink(&mut s, join, out_f);
            s.m.terminate(join, Term::Ret);
        }
        PcGoldenUniformityCase::NonDominatingUndefPhi => {
            let b5 = s.pc_cbv_handle(5, 64);
            let tid = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
            let active = s.m.cmp(b, pred::IULT, tid, one);
            let body = s.m.new_block();
            let join = s.m.new_block();
            s.m.terminate(b, Term::CondBr(active, body, join));
            let row0 = s.op(body, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[b5, zero]);
            let srv_id = s.m.extract(body, row0, 0);
            s.m.terminate(body, Term::Br(join));
            let phi_u = s.m.phi(join, i32t);
            s.m.set_phi(phi_u, vec![(undef_i32, b), (srv_id, body)]);
            let h_u = s.heap_handle_clamped(join, phi_u, false, true, (11, 0), Some(999_999));
            let v_u = emit_raw_read(&mut s, join, h_u);
            emit_sink(&mut s, join, v_u);
            s.m.terminate(join, Term::Ret);
        }
        PcGoldenUniformityCase::PromotedB8AndTextureUavWriterRawSrv => {
            let b8 = s.pc_cbv_handle(8, 1024);
            let row0 = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[b8, zero]);
            let srv_id = s.m.extract(b, row0, 0);
            let tex_uav_id = s.m.extract(b, row0, 1);
            let srv_h = s.heap_handle_clamped(b, srv_id, false, true, (11, 0), Some(999_999));
            let res_ret_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
            let loaded = s.op(
                b,
                "rawBufferLoad.i32",
                Attr::ReadOnly,
                res_ret_i32,
                139,
                &[srv_h, zero, undef_i32, mask1, align4],
            );
            let loaded_id = s.m.extract(b, loaded, 0);
            let four = s.m.i32(4);
            let loaded_f = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[srv_h, four, undef_i32, mask1, align4],
            );
            let val_f = s.m.extract(b, loaded_f, 0);

            let tid = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
            let mut live_vals = Vec::with_capacity(96);
            for row_idx in 1..=24u32 {
                let ri = s.m.i32(row_idx);
                let row = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[b8, ri]);
                for comp in 0..4u32 {
                    let c = s.m.extract(b, row, comp);
                    live_vals.push(s.m.bin(b, Bin::Xor, c, tid));
                }
            }
            let b2 = s.m.new_block();
            let b3 = s.m.new_block();
            let cond = s.m.cmp(b, pred::NE, tid, zero);
            s.m.terminate(b, Term::CondBr(cond, b2, b3));

            let mut acc = zero;
            for &v in &live_vals {
                acc = s.m.bin(b2, Bin::Xor, acc, v);
            }
            let h2 = s.heap_handle_clamped(b2, loaded_id, false, true, (11, 0), Some(999_999));
            let v2 = emit_raw_read(&mut s, b2, h2);
            let f_acc = s.m.cast(b2, Cast::Bitcast, acc, f32t);
            let tmp_f = s.m.bin(b2, Bin::Add, val_f, f_acc);
            let out_f = s.m.bin(b2, Bin::Add, v2, tmp_f);
            let tex_uav = s.heap_handle_clamped(b2, tex_uav_id, false, true, (0x1002, 0x409), Some(999_999));
            let mask15 = s.m.i8(15);
            s.op(
                b2,
                "textureStore.f32",
                Attr::NoUnwind,
                s.t.void,
                67,
                &[tex_uav, tid, zero, undef_i32, out_f, out_f, out_f, out_f, mask15],
            );
            s.m.terminate(b2, Term::Ret);

            let mut acc3 = zero;
            for &v in &live_vals {
                acc3 = s.m.bin(b3, Bin::Xor, acc3, v);
            }
            let f_acc3 = s.m.cast(b3, Cast::Bitcast, acc3, f32t);
            let out3 = s.m.bin(b3, Bin::Add, val_f, f_acc3);
            let tex_uav3 = s.heap_handle_clamped(b3, tex_uav_id, false, true, (0x1002, 0x409), Some(999_999));
            s.op(
                b3,
                "textureStore.f32",
                Attr::NoUnwind,
                s.t.void,
                67,
                &[tex_uav3, tid, zero, undef_i32, out3, out3, out3, out3, mask15],
            );
            s.m.terminate(b3, Term::Ret);
        }
        PcGoldenUniformityCase::TypedBufferUavWriterBlocksRawAndTypedSrv => {
            let b8 = s.pc_cbv_handle(8, 1024);
            let row0 = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[b8, zero]);
            let raw_srv_id = s.m.extract(b, row0, 0);
            let typed_srv_id = s.m.extract(b, row0, 1);
            let buf_uav_id = s.m.extract(b, row0, 2);
            let raw_srv_h = s.heap_handle_clamped(b, raw_srv_id, false, true, (11, 0), Some(999_999));
            let typed_srv_h = s.heap_handle_clamped(b, typed_srv_id, false, true, (10, 0x405), Some(999_999));
            let res_ret_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
            let raw_load = s.op(
                b,
                "rawBufferLoad.i32",
                Attr::ReadOnly,
                res_ret_i32,
                139,
                &[raw_srv_h, zero, undef_i32, mask1, align4],
            );
            let raw_id = s.m.extract(b, raw_load, 0);
            let typed_load = s.op(
                b,
                "bufferLoad.i32",
                Attr::ReadOnly,
                res_ret_i32,
                68,
                &[typed_srv_h, zero, undef_i32],
            );
            let typed_id = s.m.extract(b, typed_load, 0);

            let tid = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
            let mut live_vals = Vec::with_capacity(96);
            for row_idx in 1..=24u32 {
                let ri = s.m.i32(row_idx);
                let row = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[b8, ri]);
                for comp in 0..4u32 {
                    let c = s.m.extract(b, row, comp);
                    live_vals.push(s.m.bin(b, Bin::Xor, c, tid));
                }
            }
            let b2 = s.m.new_block();
            let b3 = s.m.new_block();
            let cond = s.m.cmp(b, pred::NE, tid, zero);
            s.m.terminate(b, Term::CondBr(cond, b2, b3));

            let mut acc = s.m.bin(b2, Bin::Add, raw_id, typed_id);
            acc = s.m.bin(b2, Bin::Xor, acc, tid);
            for &v in &live_vals {
                acc = s.m.bin(b2, Bin::Xor, acc, v);
            }
            let h_raw = s.heap_handle_clamped(b2, raw_id, false, false, (11, 0), Some(999_999));
            let h_typed = s.heap_handle_clamped(b2, typed_id, false, false, (11, 0), Some(999_999));
            let vr = emit_raw_read(&mut s, b2, h_raw);
            let vt = emit_raw_read(&mut s, b2, h_typed);
            let vri = s.m.cast(b2, Cast::Bitcast, vr, i32t);
            let vti = s.m.cast(b2, Cast::Bitcast, vt, i32t);
            let vsum = s.m.bin(b2, Bin::Add, vri, vti);
            let sum = s.m.bin(b2, Bin::Add, acc, vsum);
            let buf_uav = s.heap_handle_clamped(b2, buf_uav_id, false, true, (0x100a, 0x405), Some(999_999));
            let mask15 = s.m.i8(15);
            s.op(
                b2,
                "bufferStore.i32",
                Attr::NoUnwind,
                s.t.void,
                69,
                &[buf_uav, tid, undef_i32, sum, sum, sum, sum, mask15],
            );
            s.m.terminate(b2, Term::Ret);

            let mut acc3 = s.m.bin(b3, Bin::Add, raw_id, typed_id);
            for &v in &live_vals {
                acc3 = s.m.bin(b3, Bin::Xor, acc3, v);
            }
            let buf_uav3 = s.heap_handle_clamped(b3, buf_uav_id, false, true, (0x100a, 0x405), Some(999_999));
            s.op(
                b3,
                "bufferStore.i32",
                Attr::NoUnwind,
                s.t.void,
                69,
                &[buf_uav3, tid, undef_i32, acc3, acc3, acc3, acc3, mask15],
            );
            s.m.terminate(b3, Term::Ret);
        }
        PcGoldenUniformityCase::TextureUavWriterBlocksTextureSrv => {
            let b8 = s.pc_cbv_handle(8, 1024);
            let row0 = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[b8, zero]);
            let tex_srv_id = s.m.extract(b, row0, 0);
            let tex_uav_id = s.m.extract(b, row0, 1);
            let tex_srv_h = s.heap_handle_clamped(b, tex_srv_id, false, true, (2, 0x405), Some(999_999));
            let res_ret_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
            let tex_load = s.op(
                b,
                "textureLoad.i32",
                Attr::ReadOnly,
                res_ret_i32,
                66,
                &[tex_srv_h, zero, zero, zero, undef_i32, zero, zero, undef_i32],
            );
            let loaded_id = s.m.extract(b, tex_load, 0);

            let tid = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
            let mut live_vals = Vec::with_capacity(96);
            for row_idx in 1..=24u32 {
                let ri = s.m.i32(row_idx);
                let row = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[b8, ri]);
                for comp in 0..4u32 {
                    let c = s.m.extract(b, row, comp);
                    live_vals.push(s.m.bin(b, Bin::Xor, c, tid));
                }
            }
            let b2 = s.m.new_block();
            let b3 = s.m.new_block();
            let cond = s.m.cmp(b, pred::NE, tid, zero);
            s.m.terminate(b, Term::CondBr(cond, b2, b3));

            let mut acc = s.m.bin(b2, Bin::Xor, loaded_id, tid);
            for &v in &live_vals {
                acc = s.m.bin(b2, Bin::Xor, acc, v);
            }
            let h_tex = s.heap_handle_clamped(b2, loaded_id, false, false, (11, 0), Some(999_999));
            let vt = emit_raw_read(&mut s, b2, h_tex);
            let f_acc = s.m.cast(b2, Cast::Bitcast, acc, f32t);
            let out_f = s.m.bin(b2, Bin::Add, vt, f_acc);
            let tex_uav = s.heap_handle_clamped(b2, tex_uav_id, false, true, (0x1002, 0x409), Some(999_999));
            let mask15 = s.m.i8(15);
            s.op(
                b2,
                "textureStore.f32",
                Attr::NoUnwind,
                s.t.void,
                67,
                &[tex_uav, tid, zero, undef_i32, out_f, out_f, out_f, out_f, mask15],
            );
            s.m.terminate(b2, Term::Ret);

            let mut acc3 = loaded_id;
            for &v in &live_vals {
                acc3 = s.m.bin(b3, Bin::Xor, acc3, v);
            }
            let out3 = s.m.cast(b3, Cast::Bitcast, acc3, f32t);
            let tex_uav3 = s.heap_handle_clamped(b3, tex_uav_id, false, true, (0x1002, 0x409), Some(999_999));
            s.op(
                b3,
                "textureStore.f32",
                Attr::NoUnwind,
                s.t.void,
                67,
                &[tex_uav3, tid, zero, undef_i32, out3, out3, out3, out3, mask15],
            );
            s.m.terminate(b3, Term::Ret);
        }
    }

    let mut stores = super::StoreProvenance::no_stores();
    let mut report = PcUniformityReport::default();
    let mut emitted_flags = PcAccessFlags::NONE;
    let dxil = if matches!(
        case,
        PcGoldenUniformityCase::BlackwellUrPromotionUavWriterRawSrv
            | PcGoldenUniformityCase::PromotedB8AndTextureUavWriterRawSrv
            | PcGoldenUniformityCase::TypedBufferUavWriterBlocksRawAndTypedSrv
            | PcGoldenUniformityCase::TextureUavWriterBlocksTextureSrv
    ) {
        super::with_blackwell_reg_opt("f32-ur-aggr", || {
            s.finish_pc(&mut stores, &mut report, &mut emitted_flags)
        })
    } else {
        s.finish_pc(&mut stores, &mut report, &mut emitted_flags)
    };
    (dxil, report)
}
