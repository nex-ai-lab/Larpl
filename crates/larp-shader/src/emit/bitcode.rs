//! A DXIL module and its LLVM 3.7 bitcode, written with unabbreviated
//! records only (the format DXIL fixes; codes from LLVM's `LLVMBitCodes.h`).
//!
//! Values are symbolic while the module is built ([`V`]) and numbered when
//! it is written: functions, then constants (all at module level), then the
//! instructions of `main` in block order.


mod d2;
mod lds_preload;
mod load_vec;
mod mesh_fold;
pub mod opt;
mod structural;
mod pairs;
pub(super) mod pass;
pub(super) mod rect_vs;
mod reuse;
pub(in crate::emit) mod uniform_analysis;
mod uniformity;
mod verify;
#[cfg(test)]
pub(crate) mod cbuffer_rows;

use std::cell::Cell;

pub(super) type FxHashMap<K, V> = crate::det::HashMap<K, V>;
pub(super) type FxHashSet<K> = crate::det::HashSet<K>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Ty(u32);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TypeDef {
    Void,
    Int(u32),
    Float,
    Double,
    /// A 16-bit float (native 16-bit modules only, [`Module::layout`]).
    Half,
    /// Pointee and address space.
    Ptr(Ty, u32),
    Struct(Option<String>, Vec<Ty>),
    Array(u32, Ty),
    Vector(u32, Ty),
    Func(Ty, Vec<Ty>),
}

pub(crate) enum LdsState {
    Absent,
    Valid { global: V, dwords: u32 },
    Unsupported,
}

/// A value: a global variable, a function, a module constant, or an
/// instruction result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum V {
    Global(u32),
    Func(u32),
    Const(u32),
    Inst(u32),
}

/// A global variable declaration (thread-group shared memory).
struct Global {
    name: String,
    ty: Ty,
    /// Its pointer type.
    ptr: Ty,
    space: u32,
    /// An internal constant with this initialiser (a constant table).
    init: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(in crate::emit) enum Const {
    Int(i64),
    Half(u16),
    Float(u32),
    Undef,
    Aggregate(Vec<u32>),
}

/// LLVM binary opcodes (the same codes serve the float forms).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Bin {
    Add = 0,
    Sub = 1,
    Mul = 2,
    UDiv = 3,
    SDiv = 4,
    URem = 5,
    Shl = 7,
    LShr = 8,
    AShr = 9,
    And = 10,
    Or = 11,
    Xor = 12,
}

/// `atomicrmw` operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rmw {
    Xchg = 0,
    Add = 1,
    Sub = 2,
    And = 3,
    Or = 5,
    Xor = 6,
    Max = 7,
    Min = 8,
    UMax = 9,
    UMin = 10,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cast {
    Trunc = 0,
    ZExt = 1,
    SExt = 2,
    FpToUi = 3,
    FpToSi = 4,
    UiToFp = 5,
    SiToFp = 6,
    #[allow(dead_code)]
    FpTrunc = 7,
    #[allow(dead_code)]
    FpExt = 8,
    Bitcast = 11,
}

/// Compare predicates: floats 0-15, integers 32-41.
pub(crate) mod pred {
    // FALSE and TRUE are not emitted: WARP removes its device on them (and
    // DXC folds them away), so constant compares lower as constants.
    #[allow(dead_code)]
    pub const FALSE: u8 = 0;
    pub const OEQ: u8 = 1;
    pub const OGT: u8 = 2;
    pub const OGE: u8 = 3;
    pub const OLT: u8 = 4;
    pub const OLE: u8 = 5;
    // Not emitted: the AMD D3D12 driver treats it as UNE, so `v_cmp_lg`
    // lowers as OLT | OGT instead.
    #[allow(dead_code)]
    pub const ONE: u8 = 6;
    pub const ORD: u8 = 7;
    pub const UNO: u8 = 8;
    pub const UEQ: u8 = 9;
    pub const UGT: u8 = 10;
    pub const UGE: u8 = 11;
    pub const ULT: u8 = 12;
    pub const ULE: u8 = 13;
    pub const UNE: u8 = 14;
    #[allow(dead_code)]
    pub const TRUE: u8 = 15;
    pub const EQ: u8 = 32;
    pub const NE: u8 = 33;
    pub const IUGT: u8 = 34;
    pub const IUGE: u8 = 35;
    pub const IULT: u8 = 36;
    pub const IULE: u8 = 37;
    pub const SGT: u8 = 38;
    pub const SGE: u8 = 39;
    pub const SLT: u8 = 40;
    pub const SLE: u8 = 41;
}

/// LLVM 3.7 `FastMathMap` flags for floating-point `Op::Bin` (`FUNC_CODE_INST_BINOP`).
pub(crate) mod fmf {
    /// `UnsafeAlgebra`: permits algebraic reassociation and FMA contraction.
    pub const UNSAFE_ALGEBRA: u8 = 1 << 0;
    /// `NoNaNs` (`nnan`).
    pub const NO_NANS: u8 = 1 << 1;
    /// `NoInfs` (`ninf`).
    pub const NO_INFS: u8 = 1 << 2;
    /// `NoSignedZeros` (`nsz`).
    pub const NO_SIGNED_ZEROS: u8 = 1 << 3;
    /// `AllowReciprocal` (`arcp`): permits lowering `1.0 / x` to hardware `rcp(x)`
    /// without assuming inputs are non-NaN/non-Inf or ignoring signed zeros.
    pub const ARCP: u8 = 1 << 4;
    /// NaN/Inf-preserving subset (`NoSignedZeros | AllowReciprocal`, `0x18`).
    /// Note: in LLVM 3.7 bitcode, `UnsafeAlgebra` (`1 << 0`) implicitly sets all 5 `fast` bits
    /// (including `NoNaNs` and `NoInfs`), so `0x18` is the maximal NaN/Inf-preserving mask.
    pub const SAFE: u8 = NO_SIGNED_ZEROS | ARCP;
    /// Full LLVM 3.7 `fast` (`0x1f`).
    pub const FAST: u8 = UNSAFE_ALGEBRA | NO_NANS | NO_INFS | NO_SIGNED_ZEROS | ARCP;
}

/// LLVM 3.7 `OverflowingBinaryOperatorOptionalFlags` for integer `Op::Bin` (`FUNC_CODE_INST_BINOP`).
pub(crate) mod bin_flags {
    pub const OBO_NUW: u8 = 1 << 0;
    pub const OBO_NSW: u8 = 1 << 1;
}

#[derive(Debug, Clone, PartialEq)]
pub(in crate::emit) enum Op {
    Bin(Bin, V, V, u8),
    Cast(Cast, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    /// Filled in later: (value, block).
    Phi(Vec<(V, usize)>),
    /// `getelementptr` over the pointee type, from a pointer.
    Gep(Ty, V, Vec<V>),
    Load(V),
    /// Pointer, value.
    Store(V, V),
    AtomicRmw(Rmw, V, V),
    /// Pointer, expected, new; returns `{i32, i1}`.
    CmpXchg(V, V, V),
}

#[derive(Debug, Clone)]
pub(in crate::emit) struct Inst {
    ty: Ty,
    pub(in crate::emit) op: Op,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Term {
    Br(usize),
    CondBr(V, usize, usize),
    Ret,
}

#[derive(Debug, Clone, Default)]
pub(in crate::emit) struct Block {
    pub(in crate::emit) phis: Vec<u32>,
    pub(in crate::emit) body: Vec<u32>,
    term: Option<Term>,
}

/// Function attributes of a `dx.op` declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Attr {
    ReadNone = 1,
    NoUnwind = 2,
    ReadOnly = 3,
    /// Barriers.
    NoDuplicate = 4,
}

pub(in crate::emit) struct Func {
    pub(in crate::emit) name: String,
    ty: Ty,
    attr: Option<Attr>,
    body: bool,
}

/// A metadata node operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Md(u32);

enum MdDef {
    Str(String),
    Value(Ty, V),
    Node(Vec<Option<Md>>),
}

#[derive(Default)]
pub(crate) struct Module {
    types: Vec<TypeDef>,
    type_ids: FxHashMap<TypeDef, u32>,
    /// Cached primitive type ids, populated on first insertion so `types` order
    /// is unchanged while hot queries (`i32`, `bool`, `void`, `f32`) avoid hashing.
    ty_void: Option<Ty>,
    ty_i1: Option<Ty>,
    ty_i8: Option<Ty>,
    ty_i32: Option<Ty>,
    ty_f32: Option<Ty>,
    pub(in crate::emit) consts: Vec<(Ty, Const)>,
    const_ids: FxHashMap<(Ty, Const), u32>,
    globals: Vec<Global>,
    pub(in crate::emit) funcs: Vec<Func>,
    func_ids: FxHashMap<String, u32>,
    pub(in crate::emit) insts: Vec<Inst>,
    store_handles: FxHashMap<V, super::StoreProvenance>,
    pub(in crate::emit) blocks: Vec<Block>,
    mds: Vec<MdDef>,
    named: Vec<(String, Vec<Md>)>,
    pub(crate) legacy_mul_sites: FxHashSet<u32>,
    /// `Bin::Add` instruction ids emitted by console `v_mad_legacy_f32` /
    /// `v_mac_legacy_f32`, eligible for Bitwuzla-verified `FMad` contraction.
    pub(crate) legacy_mad_sites: Vec<(u32, u32)>,
    /// `Select` instruction ids emitted by `Lower::legacy_mul` eligible for post-FACTS
    /// elimination in `Module::simplify_legacy_mul_guards`.
    legacy_mul_guards: Vec<u32>,
    /// `Bin::Add` instruction ids emitted by `v_mad_legacy_f32`/`v_mac_legacy_f32` eligible
    /// for post-guard `FMad` fusion in `Module::fuse_fmad_candidates`.
    fmad_candidates: Vec<u32>,
    /// Synthetic `LOOP_LIMIT` compare instruction ids eligible for `Module::strip_bounded_loop_guards`.
    loop_limit_guards: Vec<u32>,
    /// Set only for an all-lane, exact count plan with real count operands.
    pub(crate) exact_mesh_counts: bool,
    allow_byte_loop: bool,
    /// A guarded read can collapse to dword zero and reuse a dominating read of that slot.
    guarded_lds_zero: bool,
    /// Before CSE, direct t252 projections keyed by original base and byte displacement.
    table_words: Vec<(usize, V, u32, V)>,
    /// Optional live-in dword budget for a profiled Blackwell cliff.
    cliff_cap: Option<usize>,
    /// Keep the PC pass and material metadata rows shared across their bounds checks.
    pub(in crate::emit) protect_pc_metadata_rows: bool,
    /// Whether this module is a pixel shader (helper lanes restrict `WaveReadLaneFirst` waterfalls).
    pixel: bool,
    folded_quad_zero: bool,
    /// Whether `Rule::LanePairs` pairing was applied to this module.
    pub(crate) lane_pairs: bool,
    /// Pixel blocks where the lowerer proved the quad executes together.
    whole_quad: crate::det::HashSet<usize>,
    uniform_solutions: uniform_analysis::UniformityCache,
    /// LLVM 3.7 fast-math bitmask (`0` = off, `fmf::SAFE`, or `fmf::FAST`) emitted on
    /// non-strict f32 arithmetic in [`Self::write`].
    fast_fp_flags: u8,
    /// Output signature element ids (`SV_Position`, `SV_Depth*`, `SV_ClipDistance`,
    /// `SV_CullDistance`) whose full backward dataflow cone stays strictly IEEE-exact.
    strict_outputs: Vec<u32>,
}

impl Module {
    pub(crate) fn set_fast_fp_flags(&mut self, flags: u8) {
        self.fast_fp_flags = flags;
    }

    pub(crate) fn set_strict_outputs(&mut self, outputs: Vec<u32>) {
        self.strict_outputs = outputs;
    }

    #[inline]
    pub(super) fn func_name(&self, f: u32) -> &str {
        self.funcs.get(f as usize).map_or("", |fd| fd.name.as_str())
    }

    /// Protect both the strict dataflow cone and local operations that can
    /// produce or consume non-finite values from `fast` and `FMad` contraction.
    pub(super) fn strict_fp_insts(&self) -> Vec<bool> {
        // Cone split adapted from Arkenoz's vodka PR #1141 (1dad346e).
        // The walk uses the strict bit as its visited marker. Setting it for
        // local guards first would stop the walk before their operands.
        let mut strict = self.strict_fp_cone();
        // Even outside the cone, keep expected infinities such as 1.0 / 0.0
        // in ShallowWaterSim and log2(0.0) * 0.25 in PS_FoamIntensity.
        for blk in &self.blocks {
            for &i in &blk.body {
                let inst = &self.insts[i as usize];
                if strict[i as usize] || !matches!(self.types[inst.ty.0 as usize], TypeDef::Float) {
                    continue;
                }
                strict[i as usize] = match &inst.op {
                    Op::Bin(Bin::SDiv, _, _, _) => true,
                    Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, a, b, _) => {
                        self.may_be_non_finite_fast(*a, 2, None)
                            || self.may_be_non_finite_fast(*b, 2, None)
                    }
                    _ => false,
                };
            }
        }
        strict
    }

    /// Instructions contributing to outputs and checks that require strict math:
    /// - The full backward dataflow cone of every `storeOutput` /
    ///   `storeVertexOutput` targeting `self.strict_outputs` (`SV_Position`,
    ///   `SV_Depth*`, `SV_ClipDistance`, `SV_CullDistance`), including through
    ///   LDS loads/stores.
    /// - The full backward dataflow cone of `dx.op.isSpecialFloat.*` and
    ///   `fcmp ord` / `uno` so `nnan`/`ninf` never eliminates NaN/Inf checks
    ///   in iterative simulations (`ShallowWaterSim`, `PS_InteractionFoam`).
    fn strict_fp_cone(&self) -> Vec<bool> {
        let mut strict = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |v: V, strict: &mut [bool], work: &mut Vec<u32>| {
            if let V::Inst(idx) = v
                && !strict[idx as usize]
            {
                strict[idx as usize] = true;
                work.push(idx);
            }
        };
        let mut has_stores = false;
        for blk in &self.blocks {
            for &i in &blk.body {
                match &self.insts[i as usize].op {
                    Op::Store(..) => has_stores = true,
                    Op::Cmp(p, a, b) if matches!(*p, pred::ORD | pred::UNO) => {
                        mark(*a, &mut strict, &mut work);
                        mark(*b, &mut strict, &mut work);
                    }
                    Op::Call(f, args) => {
                        let name = self.func_name(*f);
                        if !self.strict_outputs.is_empty()
                            && (name.starts_with("dx.op.storeOutput.")
                                || name.starts_with("dx.op.storeVertexOutput."))
                            && let Some(&sig_v) = args.get(1)
                            && let Some(sig_id) = self.int_value(sig_v)
                            && u32::try_from(sig_id)
                                .ok()
                                .is_some_and(|id| self.strict_outputs.contains(&id))
                            && let Some(&val) = args.get(4)
                        {
                            mark(val, &mut strict, &mut work);
                        } else if name.starts_with("dx.op.isSpecialFloat.")
                            && let Some(&val) = args.get(1)
                        {
                            mark(val, &mut strict, &mut work);
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut seeded_lds = false;
        while let Some(i) = work.pop() {
            if matches!(self.insts[i as usize].op, Op::Load(..)) && has_stores && !seeded_lds {
                seeded_lds = true;
                for blk in &self.blocks {
                    for &s in &blk.body {
                        if let Op::Store(_, val) = self.insts[s as usize].op {
                            mark(val, &mut strict, &mut work);
                        }
                    }
                }
            }
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(v, &mut strict, &mut work);
            });
        }
        strict
    }

    pub(super) fn note_store_handle(&mut self, handle: V, stores: super::StoreProvenance) {
        let entry = self.store_handles.entry(handle).or_insert_with(super::StoreProvenance::no_stores);
        if *entry != stores {
            entry.merge(&stores);
        }
    }

    /// Visit the assembled module, including host-injected and optimizer-generated writes.
    /// A rewritten handle with no trace falls back to its annotated domain.
    pub(super) fn store_provenance(&self) -> super::StoreProvenance {
        use super::{StoreKind, StoreProvenance as Stores};
        let mut out = Stores::no_stores();
        for &i in self.blocks.iter().flat_map(|block| &block.body) {
            let (handle, kind, atomic) = match &self.insts[i as usize].op {
                Op::Call(f, args) => {
                    let name = self.funcs[*f as usize].name.as_str();
                    let base = name.strip_prefix("dx.op.").unwrap_or(name);
                    let class = base.split('.').next().unwrap_or(base);
                    let handle = args.get(1).copied();
                    let (kind, atomic) = match class {
                        "annotateHandle" | "createHandle" | "createHandleFromBinding"
                        | "createHandleFromHeap" | "createHandleForLib" => {
                            out.accesses_resources = true;
                            continue;
                        }
                        "rawBufferStore" | "rawBufferVectorStore" | "bufferStore" | "bufferUpdateCounter" =>
                            (Some(StoreKind::Buffer), class == "bufferUpdateCounter"),
                        "textureStore" | "textureStoreSample" => (Some(StoreKind::Image), false),
                        "atomicBinOp" | "atomicCompareExchange" => (None, true),
                        class if super::store_provenance::known_no_store(class) => continue,
                        _ => {
                            out.merge(&Stores::unknown());
                            continue;
                        }
                    };
                    (handle, kind, atomic)
                }
                Op::Store(ptr, _) | Op::AtomicRmw(_, ptr, _) | Op::CmpXchg(ptr, _, _)
                    if !self.is_lds_ptr(*ptr) => {
                        out.merge(&Stores::unknown());
                        continue;
                    }
                _ => continue,
            };
            out.accesses_resources = true;
            if atomic {
                out.store_flags |= Stores::HAS_ATOMICS;
            }
            if let Some(stores) = handle.and_then(|h| self.store_handles.get(&h)) {
                out.merge(stores);
                continue;
            }
            let kind = kind.or_else(|| {
                let (props, _) = self.handle_annotation(handle?)?;
                match props & 0xff {
                    1..=9 | 17..=19 => Some(StoreKind::Image),
                    10..=12 => Some(StoreKind::Buffer),
                    _ => None,
                }
            });
            if let Some(kind) = kind {
                out.note_dynamic(kind);
                // An untracked buffer handle could be a root or an address-based write.
                if kind == StoreKind::Buffer {
                    out.store_flags |= Stores::STORES_ROOT_UAV | Stores::STORES_RAW_MEMORY_ADDR;
                }
            } else {
                out.merge(&Stores::unknown());
            }
        }
        out.written_table_uavs.sort_unstable();
        out.written_table_uavs.dedup();
        out
    }

    fn ty(&mut self, def: TypeDef) -> Ty {
        if let Some(&t) = self.type_ids.get(&def) {
            return Ty(t);
        }
        let t = Ty(self.types.len() as u32);
        match def {
            TypeDef::Void => self.ty_void = Some(t),
            TypeDef::Int(1) => self.ty_i1 = Some(t),
            TypeDef::Int(8) => self.ty_i8 = Some(t),
            TypeDef::Int(32) => self.ty_i32 = Some(t),
            TypeDef::Float => self.ty_f32 = Some(t),
            _ => {}
        }
        self.types.push(def.clone());
        self.type_ids.insert(def, t.0);
        t
    }

    pub fn void(&mut self) -> Ty {
        if let Some(t) = self.ty_void {
            return t;
        }
        self.ty(TypeDef::Void)
    }
    pub fn int(&mut self, bits: u32) -> Ty {
        match bits {
            1 => {
                if let Some(t) = self.ty_i1 {
                    return t;
                }
            }
            8 => {
                if let Some(t) = self.ty_i8 {
                    return t;
                }
            }
            32 => {
                if let Some(t) = self.ty_i32 {
                    return t;
                }
            }
            _ => {}
        }
        self.ty(TypeDef::Int(bits))
    }
    pub fn float(&mut self) -> Ty {
        if let Some(t) = self.ty_f32 {
            return t;
        }
        self.ty(TypeDef::Float)
    }
    pub fn double(&mut self) -> Ty {
        self.ty(TypeDef::Double)
    }
    pub fn half(&mut self) -> Ty {
        self.ty(TypeDef::Half)
    }
    pub fn ptr(&mut self, to: Ty) -> Ty {
        self.ty(TypeDef::Ptr(to, 0))
    }
    pub fn ptr_in(&mut self, to: Ty, space: u32) -> Ty {
        self.ty(TypeDef::Ptr(to, space))
    }
    pub fn vector(&mut self, n: u32, of: Ty) -> Ty {
        self.ty(TypeDef::Vector(n, of))
    }

    pub fn array(&mut self, n: u32, of: Ty) -> Ty {
        self.ty(TypeDef::Array(n, of))
    }
    pub fn named_struct(&mut self, name: &str, fields: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Struct(Some(name.into()), fields))
    }
    pub fn func_ty(&mut self, ret: Ty, params: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Func(ret, params))
    }

    fn is_void(&self, t: Ty) -> bool {
        self.types[t.0 as usize] == TypeDef::Void
    }

    fn constant(&mut self, ty: Ty, c: Const) -> V {
        let key = (ty, c);
        if let Some(&i) = self.const_ids.get(&key) {
            return V::Const(i);
        }
        let i = self.consts.len() as u32;
        self.consts.push(key.clone());
        self.const_ids.insert(key, i);
        V::Const(i)
    }

    pub fn int_const(&mut self, ty: Ty, v: i64) -> V {
        self.constant(ty, Const::Int(v))
    }
    pub fn i32(&mut self, v: u32) -> V {
        let t = self.int(32);
        self.int_const(t, i64::from(v as i32))
    }
    #[cfg_attr(not(feature = "host"), allow(dead_code))]
    pub fn i16(&mut self, v: u16) -> V {
        let t = self.int(16);
        self.int_const(t, i64::from(v as i16))
    }
    pub fn i8(&mut self, v: u8) -> V {
        let t = self.int(8);
        self.int_const(t, i64::from(v as i8))
    }
    pub fn bool(&mut self, v: bool) -> V {
        let t = self.int(1);
        self.int_const(t, -i64::from(v))
    }
    #[cfg_attr(not(feature = "host"), allow(dead_code))]
    pub fn f16(&mut self, bits: u16) -> V {
        let t = self.half();
        self.constant(t, Const::Half(bits))
    }
    pub fn f32(&mut self, bits: u32) -> V {
        let t = self.float();
        self.constant(t, Const::Float(bits))
    }
    pub fn f32_constant_bits(&self, v: V) -> Option<u32> {
        if !matches!(self.types[self.type_of(v).0 as usize], TypeDef::Float) {
            return None;
        }
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Float(bits) => Some(bits),
                _ => None,
            },
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, x)
                    if matches!(self.types[self.type_of(x).0 as usize], TypeDef::Int(32)) =>
                {
                    self.int_value(x).map(|bits| bits as u32)
                }
                _ => None,
            },
            _ => None,
        }
    }
    pub fn undef(&mut self, ty: Ty) -> V {
        self.constant(ty, Const::Undef)
    }
    /// A constant struct or array of constants.
    pub fn aggregate(&mut self, ty: Ty, fields: &[V]) -> V {
        let ids = fields
            .iter()
            .map(|f| match f {
                V::Const(i) => *i,
                _ => panic!("aggregate of a non-constant"),
            })
            .collect();
        self.constant(ty, Const::Aggregate(ids))
    }

    /// The value of an integer constant; `None` for anything else.
    pub fn int_value(&self, v: V) -> Option<i64> {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Int(x) => Some(x),
                _ => None,
            },
            _ => None,
        }
    }

    /// The IEEE 754 bit pattern of an f32 constant; `None` for anything else.
    pub fn float_bits(&self, v: V) -> Option<u32> {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Float(bits) => Some(bits),
                _ => None,
            },
            _ => None,
        }
    }

    /// The IEEE 754 bit pattern of an f16 constant; `None` for anything else.
    pub fn half_bits(&self, v: V) -> Option<u16> {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Half(bits) => Some(bits),
                _ => None,
            },
            _ => None,
        }
    }

    pub(crate) fn mark_legacy_mad_site(&mut self, add: V, prod: V) {
        let V::Inst(add_i) = add else { return };
        let V::Inst(mut prod_i) = prod else { return };
        // Unwrap legacy_mul guard Select(..., 0.0, mul) to the exact underlying Bin::Mul
        // so `contract_legacy_mads` only ever contracts the tagged product operand.
        for _ in 0..4 {
            match self.insts[prod_i as usize].op {
                Op::Bin(Bin::Mul, _, _, _) => {
                    self.legacy_mad_sites.push((add_i, prod_i));
                    return;
                }
                Op::Select(_, a, b) => {
                    if let V::Inst(bi) = b
                        && matches!(self.insts[bi as usize].op, Op::Bin(Bin::Mul, _, _, _) | Op::Select(..))
                    {
                        prod_i = bi;
                    } else if let V::Inst(ai) = a
                        && matches!(self.insts[ai as usize].op, Op::Bin(Bin::Mul, _, _, _) | Op::Select(..))
                    {
                        prod_i = ai;
                    } else {
                        return;
                    }
                }
                _ => return,
            }
        }
    }

    pub(crate) fn forget_hints(&mut self, rewritten: impl Fn(u32) -> bool) {
        self.legacy_mul_sites.retain(|&id| !rewritten(id));
        self.legacy_mad_sites
            .retain(|&(add, prod)| !rewritten(add) && !rewritten(prod));
        self.legacy_mul_guards.retain(|&id| !rewritten(id));
        self.fmad_candidates.retain(|&id| !rewritten(id));
        self.loop_limit_guards.retain(|&id| !rewritten(id));
    }

    pub(crate) fn mark_legacy_mul_guard(&mut self, v: V) {
        if let V::Inst(i) = v {
            self.legacy_mul_guards.push(i);
        }
    }

    #[allow(dead_code)]
    pub(crate) fn mark_fmad_candidate(&mut self, v: V) {
        if let V::Inst(i) = v {
            self.fmad_candidates.push(i);
        }
    }

    pub(crate) fn mark_loop_limit_guard(&mut self, v: V) {
        if let V::Inst(i) = v {
            self.loop_limit_guards.push(i);
        }
    }

    pub(crate) fn set_pixel(&mut self, pixel: bool) {
        self.pixel = pixel;
    }

    pub(crate) fn block_count(&self) -> usize {
        self.blocks.len()
    }

    #[cfg(all(test, windows))]
    pub(super) fn typed_buffer_accesses(&self) -> impl Iterator<Item = (&str, [i64; 2], Option<i64>)> {
        self.insts.iter().filter_map(move |inst| {
            let Op::Call(func, args) = &inst.op else { return None };
            let name = self.funcs[*func as usize].name.as_str();
            let store = name.starts_with("dx.op.bufferStore.");
            if !store && !name.starts_with("dx.op.bufferLoad.") {
                return None;
            }
            let V::Inst(handle) = *args.get(1)? else { return None };
            let Op::Call(annotate, props) = &self.insts[handle as usize].op else { return None };
            if self.funcs[*annotate as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *props.get(2)? else { return None };
            let Const::Aggregate(values) = &self.consts[props as usize].1 else { return None };
            let [kind, format] = values.as_slice() else { return None };
            let props = [self.int_value(V::Const(*kind))?, self.int_value(V::Const(*format))?];
            let mask = if store { self.int_value(*args.last()?) } else { None };
            Some((name, props, mask))
        })
    }

    /// Gives constant `old` the content of `new` (both stay valid).
    pub fn replace_const(&mut self, old: V, new: V) {
        if let (V::Const(o), V::Const(n)) = (old, new) {
            self.consts[o as usize] = self.consts[n as usize].clone();
        }
    }

    /// Looks up an already-declared `dx.op.<name>` function without allocating
    /// a `String` or parameter `Vec<Ty>` on hit, verifying its stored signature
    /// matches `(ret, [opcode_ty, args...])` so no type-table side effect is
    /// ever bypassed on a mismatch.
    pub(crate) fn existing_dx_op(
        &self,
        name: &str,
        ret: Ty,
        opcode_ty: Ty,
        args: &[V],
    ) -> Option<V> {
        let mut buf = [0u8; 64];
        let id = if 6 + name.len() <= buf.len() {
            buf[..6].copy_from_slice(b"dx.op.");
            buf[6..6 + name.len()].copy_from_slice(name.as_bytes());
            let key = std::str::from_utf8(&buf[..6 + name.len()]).ok()?;
            *self.func_ids.get(key)?
        } else {
            let full = format!("dx.op.{name}");
            *self.func_ids.get(&full)?
        };
        let fty = self.funcs[id as usize].ty;
        let TypeDef::Func(f_ret, ref f_params) = self.types[fty.0 as usize] else {
            return None;
        };
        if f_ret != ret || f_params.len() != 1 + args.len() || f_params[0] != opcode_ty {
            return None;
        }
        for (&p, &a) in f_params[1..].iter().zip(args) {
            if p != self.type_of(a) {
                return None;
            }
        }
        Some(V::Func(id))
    }

    /// A function declaration (or `main` with `body`), found by name.
    pub fn function(&mut self, name: &str, ty: Ty, attr: Option<Attr>, body: bool) -> V {
        if let Some(&i) = self.func_ids.get(name) {
            return V::Func(i);
        }
        let i = self.funcs.len() as u32;
        self.funcs.push(Func {
            name: name.into(),
            ty,
            attr,
            body,
        });
        self.func_ids.insert(name.into(), i);
        V::Func(i)
    }

    /// An external global of type `ty` in address space `space` (DXIL
    /// declares thread-group shared memory this way).
    pub fn global(&mut self, name: &str, ty: Ty, space: u32) -> V {
        let ptr = self.ptr_in(ty, space);
        self.globals.push(Global {
            name: name.into(),
            ty,
            ptr,
            space,
            init: None,
        });
        V::Global(self.globals.len() as u32 - 1)
    }

    /// Byte size of all group-shared allocations as serialized in the module.
    pub(crate) fn group_shared_bytes(&self) -> u32 {
        self.globals.iter().filter(|g| g.space == 3).map(|g| {
            let TypeDef::Array(n, elem) = self.types[g.ty.0 as usize] else {
                unreachable!("group shared memory is emitted as a dword array");
            };
            assert_eq!(self.types[elem.0 as usize], TypeDef::Int(32));
            n * 4
        }).sum()
    }

    pub(crate) fn resolve_lds_state(&self) -> LdsState {
        let mut found: Option<(u32, u32)> = None;
        for (idx, g) in self.globals.iter().enumerate() {
            if g.space != 3 {
                continue;
            }
            if found.is_some() || g.init.is_some() || g.name != "lds" {
                return LdsState::Unsupported;
            }
            let TypeDef::Array(len, elem_ty) = self.types[g.ty.0 as usize] else {
                return LdsState::Unsupported;
            };
            if len == 0 || self.types[elem_ty.0 as usize] != TypeDef::Int(32) {
                return LdsState::Unsupported;
            }
            if self.types[g.ptr.0 as usize] != TypeDef::Ptr(g.ty, 3) {
                return LdsState::Unsupported;
            }
            found = Some((idx as u32, len));
        }
        match found {
            None => LdsState::Absent,
            Some((idx, dwords)) => LdsState::Valid {
                global: V::Global(idx),
                dwords,
            },
        }
    }

    /// An internal constant global initialised with the constant `init`.
    pub fn constant_global(&mut self, name: &str, init: V) -> V {
        let V::Const(i) = init else {
            panic!("a global initialised with a non-constant")
        };
        let ty = self.consts[i as usize].0;
        let g = self.global(name, ty, 0);
        if let V::Global(n) = g {
            self.globals[n as usize].init = Some(i);
        }
        g
    }

    pub fn new_block(&mut self) -> usize {
        self.blocks.push(Block::default());
        self.blocks.len() - 1
    }

    pub fn type_of(&self, v: V) -> Ty {
        match v {
            V::Global(i) => self.globals[i as usize].ptr,
            V::Const(i) => self.consts[i as usize].0,
            V::Inst(i) => self.insts[i as usize].ty,
            V::Func(i) => {
                let t = self.funcs[i as usize].ty;
                *self
                    .type_ids
                    .get(&TypeDef::Ptr(t, 0))
                    .map(|t| Ty(*t))
                    .as_ref()
                    .expect("function pointer type")
            }
        }
    }

    fn push(&mut self, block: usize, ty: Ty, op: Op) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        // Terminators are kept apart, so a block can still grow at its end.
        self.blocks[block].body.push(i);
        V::Inst(i)
    }

    pub fn bin(&mut self, block: usize, op: Bin, a: V, b: V) -> V {
        let ty = self.type_of(a);
        self.push(block, ty, Op::Bin(op, a, b, 0))
    }
    pub fn bin_fmf(&mut self, block: usize, op: Bin, a: V, b: V, fmf: u8) -> V {
        let ty = self.type_of(a);
        self.push(block, ty, Op::Bin(op, a, b, fmf))
    }
    pub fn bin_flags(&mut self, block: usize, op: Bin, a: V, b: V, flags: u8) -> V {
        let ty = self.type_of(a);
        self.push(block, ty, Op::Bin(op, a, b, flags))
    }
    pub fn mark_whole_quad(&mut self, block: usize) {
        self.whole_quad.insert(block);
    }
    pub(crate) fn proven_most(&self, v: V) -> Option<u32> {
        self.proven_most_within(v, 12, &Cell::new(PROOF_VISITS))
    }
    fn proven_most_within(&self, v: V, depth: u8, visits: &Cell<u32>) -> Option<u32> {
        visits.set(visits.get().checked_sub(1)?);
        if let Some((bits, k)) = self.int_k(v) {
            return (bits <= 32).then_some(k as u32);
        }
        let V::Inst(i) = v else { return None };
        let inst = &self.insts[i as usize];
        if self.int_bits(inst.ty)? > 32 {
            return None;
        }
        let next = depth.checked_sub(1)?;
        let at = |x: V| self.proven_most_within(x, next, visits);
        let lower = |x: Option<u32>, y: Option<u32>| match (x, y) {
            (Some(x), Some(y)) => Some(x.min(y)),
            (x, y) => x.or(y),
        };
        let amount = |x: V| self.known_int(x, visits).map(|k| k & 31);
        match &inst.op {
            Op::Bin(Bin::And, a, b, _) => lower(at(*a), at(*b)),
            Op::Bin(Bin::Or | Bin::Xor, a, b, _) => {
                Some(u32::MAX.checked_shr(at(*a)?.max(at(*b)?).leading_zeros()).unwrap_or(0))
            }
            Op::Bin(Bin::Add, a, b, _) => at(*a)?.checked_add(at(*b)?),
            Op::Bin(Bin::Mul, a, b, _) => at(*a)?.checked_mul(at(*b)?),
            Op::Bin(Bin::Shl, a, b, _) => {
                let (most, by) = (at(*a)?, amount(*b)?);
                (most.leading_zeros() >= by).then(|| most << by)
            }
            Op::Bin(Bin::LShr, a, b, _) => Some(at(*a).unwrap_or(u32::MAX) >> amount(*b).unwrap_or(0)),
            Op::Bin(Bin::UDiv, a, b, _) => {
                let by = self.known_int(*b, visits).filter(|&by| by != 0)?;
                Some(at(*a).unwrap_or(u32::MAX) / by)
            }
            Op::Bin(Bin::URem, a, b, _) => {
                let by = self.known_int(*b, visits).filter(|&by| by != 0)?;
                lower(at(*a), Some(by - 1))
            }
            Op::Cast(Cast::Bitcast, a) => at(*a),
            Op::Cast(Cast::ZExt, a) => {
                let bits = self.int_bits(self.type_of(*a))?;
                lower(at(*a), (bits < 32).then(|| (1u32 << bits) - 1))
            }
            Op::Select(_, a, b) => Some(at(*a)?.max(at(*b)?)),
            Op::Call(_, args) => match self.int_sum(*args.first()?)? {
                39 => Some(at(args[1])?.max(at(args[2])?)),
                40 => lower(at(args[1]), at(args[2])),
                52 => Some(u32::MAX.checked_shr(32 - amount(args[1])?).unwrap_or(0)),
                93 => Some(65_535 * 1024 + 1023),
                94 => Some(65_535),
                95 | 96 => Some(1023),
                111 => Some(127),
                117 => at(args[1]),
                _ => None,
            },
            _ => None,
        }
    }
    fn known_int(&self, v: V, visits: &Cell<u32>) -> Option<u32> {
        visits.set(visits.get().checked_sub(1)?);
        if let Some((bits, k)) = self.int_k(v) {
            return (bits <= 32).then_some(k as u32);
        }
        let V::Inst(i) = v else { return None };
        let inst = &self.insts[i as usize];
        if self.int_bits(inst.ty)? != 32 {
            return None;
        }
        match inst.op {
            Op::Bin(Bin::And, a, b, _) => Some(self.known_int(a, visits)? & self.known_int(b, visits)?),
            Op::Bin(Bin::Add, a, b, _) => Some(self.known_int(a, visits)?.wrapping_add(self.known_int(b, visits)?)),
            _ => None,
        }
    }
    pub(crate) fn add_operands(&self, v: V) -> Option<(V, V)> {
        let V::Inst(i) = v else { return None };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Add, a, b, _) => Some((a, b)),
            _ => None,
        }
    }
    #[cfg(test)]
    pub(crate) fn call_operand(&self, call: V, n: usize) -> Option<V> {
        let V::Inst(i) = call else { return None };
        let Op::Call(_, args) = &self.insts[i as usize].op else { return None };
        args.get(n).copied()
    }
    #[cfg(test)]
    pub(crate) fn offset_given(&self, v: V, given: &dyn Fn(V) -> Option<u32>) -> Option<u32> {
        if let Some(value) = given(v) {
            return Some(value);
        }
        if let Some(k) = self.int_sum(v) {
            return Some(k);
        }
        let V::Inst(i) = v else { return None };
        let at = |x: V| self.offset_given(x, given);
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add, a, b, _) => Some(at(*a)?.wrapping_add(at(*b)?)),
            Op::Bin(Bin::Sub, a, b, _) => Some(at(*a)?.wrapping_sub(at(*b)?)),
            Op::Call(_, args) if self.int_sum(args[0]) == Some(40) => Some(at(args[1])?.min(at(args[2])?)),
            _ => None,
        }
    }
    pub(crate) fn int_sum(&self, v: V) -> Option<u32> {
        self.int_sum_depth(v, 8)
    }
    fn int_sum_depth(&self, v: V, depth: u8) -> Option<u32> {
        if let Some((32, k)) = self.int_k(v) {
            return Some(k as u32);
        }
        let next = depth.checked_sub(1)?;
        let (a, b) = self.add_operands(v)?;
        Some(self.int_sum_depth(a, next)?.wrapping_add(self.int_sum_depth(b, next)?))
    }
    pub fn cast(&mut self, block: usize, op: Cast, v: V, to: Ty) -> V {
        self.push(block, to, Op::Cast(op, v))
    }
    pub fn cmp(&mut self, block: usize, pred: u8, a: V, b: V) -> V {
        let t = self.int(1);
        self.push(block, t, Op::Cmp(pred, a, b))
    }
    fn same_test(&self, a: V, b: V) -> bool {
        match (a, b) {
            _ if a == b => true,
            (V::Inst(x), V::Inst(y)) => match (&self.insts[x as usize].op, &self.insts[y as usize].op) {
                (Op::Bin(Bin::And, p, q, _), Op::Bin(Bin::And, r, s, _)) => p == r && q == s,
                _ => false,
            },
            _ => false,
        }
    }

    pub(crate) fn fixed_when(&self, guard: V, v: V) -> Option<u32> {
        self.fixed_when_within(guard, v, 8)
    }

    fn fixed_when_within(&self, guard: V, v: V, depth: u32) -> Option<u32> {
        if let Some((_, k)) = self.int_k(v) {
            return u32::try_from(k).ok();
        }
        let (V::Inst(i), true) = (v, depth > 0) else { return None };
        match self.insts[i as usize].op {
            Op::Select(when, held, _) if self.same_test(guard, when) => self.fixed_when_within(guard, held, depth - 1),
            Op::Bin(Bin::Add, a, b, _) => self
                .fixed_when_within(guard, a, depth - 1)?
                .checked_add(self.fixed_when_within(guard, b, depth - 1)?),
            _ => None,
        }
    }

    pub(super) fn lds_dword(
        &mut self, block: usize, addr: V, bytes: u32, guard: Option<V>, title_words: u32, dwords: u32
    ) -> V {
        let base = match (guard, addr) {
            (Some(g), V::Inst(i)) => match self.insts[i as usize].op {
                Op::Select(cond, active, _) if self.same_test(g, cond) => active,
                _ => addr,
            },
            _ => addr,
        };
        let reads_zero = base != addr && self.int_k(base) == Some((32, 0)) && bytes < 4;
        // When EXEC selects slot zero, keep an already safe inactive address instead of
        // introducing an unconditional read of slot zero before the group initialized it.
        let bounded = reads_zero
            && self.proven_most(addr)
                .and_then(|k| k.checked_add(bytes))
                .is_some_and(|k| k / 4 < title_words);
        self.guarded_lds_zero |= reads_zero && !bounded;
        let base = if bounded { addr } else { base };
        let index = if guard.is_some() && let Some((32, k)) = self.int_k(base) {
            self.i32((k as u32).wrapping_add(bytes) >> 2)
        } else {
            let offset = self.i32(bytes);
            let at = self.bin(block, Bin::Add, base, offset);
            let two = self.i32(2);
            self.bin(block, Bin::LShr, at, two)
        };
        if let Some(g) = guard
            && !bounded
            && !(addr == base && self.int_k(index).is_some_and(|(_, k)| k < u64::from(dwords)))
        {
            let zero = self.i32(0);
            return self.select(block, g, index, zero);
        }
        index
    }

    pub fn select(&mut self, block: usize, c: V, t: V, f: V) -> V {
        let ty = self.type_of(t);
        self.push(block, ty, Op::Select(c, t, f))
    }
    pub fn extract(&mut self, block: usize, agg: V, index: u32) -> V {
        let ty = match &self.types[self.type_of(agg).0 as usize] {
            TypeDef::Struct(_, f) => f[index as usize],
            TypeDef::Array(n, t) if index < *n => *t,
            TypeDef::Vector(n, t) if index < *n => {
                let elem = *t;
                self.i32(index);
                elem
            }
            t => panic!("invalid extraction of element {index} from {t:?}"),
        };
        self.push(block, ty, Op::Extract(agg, index))
    }
    pub fn call(&mut self, block: usize, f: V, args: Vec<V>) -> V {
        let V::Func(i) = f else {
            panic!("call of a non-function")
        };
        let TypeDef::Func(ret, _) = self.types[self.funcs[i as usize].ty.0 as usize] else {
            unreachable!()
        };
        self.push(block, ret, Op::Call(i, args))
    }
    /// A phi at the top of `block`; incoming values come with [`Module::set_phi`].
    pub fn phi(&mut self, block: usize, ty: Ty) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst {
            ty,
            op: Op::Phi(Vec::new()),
        });
        self.blocks[block].phis.push(i);
        V::Inst(i)
    }
    /// The address of element `index` of the array `ptr` points to.
    pub fn element(&mut self, block: usize, ptr: V, index: V) -> V {
        let TypeDef::Ptr(arr, space) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("element of a non-pointer")
        };
        let TypeDef::Array(_, elem) = self.types[arr.0 as usize] else {
            panic!("element of a non-array")
        };
        let ty = self.ptr_in(elem, space);
        let zero = self.i32(0);
        self.push(block, ty, Op::Gep(arr, ptr, vec![zero, index]))
    }
    pub fn load(&mut self, block: usize, ptr: V) -> V {
        let TypeDef::Ptr(ty, _) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("load from a non-pointer")
        };
        self.push(block, ty, Op::Load(ptr))
    }
    pub fn store(&mut self, block: usize, ptr: V, value: V) {
        let void = self.void();
        self.push(block, void, Op::Store(ptr, value));
    }
    pub fn atomic(&mut self, block: usize, op: Rmw, ptr: V, value: V) -> V {
        let ty = self.type_of(value);
        self.push(block, ty, Op::AtomicRmw(op, ptr, value))
    }
    /// The old value of a compare-exchange.
    pub fn cmpxchg(&mut self, block: usize, ptr: V, expected: V, new: V) -> V {
        let (i32t, i1) = (self.type_of(new), self.int(1));
        let pair = self.ty(TypeDef::Struct(None, vec![i32t, i1]));
        let r = self.push(block, pair, Op::CmpXchg(ptr, expected, new));
        self.extract(block, r, 0)
    }

    pub fn set_phi(&mut self, phi: V, incoming: Vec<(V, usize)>) {
        let V::Inst(i) = phi else { panic!() };
        self.insts[i as usize].op = Op::Phi(incoming);
    }
    // Move the outgoing edges along with the suffix, preserving successor phis.
    fn split_tail(&mut self, block: usize, pos: usize) -> usize {
        let tail = self.new_block();
        self.blocks[tail].body = self.blocks[block].body.split_off(pos);
        self.blocks[tail].term = self.blocks[block].term.take();
        for &s in successors(self.blocks[tail].term).iter() {
            for &id in &self.blocks[s].phis {
                if let Op::Phi(inc) = &mut self.insts[id as usize].op {
                    for (_, p) in inc {
                        if *p == block {
                            *p = tail;
                        }
                    }
                }
            }
        }
        tail
    }

    pub fn terminate(&mut self, block: usize, t: Term) {
        self.blocks[block].term = Some(t);
    }

    /// How `block` ends, once it does.
    pub fn term(&self, block: usize) -> Option<Term> {
        self.blocks[block].term
    }

    /// Moves the original entry block (`blocks[0]`) into a fresh block and
    /// clears `blocks[0]` so a pass can prepend a new entry prologue.
    pub(crate) fn split_entry(&mut self) -> usize {
        let body = self.split_tail(0, 0);
        for (b, _, _, _) in &mut self.table_words {
            if *b == 0 {
                *b = body;
            }
        }
        self.whole_quad.clear();
        self.uniform_solutions = Default::default();
        body
    }

    /// Blocks reachable from `start`, in DFS discovery order.
    pub(crate) fn reachable_blocks(&self, start: usize) -> Vec<usize> {
        let mut seen = vec![false; self.blocks.len()];
        let mut order = Vec::new();
        let mut stack = vec![start];
        while let Some(b) = stack.pop() {
            if b >= self.blocks.len() || seen[b] {
                continue;
            }
            seen[b] = true;
            order.push(b);
            let succs = successors(self.blocks[b].term);
            for &s in succs.iter().rev() {
                if s < self.blocks.len() && !seen[s] {
                    stack.push(s);
                }
            }
        }
        order
    }

    /// Body instruction ids of `block`.
    pub(crate) fn block_body(&self, block: usize) -> &[u32] {
        &self.blocks[block].body
    }

    /// Successor block ids of `block` (0, 1, or 2).
    pub(crate) fn block_succs(&self, block: usize) -> Vec<usize> {
        successors(self.blocks[block].term).to_vec()
    }

    /// If instruction `id` is a call, returns `(callee_name, args, result_ty)`.
    pub(crate) fn inst_call(&self, id: u32) -> Option<(&str, &[V], Ty)> {
        let inst = self.insts.get(id as usize)?;
        if let Op::Call(f, args) = &inst.op {
            Some((self.func_name(*f), args.as_slice(), inst.ty))
        } else {
            None
        }
    }

    /// The handle, literal row and component of an i32 CBV word.
    pub(crate) fn cbuffer_i32_word(&self, value: V) -> Option<(V, i64, u32)> {
        let V::Inst(id) = value else { return None };
        let Op::Extract(V::Inst(load), component) = self.insts.get(id as usize)?.op else { return None };
        let ("dx.op.cbufferLoadLegacy.i32", [_, handle, row], _) = self.inst_call(load)? else { return None };
        Some((*handle, self.int_value(*row)?, component))
    }

    /// Removes instructions matching `pred` from `blocks[block].body`.
    pub(crate) fn remove_body_insts(&mut self, block: usize, pred: impl Fn(u32) -> bool) {
        self.blocks[block].body.retain(|&id| !pred(id));
    }

    /// Replaces every use of `old` across all instructions, phis, and terminators.
    pub(crate) fn replace_uses(&mut self, old: V, new: V) {
        if old == new {
            return;
        }
        for inst in &mut self.insts {
            map_operands(&mut inst.op, |v| {
                if *v == old {
                    *v = new;
                }
            });
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(cond, _, _)) = &mut blk.term
                && *cond == old
            {
                *cond = new;
            }
        }
        self.uniform_solutions = Default::default();
    }

    /// Clones a closed subgraph (`blocks`, entered at `entry`, whose exit block
    /// `exit_block` has its terminator set to `Br(exit_target)` in the clone).
    /// Values in `subst` are substituted before cloning. Returns
    /// `(cloned_entry, value_map)` where `value_map` maps every instruction
    /// `V::Inst` in `blocks` to its cloned `V::Inst`.
    pub(crate) fn clone_subgraph(
        &mut self,
        blocks: &[usize],
        entry: usize,
        exit_block: usize,
        exit_target: usize,
        subst: &FxHashMap<V, V>,
    ) -> (usize, FxHashMap<V, V>) {
        // Stale per-instruction/per-block hint tables would point only at the
        // first copy after cloning; clear them so finish-time passes stay sound.
        self.table_words.clear();
        self.legacy_mul_sites.clear();
        self.legacy_mad_sites.clear();
        self.legacy_mul_guards.clear();
        self.fmad_candidates.clear();
        self.loop_limit_guards.clear();
        self.whole_quad.clear();
        self.uniform_solutions = Default::default();

        let mut block_map: FxHashMap<usize, usize> = FxHashMap::default();
        for &b in blocks {
            block_map.insert(b, self.new_block());
        }
        let mut val_map: FxHashMap<V, V> = subst.clone();

        // Pass 1: clone phis and body instructions to populate `val_map`.
        let mut cloned_insts: Vec<u32> = Vec::new();
        for &b in blocks {
            let nb = block_map[&b];
            let old_phis = self.blocks[b].phis.clone();
            for old_id in old_phis {
                let inst = self.insts[old_id as usize].clone();
                let new_id = self.insts.len() as u32;
                self.insts.push(inst);
                self.blocks[nb].phis.push(new_id);
                val_map.insert(V::Inst(old_id), V::Inst(new_id));
                cloned_insts.push(new_id);
            }
            let old_body = self.blocks[b].body.clone();
            for old_id in old_body {
                let inst = self.insts[old_id as usize].clone();
                let new_id = self.insts.len() as u32;
                self.insts.push(inst);
                self.blocks[nb].body.push(new_id);
                val_map.insert(V::Inst(old_id), V::Inst(new_id));
                cloned_insts.push(new_id);
            }
        }

        // Pass 2: remap operands, phi incoming blocks, and terminators.
        for new_id in cloned_insts {
            let op = &mut self.insts[new_id as usize].op;
            map_operands(op, |v| {
                if let Some(&mapped) = val_map.get(v) {
                    *v = mapped;
                }
            });
            if let Op::Phi(inc) = op {
                for (_, pred_blk) in inc {
                    if let Some(&nb) = block_map.get(pred_blk) {
                        *pred_blk = nb;
                    }
                }
            }
        }
        for &b in blocks {
            let nb = block_map[&b];
            let new_term = if b == exit_block {
                Some(Term::Br(exit_target))
            } else {
                self.blocks[b].term.map(|t| match t {
                    Term::Br(dst) => Term::Br(block_map.get(&dst).copied().unwrap_or(dst)),
                    Term::CondBr(c, t_blk, f_blk) => Term::CondBr(
                        val_map.get(&c).copied().unwrap_or(c),
                        block_map.get(&t_blk).copied().unwrap_or(t_blk),
                        block_map.get(&f_blk).copied().unwrap_or(f_blk),
                    ),
                    Term::Ret => Term::Br(exit_target),
                })
            };
            self.blocks[nb].term = new_term;
        }
        (block_map[&entry], val_map)
    }

    pub fn md_str(&mut self, s: &str) -> Md {
        self.mds.push(MdDef::Str(s.into()));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn md_value(&mut self, v: V) -> Md {
        let ty = self.type_of(v);
        self.mds.push(MdDef::Value(ty, v));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn md_node(&mut self, ops: Vec<Option<Md>>) -> Md {
        self.mds.push(MdDef::Node(ops));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn named_md(&mut self, name: &str, nodes: Vec<Md>) {
        self.named.push((name.into(), nodes));
    }

    /// The module as bitcode.
    /// Which instructions are written: every body instruction, the branch
    /// conditions, and whatever they read, transitively (a phi nothing reads
    /// is dropped). A worklist visits each instruction once, so a long chain
    /// of merges costs one pass, not one pass per merge.
    fn live(&self) -> Vec<bool> {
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
        for b in &self.blocks {
            for &i in &b.body {
                mark(&mut live, &mut work, V::Inst(i));
            }
            if let Some(Term::CondBr(c, ..)) = b.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        live
    }

    /// Gives every loop one latch ([`Self::split_shared_latches`],
    /// [`Self::unify_latches`]) and changes nothing else: no value is
    /// rerouted or left undefined. dxil-spirv's structurizer (vkd3d-proton
    /// v3.1-83 and later) converts programs with several returns and loops
    /// of several exits as they are, but never finishes on a header with two
    /// back edges. Its legacy structurizer, in older vkd3d-proton builds, got
    /// loops leaving both to a return and to the code after them wrong, and
    /// the NVIDIA Linux driver crashed compiling what it made of them; the
    /// module is not reshaped for those builds.
    pub fn single_latches(&mut self) {
        let analysis = self.analyze();
        let split = self.split_shared_latches(&analysis.0, &analysis.2);
        if split {
            let analysis = self.analyze();
            self.unify_latches(&analysis.0, &analysis.1, &analysis.2);
        } else {
            self.unify_latches(&analysis.0, &analysis.1, &analysis.2);
        }
    }

    /// A block that branches back to two loop headers (the inner loop's,
    /// and the outer's: "continue the outer loop" from inside the inner one)
    /// gets a latch block of its own for the outer loop, so each loop has
    /// one. dxil-spirv's structurizer never finished on a compute program
    /// with such a block. Returns whether any latch was split.
    fn split_shared_latches(&mut self, rpo: &[usize], idom: &[usize]) -> bool {
        let mut changed = false;
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        for &u in rpo {
            let Some(Term::CondBr(c, t, f)) = self.blocks[u].term else { continue };
            if t == f || !dominates(t, u) || !dominates(f, u) {
                continue;
            }
            // The outer header dominates the inner one.
            let outer_is_t = dominates(t, f);
            let outer = if outer_is_t { t } else { f };
            let latch = self.new_block();
            self.terminate(latch, Term::Br(outer));
            for p in self.blocks[outer].phis.clone() {
                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                    for x in inc.iter_mut().filter(|x| x.1 == u) {
                        x.1 = latch;
                    }
                }
            }
            self.blocks[u].term = Some(if outer_is_t {
                Term::CondBr(c, latch, f)
            } else {
                Term::CondBr(c, t, latch)
            });
            changed = true;
        }
        changed
    }

    /// A loop header reached by two or more back edges ("continue" from
    /// two places) gets one latch block they all go through, as DXC's loops
    /// have (LLVM's loop-simplify). dxil-spirv's structurizer never finished
    /// on compute programs with such a header (the title's
    /// irradiance cache shading).
    fn unify_latches(&mut self, rpo: &[usize], preds: &[Vec<usize>], idom: &[usize]) {
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        for &h in rpo {
            let mut back: Vec<usize> = preds[h].iter().copied().filter(|&u| dominates(h, u)).collect();
            back.sort_unstable();
            back.dedup();
            if back.len() < 2 {
                continue;
            }
            let latch = self.new_block();
            self.terminate(latch, Term::Br(h));
            for p in self.blocks[h].phis.clone() {
                let ty = self.insts[p as usize].ty;
                let Op::Phi(incoming) = self.insts[p as usize].op.clone() else { continue };
                let (round, mut kept): (Vec<_>, Vec<_>) = incoming.into_iter().partition(|x| back.contains(&x.1));
                let Some(&(first, _)) = round.first() else { continue };
                let v = if round.iter().all(|x| x.0 == first) {
                    first
                } else {
                    let q = self.phi(latch, ty);
                    self.set_phi(q, round);
                    q
                };
                kept.push((v, latch));
                self.set_phi(V::Inst(p), kept);
            }
            let to = |b: usize| if b == h { latch } else { b };
            for &u in &back {
                self.blocks[u].term = match self.blocks[u].term {
                    Some(Term::Br(t)) => Some(Term::Br(to(t))),
                    Some(Term::CondBr(c, t, f)) => Some(Term::CondBr(c, to(t), to(f))),
                    other => other,
                };
            }
        }
    }

    /// Reverse postorder from the entry, predecessors, immediate dominators
    /// (Cooper, Harvey and Kennedy; `usize::MAX` for unreachable blocks).
    fn analyze(&self) -> (Vec<usize>, Vec<Vec<usize>>, Vec<usize>) {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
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
        let rpo = post;
        let mut order = vec![usize::MAX; n];
        for (i, &b) in rpo.iter().enumerate() {
            order[b] = i;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &rpo {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX {
                        p
                    } else {
                        let (mut x, mut y) = (p, new);
                        while x != y {
                            while order[x] > order[y] {
                                x = idom[x];
                            }
                            while order[y] > order[x] {
                                y = idom[y];
                            }
                        }
                        x
                    };
                }
                if new != idom[b] {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        (rpo, preds, idom)
    }

    /// Whether any instruction emitted from reachable blocks uses `half` or `i16`.
    pub fn uses_16bit(&self) -> bool {
        let is_16 = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Half | TypeDef::Int(16));
        if !self.types.iter().any(|t| matches!(t, TypeDef::Half | TypeDef::Int(16))) {
            return false;
        }
        let live = self.live();
        let mut seen = vec![false; self.blocks.len()];
        let mut stack = vec![0usize];
        if !seen.is_empty() {
            seen[0] = true;
        }
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        for (b, blk) in self.blocks.iter().enumerate() {
            if !seen[b] {
                continue;
            }
            for &i in blk.phis.iter().filter(|&&i| live[i as usize]).chain(&blk.body) {
                let inst = &self.insts[i as usize];
                if is_16(inst.ty) {
                    return true;
                }
                let mut found = false;
                for_each_operand(&inst.op, |v| {
                    found |= is_16(self.type_of(v));
                });
                if found {
                    return true;
                }
            }
        }
        false
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn write(&self) -> Vec<u8> {
        let has_16 = self.types.iter().any(|t| matches!(t, TypeDef::Half | TypeDef::Int(16)));
        self.write_with(has_16)
    }

    pub fn write_with(&self, native_16bit_layout: bool) -> Vec<u8> {
        let est_words = self
            .insts
            .len()
            .saturating_mul(4)
            .saturating_add(self.consts.len().saturating_mul(2))
            .saturating_add(self.mds.len().saturating_mul(4))
            .saturating_add(256);
        let mut w = Writer::with_capacity(est_words);
        // Reusable scratch buffer for variable-length records across all blocks.
        let mut r: Vec<u64> = Vec::with_capacity(16);
        w.bytes(b"BC\xC0\xDE");
        w.enter(MODULE_BLOCK, 3);
        w.record(1, &[1]); // VERSION: relative value ids

        // Attribute groups 1-4 and one list per group.
        w.enter(PARAMATTR_GROUP_BLOCK, 3);
        for (id, kinds) in [
            (1, &[18u64, 20][..]),
            (2, &[18]),
            (3, &[18, 21]),
            (4, &[12, 18]),
        ] {
            r.clear();
            r.extend([id, 0xFFFF_FFFF]);
            for &k in kinds {
                r.extend([0, k]);
            }
            w.record(3, &r);
        }
        w.exit();
        w.enter(PARAMATTR_BLOCK, 3);
        for id in 1..=4 {
            w.record(2, &[id]);
        }
        w.exit();

        w.enter(TYPE_BLOCK, 4);
        w.record(1, &[self.types.len() as u64]);
        for t in &self.types {
            match t {
                TypeDef::Void => w.record(2, &[]),
                TypeDef::Float => w.record(3, &[]),
                TypeDef::Double => w.record(4, &[]),
                TypeDef::Half => w.record(10, &[]),
                TypeDef::Int(b) => w.record(7, &[u64::from(*b)]),
                TypeDef::Ptr(p, space) => w.record(8, &[u64::from(p.0), u64::from(*space)]),
                TypeDef::Array(n, e) => w.record(11, &[u64::from(*n), u64::from(e.0)]),
                TypeDef::Vector(n, e) => w.record(12, &[u64::from(*n), u64::from(e.0)]),
                TypeDef::Struct(name, fields) => {
                    r.clear();
                    r.push(0);
                    r.extend(fields.iter().map(|f| u64::from(f.0)));
                    match name {
                        Some(n) => {
                            w.record_bytes(19, &[], n.as_bytes());
                            w.record(20, &r);
                        }
                        None => w.record(18, &r),
                    }
                }
                TypeDef::Func(ret, params) => {
                    r.clear();
                    r.extend([0, u64::from(ret.0)]);
                    r.extend(params.iter().map(|p| u64::from(p.0)));
                    w.record(21, &r);
                }
            }
        }
        w.exit();

        w.record_bytes(2, &[], b"dxil-ms-dx");
        let datalayout: &[u8] = if native_16bit_layout {
            b"e-m:e-p:32:32-i1:32-i8:8-i16:16-i32:32-i64:64-f16:16-f32:32-f64:64-n8:16:32:64"
        } else {
            b"e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64"
        };
        w.record_bytes(3, &[], datalayout);
        let first_const = (self.globals.len() + self.funcs.len()) as u64;
        for g in &self.globals {
            // [type, address space << 2 | explicit type | constant, init id
            // + 1, linkage (external 0, internal 3), log2 alignment + 1,
            // section]
            let (constant, init, linkage) = match g.init {
                Some(i) => (1, first_const + u64::from(i) + 1, 3),
                None => (0, 0, 0),
            };
            w.record(
                7,
                &[
                    u64::from(g.ty.0),
                    u64::from(g.space) << 2 | 2 | constant,
                    init,
                    linkage,
                    3,
                    0,
                ],
            );
        }
        for f in &self.funcs {
            // [type, cc, isproto, linkage, paramattr, align, section,
            // visibility, gc, unnamed_addr, prologue, dllstorage, comdat, prefix]
            let attr = f.attr.map_or(0, |a| a as u64);
            w.record(
                8,
                &[
                    u64::from(f.ty.0),
                    0,
                    u64::from(!f.body),
                    0,
                    attr,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
            );
        }

        // Value ids: globals, functions, constants, instructions.
        let globals = self.globals.len() as u32;
        let funcs = globals + self.funcs.len() as u32;
        let const_id = |i: u32| u64::from(funcs + i);
        w.enter(CONSTANTS_BLOCK, 4);
        let mut current = None;
        for (ty, c) in &self.consts {
            if current != Some(*ty) {
                w.record(1, &[u64::from(ty.0)]);
                current = Some(*ty);
            }
            match c {
                Const::Undef => w.record(3, &[]),
                Const::Int(v) => w.record(4, &[signed(*v)]),
                Const::Half(bits) => w.record(6, &[u64::from(*bits)]),
                Const::Float(bits) => w.record(6, &[u64::from(*bits)]),
                Const::Aggregate(ids) => {
                    r.clear();
                    r.extend(ids.iter().map(|&i| const_id(i)));
                    w.record(7, &r);
                }
            }
        }
        w.exit();

        // Phis nothing reads are left out (one register per phi makes many).
        let live = self.live();

        // Blocks are laid out in reverse postorder, so every block follows
        // its forward predecessors (drivers take a branch to an earlier
        // block for a loop's back edge).
        let succs = |b: usize| successors(self.blocks[b].term);
        let mut seen = vec![false; self.blocks.len()];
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
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in post.iter().enumerate() {
            pos[b] = n as u64;
        }
        // An empty latch (only a branch back to its loop header) is folded
        // into its one predecessor, so the exiting block is the latch as in
        // DXC's loops; the AMD driver hangs on divergent loops otherwise.
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for &b in &post {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        let mut fold = vec![None; self.blocks.len()];
        for &b in &post {
            let blk = &self.blocks[b];
            if let (Some(Term::Br(h)), true, [p]) = (
                blk.term,
                blk.phis.is_empty() && blk.body.is_empty(),
                &preds[b][..],
            ) && pos[h] < pos[b]
                && !succs(*p).contains(&h)
                // Not into the latch of another loop: one block would close
                // two loops (see `split_shared_latches`).
                && !succs(*p).iter().any(|&s| s != b && pos[s] <= pos[*p])
            {
                fold[b] = Some((*p, h));
            }
        }
        let layout: Vec<usize> = post.into_iter().filter(|&b| fold[b].is_none()).collect();
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in layout.iter().enumerate() {
            pos[b] = n as u64;
        }
        // Branch targets and phi blocks through folded latches.
        let target = |t: usize| fold[t].map_or(pos[t], |(_, h)| pos[h]);
        let from = |b: usize| fold[b].map_or(pos[b], |(p, _)| pos[p]);

        // Instruction value ids, in layout order.
        let base = funcs + self.consts.len() as u32;
        let mut ids = vec![u32::MAX; self.insts.len()];
        let mut next = base;
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                if !self.is_void(self.insts[i as usize].ty) {
                    ids[i as usize] = next;
                    next += 1;
                }
            }
        }
        let abs = |v: V| -> u32 {
            match v {
                V::Global(i) => i,
                V::Func(i) => globals + i,
                V::Const(i) => funcs + i,
                V::Inst(i) => {
                    let id = ids[i as usize];
                    assert_ne!(id, u32::MAX, "use of a void value");
                    id
                }
            }
        };

        w.enter(METADATA_BLOCK, 3);
        for m in &self.mds {
            match m {
                MdDef::Str(s) => w.record_bytes(1, &[], s.as_bytes()),
                MdDef::Value(ty, v) => w.record(2, &[u64::from(ty.0), u64::from(abs(*v))]),
                MdDef::Node(ops) => {
                    r.clear();
                    r.extend(ops.iter().map(|o| o.map_or(0, |m| u64::from(m.0) + 1)));
                    w.record(3, &r);
                }
            }
        }
        for (name, nodes) in &self.named {
            w.record_bytes(4, &[], name.as_bytes());
            r.clear();
            r.extend(nodes.iter().map(|m| u64::from(m.0)));
            w.record(10, &r);
        }
        w.exit();
        // The metadata kinds an LLVM 3.7 module declares, as DXC writes them.
        w.enter(METADATA_BLOCK, 3);
        for (id, kind) in [
            "dbg",
            "tbaa",
            "prof",
            "fpmath",
            "range",
            "tbaa.struct",
            "invariant.load",
            "alias.scope",
            "noalias",
            "nontemporal",
            "llvm.mem.parallel_loop_access",
            "nonnull",
            "dereferenceable",
            "dereferenceable_or_null",
        ]
        .into_iter()
        .enumerate()
        {
            w.record_bytes(6, &[id as u64], kind.as_bytes());
        }
        w.exit();

        w.enter(VALUE_SYMTAB_BLOCK, 4);
        let names = self.globals.iter().map(|g| &g.name);
        for (i, name) in names.chain(self.funcs.iter().map(|f| &f.name)).enumerate() {
            w.record_bytes(1, &[i as u64], name.as_bytes());
        }
        w.exit();

        let strict_fp = if self.fast_fp_flags != 0 {
            self.strict_fp_insts()
        } else {
            Vec::new()
        };
        w.enter(FUNCTION_BLOCK, 4);
        w.record(1, &[layout.len() as u64]);
        let mut inst_id = base;
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                let inst = &self.insts[i as usize];
                let rel = |v: V| {
                    let a = abs(v);
                    assert!(a < inst_id, "forward reference outside a phi");
                    u64::from(inst_id - a)
                };
                match &inst.op {
                    Op::Bin(op, a, b, fmf) => {
                        // Emit fast-math flags on non-strict f32 ops so the host driver can
                        // fuse `FFMA`, while keeping the entire `SV_Position`/`SV_Depth*`/
                        // clip/cull backward cone, `isSpecialFloat`/`ord`/`uno` inputs,
                        // local non-finite producers, and `fsub ±0.0, x` sign-bit negations
                        // strictly IEEE-exact.
                        let is_fneg = *op == Bin::Sub && self.float_k(*a) == Some(0.0);
                        let out_fmf = if self.fast_fp_flags != 0
                            && !strict_fp[i as usize]
                            && !is_fneg
                            && matches!(self.types[inst.ty.0 as usize], TypeDef::Float)
                            && matches!(op, Bin::Add | Bin::Sub | Bin::Mul | Bin::SDiv)
                        {
                            *fmf | self.fast_fp_flags
                        } else {
                            *fmf
                        };
                        if out_fmf != 0 {
                            w.record(2, &[rel(*a), rel(*b), *op as u64, u64::from(out_fmf)]);
                        } else {
                            w.record(2, &[rel(*a), rel(*b), *op as u64]);
                        }
                    }
                    Op::Cast(op, v) => w.record(3, &[rel(*v), u64::from(inst.ty.0), *op as u64]),
                    Op::Cmp(p, a, b) => w.record(28, &[rel(*a), rel(*b), u64::from(*p)]),
                    Op::Select(c, t, f) => w.record(29, &[rel(*t), rel(*f), rel(*c)]),
                    Op::Extract(a, idx) => {
                        if matches!(self.types[self.type_of(*a).0 as usize], TypeDef::Vector(..)) {
                            let index = self.const_ids[&(self.ty_i32.unwrap(), Const::Int(i64::from(*idx)))];
                            w.record(6, &[rel(*a), rel(V::Const(index))]);
                        } else {
                            w.record(26, &[rel(*a), u64::from(*idx)]);
                        }
                    }
                    Op::Call(f, args) => {
                        r.clear();
                        r.extend([0, 1 << 15, u64::from(self.funcs[*f as usize].ty.0)]);
                        r.push(rel(V::Func(*f)));
                        r.extend(args.iter().map(|&a| rel(a)));
                        w.record(34, &r);
                    }
                    Op::Phi(incoming) => {
                        r.clear();
                        r.push(u64::from(inst.ty.0));
                        for &(v, b) in incoming {
                            r.push(signed(i64::from(inst_id) - i64::from(abs(v))));
                            r.push(from(b));
                        }
                        w.record(16, &r);
                    }
                    Op::Gep(ty, p, idx) => {
                        r.clear();
                        r.extend([0, u64::from(ty.0), rel(*p)]);
                        r.extend(idx.iter().map(|&i| rel(i)));
                        w.record(43, &r);
                    }
                    // Alignment 4 (log2 + 1), not volatile.
                    Op::Load(p) => w.record(20, &[rel(*p), u64::from(inst.ty.0), 3, 0]),
                    Op::Store(p, v) => w.record(44, &[rel(*p), rel(*v), 3, 0]),
                    // Sequentially consistent, across threads.
                    Op::AtomicRmw(op, p, v) => {
                        w.record(38, &[rel(*p), rel(*v), *op as u64, 0, 6, 1])
                    }
                    Op::CmpXchg(p, c, n) => {
                        w.record(46, &[rel(*p), rel(*c), rel(*n), 0, 6, 1, 6, 0]);
                    }
                }
                if !self.is_void(inst.ty) {
                    inst_id += 1;
                }
            }
            match b.term.expect("unterminated block") {
                Term::Ret => w.record(10, &[]),
                Term::Br(t) => w.record(11, &[target(t)]),
                Term::CondBr(c, t, f) => {
                    let a = abs(c);
                    assert!(a < inst_id);
                    w.record(11, &[target(t), target(f), u64::from(inst_id - a)]);
                }
            }
        }
        w.exit();
        w.exit();
        w.finish()
    }
}

const PROOF_VISITS: u32 = 1 << 14;

const MODULE_BLOCK: u64 = 8;
const PARAMATTR_BLOCK: u64 = 9;
const PARAMATTR_GROUP_BLOCK: u64 = 10;
const CONSTANTS_BLOCK: u64 = 11;
const FUNCTION_BLOCK: u64 = 12;
const VALUE_SYMTAB_BLOCK: u64 = 14;
const METADATA_BLOCK: u64 = 15;
const TYPE_BLOCK: u64 = 17;

/// Calls `f` with every value `op` reads, in operand order.
pub(self) fn for_each_operand(op: &Op, mut f: impl FnMut(V)) {
    match op {
        Op::Bin(_, a, b, _) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(*a);
            f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(*a);
            f(*b);
            f(*c);
        }
        Op::Call(_, args) => args.iter().copied().for_each(f),
        Op::Phi(inc) => inc.iter().for_each(|x| f(x.0)),
        Op::Gep(_, p, idx) => {
            f(*p);
            idx.iter().copied().for_each(f);
        }
    }
}

fn map_operands(op: &mut Op, mut f: impl FnMut(&mut V)) {
    match op {
        Op::Bin(_, a, b, _) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(a);
            f(b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => f(v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(a);
            f(b);
            f(c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(f),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| f(&mut x.0)),
        Op::Gep(_, p, idx) => {
            f(p);
            idx.iter_mut().for_each(f);
        }
    }
}

/// A block's successors (at most two), without allocating.
struct Succs {
    to: [usize; 2],
    len: usize,
}

impl std::ops::Deref for Succs {
    type Target = [usize];
    fn deref(&self) -> &[usize] {
        &self.to[..self.len]
    }
}

pub(self) fn successors(term: Option<Term>) -> Succs {
    match term {
        Some(Term::Br(t)) => Succs { to: [t, 0], len: 1 },
        Some(Term::CondBr(_, t, f)) => Succs { to: [t, f], len: 2 },
        _ => Succs { to: [0, 0], len: 0 },
    }
}

/// LLVM's signed VBR operand: magnitude shifted left, sign in bit 0.
fn signed(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        (v.unsigned_abs() << 1) | 1
    }
}

/// The bitstream: little-endian 32-bit words filled from bit 0.
#[derive(Default)]
struct Writer {
    words: Vec<u32>,
    cur: u64,
    bits: u32,
    /// Per open block: abbreviation width, index of its length word.
    stack: Vec<(u32, usize)>,
}

impl Writer {
    fn with_capacity(words: usize) -> Self {
        Self {
            words: Vec::with_capacity(words),
            cur: 0,
            bits: 0,
            stack: Vec::with_capacity(4),
        }
    }

    #[inline]
    fn width(&self) -> u32 {
        self.stack.last().map_or(2, |b| b.0)
    }

    #[inline]
    fn emit(&mut self, v: u64, width: u32) {
        debug_assert!(width <= 32 && (width == 64 || v >> width == 0));
        self.cur |= v << self.bits;
        self.bits += width;
        if self.bits >= 32 {
            self.words.push(self.cur as u32);
            self.cur >>= 32;
            self.bits -= 32;
        }
    }

    #[inline]
    fn vbr(&mut self, mut v: u64, width: u32) {
        let hi = 1u64 << (width - 1);
        if v < hi {
            self.emit(v, width);
            return;
        }
        while v >= hi {
            self.emit((v & (hi - 1)) | hi, width);
            v >>= width - 1;
        }
        self.emit(v, width);
    }

    fn align(&mut self) {
        if self.bits > 0 {
            self.words.push(self.cur as u32);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.emit(u64::from(x), 8);
        }
    }

    fn enter(&mut self, id: u64, width: u32) {
        self.emit(1, self.width()); // ENTER_SUBBLOCK
        self.vbr(id, 8);
        self.vbr(u64::from(width), 4);
        self.align();
        self.words.push(0);
        self.stack.push((width, self.words.len()));
    }

    fn exit(&mut self) {
        self.emit(0, self.width()); // END_BLOCK
        self.align();
        let (_, start) = self.stack.pop().expect("open block");
        self.words[start - 1] = (self.words.len() - start) as u32;
    }

    /// An unabbreviated record.
    fn record(&mut self, code: u64, ops: &[u64]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr(ops.len() as u64, 6);
        for &o in ops {
            self.vbr(o, 6);
        }
    }

    /// An unabbreviated record with `prefix` operands followed by raw bytes
    /// encoded as VBR6 operands (bit-exact with `chars()` without allocating).
    fn record_bytes(&mut self, code: u64, prefix: &[u64], bytes: &[u8]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr((prefix.len() + bytes.len()) as u64, 6);
        for &o in prefix {
            self.vbr(o, 6);
        }
        for &b in bytes {
            self.vbr(u64::from(b), 6);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align();
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proven_most_bounds_integer_arithmetic_and_nothing_built_of_floats() {
        let mut m = Module::default();
        let b = m.new_block();
        let (i32t, i8t, f32t) = (m.int(32), m.int(8), m.float());
        let one = m.f32(0x3F80_0000);
        let x = m.cast(b, Cast::Bitcast, one, i32t);
        let [mask, k4, k8, k16, near] = [0xFFFF, 4, 8, 16, 0xFFFF_0001].map(|v| m.i32(v));
        let low = m.bin(b, Bin::And, x, mask);
        let shifted = m.bin(b, Bin::Shl, low, k4);
        let past = m.bin(b, Bin::Shl, shifted, k16);
        let wraps = m.bin(b, Bin::Add, low, near);
        let top = m.bin(b, Bin::LShr, x, k8);
        let byte = m.cast(b, Cast::Trunc, x, i8t);
        let widened = m.cast(b, Cast::ZExt, byte, i32t);
        let float = m.cast(b, Cast::Bitcast, low, f32t);
        let sum = m.bin(b, Bin::Add, float, float);
        let back = m.cast(b, Cast::Bitcast, sum, i32t);
        let bounds = [x, low, shifted, past, wraps, top, widened, back].map(|v| m.proven_most(v));
        assert_eq!(bounds, [None, Some(0xFFFF), Some(0xF_FFF0), None, None, Some(0xFF_FFFF), Some(0xFF), None]);
        let by_unknown = [Bin::LShr, Bin::Shl, Bin::UDiv, Bin::URem].map(|op| m.bin(b, op, low, x));
        assert_eq!(by_unknown.map(|v| m.proven_most(v)), [Some(0xFFFF), None, None, None]);
        let by_known = [(Bin::UDiv, low, k8), (Bin::URem, x, k16)].map(|(op, a, k)| m.bin(b, op, a, k));
        assert_eq!(by_known.map(|v| m.proven_most(v)), [Some(0x1FFF), Some(15)]);
    }

    #[test]
    fn proven_most_gives_up_at_once_on_a_shared_value_added_to_itself_35_times() {
        let mut m = Module::default();
        let b = m.new_block();
        let [one, two, low5, mask] = [1, 2, 31, 0xFFFF].map(|v| m.i32(v));
        let doubled = (0..35).fold(one, |d, _| m.bin(b, Bin::Add, d, d));
        let past = m.bin(b, Bin::Add, doubled, two);
        let by = m.bin(b, Bin::And, past, low5);
        let shifted = m.bin(b, Bin::LShr, mask, by);
        assert_eq!(m.proven_most(shifted), Some(0xFFFF));
        assert_eq!(m.proven_most(doubled), None);
        let few = (0..10).fold(one, |d, _| m.bin(b, Bin::Add, d, d));
        let by_few = m.bin(b, Bin::And, few, low5);
        let few_past = m.bin(b, Bin::Add, by_few, two);
        let exact = m.bin(b, Bin::LShr, mask, few_past);
        assert_eq!([few, exact].map(|v| m.proven_most(v)), [Some(1024), Some(0x3FFF)]);
    }

    #[test]
    fn writer_record_bytes_and_finish_match_reference() {
        let payloads: &[(&[u64], &[u8])] = &[
            (&[], b""),
            (&[], b"dxil-ms-dx"),
            (&[0], b"dbg"),
            (&[42, 999], b"dx.op.rawBufferLoad.i32"),
            (
                &[],
                b"e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64",
            ),
        ];
        for &(prefix, bytes) in payloads {
            let mut w_new = Writer::with_capacity(16);
            w_new.enter(MODULE_BLOCK, 3);
            w_new.record_bytes(6, prefix, bytes);
            w_new.exit();
            let got = w_new.finish();

            let mut w_ref = Writer::default();
            w_ref.enter(MODULE_BLOCK, 3);
            let mut ops = prefix.to_vec();
            ops.extend(bytes.iter().map(|&b| u64::from(b)));
            w_ref.record(6, &ops);
            w_ref.exit();
            w_ref.align();
            let expected: Vec<u8> = w_ref.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn primitive_type_cache_preserves_insertion_order_and_single_latches() {
        let mut m = Module::default();
        let f = m.float();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let i8t = m.int(8);
        let void = m.void();
        assert_eq!(m.types, vec![TypeDef::Float, TypeDef::Int(32), TypeDef::Int(1), TypeDef::Int(8), TypeDef::Void]);
        assert_eq!(m.float(), f);
        assert_eq!(m.int(32), i32t);
        assert_eq!(m.int(1), i1t);
        assert_eq!(m.int(8), i8t);
        assert_eq!(m.void(), void);

        // Nested loop with shared latch (triggers split_shared_latches + unify_latches).
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        let _main = m.function("main", fty, None, true);
        let entry = m.new_block();
        let outer = m.new_block();
        let inner = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();
        let zero = m.i32(0);
        let one = m.i32(1);
        let p_outer = m.phi(outer, i32t);
        let p_inner = m.phi(inner, i32t);
        let next = m.bin(latch, Bin::Add, p_inner, one);
        let c1 = m.cmp(latch, pred::IULT, next, one);
        let c2 = m.cmp(outer, pred::EQ, p_outer, zero);
        m.terminate(entry, Term::Br(outer));
        m.terminate(outer, Term::CondBr(c2, inner, exit));
        m.terminate(inner, Term::Br(latch));
        m.terminate(latch, Term::CondBr(c1, inner, outer));
        m.terminate(exit, Term::Ret);
        m.set_phi(p_outer, vec![(zero, entry), (next, latch)]);
        m.set_phi(p_inner, vec![(p_outer, outer), (next, latch)]);

        m.single_latches();
        let bytes = m.write();
        assert!(bytes.starts_with(b"BC\xC0\xDE"));
    }

    fn is_strict(strict: &[bool], value: V) -> bool {
        let V::Inst(i) = value else { unreachable!() };
        strict[i as usize]
    }

    #[test]
    fn strict_fp_traces_denominator_through_division() {
        let mut m = Module::default();
        let b = m.new_block();
        let float = m.float();
        let ptr = m.global("in", float, 3);
        let [a, x, y] = std::array::from_fn(|_| m.load(b, ptr));
        let one = m.f32(1.0f32.to_bits());
        let product = m.bin(b, Bin::Mul, a, x);
        let denominator = m.bin(b, Bin::Add, product, y);
        let reciprocal = m.bin(b, Bin::SDiv, one, denominator);
        m.cmp(b, pred::UNO, reciprocal, one);

        let strict = m.strict_fp_insts();
        assert!(is_strict(&strict, reciprocal));
        assert!(is_strict(&strict, denominator));
        assert!(is_strict(&strict, product));
    }

    #[test]
    fn strict_fp_traces_both_inputs_of_guarded_output_consumers() {
        for op in [Bin::Add, Bin::Sub, Bin::Mul] {
            let mut s = crate::emit::shader::Shader::new(false);
            let b = s.entry;
            let ptr = s.m.global("in", s.t.f32, 3);
            let [x, y] = std::array::from_fn(|_| s.m.load(b, ptr));
            let one = s.m.f32(1.0f32.to_bits());
            let denominator = s.m.bin(b, Bin::Add, x, one);
            let reciprocal = s.m.bin(b, Bin::SDiv, one, denominator);
            let scale = s.m.bin(b, Bin::Mul, x, y);
            let output = s.m.bin(b, op, reciprocal, scale);
            let zero = s.m.i32(0);
            let col = s.m.i8(0);
            s.op(
                b,
                "storeOutput.f32",
                Attr::NoUnwind,
                s.t.void,
                5,
                &[zero, zero, col, output],
            );
            s.m.set_strict_outputs(vec![0]);

            let strict = s.m.strict_fp_insts();
            assert!(is_strict(&strict, output));
            assert!(is_strict(&strict, denominator));
            assert!(is_strict(&strict, scale));

            // Ordinary shading keeps the local guards without making their inputs strict.
            s.m.set_strict_outputs(vec![]);
            let local = s.m.strict_fp_insts();
            assert!(is_strict(&local, reciprocal));
            assert!(is_strict(&local, output));
            assert!(!is_strict(&local, denominator));
            assert!(!is_strict(&local, scale));
        }
    }

    #[test]
    fn strict_fp_protects_is_special_float_and_lds_roundtrip() {
        let mut s = crate::emit::shader::Shader::new(false);
        let b = s.entry;
        let ptr = s.m.global("lds", s.t.f32, 3);
        let in_ptr = s.m.global("in", s.t.f32, 3);
        let [x, y, z] = std::array::from_fn(|_| s.m.load(b, in_ptr));
        let stored_val = s.m.bin(b, Bin::Mul, x, y);
        s.m.store(b, ptr, stored_val);
        let loaded = s.m.load(b, ptr);
        s.op(b, "isSpecialFloat.f32", Attr::ReadNone, s.t.i1, 10, &[loaded]);
        let unrelated = s.m.bin(b, Bin::Mul, y, z);

        let strict = s.m.strict_fp_insts();
        assert!(is_strict(&strict, loaded));
        assert!(is_strict(&strict, stored_val));
        assert!(!is_strict(&strict, unrelated));
    }
}
