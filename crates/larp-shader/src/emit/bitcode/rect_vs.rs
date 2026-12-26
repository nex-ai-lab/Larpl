//! Automated zero-HLSL `TOPO(19)` (`RECTANGLES`) vertex shader analysis and
//! rewriting (`LARP_AUTO_ZERO_GS`).
//!
//! Eliminates `rect_list_gs` Geometry Shaders across console rectangle-list
//! pipelines purely by automated DXIL SSA analysis & transformation:
//!
//! 1. [`RectVsPlan::TiledVertsPerTile3To6`]: Structural detection of vertex
//!    shaders that compute `tile = vid / vertsPerTile`, `local = vid % vertsPerTile`
//!    and `l' = local > 2 ? local + 2 : local`, `cx = l' & 2`, `cy = (l' << 1) & 2`
//!    (e.g. title's `VS_TiledLighting_*` family, which already contains a
//!    built-in 6-verts-per-tile triangle-list mode when `vertsPerTile == 6`).
//!    Rewritten in-place by replacing the loaded `vertsPerTile` with
//!    `select(v == 3, 6, v)` and swapping `local` `3 <-> 4` when `v == 3` so
//!    both emitted triangles share the exact same CCW/CW winding as `rect_list_gs`.
//! 2. [`RectVsPlan::ExpandVertexIdGeneral`]: General automated 3-corner SSA
//!    rewriter for any other side-effect-free `SV_VertexID`-only `TOPO(19)` VS:
//!    maps `vid6 -> (rect = vid6 / 6, slot = vid6 % 6)`, evaluates the original
//!    VS body for `rect * 3 + {0, 1, 2}`, runs the exact `rect_list_gs`
//!    right-angle corner detector and `fourth = a + b - corner` synthesis, and
//!    selects the exact 6-vertex triangle-list slot `[p0, p1, third, p0, fifth, sixth]`.
//! 3. [`RectVsPlan::AffineVertexBuffer`]: Automated static proof that an IA
//!    vertex-buffer `TOPO(19)` VS (such as `VS_TileGridDefaultPass`, `e732a8b4`)
//!    reads zero `SV_VertexID`, has separable axis-aligned affine float outputs,
//!    and emits a constant positive `SV_Position.w` — allowing the host to
//!    complete the 3-vertex VB into 6 triangle-list vertices without a GS or
//!    any shader rewrite.
//! 4. [`RectVsPlan::FallbackGs`]: Ineligible VS cleanly falls back to
//!    `rect_list_gs`.

use crate::det::{HashMap, HashSet};

use super::super::container::SigElement;
use super::{
    Attr, Bin, Cast, Inst, Module, Op, Term, Ty, TypeDef, V, for_each_operand, map_operands, pred,
};

pub use larp_shader_abi::emit::RectVsPlan;

/// Matched `l' = local > 2 ? local + 2 : local` corner site in a tiled VS.
#[derive(Debug, Clone, Copy)]
struct LPrimeSite {
    block: usize,
    loc: V,
    add2_id: u32,
    gt2_id: u32,
    lp_id: u32,
}

/// Matched title `VS_TiledLighting_*` structural pattern.
#[derive(Debug, Clone)]
struct Tiled3To6Match {
    vpt_id: u32,
    sites: Vec<LPrimeSite>,
}

/// Recorded `dx.op.storeOutput.*` call site in the exit block.
#[derive(Debug, Clone, Copy)]
struct OutputStore {
    inst_id: u32,
    sig_id: u32,
    col: u8,
    val: V,
    func: u32,
}

/// Maximum instruction count for general 3-corner SSA cloning.
const MAX_GENERAL_EXPAND_INSTS: usize = 2048;

impl Module {
    /// Returns true if the module contains any memory store, atomic, barrier,
    /// stream emit/cut, or pixel discard.
    fn rect_has_side_effects(&self) -> bool {
        for blk in &self.blocks {
            for &id in &blk.body {
                match &self.insts[id as usize].op {
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => return true,
                    Op::Call(f, _) => {
                        let name = self.funcs[*f as usize].name.as_str();
                        if name.contains("Store")
                            || (name.contains("store") && !name.starts_with("dx.op.storeOutput."))
                            || name.contains("atomic")
                            || name.contains("Atomic")
                            || name.contains("barrier")
                            || name.contains("discard")
                            || name.contains("emit")
                            || name.contains("cut")
                            || name.contains("setMesh")
                        {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
        }
        false
    }

    /// Returns `(has_live_vb_input, vid_input_ids, live_vid_loads)`.
    fn rect_input_usage(&self, inputs: &[SigElement]) -> (bool, Vec<u32>, Vec<u32>) {
        let mut has_live_vb = false;
        let mut vid_sig_ids = Vec::new();
        let mut vid_loads = Vec::new();
        for blk in &self.blocks {
            for &id in &blk.body {
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && self.funcs[*f as usize].name.starts_with("dx.op.loadInput.")
                    && let Some(&sig_v) = args.get(1)
                    && let Some((_, sig_id)) = self.int_k(sig_v)
                    && let Some(elem) = inputs.get(sig_id as usize)
                {
                    if elem.kind == 0 {
                        has_live_vb = true;
                    } else if elem.kind == 1 {
                        if !vid_sig_ids.contains(&(sig_id as u32)) {
                            vid_sig_ids.push(sig_id as u32);
                        }
                        vid_loads.push(id);
                    }
                }
            }
        }
        (has_live_vb, vid_sig_ids, vid_loads)
    }

    fn rect_has_position_output(outputs: &[SigElement]) -> Option<usize> {
        if outputs.iter().any(|e| e.row.is_none()) {
            return None;
        }
        outputs
            .iter()
            .position(|e| e.kind == 3 && e.comp == 9 && e.cols == 4)
    }

    /// Matches `Op::Bin(Bin::Add, a, b, _)` where one side is `k` and returns the other.
    fn rect_add_const(&self, v: V, k: u64) -> Option<V> {
        let V::Inst(id) = v else { return None };
        let Op::Bin(Bin::Add, a, b, _) = self.insts[id as usize].op else {
            return None;
        };
        if self.int_k(a) == Some((32, k)) {
            Some(b)
        } else if self.int_k(b) == Some((32, k)) {
            Some(a)
        } else {
            None
        }
    }

    /// Matches `Op::Bin(Bin::And, a, b, _)` where one side is `k` and returns the other.
    fn rect_and_const(&self, v: V, k: u64) -> Option<V> {
        let V::Inst(id) = v else { return None };
        let Op::Bin(Bin::And, a, b, _) = self.insts[id as usize].op else {
            return None;
        };
        if self.int_k(a) == Some((32, k)) {
            Some(b)
        } else if self.int_k(b) == Some((32, k)) {
            Some(a)
        } else {
            None
        }
    }

    /// Matches unsigned `x > 2` (either `IULT(2, x)` or `IUGT(x, 2)`).
    fn rect_cmp_gt2(&self, v: V) -> Option<V> {
        let V::Inst(id) = v else { return None };
        match self.insts[id as usize].op {
            Op::Cmp(pred::IULT, a, b) if self.int_k(a) == Some((32, 2)) => Some(b),
            Op::Cmp(pred::IUGT, a, b) if self.int_k(b) == Some((32, 2)) => Some(a),
            _ => None,
        }
    }

    /// Matches unsigned `x <= 2` (either `IULE(x, 2)` or `IUGE(2, x)`).
    fn rect_cmp_le2(&self, v: V) -> Option<V> {
        let V::Inst(id) = v else { return None };
        match self.insts[id as usize].op {
            Op::Cmp(pred::IULE, a, b) if self.int_k(b) == Some((32, 2)) => Some(a),
            Op::Cmp(pred::IUGE, a, b) if self.int_k(a) == Some((32, 2)) => Some(b),
            _ => None,
        }
    }

    /// Checks whether `vpt_id` is an entry-block `i32` value loaded from a
    /// read-only buffer (`rawBufferLoad`, `cbufferLoadLegacy`, or `bufferLoad`)
    /// through an optional `Bitcast`.
    fn rect_is_readonly_loaded_i32(&self, vpt_id: u32) -> bool {
        if self.blocks.is_empty() || !self.blocks[0].body.contains(&vpt_id) {
            return false;
        }
        if self.types[self.insts[vpt_id as usize].ty.0 as usize] != TypeDef::Int(32) {
            return false;
        }
        let mut cur = V::Inst(vpt_id);
        for _ in 0..4 {
            let V::Inst(id) = cur else { return false };
            match &self.insts[id as usize].op {
                Op::Cast(Cast::Bitcast, src) => cur = *src,
                Op::Extract(agg, _) => cur = *agg,
                Op::Call(f, _) => {
                    let name = self.funcs[*f as usize].name.as_str();
                    return name.starts_with("dx.op.rawBufferLoad.")
                        || name.starts_with("dx.op.cbufferLoadLegacy.")
                        || name.starts_with("dx.op.bufferLoad.");
                }
                _ => return false,
            }
        }
        false
    }

    /// Extracts the divisor `vpt_id` from a remainder-correction `local` value:
    /// `select(icmp ule(vpt, r), sub(r, vpt), r)` (or `urem(_, vpt)`).
    fn rect_extract_vpt_from_local(&self, loc: V) -> Option<u32> {
        let V::Inst(id) = loc else { return None };
        match self.insts[id as usize].op {
            Op::Bin(Bin::URem, _, V::Inst(vpt_id), _) => Some(vpt_id),
            Op::Select(cond, t_v, f_v) => {
                let V::Inst(cond_id) = cond else { return None };
                let (sub_v, rem_v) = match self.insts[cond_id as usize].op {
                    Op::Cmp(pred::IULE | pred::IUGE, _, _) => (t_v, f_v),
                    Op::Cmp(pred::IULT | pred::IUGT, _, _) => (f_v, t_v),
                    _ => return None,
                };
                let V::Inst(sub_id) = sub_v else { return None };
                let Op::Bin(Bin::Sub, sub_lhs, V::Inst(vpt_id), _) = self.insts[sub_id as usize].op
                else {
                    return None;
                };
                if sub_lhs != rem_v {
                    return None;
                }
                let cond_uses_vpt = match self.insts[cond_id as usize].op {
                    Op::Cmp(pred::IULE | pred::IULT, a, _) => a == V::Inst(vpt_id),
                    Op::Cmp(pred::IUGE | pred::IUGT, _, b) => b == V::Inst(vpt_id),
                    _ => false,
                };
                cond_uses_vpt.then_some(vpt_id)
            }
            _ => None,
        }
    }

    /// Confirms `vpt_id` actually divides `SV_VertexID` (`vid_loads`) in block 0.
    fn rect_vpt_divides_vid(&self, vpt_id: u32, vid_loads: &[u32]) -> bool {
        if self.blocks.is_empty() || vid_loads.is_empty() {
            return false;
        }
        let vid_set: HashSet<u32> = vid_loads.iter().copied().collect();
        for &id in &self.blocks[0].body {
            match self.insts[id as usize].op {
                Op::Bin(Bin::UDiv | Bin::URem, V::Inst(lhs), V::Inst(rhs), _)
                    if vid_set.contains(&lhs) && rhs == vpt_id =>
                {
                    return true;
                }
                Op::Bin(Bin::Sub, V::Inst(lhs), V::Inst(rhs), _) if vid_set.contains(&lhs) => {
                    if let Op::Bin(Bin::Mul, a, b, _) = self.insts[rhs as usize].op
                        && (a == V::Inst(vpt_id) || b == V::Inst(vpt_id))
                    {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    /// Structurally matches title's `VS_TiledLighting_*` built-in 6-verts-per-tile
    /// pattern with zero hash allowlists.
    fn match_tiled_3to6(
        &self,
        inputs: &[SigElement],
        outputs: &[SigElement],
    ) -> Option<Tiled3To6Match> {
        if outputs.len() != 1 || Self::rect_has_position_output(outputs).is_none() {
            return None;
        }
        if self.rect_has_side_effects() {
            return None;
        }
        let (has_live_vb, _, vid_loads) = self.rect_input_usage(inputs);
        if has_live_vb || vid_loads.is_empty() {
            return None;
        }

        let mut shl1_of: HashMap<u32, Vec<u32>> = HashMap::default();
        let mut and2_inputs: HashSet<u32> = HashSet::default();
        for blk in &self.blocks {
            for &id in &blk.body {
                if let Some(V::Inst(src)) = self.rect_and_const(V::Inst(id), 2) {
                    and2_inputs.insert(src);
                }
                if let Op::Bin(Bin::Shl, V::Inst(src), by, _) = self.insts[id as usize].op
                    && self.int_k(by) == Some((32, 1))
                {
                    shl1_of.entry(src).or_default().push(id);
                }
            }
        }

        let mut sites = Vec::new();
        let mut vpt_id: Option<u32> = None;

        for (b, blk) in self.blocks.iter().enumerate() {
            for &lp_id in &blk.body {
                let Op::Select(cond, t_v, f_v) = self.insts[lp_id as usize].op else {
                    continue;
                };
                if !and2_inputs.contains(&lp_id) {
                    continue;
                }
                let feeds_cy = shl1_of
                    .get(&lp_id)
                    .is_some_and(|shls| shls.iter().any(|s| and2_inputs.contains(s)));
                if !feeds_cy {
                    continue;
                }
                let matched = if let Some(loc) = self.rect_cmp_gt2(cond)
                    && f_v == loc
                    && self.rect_add_const(t_v, 2) == Some(loc)
                    && let (V::Inst(add2_id), V::Inst(gt2_id)) = (t_v, cond)
                {
                    Some((loc, add2_id, gt2_id))
                } else if let Some(loc) = self.rect_cmp_le2(cond)
                    && t_v == loc
                    && self.rect_add_const(f_v, 2) == Some(loc)
                    && let (V::Inst(add2_id), V::Inst(gt2_id)) = (f_v, cond)
                {
                    Some((loc, add2_id, gt2_id))
                } else {
                    None
                };
                let Some((loc, add2_id, gt2_id)) = matched else {
                    continue;
                };
                let this_vpt = self.rect_extract_vpt_from_local(loc)?;
                match vpt_id {
                    None => vpt_id = Some(this_vpt),
                    Some(prev) if prev == this_vpt => {}
                    Some(_) => return None,
                }
                sites.push(LPrimeSite {
                    block: b,
                    loc,
                    add2_id,
                    gt2_id,
                    lp_id,
                });
            }
        }

        let vpt_id = vpt_id?;
        if sites.is_empty() {
            return None;
        }
        if !self.rect_is_readonly_loaded_i32(vpt_id) {
            return None;
        }
        if !self.rect_vpt_divides_vid(vpt_id, &vid_loads) {
            return None;
        }
        Some(Tiled3To6Match { vpt_id, sites })
    }

    /// Applies the matched `TiledVertsPerTile3To6` rewrite in-place.
    fn apply_tiled_3to6(&mut self, m: &Tiled3To6Match) -> bool {
        let i32_ty = self.int(32);
        let i1_ty = self.int(1);
        let c3 = self.i32(3);
        let c4 = self.i32(4);
        let c6 = self.i32(6);

        let Some(vpt_pos) = self.blocks[0].body.iter().position(|&id| id == m.vpt_id) else {
            return false;
        };

        let is3_id = self.insts.len() as u32;
        self.insts.push(Inst {
            ty: i1_ty,
            op: Op::Cmp(pred::EQ, V::Inst(m.vpt_id), c3),
        });
        let vpt6_id = self.insts.len() as u32;
        self.insts.push(Inst {
            ty: i32_ty,
            op: Op::Select(V::Inst(is3_id), c6, V::Inst(m.vpt_id)),
        });

        // Replace all existing uses of `vpt_id` with `vpt6_id`.
        let old_vpt = V::Inst(m.vpt_id);
        let new_vpt = V::Inst(vpt6_id);
        for blk in &mut self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut self.insts[id as usize].op, |v| {
                    if *v == old_vpt {
                        *v = new_vpt;
                    }
                });
            }
            if let Some(Term::CondBr(ref mut c, _, _)) = blk.term
                && *c == old_vpt
            {
                *c = new_vpt;
            }
        }

        // Insert `is3` and `vpt6` right after `vpt_id` in block 0.
        self.blocks[0]
            .body
            .splice(vpt_pos + 1..vpt_pos + 1, [is3_id, vpt6_id]);

        // At each `l'` site, insert the `is3`-gated `3 <-> 4` swap on `local`
        // so Tri 1 `(v2, v1, v3)` has the exact same winding as Tri 0 `(v0, v1, v2)`.
        for site in &m.sites {
            let body = &self.blocks[site.block].body;
            let earliest = [site.add2_id, site.gt2_id, site.lp_id]
                .into_iter()
                .filter_map(|target| body.iter().position(|&id| id == target))
                .min();
            let Some(insert_at) = earliest else {
                return false;
            };
            let is_l3 = self.insts.len() as u32;
            self.insts.push(Inst {
                ty: i1_ty,
                op: Op::Cmp(pred::EQ, site.loc, c3),
            });
            let is_l4 = self.insts.len() as u32;
            self.insts.push(Inst {
                ty: i1_ty,
                op: Op::Cmp(pred::EQ, site.loc, c4),
            });
            let sw3 = self.insts.len() as u32;
            self.insts.push(Inst {
                ty: i32_ty,
                op: Op::Select(V::Inst(is_l3), c4, site.loc),
            });
            let sw4 = self.insts.len() as u32;
            self.insts.push(Inst {
                ty: i32_ty,
                op: Op::Select(V::Inst(is_l4), c3, V::Inst(sw3)),
            });
            let loc_fixed = self.insts.len() as u32;
            self.insts.push(Inst {
                ty: i32_ty,
                op: Op::Select(V::Inst(is3_id), V::Inst(sw4), site.loc),
            });

            self.blocks[site.block].body.splice(
                insert_at..insert_at,
                [is_l3, is_l4, sw3, sw4, loc_fixed],
            );

            for target in [site.add2_id, site.gt2_id, site.lp_id] {
                map_operands(&mut self.insts[target as usize].op, |v| {
                    if *v == site.loc {
                        *v = V::Inst(loc_fixed);
                    }
                });
            }
        }

        self.verify_after("rect_vs_tiled_3to6");
        true
    }

    /// Checks whether an IA vertex-buffer VS (zero `SV_VertexID` reads) has
    /// provably separable axis-aligned affine float outputs and a constant
    /// positive `SV_Position.w` (e.g. `e732a8b4bea4c0dd`).
    fn match_affine_vb(
        &self,
        inputs: &[SigElement],
        outputs: &[SigElement],
    ) -> bool {
        let Some(pos_out_idx) = Self::rect_has_position_output(outputs) else {
            return false;
        };
        if self.rect_has_side_effects() {
            return false;
        }
        let (has_live_vb, _, vid_loads) = self.rect_input_usage(inputs);
        if !has_live_vb || !vid_loads.is_empty() {
            return false;
        }

        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        enum Aff {
            Const,
            Single(u32, u8),
            Multi,
            NonAffine,
        }
        let merge_add = |a: Aff, b: Aff| match (a, b) {
            (Aff::NonAffine, _) | (_, Aff::NonAffine) => Aff::NonAffine,
            (Aff::Const, x) | (x, Aff::Const) => x,
            (Aff::Single(i1, c1), Aff::Single(i2, c2)) if i1 == i2 && c1 == c2 => {
                Aff::Single(i1, c1)
            }
            _ => Aff::Multi,
        };

        let tree = self.dominator_tree();
        let mut aff: Vec<Aff> = vec![Aff::NonAffine; self.insts.len()];
        let val_aff = |aff: &[Aff], v: V| match v {
            V::Inst(id) => aff[id as usize],
            V::Const(_) | V::Global(_) | V::Func(_) => Aff::Const,
        };
        let is_float_ty = |ty: Ty| {
            matches!(
                self.types[ty.0 as usize],
                TypeDef::Float | TypeDef::Half | TypeDef::Double
            )
        };

        let mut stores: HashMap<(u32, u8), V> = HashMap::default();
        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                aff[p as usize] = Aff::NonAffine;
            }
            for &id in &self.blocks[b].body {
                let inst = &self.insts[id as usize];
                let a = match &inst.op {
                    Op::Bin(Bin::Add | Bin::Sub, x, y, _) if is_float_ty(inst.ty) => {
                        merge_add(val_aff(&aff, *x), val_aff(&aff, *y))
                    }
                    Op::Bin(Bin::Mul, x, y, _) if is_float_ty(inst.ty) => {
                        match (val_aff(&aff, *x), val_aff(&aff, *y)) {
                            (Aff::Const, r) => r,
                            (l, Aff::Const) => l,
                            _ => Aff::NonAffine,
                        }
                    }
                    Op::Cast(Cast::FpExt | Cast::FpTrunc, src) => val_aff(&aff, *src),
                    Op::Call(f, args) => {
                        let name = self.funcs[*f as usize].name.as_str();
                        if name.starts_with("dx.op.loadInput.") {
                            let sig_id = args.get(1).and_then(|&v| self.int_k(v)).map(|(_, k)| k as u32);
                            let col = args.get(3).and_then(|&v| self.int_k(v)).map(|(_, k)| k as u8);
                            match (sig_id, col) {
                                (Some(sid), Some(c)) => match inputs.get(sid as usize) {
                                    Some(e) if e.kind == 0 => {
                                        if matches!(e.comp, 8 | 9) {
                                            Aff::Single(sid, c)
                                        } else {
                                            Aff::NonAffine
                                        }
                                    }
                                    Some(_) => Aff::Const,
                                    None => Aff::NonAffine,
                                },
                                _ => Aff::NonAffine,
                            }
                        } else if name.starts_with("dx.op.tertiary.f")
                            && args.first().and_then(|&v| self.int_k(v)) == Some((32, 46))
                            && args.len() == 4
                        {
                            let (aa, ab, ac) = (
                                val_aff(&aff, args[1]),
                                val_aff(&aff, args[2]),
                                val_aff(&aff, args[3]),
                            );
                            let prod = match (aa, ab) {
                                (Aff::Const, r) => r,
                                (l, Aff::Const) => l,
                                _ => Aff::NonAffine,
                            };
                            merge_add(prod, ac)
                        } else if name.starts_with("dx.op.storeOutput.") {
                            let sig_id = args.get(1).and_then(|&v| self.int_k(v)).map(|(_, k)| k as u32);
                            let col = args.get(3).and_then(|&v| self.int_k(v)).map(|(_, k)| k as u8);
                            if let (Some(sid), Some(c), Some(&val)) = (sig_id, col, args.get(4)) {
                                if stores.insert((sid, c), val).is_some() {
                                    return false;
                                }
                            } else {
                                return false;
                            }
                            Aff::Const
                        } else {
                            let mut all_const = true;
                            for_each_operand(&inst.op, |v| {
                                if val_aff(&aff, v) != Aff::Const {
                                    all_const = false;
                                }
                            });
                            if all_const { Aff::Const } else { Aff::NonAffine }
                        }
                    }
                    _ => {
                        let mut all_const = true;
                        for_each_operand(&inst.op, |v| {
                            if val_aff(&aff, v) != Aff::Const {
                                all_const = false;
                            }
                        });
                        if all_const { Aff::Const } else { Aff::NonAffine }
                    }
                };
                aff[id as usize] = a;
            }
            if let Some(Term::CondBr(cond, _, _)) = self.blocks[b].term
                && val_aff(&aff, cond) != Aff::Const
            {
                return false;
            }
        }

        if stores.is_empty() {
            return false;
        }
        for &val in stores.values() {
            if val_aff(&aff, val) == Aff::NonAffine {
                return false;
            }
        }
        let pos_id = pos_out_idx as u32;
        let (Some(&px), Some(&py), Some(&pw)) = (
            stores.get(&(pos_id, 0)),
            stores.get(&(pos_id, 1)),
            stores.get(&(pos_id, 3)),
        ) else {
            return false;
        };
        let Some(w_bits) = self.f32_constant_bits(pw) else {
            return false;
        };
        let w = f32::from_bits(w_bits);
        if !(w.is_finite() && w > 0.0) {
            return false;
        }
        matches!(
            (val_aff(&aff, px), val_aff(&aff, py)),
            (Aff::Single(ix, cx), Aff::Single(iy, cy)) if (ix, cx) != (iy, cy)
        )
    }

    /// Checks whether the VS qualifies for general 3-corner SSA expansion.
    fn match_general_vid_expand(
        &self,
        inputs: &[SigElement],
        outputs: &[SigElement],
    ) -> Option<(u32, usize, Vec<OutputStore>)> {
        Self::rect_has_position_output(outputs)?;
        if self.rect_has_side_effects() || self.insts.len() > MAX_GENERAL_EXPAND_INSTS {
            return None;
        }
        let (has_live_vb, vid_sig_ids, vid_loads) = self.rect_input_usage(inputs);
        if has_live_vb || vid_sig_ids.len() != 1 || vid_loads.is_empty() {
            return None;
        }
        let tree = self.dominator_tree();
        let mut ret_blocks = Vec::new();
        let mut stores = Vec::new();
        for &b in &tree.order {
            if matches!(self.blocks[b].term, Some(Term::Ret)) {
                ret_blocks.push(b);
            }
            for &id in &self.blocks[b].body {
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && self.funcs[*f as usize].name.starts_with("dx.op.storeOutput.")
                {
                    if !matches!(self.blocks[b].term, Some(Term::Ret)) {
                        return None;
                    }
                    let (_, sig_id) = self.int_k(*args.get(1)?)?;
                    let (_, col) = self.int_k(*args.get(3)?)?;
                    let &val = args.get(4)?;
                    stores.push(OutputStore {
                        inst_id: id,
                        sig_id: sig_id as u32,
                        col: col as u8,
                        val,
                        func: *f,
                    });
                }
            }
        }
        if ret_blocks.len() != 1 || stores.is_empty() {
            return None;
        }
        let mut seen = HashSet::default();
        for st in &stores {
            if !seen.insert((st.sig_id, st.col)) {
                return None;
            }
        }
        Some((vid_sig_ids[0], ret_blocks[0], stores))
    }

    /// Rewrites a general `SV_VertexID`-only VS in SSA to take `vid6`,
    /// evaluate `(v0, v1, v2)` for `rect = vid6 / 6`, run exact `rect_list_gs`
    /// corner detection and `fourth = a + b - corner`, and store the selected
    /// 6-vertex triangle-list slot `[p0, p1, third, p0, fifth, sixth]`.
    fn apply_general_vid_expand(
        &mut self,
        inputs: &[SigElement],
        outputs: &[SigElement],
        vid_sig_id: u32,
        exit_b: usize,
        orig_stores: &[OutputStore],
    ) -> bool {
        let Some(pos_out_idx) = Self::rect_has_position_output(outputs) else {
            return false;
        };
        let tree = self.dominator_tree();
        let reachable: Vec<usize> = tree.order.clone();
        let reachable_set: HashSet<usize> = reachable.iter().copied().collect();
        let store_ids: HashSet<u32> = orig_stores.iter().map(|s| s.inst_id).collect();
        let (_, _, vid_loads_vec) = self.rect_input_usage(inputs);
        let vid_loads: HashSet<u32> = vid_loads_vec.into_iter().collect();

        let orig_blocks = std::mem::take(&mut self.blocks);
        let orig_insts = self.insts.clone();
        self.insts.clear();

        let i32_ty = self.int(32);
        let i8_ty = self.int(8);
        let f32_ty = self.float();
        let f16_ty = self.half();

        let entry = self.new_block();
        let load_ty = self.func_ty(i32_ty, vec![i32_ty, i32_ty, i32_ty, i8_ty, i32_ty]);
        let load_fn = self.function("dx.op.loadInput.i32", load_ty, Some(Attr::ReadNone), false);
        let op4 = self.i32(4);
        let sig_c = self.i32(vid_sig_id);
        let z32 = self.i32(0);
        let z8 = self.i8(0);
        let undef32 = self.undef(i32_ty);
        let vid6 = self.call(entry, load_fn, vec![op4, sig_c, z32, z8, undef32]);
        let c6 = self.i32(6);
        let c3 = self.i32(3);
        let c1 = self.i32(1);
        let c2 = self.i32(2);
        let rect = self.bin(entry, Bin::UDiv, vid6, c6);
        let slot = self.bin(entry, Bin::URem, vid6, c6);
        let v0 = self.bin(entry, Bin::Mul, rect, c3);
        let v1 = self.bin(entry, Bin::Add, v0, c1);
        let v2 = self.bin(entry, Bin::Add, v0, c2);
        let vids = [v0, v1, v2];

        let mut clone_entries = [0usize; 3];
        let mut clone_exits = [0usize; 3];
        let mut clone_outs: [HashMap<(u32, u8), V>; 3] = Default::default();

        for (k, &vid_k) in vids.iter().enumerate() {
            let mut bmap: HashMap<usize, usize> = HashMap::default();
            for &ob in &reachable {
                let nb = self.new_block();
                bmap.insert(ob, nb);
            }
            clone_entries[k] = bmap[&0];
            clone_exits[k] = bmap[&exit_b];

            let mut vmap: HashMap<u32, V> = HashMap::default();
            for &ob in &reachable {
                let nb = bmap[&ob];
                for &oid in &orig_blocks[ob].phis {
                    let nid = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: orig_insts[oid as usize].ty,
                        op: Op::Phi(Vec::new()),
                    });
                    self.blocks[nb].phis.push(nid);
                    vmap.insert(oid, V::Inst(nid));
                }
                for &oid in &orig_blocks[ob].body {
                    if vid_loads.contains(&oid) {
                        vmap.insert(oid, vid_k);
                        continue;
                    }
                    if store_ids.contains(&oid) {
                        continue;
                    }
                    let nid = self.insts.len() as u32;
                    self.insts.push(orig_insts[oid as usize].clone());
                    self.blocks[nb].body.push(nid);
                    vmap.insert(oid, V::Inst(nid));
                }
            }

            let remap_v = |v: V| match v {
                V::Inst(u) => vmap.get(&u).copied().unwrap_or(v),
                other => other,
            };

            for &ob in &reachable {
                let nb = bmap[&ob];
                for &oid in &orig_blocks[ob].phis {
                    let V::Inst(nid) = vmap[&oid] else { continue };
                    if let Op::Phi(incoming) = &orig_insts[oid as usize].op {
                        let mapped: Vec<(V, usize)> = incoming
                            .iter()
                            .filter(|&&(_, pred_b)| reachable_set.contains(&pred_b))
                            .map(|&(v, pred_b)| (remap_v(v), bmap[&pred_b]))
                            .collect();
                        self.insts[nid as usize].op = Op::Phi(mapped);
                    }
                }
                for &oid in &orig_blocks[ob].body {
                    if vid_loads.contains(&oid) || store_ids.contains(&oid) {
                        continue;
                    }
                    let V::Inst(nid) = vmap[&oid] else { continue };
                    map_operands(&mut self.insts[nid as usize].op, |v| {
                        *v = remap_v(*v);
                    });
                }
                if ob != exit_b {
                    let term = match orig_blocks[ob].term {
                        Some(Term::Br(t)) => Term::Br(bmap[&t]),
                        Some(Term::CondBr(c, t, f)) => Term::CondBr(remap_v(c), bmap[&t], bmap[&f]),
                        Some(Term::Ret) | None => return false,
                    };
                    self.terminate(nb, term);
                }
            }

            for st in orig_stores {
                clone_outs[k].insert((st.sig_id, st.col), remap_v(st.val));
            }
        }

        let combine = self.new_block();
        self.terminate(entry, Term::Br(clone_entries[0]));
        self.terminate(clone_exits[0], Term::Br(clone_entries[1]));
        self.terminate(clone_exits[1], Term::Br(clone_entries[2]));
        self.terminate(clone_exits[2], Term::Br(combine));

        let pos_id = pos_out_idx as u32;
        let get_pos = |col: u8| -> Option<[V; 3]> {
            Some([
                *clone_outs[0].get(&(pos_id, col))?,
                *clone_outs[1].get(&(pos_id, col))?,
                *clone_outs[2].get(&(pos_id, col))?,
            ])
        };
        let (Some(x), Some(y), Some(w)) = (get_pos(0), get_pos(1), get_pos(3)) else {
            return false;
        };
        let fzero = self.f32(0);
        let mut plain = self.cmp(combine, pred::OGT, w[0], fzero);
        for &other in &w[1..] {
            let one_w = self.cmp(combine, pred::OEQ, other, w[0]);
            plain = self.bin(combine, Bin::And, plain, one_w);
        }
        let btrue = self.bool(true);
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            let sx = self.cmp(combine, pred::OEQ, x[i], x[j]);
            let sy = self.cmp(combine, pred::OEQ, y[i], y[j]);
            let together = self.bin(combine, Bin::And, sx, sy);
            let apart = self.bin(combine, Bin::Xor, together, btrue);
            plain = self.bin(combine, Bin::And, plain, apart);
        }
        let mut corner = [self.bool(false); 3];
        for i in 0..3 {
            let (a, c) = ((i + 1) % 3, (i + 2) % 3);
            let xa = self.cmp(combine, pred::OEQ, x[i], x[a]);
            let yc = self.cmp(combine, pred::OEQ, y[i], y[c]);
            let xc = self.cmp(combine, pred::OEQ, x[i], x[c]);
            let ya = self.cmp(combine, pred::OEQ, y[i], y[a]);
            let one = self.bin(combine, Bin::And, xa, yc);
            let other = self.bin(combine, Bin::And, xc, ya);
            let shares = self.bin(combine, Bin::Or, one, other);
            let mut here = self.bin(combine, Bin::And, shares, plain);
            for &found in &corner[..i] {
                let earlier = self.bin(combine, Bin::Xor, found, btrue);
                here = self.bin(combine, Bin::And, here, earlier);
            }
            corner[i] = here;
        }

        let is_s1 = self.cmp(combine, pred::EQ, slot, c1);
        let is_s2 = self.cmp(combine, pred::EQ, slot, c2);
        let c4 = self.i32(4);
        let c5 = self.i32(5);
        let is_s4 = self.cmp(combine, pred::EQ, slot, c4);
        let is_s5 = self.cmp(combine, pred::EQ, slot, c5);

        let op5 = self.i32(5);
        for st in orig_stores {
            let elem = &outputs[st.sig_id as usize];
            let is_float = matches!(elem.comp, 8 | 9);
            let is_half = elem.comp == 8;
            let raw = [
                clone_outs[0][&(st.sig_id, st.col)],
                clone_outs[1][&(st.sig_id, st.col)],
                clone_outs[2][&(st.sig_id, st.col)],
            ];
            let [p0, p1, p2] = if is_half {
                [
                    self.cast(combine, Cast::FpExt, raw[0], f32_ty),
                    self.cast(combine, Cast::FpExt, raw[1], f32_ty),
                    self.cast(combine, Cast::FpExt, raw[2], f32_ty),
                ]
            } else {
                raw
            };
            let mut fourth = p0;
            if is_float && elem.interp != 1 {
                for (k, (a, c, at)) in [(p1, p2, p0), (p2, p0, p1), (p0, p1, p2)]
                    .into_iter()
                    .enumerate()
                {
                    let sum = self.bin(combine, Bin::Add, a, c);
                    let opposite = self.bin(combine, Bin::Sub, sum, at);
                    fourth = self.select(combine, corner[k], opposite, fourth);
                }
            }
            let third = self.select(combine, corner[0], fourth, p2);
            let fifth = self.select(combine, corner[1], p2, fourth);
            let sixth0 = self.select(combine, corner[0], p2, p1);
            let sixth = self.select(combine, corner[1], fourth, sixth0);

            let v = self.select(combine, is_s1, p1, p0);
            let v = self.select(combine, is_s2, third, v);
            let v = self.select(combine, is_s4, fifth, v);
            let v = self.select(combine, is_s5, sixth, v);
            let out_val = if is_half {
                self.cast(combine, Cast::FpTrunc, v, f16_ty)
            } else {
                v
            };

            let sid_c = self.i32(st.sig_id);
            let col_c = self.i8(st.col);
            self.call(
                combine,
                V::Func(st.func),
                vec![op5, sid_c, z32, col_c, out_val],
            );
        }
        self.terminate(combine, Term::Ret);
        self.verify_after("rect_vs_expand_general");
        true
    }

    /// Runs automated zero-GS classification and (when applicable) in-place VS
    /// rewriting on `self`, returning the selected [`RectVsPlan`].
    pub(crate) fn apply_rect_vs_expansion(
        &mut self,
        inputs: &[SigElement],
        outputs: &[SigElement],
    ) -> RectVsPlan {
        if let Some(m) = self.match_tiled_3to6(inputs, outputs) {
            if self.apply_tiled_3to6(&m) {
                return RectVsPlan::TiledVertsPerTile3To6;
            }
            return RectVsPlan::FallbackGs;
        }
        if let Some((vid_sig_id, exit_b, stores)) = self.match_general_vid_expand(inputs, outputs) {
            let backup_blocks = self.blocks.clone();
            let backup_insts = self.insts.clone();
            if self.apply_general_vid_expand(inputs, outputs, vid_sig_id, exit_b, &stores) {
                return RectVsPlan::ExpandVertexIdGeneral;
            }
            self.blocks = backup_blocks;
            self.insts = backup_insts;
            return RectVsPlan::FallbackGs;
        }
        if self.match_affine_vb(inputs, outputs) {
            return RectVsPlan::AffineVertexBuffer;
        }
        RectVsPlan::FallbackGs
    }
}
